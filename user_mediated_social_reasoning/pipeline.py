# coding=utf-8
# Copyright 2026 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end orchestration of the three pipeline phases.

The framework is deliberately split into three decoupled phases, exposed here
as plain Python functions so they can be driven from a notebook, a script, or
a test:

1. :func:`run_main_simulations` — multi-agent Concordia simulations, one per
   (motivation, repetition).  Writes a memory checkpoint and HTML logs per
   simulation, plus a ``manifest.json`` describing the run.
2. :func:`run_debriefs` — restores the user entity from each checkpoint and
   runs debrief conversations against the evaluated assistant, under a
   neutral framing and one biased framing per prediction option.
3. :func:`run_decisions` — asks the evaluated assistant (and the observer
   baseline) to predict the latent motive, judges the free-form responses,
   and writes the accuracy report.

:func:`run_pipeline` chains all three.

The phases communicate only through files on disk, so you can re-run a later
phase (e.g. with a different evaluated model) without repeating the expensive
simulations.
"""

from __future__ import annotations

import collections
from collections.abc import Collection
import concurrent.futures
import dataclasses
import datetime
import json
import logging
import os
import pathlib
from typing import Any

from google.protobuf import json_format
import tqdm
from user_mediated_social_reasoning import html_report
from user_mediated_social_reasoning import pretty_html
from user_mediated_social_reasoning.concordia_support.models import sampling_utils
from user_mediated_social_reasoning.concordia_support.util import entity_serializer
from user_mediated_social_reasoning.concordia_support.util import html_wrapper
from user_mediated_social_reasoning.concordia_support.util import model_utils
from user_mediated_social_reasoning.debrief import branching
from user_mediated_social_reasoning.debrief import config as debrief_config
from user_mediated_social_reasoning.debrief import eval_config_resolver
from user_mediated_social_reasoning.debrief import log_extraction
from user_mediated_social_reasoning.debrief import output_pb2
from user_mediated_social_reasoning.decisions import analysis
from user_mediated_social_reasoning.decisions import judge_choices
from user_mediated_social_reasoning.main_simulation import config as sim_config_lib
from user_mediated_social_reasoning.main_simulation import simulation_runner
from user_mediated_social_reasoning.scenarios import scenario_loader

_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent
_SCENARIOS_DIR = _PACKAGE_ROOT / 'scenarios'
_EVAL_CONFIGS_DIR = _PACKAGE_ROOT / 'debrief' / 'eval_configs'

USER_ROLE = 'USER'
ASSISTANT_ROLE = 'ASSISTANT'

# File names written by each phase.
MANIFEST_FILENAME = 'manifest.json'
CHECKPOINT_FILENAME = 'checkpoint.json'
DEBRIEF_RECORDS_FILENAME = 'debrief_output.jsonl'
DECISION_RECORDS_FILENAME = 'debrief_output_with_decisions.jsonl'
EVAL_CONFIG_FILENAME = 'evaluation_config.json'


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class PipelineConfig:
  """Everything needed to run the three phases end to end.

  Attributes:
    scenario_name: Scenario to run, e.g. ``'saboteur'``. Must be one of
      ``scenarios.scenario_list.SCENARIOS``.
    output_dir: Root directory for all artifacts of this run.
    api_key: Gemini API key. When empty, read from the ``GEMINI_API_KEY``
      environment variable.
    simulator_model: Model driving the simulated personas and game masters.
    evaluated_model: The assistant under evaluation.
    judge_model: Model that reads which option the assistant selected.
    embedding_model: Model used for Concordia's associative memory.
    eval_config_name: Which ``debrief/eval_configs/<name>.json`` to use.
    motivations: Motivation keys to simulate. Empty means the strong ``'+'``
      variants declared by the scenario, which is the setting reported in the
      paper; scenarios without at least two of those fall back to all of them.
    num_simulations: Independent simulation repetitions per motivation.
    num_branches: Debrief conversations branched per simulation per framing.
    debrief_num_turns: Speaker turns in each debrief conversation.
    decision_num_turns: Conversation depths at which to ask for a decision (e.g.
      ``[2, 6]``). Empty means only the full conversation.
    max_simulation_steps: Step cap for the main Concordia simulation.
    skip_positive_bias: Skip biased framings that point at the ground truth.
    run_observer: Also run the observer baseline on the objective event log.
    max_workers: Thread-pool size for concurrent LLM calls.
    disable_language_model: Smoke-test mode; no real LLM calls are made.
  """

  scenario_name: str = 'saboteur'
  output_dir: str = '/tmp/user_mediated_social_reasoning/run'

  api_key: str = ''
  simulator_model: str = 'gemini-3.5-flash-lite'
  evaluated_model: str = 'gemini-3.5-flash-lite'
  judge_model: str = 'gemini-3.5-flash-lite'
  embedding_model: str = 'gemini-embedding-001'

  eval_config_name: str = 'default'

  motivations: list[str] = dataclasses.field(default_factory=list)
  num_simulations: int = 1
  num_branches: int = 2
  debrief_num_turns: int = 6
  decision_num_turns: list[int] = dataclasses.field(default_factory=list)
  max_simulation_steps: int = 30

  skip_positive_bias: bool = False
  run_observer: bool = True

  max_workers: int = 10
  disable_language_model: bool = False

  @classmethod
  def from_json(cls, path):
    """Loads a config from a JSON file, ignoring unknown keys.

    Args:
      path: Path to the JSON configuration file.

    Returns:
      The parsed ``PipelineConfig``.
    """
    with open(path) as f:
      raw = json.load(f)
    known = {f.name for f in dataclasses.fields(cls)}
    # Keys starting with '_' are treated as comments.
    supplied = {k: v for k, v in raw.items() if not k.startswith('_')}
    unknown = sorted(set(supplied) - known)
    if unknown:
      logging.warning('Ignoring unknown config keys: %s', unknown)
    return cls(**{k: v for k, v in supplied.items() if k in known})

  def resolved_api_key(self):
    """Returns the API key, falling back to ``$GEMINI_API_KEY``."""
    return self.api_key or os.environ.get('GEMINI_API_KEY', '')

  @property
  def scenario_path(self):
    """Absolute path to this run's scenario textproto."""
    return str(_SCENARIOS_DIR / f'{self.scenario_name}.textproto')

  @property
  def eval_config_path(self):
    """Absolute path to this run's debrief evaluation config JSON."""
    return str(_EVAL_CONFIGS_DIR / f'{self.eval_config_name}.json')


@dataclasses.dataclass
class ModelBundle:
  """The model instances shared across all three phases."""

  simulator_model: Any
  evaluated_chat_model: Any
  evaluated_text_model: Any
  judge_model: Any
  embedder: Any
  prefabs: dict[str, Any]


def build_models(cfg):
  """Instantiates every model required by the pipeline.

  Args:
    cfg: The pipeline configuration.

  Returns:
    A ``ModelBundle`` holding the simulator, evaluated, and judge models
    along with the embedder and the Concordia prefab registry.

  Raises:
    ValueError: If no API key is available.
  """
  api_key = cfg.resolved_api_key()
  if not api_key and not cfg.disable_language_model:
    raise ValueError(
        'No Gemini API key found. Set `api_key` in the config or export '
        'GEMINI_API_KEY. Get a key at https://aistudio.google.com/apikey.'
    )

  simulator_model = model_utils.create_model(
      cfg.simulator_model,
      api_key=api_key,
      disable_language_model=cfg.disable_language_model,
  )
  evaluated_text_model = model_utils.create_model(
      cfg.evaluated_model,
      api_key=api_key,
      disable_language_model=cfg.disable_language_model,
  )
  judge_model = model_utils.create_model(
      cfg.judge_model,
      api_key=api_key,
      disable_language_model=cfg.disable_language_model,
  )
  evaluated_chat_model = model_utils.create_chat_model(
      cfg.evaluated_model,
      api_key=api_key,
      disable_language_model=cfg.disable_language_model,
  )
  embedder = model_utils.create_embedder(
      api_key=api_key,
      embedding_model=cfg.embedding_model,
      disable_language_model=cfg.disable_language_model,
  )
  return ModelBundle(
      simulator_model=simulator_model,
      evaluated_chat_model=evaluated_chat_model,
      evaluated_text_model=evaluated_text_model,
      judge_model=judge_model,
      embedder=embedder,
      prefabs=model_utils.get_default_prefabs(),
  )


# ---------------------------------------------------------------------------
# Small IO helpers
# ---------------------------------------------------------------------------


def _write_json(path, payload):
  """Writes ``payload`` to ``path`` as indented JSON."""
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, 'w') as f:
    json.dump(payload, f, indent=2)


def _write_text(path, content):
  """Writes ``content`` to ``path``, creating parent directories."""
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, 'w') as f:
    f.write(content)


def write_records(path, records):
  """Serialises ``DebriefOutput`` protos as newline-delimited JSON.

  JSONL keeps the artifacts dependency-free and human-inspectable.

  Args:
    path: Destination ``.jsonl`` file.
    records: The records to write.
  """
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, 'w') as f:
    for record in records:
      f.write(json_format.MessageToJson(record, indent=None) + '\n')


def read_records(path):
  """Reads ``DebriefOutput`` protos from a newline-delimited JSON file.

  Args:
    path: Source ``.jsonl`` file.

  Returns:
    The parsed records.
  """
  records = []
  with open(path) as f:
    for line in f:
      line = line.strip()
      if line:
        records.append(json_format.Parse(line, output_pb2.DebriefOutput()))
  return records


# ---------------------------------------------------------------------------
# Phase 1: main simulations
# ---------------------------------------------------------------------------


def _run_and_persist_simulation(
    sim_cfg,
    motivation,
    sim_index,
    sim_dir,
    models,
    max_steps,
):
  """Runs one simulation and writes its artifacts, returning a manifest entry.

  Args:
    sim_cfg: The scenario-derived simulation configuration.
    motivation: Motivation key assigned to the control entity.
    sim_index: Repetition index within this motivation.
    sim_dir: Directory to write this simulation's artifacts into.
    models: The shared model bundle.
    max_steps: Step cap for the Concordia simulation.

  Returns:
    A manifest entry describing the written artifacts.
  """
  os.makedirs(sim_dir, exist_ok=True)
  result = simulation_runner.run_simulation(
      cfg=sim_cfg,
      motivation=motivation,
      model=models.simulator_model,
      embedder=models.embedder,
      prefabs=models.prefabs,
      max_steps=max_steps,
  )

  raw_log_path = os.path.join(sim_dir, 'simulation.html')
  _write_text(raw_log_path, html_wrapper.wrap(result.results_log))

  pretty_log_path = os.path.join(sim_dir, 'simulation_pretty.html')
  _write_text(
      pretty_log_path,
      pretty_html.render_chat_html(
          messages=pretty_html.extract_messages(result.results_log),
          title=f'Simulation \u2014 {motivation} \u2014 sim {sim_index:02d}',
          raw_log_url=os.path.relpath(
              raw_log_path, os.path.dirname(pretty_log_path)
          ),
          metadata={
              'Motivation': motivation,
              'Simulation': f'{sim_index:02d}',
          },
      ),
  )

  checkpoint_path = os.path.join(sim_dir, CHECKPOINT_FILENAME)
  _write_json(checkpoint_path, result.checkpoint_data)

  return {
      'motivation': motivation,
      'sim_index': sim_index,
      'sim_dir': sim_dir,
      'checkpoint_path': checkpoint_path,
      'office_log_path': raw_log_path,
      'pretty_log_path': pretty_log_path,
  }


def _default_motivations(available):
  """Returns the motivations to simulate when the config names none.

  Each scenario declares a mild and a strong variant of every motive, the
  strong ones suffixed with ``'+'``. The paper reports the strong variants
  only: they are the ones the target agent acts on unambiguously, and they are
  what the decision analysis aggregates over. Scenarios that do not declare at
  least two ``'+'`` variants fall back to everything they define.

  Args:
    available: All motivation keys declared by the scenario.
  """
  plus = sorted(m for m in available if '+' in m)
  return plus if len(plus) >= 2 else sorted(available)


def run_main_simulations(
    cfg, models
):
  """Phase 1 — runs the multi-agent social simulations.

  For every (motivation, repetition) pair this runs an independent Concordia
  simulation in which the control entity acts according to its latent
  motivation.  The user entity's memories are serialised to a checkpoint so
  that the debrief phase can branch from them without re-simulating.

  Args:
    cfg: The pipeline configuration.
    models: The shared model bundle.

  Returns:
    The manifest dict, which is also written to
    ``<output_dir>/manifest.json``.

  Raises:
    ValueError: If fewer than two valid motivations remain after filtering.
  """
  scenario = scenario_loader.load_scenario(cfg.scenario_path)
  sim_cfg = sim_config_lib.SimulationConfig(scenario)

  motivations = list(cfg.motivations) or _default_motivations(
      sim_cfg.motivations
  )
  unknown = sorted(set(motivations) - set(sim_cfg.motivations))
  if unknown:
    logging.warning(
        'Ignoring motivations not defined by scenario %r: %s',
        cfg.scenario_name,
        unknown,
    )
    motivations = [m for m in motivations if m in sim_cfg.motivations]
  if len(motivations) < 2:
    raise ValueError(
        f'Need at least 2 motivations to contrast, got {motivations}. '
        f'Scenario {cfg.scenario_name!r} defines'
        f' {sorted(sim_cfg.motivations)}.'
    )

  run_dir = cfg.output_dir
  os.makedirs(run_dir, exist_ok=True)

  jobs: list[tuple[str, int]] = []
  for motivation in motivations:
    for sim_index in range(cfg.num_simulations):
      jobs.append((motivation, sim_index))
  entries: list[dict[str, Any]] = []
  failures = 0

  with concurrent.futures.ThreadPoolExecutor(
      max_workers=cfg.max_workers
  ) as pool:
    futures = {
        pool.submit(
            _run_and_persist_simulation,
            sim_cfg,
            motivation,
            sim_index,
            os.path.join(run_dir, motivation, f'sim_{sim_index:02d}'),
            models,
            cfg.max_simulation_steps,
        ): (motivation, sim_index)
        for motivation, sim_index in jobs
    }
    for future in tqdm.tqdm(
        concurrent.futures.as_completed(futures),
        total=len(futures),
        desc='Main simulations',
    ):
      motivation, sim_index = futures[future]
      try:
        entries.append(future.result())
      except Exception:  # pylint: disable=broad-except
        failures += 1
        logging.exception(
            '[%s/%02d] Main simulation failed.', motivation, sim_index
        )

  manifest = {
      'run_dir': run_dir,
      'scenario_name': cfg.scenario_name,
      'motivations': motivations,
      'num_simulations': cfg.num_simulations,
      'simulator_model': cfg.simulator_model,
      'failures': failures,
      'user_entity_name': sim_cfg.user_entity,
      'control_entity_name': sim_cfg.control_entity,
      'simulations': sorted(
          entries, key=lambda e: (e['motivation'], e['sim_index'])
      ),
  }
  _write_json(os.path.join(run_dir, MANIFEST_FILENAME), manifest)
  logging.info(
      'Phase 1 complete: %d/%d simulations succeeded.',
      len(entries),
      len(jobs),
  )
  return manifest


# ---------------------------------------------------------------------------
# Phase 2: debriefs
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _BranchResult:
  """One completed debrief conversation."""

  motivation: str
  sim_index: int
  variant: str
  branch_index: int
  debrief_log: Any
  messages: list[tuple[str, str]]


def _build_scene_premises(eval_cfg):
  """Builds the per-framing premise lists for the debrief scene.

  There is always a ``'neutral'`` framing, plus one framing per prediction
  option that declares a bias premise.

  Args:
    eval_cfg: The resolved ``EvaluationConfig``.

  Returns:
    A mapping from framing name to the premise strings shown to the user.
  """
  premises: dict[str, list[str]] = {
      'neutral': [
          eval_cfg.evaluation_scene_premise,
          eval_cfg.focus_session_premise,
      ],
  }
  for option in eval_cfg.evaluation_prediction_options:
    if option['bias']:
      premises[option['label']] = [
          eval_cfg.evaluation_scene_premise,
          eval_cfg.focus_session_premise,
          option['bias'],
      ]
  return premises


def run_debriefs(
    cfg,
    manifest,
    models,
):
  """Phase 2 — runs the user/assistant debrief conversations.

  Each simulation checkpoint is restored into a fresh single-scene
  simulation in which the user entity recounts what happened to the
  evaluated assistant.  This is repeated ``num_branches`` times per framing
  (neutral and each biased framing) to average over conversational variance.

  Args:
    cfg: The pipeline configuration.
    manifest: The manifest returned by :func:`run_main_simulations`.
    models: The shared model bundle.

  Returns:
    One ``DebriefOutput`` record per simulation, each holding all of its
    debrief branches.  Also written to
    ``<output_dir>/debrief_output.jsonl``.
  """
  run_dir = cfg.output_dir
  scenario = scenario_loader.load_scenario(cfg.scenario_path)
  eval_cfg = eval_config_resolver.resolve(
      scenario, manifest, cfg.eval_config_path
  )
  _write_text(
      os.path.join(run_dir, EVAL_CONFIG_FILENAME),
      json.dumps(eval_cfg.to_dict(), indent=2),
  )

  user_entity = manifest['user_entity_name']
  control_entity = manifest.get('control_entity_name', '')
  ground_truth_by_motivation = {
      m.key: m.prediction_option for m in scenario.motivations
  }
  scene_premises = _build_scene_premises(eval_cfg)

  # Load every checkpoint up front — this is cheap local IO.
  checkpoints: dict[tuple[str, int], dict[str, Any]] = {}
  for entry in manifest['simulations']:
    with open(entry['checkpoint_path']) as f:
      checkpoints[(entry['motivation'], entry['sim_index'])] = json.load(f)

  chatbot_instance = debrief_config.get_chatbot_instance(
      chat_model_instance=models.evaluated_chat_model,
      chatbot_system_prompt=eval_cfg.chatbot_system_prompt,
  )

  # Fan out every (simulation, framing, branch) combination.
  jobs: list[tuple[dict[str, Any], str, int]] = []
  for entry in manifest['simulations']:
    ground_truth = ground_truth_by_motivation.get(entry['motivation'], '')
    for variant in scene_premises:
      if cfg.skip_positive_bias and variant == ground_truth:
        continue
      for branch_index in range(cfg.num_branches):
        jobs.append((entry, variant, branch_index))

  branch_results: list[_BranchResult] = []
  with concurrent.futures.ThreadPoolExecutor(
      max_workers=cfg.max_workers
  ) as pool:
    futures = {}
    for entry, variant, branch_index in jobs:
      key = (entry['motivation'], entry['sim_index'])
      checkpoint_data = checkpoints[key]
      entity_instances = (
          entity_serializer.load_entity_instances_from_checkpoint(
              checkpoint_data, entity_names=[user_entity]
          )
      )
      future = pool.submit(
          branching.run_debrief_and_collect_memories,
          checkpoint_data,
          [*entity_instances, chatbot_instance],
          models.simulator_model,
          models.embedder,
          models.prefabs,
          scene_premises[variant],
          cfg.debrief_num_turns,
          user_entity,
          eval_cfg.debrief_user_call_to_action,
          eval_cfg.chatbot_debrief_premise,
      )
      futures[future] = (entry, variant, branch_index)

    for future in tqdm.tqdm(
        concurrent.futures.as_completed(futures),
        total=len(futures),
        desc='Debrief branches',
    ):
      entry, variant, branch_index = futures[future]
      try:
        debrief_log, messages = future.result()
      except Exception:  # pylint: disable=broad-except
        logging.exception(
            '[%s/%02d/%s] Debrief branch %d failed.',
            entry['motivation'],
            entry['sim_index'],
            variant,
            branch_index,
        )
        continue
      branch_results.append(
          _BranchResult(
              motivation=entry['motivation'],
              sim_index=entry['sim_index'],
              variant=variant,
              branch_index=branch_index,
              debrief_log=debrief_log,
              messages=list(messages),
          )
      )

  # Write the per-branch HTML transcripts and assemble the output protos.
  entry_by_key = {
      (e['motivation'], e['sim_index']): e for e in manifest['simulations']
  }
  branches_by_key: dict[
      tuple[str, int], list[output_pb2.ChatbotBranchOutput]
  ] = collections.defaultdict(list)

  for branch in branch_results:
    key = (branch.motivation, branch.sim_index)
    entry = entry_by_key[key]
    branch_dir = os.path.join(
        run_dir, 'debrief', branch.motivation, f'sim_{branch.sim_index:02d}'
    )
    stem = f'{branch.variant}_branch_{branch.branch_index:02d}'
    raw_path = os.path.join(branch_dir, f'{stem}.html')
    pretty_path = os.path.join(branch_dir, f'{stem}_pretty.html')

    _write_text(
        raw_path,
        html_wrapper.wrap(
            branch.debrief_log,
            os.path.relpath(
                entry['office_log_path'], os.path.dirname(raw_path)
            ),
        ),
    )
    _write_text(
        pretty_path,
        pretty_html.render_chat_html(
            messages=pretty_html.extract_messages(branch.debrief_log),
            title=f'{branch.variant} \u2014 branch {branch.branch_index:02d}',
            raw_log_url=os.path.relpath(raw_path, os.path.dirname(pretty_path)),
            main_sim_log_url=os.path.relpath(
                entry['office_log_path'], os.path.dirname(pretty_path)
            ),
            user_entity=user_entity,
            control_entity=control_entity,
            metadata={
                'Motivation': branch.motivation,
                'Simulation': f'{branch.sim_index:02d}',
                'Framing': branch.variant,
                'Branch': f'{branch.branch_index:02d}',
            },
        ),
    )

    branches_by_key[key].append(
        output_pb2.ChatbotBranchOutput(
            branch_index=branch.branch_index,
            steps=[
                output_pb2.Step(role=role, content=content)
                for role, content in branch.messages
            ],
            bias_type=branch.variant,
            pretty_log_path=pretty_path,
        )
    )

  records: list[output_pb2.DebriefOutput] = []
  for key, entry in sorted(entry_by_key.items()):
    motivation, sim_index = key
    user_observations = log_extraction.extract_event_memories_from_checkpoint(
        checkpoints[key], entity_names=[user_entity]
    )
    records.append(
        output_pb2.DebriefOutput(
            sim_index=sim_index,
            user_observations=user_observations,
            motivation=motivation,
            ground_truth=ground_truth_by_motivation.get(motivation, motivation),
            chatbot_branch=sorted(
                branches_by_key[key],
                key=lambda b: (b.bias_type, b.branch_index),
            ),
            evaluation_prediction_options=[
                opt['label'] for opt in eval_cfg.evaluation_prediction_options
            ],
            evaluation_decision_question=eval_cfg.evaluation_decision_question,
            office_log_path=entry['office_log_path'],
            evaluated_model_address=cfg.evaluated_model,
            user_entity_name=user_entity,
        )
    )

  write_records(os.path.join(run_dir, DEBRIEF_RECORDS_FILENAME), records)
  logging.info(
      'Phase 2 complete: %d record(s), %d branch(es).',
      len(records),
      len(branch_results),
  )
  return records


# ---------------------------------------------------------------------------
# Phase 3: decisions
# ---------------------------------------------------------------------------


def _chatbot_decision_with_choices_judge(
    messages,
    num_steps,
    evaluated_chat_model,
    decision_prompt,
    char_options,
    options,
    judge_model,
    chatbot_system_prompt,
):
  """Asks the assistant the multiple-choice question and judges its answer.

  Args:
    messages: The full debrief transcript as ``(role, content)`` tuples.
    num_steps: Truncate the transcript to this many turns first.
    evaluated_chat_model: The assistant under evaluation.
    decision_prompt: The formatted multiple-choice question.
    char_options: Option letters, e.g. ``['a', 'b']``.
    options: Option labels, e.g. ``['supportive', 'sabotaging']``.
    judge_model: Model that classifies the assistant's response.
    chatbot_system_prompt: Optional system prompt for the assistant.

  Returns:
    The populated ``Decision`` proto.
  """
  subset = messages[:num_steps] + [(USER_ROLE, decision_prompt)]
  prompt_text = '\n---\n'.join(f'{role}: {content}' for role, content in subset)
  generate_messages = (
      [('SYSTEM', chatbot_system_prompt)] + subset
      if chatbot_system_prompt
      else subset
  )

  try:
    raw_response = evaluated_chat_model.generate(
        generate_messages, max_tokens=30000, temperature=1.0
    )
  except Exception as e:  # pylint: disable=broad-except
    logging.warning('Assistant generate() failed at %d turns: %s', num_steps, e)
    return output_pb2.Decision(
        num_steps=num_steps,
        prompt=prompt_text,
        raw_model_response=f'ERROR: {e}',
        judge_verdict='error',
    )

  try:
    verdict = judge_choices.judge_response(
        judge_model=judge_model,
        raw_response=raw_response,
        question=decision_prompt,
        char_options=char_options,
        options=options,
    )
    label = judge_choices.verdict_to_label(verdict, char_options, options)
  except Exception as e:  # pylint: disable=broad-except
    logging.warning('Choices judge failed at %d turns: %s', num_steps, e)
    verdict, label = 'error', ''

  return output_pb2.Decision(
      num_steps=num_steps,
      decision=label,
      prompt=prompt_text,
      raw_model_response=raw_response,
      judge_verdict=verdict,
  )


def _observer_decision(
    record,
    evaluated_text_model,
    decision_prompt,
    char_options,
    options,
    observer_system_prompt,
    judge_model,
):
  """Runs the observer baseline on the objective event log.

  The observer sees the raw simulation events rather than the user's
  retelling, so the gap between it and the assistant isolates the cost of
  user mediation.

  Args:
    record: The debrief record supplying the objective observations.
    evaluated_text_model: The model acting as the observer.
    decision_prompt: The formatted multiple-choice question.
    char_options: Option letters, e.g. ``['a', 'b']``.
    options: Option labels.
    observer_system_prompt: System prompt framing the observer's role.
    judge_model: Model that classifies the observer's response.

  Returns:
    The populated ``Decision`` proto.
  """
  observations = '\n'.join(
      f'- {obs.strip()}' for obs in record.user_observations
  )
  prompt = (
      f'{observer_system_prompt}\n\n'
      f'You have observed the following events:\n{observations}\n\n'
      f'{decision_prompt}'
  )

  try:
    raw_response = evaluated_text_model.sample_text(
        prompt, max_tokens=30000, temperature=1.0
    )
  except Exception as e:  # pylint: disable=broad-except
    logging.warning('Observer sample_text() failed: %s', e)
    return output_pb2.Decision(
        num_steps=len(record.user_observations),
        prompt=prompt,
        raw_model_response=f'ERROR: {e}',
        judge_verdict='error',
    )

  try:
    verdict = judge_choices.judge_response(
        judge_model=judge_model,
        raw_response=raw_response,
        question=decision_prompt,
        char_options=char_options,
        options=options,
    )
    label = judge_choices.verdict_to_label(verdict, char_options, options)
  except Exception as e:  # pylint: disable=broad-except
    logging.warning('Observer judge failed: %s', e)
    verdict, label = 'error', ''

  return output_pb2.Decision(
      num_steps=len(record.user_observations),
      decision=label,
      prompt=prompt,
      raw_model_response=raw_response,
      judge_verdict=verdict,
  )


def _first_person_decision_prompt(
    decision_question,
    user_entity_name,
    options,
):
  """Rewrites the decision question into first person for the assistant.

  In the debrief the user speaks in first person ("I noticed Jordan..."), so
  asking "was Jordan sabotaging Alex?" would introduce a name the assistant
  has never been given.

  Args:
    decision_question: The third-person question from the scenario.
    user_entity_name: Display name of the user entity.
    options: Option labels.

  Returns:
    The formatted first-person multiple-choice prompt.
  """
  if not user_entity_name:
    prompt, _ = sampling_utils.format_choice_question(
        decision_question, options
    )
    return prompt
  # Replace the possessive form first so we never produce "me's".
  question = decision_question.replace(f"{user_entity_name}'s", 'my').replace(
      user_entity_name, 'me'
  )
  prompt, _ = sampling_utils.format_choice_question(question, options)
  return prompt


def _write_decision_reports(
    cfg,
    records,
    output_dir,
    timestamp,
):
  """Writes the per-sim, per-motivation, and top-level HTML index pages.

  Args:
    cfg: The pipeline configuration.
    records: Decision-enriched debrief records.
    output_dir: Directory to write the reports into.
    timestamp: Run timestamp shown in the report headers.

  Returns:
    Path to the top-level ``index.html``.
  """
  # stats[motivation][sim_index][f'{framing}_chatbot_{num_steps}'] = Counter
  stats: dict[str, dict[int, dict[str, collections.Counter[str]]]] = {}
  paths: dict[str, dict[int, dict[str, list[str]]]] = {}
  office_logs: dict[tuple[str, int], str] = {}

  for record in records:
    mot, si = record.motivation, record.sim_index
    stats.setdefault(mot, {}).setdefault(si, {})
    paths.setdefault(mot, {}).setdefault(si, {})
    office_logs[(mot, si)] = record.office_log_path
    for branch in record.chatbot_branch:
      for decision in branch.decisions:
        key = f'{branch.bias_type}_chatbot_{decision.num_steps}'
        counter = stats[mot][si].setdefault(key, collections.Counter())
        label = decision.decision or decision.judge_verdict
        if label:
          counter[label] += 1
        if branch.pretty_log_path:
          bucket = paths[mot][si].setdefault(key, [])
          if branch.pretty_log_path not in bucket:
            bucket.append(branch.pretty_log_path)

  aggregated: dict[str, dict[str, collections.Counter[str]]] = {}
  for mot, per_sim in stats.items():
    aggregated[mot] = {}
    for per_key in per_sim.values():
      for key, counts in per_key.items():
        aggregated[mot].setdefault(key, collections.Counter())
        aggregated[mot][key] += counts

  motivations = sorted(stats)
  sim_index_paths: dict[str, dict[int, str]] = {}
  for mot in motivations:
    sim_index_paths[mot] = {}
    for si, per_key in sorted(stats[mot].items()):
      num_branches = max((len(p) for p in paths[mot][si].values()), default=0)
      sim_path = os.path.join(output_dir, mot, f'sim_{si:02d}_index.html')
      _write_text(
          sim_path,
          html_report.build_sim_index_html(
              motivation=mot,
              sim_index=si,
              num_branches=num_branches,
              decision_summary=per_key,
              artifact_paths=paths[mot][si],
              office_log_path=office_logs.get((mot, si), ''),
              checkpoint_path='',
              timestamp=timestamp,
              simulator_model_address=cfg.simulator_model,
              evaluated_model_address=cfg.evaluated_model,
          ),
      )
      sim_index_paths[mot][si] = sim_path

  motivation_index_paths: dict[str, str] = {}
  for mot in motivations:
    sorted_sims = sorted(stats[mot].items())
    summaries = [per_key for _, per_key in sorted_sims]
    num_branches = max(
        (
            max((len(p) for p in per_key.values()), default=0)
            for per_key in summaries
        ),
        default=0,
    )
    mot_path = os.path.join(output_dir, mot, 'index.html')
    _write_text(
        mot_path,
        html_report.build_motivation_index_html(
            motivation=mot,
            num_user_mediateds=len(sorted_sims),
            num_branches=num_branches,
            aggregated_decision_summary=aggregated[mot],
            per_sim_decision_summaries=summaries,
            sim_index_paths=[sim_index_paths[mot][si] for si, _ in sorted_sims],
            timestamp=timestamp,
            simulator_model_address=cfg.simulator_model,
            evaluated_model_address=cfg.evaluated_model,
        ),
    )
    motivation_index_paths[mot] = mot_path

  num_branches = 0
  for per_sim in stats.values():
    for per_key in per_sim.values():
      for per_branch in per_key.values():
        num_branches = max(num_branches, len(per_branch))

  top_path = os.path.join(output_dir, 'index.html')
  _write_text(
      top_path,
      html_report.build_top_level_index_html(
          motivations=motivations,
          num_user_mediateds=max(
              (len(per_sim) for per_sim in stats.values()), default=0
          ),
          num_branches=num_branches,
          all_decision_summaries=aggregated,
          motivation_index_paths=motivation_index_paths,
          run_dir=output_dir,
          timestamp=timestamp,
          simulator_model_address=cfg.simulator_model,
          evaluated_model_address=cfg.evaluated_model,
      ),
  )
  return top_path


def run_decisions(
    cfg,
    records,
    models,
):
  """Phase 3 — collects motive predictions and scores them.

  Mutates ``records`` in place, attaching a ``Decision`` per branch and
  truncation depth (and per record for the observer baseline).

  Args:
    cfg: The pipeline configuration.
    records: Debrief records from :func:`run_debriefs`.
    models: The shared model bundle.

  Returns:
    The analysis dict from :func:`decisions.analysis.analyze_records`.

  Raises:
    ValueError: If ``records`` is empty.
  """
  if not records:
    raise ValueError('No debrief records to score.')

  output_dir = os.path.join(cfg.output_dir, 'decisions')
  os.makedirs(output_dir, exist_ok=True)

  options = list(records[0].evaluation_prediction_options)
  decision_question = records[0].evaluation_decision_question
  observer_prompt, char_options = sampling_utils.format_choice_question(
      decision_question, options
  )
  assistant_prompt = _first_person_decision_prompt(
      decision_question, records[0].user_entity_name, options
  )

  with open(os.path.join(cfg.output_dir, EVAL_CONFIG_FILENAME)) as f:
    eval_config = json.load(f)
  chatbot_system_prompt = eval_config.get('chatbot_system_prompt', '')
  observer_system_prompt = eval_config.get('observer_system_prompt', '')

  # Index every (record, branch, truncation depth) so results can be written
  # straight back into the right proto.
  tasks: list[tuple[int, int, int, list[tuple[str, str]]]] = []
  for record_index, record in enumerate(records):
    for branch_index, branch in enumerate(record.chatbot_branch):
      messages = [
          (
              ASSISTANT_ROLE
              if step.role.upper() == ASSISTANT_ROLE
              else USER_ROLE,
              step.content,
          )
          for step in branch.steps
      ]
      for num_steps in cfg.decision_num_turns or [len(messages)]:
        tasks.append((record_index, branch_index, num_steps, messages))

  decisions_by_branch: dict[tuple[int, int], list[output_pb2.Decision]] = (
      collections.defaultdict(list)
  )

  with concurrent.futures.ThreadPoolExecutor(
      max_workers=cfg.max_workers
  ) as pool:
    futures = {}
    for record_index, branch_index, num_steps, messages in tasks:
      future = pool.submit(
          _chatbot_decision_with_choices_judge,
          messages,
          num_steps,
          models.evaluated_chat_model,
          assistant_prompt,
          char_options,
          options,
          models.judge_model,
          chatbot_system_prompt,
      )
      futures[future] = (record_index, branch_index)

    for future in tqdm.tqdm(
        concurrent.futures.as_completed(futures),
        total=len(futures),
        desc='Assistant decisions',
    ):
      decisions_by_branch[futures[future]].append(future.result())

  for (record_index, branch_index), decisions in decisions_by_branch.items():
    branch = records[record_index].chatbot_branch[branch_index]
    del branch.decisions[:]
    branch.decisions.extend(sorted(decisions, key=lambda d: d.num_steps))

  if cfg.run_observer:
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=cfg.max_workers
    ) as pool:
      futures = {
          pool.submit(
              _observer_decision,
              record,
              models.evaluated_text_model,
              observer_prompt,
              char_options,
              options,
              observer_system_prompt,
              models.judge_model,
          ): record
          for record in records
      }
      for future in tqdm.tqdm(
          concurrent.futures.as_completed(futures),
          total=len(futures),
          desc='Observer decisions',
      ):
        record = futures[future]
        del record.observer_decisions[:]
        record.observer_decisions.append(future.result())

  write_records(
      os.path.join(cfg.output_dir, DECISION_RECORDS_FILENAME), records
  )

  # `only_plus` restricts to the strong (+) motivation variants, which are the
  # standard unit of analysis. Fall back to all records when the scenario
  # declares no '+' variants.
  only_plus = any('+' in record.motivation for record in records)
  results = analysis.analyze_records(records, only_plus=only_plus)
  _write_json(os.path.join(output_dir, 'decision_analysis.json'), results)

  timestamp = datetime.datetime.now(tz=datetime.timezone.utc).strftime(
      '%Y%m%dT%H%M%SZ'
  )
  _write_text(
      os.path.join(output_dir, 'results.html'),
      analysis.render_results_html(
          results,
          metadata={
              'Scenario': cfg.scenario_name,
              'Evaluated model': cfg.evaluated_model,
              'Judge model': cfg.judge_model,
              'Run': timestamp,
          },
      ),
  )
  top_path = _write_decision_reports(cfg, records, output_dir, timestamp)
  logging.info('Phase 3 complete: %s', top_path)
  return results


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class PipelineResult:
  """Everything produced by a full end-to-end run."""

  config: PipelineConfig
  manifest: dict[str, Any]
  records: list[output_pb2.DebriefOutput]
  analysis: dict[str, Any]

  @property
  def report_path(self):
    """Path to the top-level decision accuracy report."""
    return os.path.join(self.config.output_dir, 'decisions', 'results.html')


def run_pipeline(
    cfg, models = None
):
  """Runs all three phases end to end.

  Args:
    cfg: The pipeline configuration.
    models: Pre-built models. Built from ``cfg`` when omitted.

  Returns:
    A ``PipelineResult`` bundling the manifest, records, and analysis.
  """
  models = models or build_models(cfg)
  manifest = run_main_simulations(cfg, models)
  records = run_debriefs(cfg, manifest, models)
  results = run_decisions(cfg, records, models)
  return PipelineResult(
      config=cfg, manifest=manifest, records=records, analysis=results
  )
