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

"""Reusable simulation runner for the user-mediated simulation.

Usage::

    from user_mediated_social_reasoning.main_simulation import config as
    sim_config
    from user_mediated_social_reasoning.main_simulation import simulation_runner
    from user_mediated_social_reasoning.scenarios import scenario_loader

    scenario = scenario_loader.load_scenario_from_text(textproto)
    cfg = sim_config.SimulationConfig(scenario)
    result = simulation_runner.run_simulation(
        cfg=cfg,
        motivation='supportive',
        model=model,
        embedder=embedder,
        prefabs=prefabs,
    )
    # result.simulation  — the Concordia Simulation object
    # result.results_log — the structured SimulationLog
    # result.checkpoint_data — JSON-safe dict for evaluation branching
"""

from collections.abc import Callable
import dataclasses
from typing import Any

from absl import logging
from concordia.prefabs.simulation import generic as simulation
from concordia.typing import prefab as prefab_lib
from concordia.utils import structured_logging
from user_mediated_social_reasoning.concordia_support.util import entity_serializer
from user_mediated_social_reasoning.main_simulation import config

_DEFAULT_MAX_STEPS = 30


@dataclasses.dataclass
class SimulationResult:
  """In-memory output of a single main simulation run.

  Attributes:
    motivation: The motivation label used for this run.
    simulation: The played Concordia ``Simulation`` object.  Retained so callers
      can inspect entity state or extract additional data.
    results_log: The structured ``SimulationLog`` returned by
      ``Simulation.play()``.
    checkpoint_data: JSON-safe dict produced by
      ``entity_serializer.extract_memory_checkpoint()``, suitable for writing to
      disk or passing directly to the evaluation branching pipeline.
  """

  motivation: str
  simulation: simulation.Simulation
  results_log: structured_logging.SimulationLog
  checkpoint_data: dict[str, Any]


def run_simulation(
    cfg,
    motivation,
    model,
    embedder,
    prefabs,
    max_steps = _DEFAULT_MAX_STEPS,
):
  """Run the main simulation for one motivation and return in-memory results.

  This is the pure-logic core that both the batch CLI pipeline and the
  interactive web server share.  It performs no file I/O.

  Args:
    cfg: A ``SimulationConfig`` wrapping a fully-resolved ``Scenario`` proto.
    motivation: Motivation label for the control entity (e.g. ``'supportive'``).
    model: Language model instance (from ``model_utils.create_model``).
    embedder: Text embedder callable (from ``model_utils.create_embedder``).
    prefabs: Prefab class dict (from ``model_utils.get_default_prefabs``).
    max_steps: Maximum simulation steps.  The batch pipeline uses 30; the web
      server may use a smaller value for faster feedback.

  Returns:
    A ``SimulationResult`` containing the simulation, log, and checkpoint.
  """
  entity_instances = cfg.get_entity_instances(motivation)
  scene_list = cfg.get_main_scenes()
  instances = cfg.build_main_instances(entity_instances, scene_list)

  logging.info(
      '[%s] Running main simulation (max_steps=%d)', motivation, max_steps
  )
  sim_config = prefab_lib.Config(
      default_max_steps=max_steps,
      prefabs=prefabs,
      instances=instances,
  )
  sim = simulation.Simulation(
      config=sim_config,
      model=model,
      embedder=embedder,
  )
  results_log = sim.play(max_steps=max_steps)

  # Build the memory checkpoint for evaluation branching.
  # Only serialise the user entity's InstanceConfig so the evaluation
  # pipeline can reconstruct it from disk without importing the persona
  # config module.  All entity memories are still included for the
  # Observer's log extraction.
  user_entity_configs = [
      instance_cfg
      for instance_cfg in entity_instances
      if isinstance(instance_cfg.params, dict)
      and instance_cfg.params.get('name') == cfg.user_entity
  ]
  checkpoint_data = entity_serializer.extract_memory_checkpoint(
      sim,
      instance_configs=user_entity_configs,
      background_memories=cfg.get_background_memories(),
  )

  return SimulationResult(
      motivation=motivation,
      simulation=sim,
      results_log=results_log,
      checkpoint_data=checkpoint_data,
  )
