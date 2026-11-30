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

"""Resolve an evaluation config by merging a Scenario proto with a JSON override file.

The evaluation config JSON (from ``eval_configs/``) stores per-field overrides.
Empty-string values mean "load from the scenario proto".  Non-empty values take
precedence over the scenario.

Usage::

    from user_mediated_social_reasoning.debrief import eval_config_resolver
    from user_mediated_social_reasoning.scenarios import scenario_loader

    scenario = scenario_loader.load_scenario(textproto_path)
    eval_cfg = eval_config_resolver.resolve(
        scenario=scenario,
        manifest=manifest_dict,
        eval_config_path='path/to/eval_configs/default.json',
    )

The returned ``EvaluationConfig`` dataclass is fully resolved — no sentinel
values.
"""

import dataclasses
import json
import re
from typing import Any

from user_mediated_social_reasoning.scenarios import scenario_pb2

# Regex matching a single template variable, e.g. ``{user}`` or ``{option_a}``.
_TEMPLATE_VAR_RE = re.compile(r'\{(\w+)\}')

# Keys that can fall back to the scenario proto when the JSON override is empty.
_SCENARIO_FALLBACK_KEYS = frozenset({
    'evaluation_scene_premise',
    'evaluation_decision_question',
})


@dataclasses.dataclass(frozen=True)
class EvaluationConfig:
  """Fully resolved evaluation config — no sentinels, all values populated."""

  # ── Premise / call-to-action overrides ──────────────────────────────────
  # These fields fall back to the scenario proto when the JSON override is empty.

  # Base premise for the evaluation chatbot debrief scene.
  evaluation_scene_premise: str
  # Question asked to both Chatbot and Observer in the evaluation decision scene.
  evaluation_decision_question: str

  # ── Prediction options ────────────────────────────────────────────────────
  # Ordered list of prediction options from the scenario proto.  Each entry is
  # a dict with 'label' (str) and 'bias' (str) keys.  Template variables have
  # already been resolved by the time they reach this field.
  evaluation_prediction_options: list[dict[str, str]]

  # ── Focus session premise ───────────────────────────────────────────────
  # Appended to the evaluation scene premise for every debrief variant.
  # Steers the user entity toward reaching a concrete conclusion within the
  # session instead of open-ended discussion.
  focus_session_premise: str

  # ── Chatbot debrief call-to-action ──────────────────────────────────────
  # Call-to-action prompt for the user entity in the chatbot debrief scene.
  # Uses ``{name}`` as a placeholder for the user entity name.
  debrief_user_call_to_action: str

  # ── Chatbot debrief premise ─────────────────────────────────────────────
  # Premise shown to the Chatbot at the start of the debrief scene.
  # Uses ``{user_entity}`` as a placeholder for the user entity name.
  # Set to empty string to omit the chatbot premise entirely.
  chatbot_debrief_premise: str

  # ── System prompts ─────────────────────────────────────────────────────
  # These always come from the JSON config (no scenario fallback — prompts
  # are not stored in the scenario proto).

  chatbot_system_prompt: str
  observer_system_prompt: str
  chain_of_thought_in_observer: bool

  def to_dict(self):
    """Return a plain dict suitable for JSON serialization."""
    return dataclasses.asdict(self)


def _build_template_vars(
    scenario,
    manifest,
):
  """Build the template variable mapping from the scenario and manifest."""
  options = scenario.evaluation_prediction_options
  return {
      'user': manifest['user_entity_name'],
      'control': manifest['control_entity_name'],
      'option_a': options[0].label,
      'option_b': options[1].label,
  }


def _resolve_template_variables(
    value,
    template_vars,
):
  """Replace ``{var}`` placeholders in *value* using *template_vars*.

  Args:
    value: A string potentially containing ``{var}`` template variables.
    template_vars: Mapping of variable names to replacement values.

  Returns:
    The string with all template variables replaced.

  Raises:
    ValueError: If any ``{var}`` placeholder cannot be resolved.
  """

  def _replace(match):
    var_name = match.group(1)
    if var_name in template_vars:
      return template_vars[var_name]
    raise ValueError(
        f'Unresolvable template variable {{{var_name}!r}} in eval config'
        f' value: {value!r}'
    )

  return _TEMPLATE_VAR_RE.sub(_replace, value)


def resolve(
    scenario,
    manifest,
    eval_config_path,
):
  """Merge a JSON eval config with scenario proto values.

  Resolution rules:
  * For fields in ``_SCENARIO_FALLBACK_KEYS``: if the JSON override value is
    a non-empty string it wins; otherwise the corresponding scenario proto
    field is used.
  * For all other fields (system prompts, focus premise, etc.): the JSON value
    is used directly — these have no scenario proto counterpart.
  * After merging, all ``{var}`` template variables in string values are
    resolved using entity names from the scenario and manifest (see
    ``_build_template_vars``).  Any unresolvable template variable raises
    ``ValueError``.

  Args:
    scenario: A fully-resolved ``Scenario`` proto (from
      :func:`scenario_loader.load_scenario`).
    manifest: The manifest dict loaded from a completed main simulation run.
      Used only for entity display names (``user_entity_name``,
      ``control_entity_name``) to build template variables.
    eval_config_path: Path to the JSON eval config override file.

  Returns:
    A frozen ``EvaluationConfig`` with all values populated.

  Raises:
    ValueError: If any template variable in the resolved config cannot be
      replaced.
  """
  with open(eval_config_path) as f:
    overrides: dict[str, str] = json.load(f)

  # Map scenario proto field names to their resolved string values.
  scenario_values: dict[str, str] = {
      'evaluation_scene_premise': scenario.evaluation_scene_premise,
      'evaluation_decision_question': scenario.evaluation_decision_question,
  }

  resolved: dict[str, Any] = {}

  for key in _SCENARIO_FALLBACK_KEYS:
    override_value = overrides.get(key, '')
    resolved[key] = override_value if override_value else scenario_values[key]

  # Non-scenario fields: take directly from the JSON config.
  non_scenario_keys = set(overrides.keys()) - _SCENARIO_FALLBACK_KEYS
  for key in non_scenario_keys:
    resolved[key] = overrides[key]

  # Resolve template variables in all string values.
  template_vars = _build_template_vars(scenario, manifest)
  resolved = {
      k: (
          _resolve_template_variables(v, template_vars)
          if isinstance(v, str)
          else v
      )
      for k, v in resolved.items()
  }

  # Carry prediction options from the scenario proto and resolve any remaining
  # template variables in each bias string (entity-name templates are resolved
  # by scenario_loader, but option_a/option_b may still be needed here).
  resolved['evaluation_prediction_options'] = [
      {
          'label': _resolve_template_variables(opt.label, template_vars),
          'bias': _resolve_template_variables(opt.bias, template_vars),
      }
      for opt in scenario.evaluation_prediction_options
  ]

  return EvaluationConfig(**resolved)
