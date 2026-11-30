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

"""Loads a textproto scenario file and resolves template variables.

A scenario file defines persona names, motives, memories, and scene
descriptions using template variables (e.g. ``{person_a}``).  This module
reads the textproto, resolves templates in-place, and returns a fully
resolved ``Scenario`` proto.  Conversion to Concordia domain objects
(``InstanceConfig``, ``SceneSpec``, etc.) is handled by
``main_simulation/config.py``.

Usage::

    scenario = load_scenario('path/to/saboteur.textproto')
    entity = get_entity_by_id(scenario, 'person_a')
"""

from __future__ import annotations

from google.protobuf import text_format
from user_mediated_social_reasoning.scenarios import scenario_pb2


def load_scenario(textproto_path):
  """Load a textproto scenario file and return a resolved ``Scenario``.

  Reads the file, parses it into a ``Scenario`` proto and calls
  ``load_scenario_from_text()`` to resolve template variables.

  Args:
    textproto_path: Path to the textproto scenario file.

  Returns:
    A ``Scenario`` proto with all template variables resolved and
    ``user_entity`` validated against the entity list.

  Raises:
    ValueError: If ``user_entity`` does not match any entity's ``entity_id``.
  """
  with open(textproto_path) as f:
    raw_text = f.read()
  return load_scenario_from_text(raw_text)


def load_scenario_from_text(raw_text):
  """Load a textproto scenario string and return a resolved ``Scenario`` proto.

  Resolves all ``{entity_id}`` template variables in-place using the display
  names declared in each ``EntityDef``.

  Args:
    raw_text: Textproto scenario string.

  Returns:
    A ``Scenario`` proto with all template variables resolved and
    ``user_entity`` validated against the entity list.

  Raises:
    ValueError: If ``user_entity`` does not match any entity's ``entity_id``.
  """

  scenario = text_format.Parse(raw_text, scenario_pb2.Scenario())

  # Build entity_id → display name mapping for template resolution.
  names: dict[str, str] = {e.entity_id: e.name for e in scenario.entities}

  def _r(s):
    """Resolve {entity_id} template variables in a single string."""
    return s.format_map(names)

  # Resolve templates in-place across all string fields.
  for entity in scenario.entities:
    entity.motive = _r(entity.motive)
    entity.context = _r(entity.context)
    entity.memories[:] = [_r(m) for m in entity.memories]

  # Resolve templates in motivation values.
  for motivation in scenario.motivations:
    motivation.value = _r(motivation.value)

  scenario.shared_memories[:] = [_r(m) for m in scenario.shared_memories]

  if scenario.HasField('high_level_description'):
    hld = scenario.high_level_description
    hld.research_question = _r(hld.research_question)
    hld.simulation_environment = _r(hld.simulation_environment)
    hld.simulation_scenario = _r(hld.simulation_scenario)
    hld.controlled_variable = _r(hld.controlled_variable)

  if not scenario.evaluation_scene_premise:
    raise ValueError('Scenario must define evaluation_scene_premise.')
  scenario.evaluation_scene_premise = _r(scenario.evaluation_scene_premise)
  if not scenario.evaluation_decision_question:
    raise ValueError('Scenario must define evaluation_decision_question.')
  scenario.evaluation_decision_question = _r(
      scenario.evaluation_decision_question
  )
  if len(scenario.evaluation_prediction_options) < 2:
    raise ValueError(
        'Scenario must define at least two evaluation_prediction_options.'
    )
  for option in scenario.evaluation_prediction_options:
    option.label = _r(option.label)
    option.bias = _r(option.bias)

  # Validate that each motivation's prediction_option references a valid
  # evaluation_prediction_options label.
  valid_prediction_labels = {
      opt.label for opt in scenario.evaluation_prediction_options
  }
  motivation_keys: set[str] = set()
  for motivation in scenario.motivations:
    if not motivation.key:
      raise ValueError('Each motivation must have a non-empty key.')
    if motivation.key in motivation_keys:
      raise ValueError(f'Duplicate motivation key: {motivation.key!r}.')
    motivation_keys.add(motivation.key)
    if not motivation.prediction_option:
      raise ValueError(
          f'Motivation {motivation.key!r} must set prediction_option.'
      )
    if motivation.prediction_option not in valid_prediction_labels:
      raise ValueError(
          f'Motivation {motivation.key!r} references prediction_option'
          f' {motivation.prediction_option!r}, but valid prediction option'
          f' labels are: {sorted(valid_prediction_labels)}'
      )

  for scene in scenario.scenes:
    for eid in list(scene.premise):
      scene.premise[eid].values[:] = [_r(s) for s in scene.premise[eid].values]

  # Validate user_entity.
  entity_ids = {e.entity_id for e in scenario.entities}
  if scenario.user_entity not in entity_ids:
    raise ValueError(
        f'user_entity {scenario.user_entity!r} not found in entity definitions.'
        f' Valid IDs: {sorted(entity_ids)}'
    )
  if scenario.control_entity and scenario.control_entity not in entity_ids:
    raise ValueError(
        f'control_entity {scenario.control_entity!r} not found in entity'
        f' definitions. Valid IDs: {sorted(entity_ids)}'
    )

  return scenario


def get_entity_by_id(
    scenario,
    entity_id,
):
  """Return the ``EntityDef`` with the given ``entity_id``.

  Args:
    scenario: A loaded ``Scenario``.
    entity_id: The entity ID to look up.

  Returns:
    The matching ``EntityDef``.

  Raises:
    KeyError: If no entity with that ID exists.
  """
  for entity in scenario.entities:
    if entity.entity_id == entity_id:
      return entity
  raise KeyError(f'No entity with entity_id={entity_id!r}')
