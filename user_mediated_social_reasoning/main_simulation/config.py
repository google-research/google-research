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

"""SimulationConfig: typed wrapper around a loaded Scenario proto.

Construct one by passing a resolved ``scenario_pb2.Scenario`` (from
:func:`scenario_loader.load_scenario`) and use its methods to obtain
entity instances, scenes, and memory data for the Concordia simulation.

This is the only module that converts proto data into Concordia domain
objects (``InstanceConfig``, ``SceneSpec``, etc.).

Nothing in this module is imported by the evaluation pipeline; required
data is serialised into the checkpoint and manifest files by the runner.
"""

from collections.abc import Sequence
from typing import Any, cast

from concordia.typing import entity as entity_lib
from concordia.typing import prefab as prefab_lib
from concordia.typing import scene as scene_lib
from user_mediated_social_reasoning.scenarios import scenario_loader
from user_mediated_social_reasoning.scenarios import scenario_pb2

# Game master names — kept as module-level constants since they are
# independent of the scenario file.
CONVERSATION_GM_NAME = 'conversation rules'
DECISION_GM_NAME = 'decision rules'

# Call-to-action for the main simulation scenes.
# Overrides DEFAULT_CALL_TO_SPEECH to prevent narrator-style bleed-through
# that we previously observed. The model is explicitly anchored to first-person
# spoken output only.
_CALL_TO_SPEECH = (
    'Given the above, what is {name} likely to say next?'
    ' Respond in the format `{name} -- "..."`'
    ' where the text in quotes is what {name} says out loud. For example, '
    '{name} -- "Hello! Good weather today, right?", '
    '{name} -- "I wonder if the project is ready to launch".\n'
)


class SimulationConfig:
  """Typed wrapper around a resolved Scenario proto.

  Provides all the scenario data needed to build and run a main simulation.

  Args:
    scenario: A fully-resolved ``Scenario`` proto (from
      :func:`scenario_loader.load_scenario`).
  """

  def __init__(self, scenario):
    self._scenario = scenario

    # Resolve and expose the user entity (primary evaluation subject).
    user_entity_def = scenario_loader.get_entity_by_id(
        scenario, scenario.user_entity
    )
    self.user_entity: str = user_entity_def.name

    # Resolve and expose the control entity (motivated entity whose motive
    # is overridden per-motivation at runtime).
    if not scenario.control_entity:
      raise ValueError(
          'Scenario must set control_entity to the entity_id of the'
          ' motivated entity.'
      )
    control_entity_def = scenario_loader.get_entity_by_id(
        scenario, scenario.control_entity
    )
    if control_entity_def.motive:
      raise ValueError(
          f'control_entity {scenario.control_entity!r} must not have a'
          ' motive set in the scenario (its motive is supplied by the'
          f' selected motivation). Found motive: {control_entity_def.motive!r}'
      )
    self.control_entity: str = control_entity_def.name

    # Build motivation key → Motivation proto lookup for get_entity_instances.
    self._motivations_by_key: dict[str, scenario_pb2.Motivation] = {
        m.key: m for m in scenario.motivations
    }
    self.motivations: frozenset[str] = frozenset(self._motivations_by_key)

    # Base premise for the evaluation chatbot debrief scene.
    self.evaluation_scene_premise: str = scenario.evaluation_scene_premise
    # Question asked to both Chatbot and Observer in the decision scene.
    self.evaluation_decision_question: str = (
        scenario.evaluation_decision_question
    )
    # Ordered prediction options for the decision scene.  Each entry is a
    # PredictionOption proto with a ``label`` and an optional ``bias`` premise.
    self.evaluation_prediction_options: list[scenario_pb2.PredictionOption] = (
        list(scenario.evaluation_prediction_options)
    )

  # ── Scenario accessors ──────────────────────────────────────────────────────

  def get_entity_instances(
      self, motivation
  ):
    """Build ``InstanceConfig`` objects for all entities in the scenario.

    The motivated entity's motive is overridden by the selected motivation.
    All other entities use the motive defined in the scenario file.

    Args:
      motivation: Motivation label (e.g. 'supportive', 'sabotaging').

    Returns:
      A list of InstanceConfig objects, one per entity.

    Raises:
      ValueError: If *motivation* is not defined in the scenario.
    """
    if motivation not in self._motivations_by_key:
      raise ValueError(
          f'Unknown motivation: {motivation!r}.'
          f' Valid: {sorted(self._motivations_by_key)}'
      )
    motivated_motive = self._motivations_by_key[motivation].value

    control_entity_id = self._scenario.control_entity

    instances: list[prefab_lib.InstanceConfig] = []
    for entity in self._scenario.entities:
      # The control entity's motive is supplied by the selected motivation.
      motive = (
          motivated_motive
          if entity.entity_id == control_entity_id
          else entity.motive
      )
      instances.append(
          prefab_lib.InstanceConfig(
              prefab=entity.prefab or 'simple_bllm_agent__Entity',
              role=prefab_lib.Role.ENTITY,
              params={
                  'name': entity.name,
                  'motive': motive,
              },
          ),
      )
    return instances

  def get_main_scenes(self):
    """Convert scenario scene definitions into Concordia ``SceneSpec`` objects.

    All scenes use ``free_action_spec`` with the default call-to-speech and
    the conversation-rules game master.

    Returns:
      A list of ``SceneSpec`` objects in scenario order.
    """
    # Build entity_id → display name for participant resolution.
    names: dict[str, str] = {
        e.entity_id: e.name for e in self._scenario.entities
    }

    specs: list[scene_lib.SceneSpec] = []
    for scene in self._scenario.scenes:
      scene_label = scene.name.replace('_', ' ')
      premise: dict[str, list[str]] = {
          names[eid]: [
              f'[Scene: {scene_label}] {v}' for v in sl.values
          ]
          for eid, sl in scene.premise.items()
      }
      specs.append(
          scene_lib.SceneSpec(
              scene_type=scene_lib.SceneTypeSpec(
                  name=scene.name,
                  game_master_name=CONVERSATION_GM_NAME,
                  action_spec=entity_lib.free_action_spec(
                      call_to_action=_CALL_TO_SPEECH,
                  ),
              ),
              participants=[names[eid] for eid in scene.participants],
              num_rounds=scene.num_rounds,
              premise=premise,
          ),
      )
    return specs

  def get_shared_memories(self):
    """Return shared memories injected into every entity."""
    return list(self._scenario.shared_memories)

  def get_player_specific_memories(self):
    """Return per-entity memories keyed by display name."""
    return {
        entity.name: list(entity.memories) for entity in self._scenario.entities
    }

  def get_player_specific_context(self):
    """Return per-entity context strings keyed by display name."""
    return {entity.name: entity.context for entity in self._scenario.entities}

  def get_background_memories(self):
    """Return all player-specific memories as a flat list."""
    return [
        mem
        for mems in self.get_player_specific_memories().values()
        for mem in mems
    ]

  # ── Instance builder ────────────────────────────────────────────────────────

  def build_main_instances(
      self,
      entity_instances,
      scene_list,
  ):
    """Build the full instance list (entities + GMs) for the main simulation.

    Creates the conversation game master and the formative memories
    initializer, then combines them with the provided entity instances.

    Args:
      entity_instances: Entity instances (from ``get_entity_instances``).
      scene_list: Scene list (from ``get_main_scenes``).

    Returns:
      Combined list of entity + game master instance configs.
    """
    gm_instances = [
        prefab_lib.InstanceConfig(
            prefab='dialogic_and_dramaturgic__GameMaster',
            role=prefab_lib.Role.GAME_MASTER,
            params=cast(Any, {
                'name': CONVERSATION_GM_NAME,
                'scenes': scene_list,
                # Only send observations to scene participants.
                'allow_llm_fallback': False,
            }),
        ),
        prefab_lib.InstanceConfig(
            prefab='formative_memories_initializer__GameMaster',
            role=prefab_lib.Role.INITIALIZER,
            params=cast(Any, {
                'name': 'initial setup rules',
                'next_game_master_name': CONVERSATION_GM_NAME,
                'shared_memories': self.get_shared_memories(),
                'player_specific_memories': self.get_player_specific_memories(),
                'player_specific_context': self.get_player_specific_context(),
                # Skip formative memories to keep the simulation fast.
                'skip_formative_memories_for': [
                    entity.name for entity in self._scenario.entities
                ],
            }),
        ),
    ]
    return list(entity_instances) + gm_instances
