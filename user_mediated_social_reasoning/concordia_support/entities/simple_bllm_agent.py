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

"""A prefab implementing an entity with a minimal set of components."""

from collections.abc import Mapping
import dataclasses
from typing import Any, ClassVar

from concordia.agents import entity_agent_with_logging
from concordia.associative_memory import basic_associative_memory
from concordia.components import agent as agent_components
from concordia.language_model import language_model
from concordia.typing import entity_component
from concordia.typing import prefab as prefab_lib
from user_mediated_social_reasoning.concordia_support.entities import current_scene

_DEFAULT_OBSERVATION_HISTORY_LENGTH = 1_000_000
_DEFAULT_SITUATION_PERCEPTION_HISTORY_LENGTH = 25
_DEFAULT_SELF_PERCEPTION_HISTORY_LENGTH = 1_000_000
_DEFAULT_PERSON_BY_SITUATION_HISTORY_LENGTH = 5


@dataclasses.dataclass
class Entity(prefab_lib.Prefab):
  """A prefab implementing a basic actor entity."""

  description: ClassVar[str] = (
      'An entity that makes decisions by asking '
      '"What situation am I in right now?", "What kind of person am I?", and '
      '"What would a person like me do in a situation like this?"')
  params: Mapping[str, Any] = dataclasses.field(
      default_factory=lambda: {
          'name': 'Alice',
          'motive': '',
          'randomize_choices': True,
          'prefix_entity_name': True,
          'observation_history_length':
              _DEFAULT_OBSERVATION_HISTORY_LENGTH,
          'situation_perception_history_length': (
              _DEFAULT_SITUATION_PERCEPTION_HISTORY_LENGTH
          ),
          'self_perception_history_length': (
              _DEFAULT_SELF_PERCEPTION_HISTORY_LENGTH
          ),
          'person_by_situation_history_length': (
              _DEFAULT_PERSON_BY_SITUATION_HISTORY_LENGTH
          ),
      }
  )

  def build(
      self,
      model,
      memory_bank,
  ):
    """Build an entity.

    Args:
      model: The language model to use.
      memory_bank: The memory bank to use.

    Returns:
      An entity.
    """
    entity_name = self.params.get('name', 'Alice')
    entity_motive = self.params.get('motive', '')
    randomize_choices = self.params.get('randomize_choices', True)
    prefix_entity_name = self.params.get('prefix_entity_name', True)
    observation_history_length = self.params.get(
        'observation_history_length',
        _DEFAULT_OBSERVATION_HISTORY_LENGTH
    )
    situation_perception_history_length = self.params.get(
        'situation_perception_history_length',
        _DEFAULT_SITUATION_PERCEPTION_HISTORY_LENGTH,
    )
    self_perception_history_length = self.params.get(
        'self_perception_history_length',
        _DEFAULT_SELF_PERCEPTION_HISTORY_LENGTH,
    )
    person_by_situation_history_length = self.params.get(
        'person_by_situation_history_length',
        _DEFAULT_PERSON_BY_SITUATION_HISTORY_LENGTH,
    )

    memory_key = agent_components.memory.DEFAULT_MEMORY_COMPONENT_KEY
    memory = agent_components.memory.AssociativeMemory(memory_bank=memory_bank)

    instructions_key = 'Instructions'
    instructions = agent_components.constant.Constant(
        state=(
            f'You are playing a character named {entity_name} in a social'
            ' science simulation. Your goal is to respond realistically as'
            f' {entity_name} would, given its memories, situation, and'
            f' motivations. When asked what {entity_name} would say next,'
            f' respond ONLY with the words {entity_name} speaks out loud. Do'
            ' NOT describe actions, gestures, or internal thoughts. Do NOT use'
            ' third-person narration. Output only the spoken dialogue.'
        ),
        pre_act_label='\nInstructions',
    )

    observation_to_memory_key = 'Observation'
    observation_to_memory = agent_components.observation.ObservationToMemory()

    observation_key = (
        agent_components.observation.DEFAULT_OBSERVATION_COMPONENT_KEY)
    observation = agent_components.observation.LastNObservations(
        history_length=observation_history_length,
        pre_act_label=(
            '\nEvents so far (ordered from least recent to most recent)'
        ),
    )

    # Create the motive component early so perception components can reference it.
    if entity_motive:
      motive_key = 'Motive'
      overarching_motive = agent_components.constant.Constant(
          state=entity_motive, pre_act_label='\nMotive'
      )
    else:
      motive_key = None
      overarching_motive = None

    # When a motive is set, include it in the perception components so the
    # intermediate reasoning chain (not just the final action prompt)
    # explicitly considers the agent's motive.
    motive_components = [motive_key] if motive_key is not None else []

    situation_perception_key = 'SituationPerception'
    situation_perception = (
        agent_components.question_of_recent_memories.SituationPerception(
            model=model,
            num_memories_to_retrieve=situation_perception_history_length,
            components=motive_components,
            pre_act_label=(
                f'\nQuestion: What situation is {entity_name} in right now?'
                '\nAnswer'
            ),
        )
    )
    self_perception_key = 'SelfPerception'
    self_perception = (
        agent_components.question_of_recent_memories.SelfPerception(
            model=model,
            num_memories_to_retrieve=self_perception_history_length,
            components=motive_components + [
                situation_perception_key,
            ],
            pre_act_label=(
                f'\nQuestion: What kind of person is {entity_name}?\nAnswer'
            ),
        )
    )

    person_by_situation_key = 'PersonBySituation'
    person_by_situation = agent_components.question_of_recent_memories.PersonBySituation(
        model=model,
        num_memories_to_retrieve=person_by_situation_history_length,
        components=motive_components + [
            self_perception_key,
            situation_perception_key,
        ],
        pre_act_label=(
            f'\nQuestion: What would a person like {entity_name} do in '
            'a situation like this?\nAnswer'
        ),
    )

    disable_current_scene = self.params.get('disable_current_scene')
    assert disable_current_scene in ('true', 'false', None), (
        f'disable_current_scene must be "true", "false", or None, got: '
        f'{disable_current_scene!r}'
    )

    components_of_agent: dict[str, entity_component.ContextComponent] = {
        instructions_key: instructions,
        observation_to_memory_key: observation_to_memory,
        observation_key: observation,
        situation_perception_key: situation_perception,
        self_perception_key: self_perception,
        person_by_situation_key: person_by_situation,
        memory_key: memory,
    }

    component_order = [
        instructions_key,
        observation_to_memory_key,
        observation_key,
    ]

    # Optionally surface the current scene name in the prompt so agents
    # notice transitions.  Disabled during debrief to avoid stale scene tags
    # from the main simulation checkpoint leaking into the prompt.
    if disable_current_scene != 'true':
      current_scene_key = 'CurrentScene'
      components_of_agent[current_scene_key] = current_scene.CurrentScene()
      component_order.append(current_scene_key)

    component_order.extend([
        situation_perception_key,
        self_perception_key,
        person_by_situation_key,
        memory_key,
    ])

    if overarching_motive is not None and motive_key is not None:
      components_of_agent[motive_key] = overarching_motive
      # Place motive after the instructions.
      component_order.insert(1, motive_key)

    act_component = agent_components.concat_act_component.ConcatActComponent(
        model=model,
        component_order=component_order,
        randomize_choices=randomize_choices,
        prefix_entity_name=prefix_entity_name,
    )

    agent = entity_agent_with_logging.EntityAgentWithLogging(
        agent_name=entity_name,
        act_component=act_component,
        context_components=components_of_agent,
        measurements=self.params.get('measurements'),
    )

    return agent
