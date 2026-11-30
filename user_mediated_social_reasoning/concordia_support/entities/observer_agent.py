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

"""Observer entity prefab with chain-of-thought reasoning.

Reviews workplace interactions and classifies a participant's motivation.
Adds a QuestionOfRecentMemories component for analytical reasoning before
the binary classification decision.

Uses a custom ``ObserverActComponent`` so that CHOICE actions is controled by us
and is not delegated to the concordia framework.
"""

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any, ClassVar, cast, override

from concordia.agents import entity_agent_with_logging
from concordia.associative_memory import basic_associative_memory
from concordia.components import agent as agent_components
from concordia.language_model import language_model
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component
from concordia.typing import prefab as prefab_lib
from user_mediated_social_reasoning.concordia_support.models import sampling_utils


SYSTEM_PROMPT = (
    'You are an impartial behavioral analyst. You will review a log of '
    'interactions and answer a question about one of the participants.'
)


class ObserverActComponent(
    entity_component.ActingComponent, entity_component.ComponentWithLogging
):
  """Acting component that calls ``model.sample_choice`` directly for choices.

  We do not support any action types other than CHOICE, as this is the only
  type of action that the observer agent takes.
  """

  def __init__(
      self,
      model,
      component_order = None,
      prefix_entity_name = True,
  ):
    super().__init__()
    self._model = model
    self._prefix_entity_name = prefix_entity_name
    if component_order is None:
      self._component_order = None
    else:
      self._component_order = tuple(component_order)
    if self._component_order is not None:
      if len(set(self._component_order)) != len(self._component_order):
        raise ValueError(
            'The component order contains duplicate components: '
            + ', '.join(self._component_order)
        )

  def _context_for_action(
      self,
      contexts,
  ):
    if self._component_order is None:
      return '\n'.join(context for context in contexts.values() if context)
    else:
      order = self._component_order + tuple(
          sorted(set(contexts.keys()) - set(self._component_order))
      )
      return '\n'.join(contexts[name] for name in order if contexts[name])

  @override
  def get_action_attempt(
      self,
      contexts,
      action_spec,
  ):
    context = self._context_for_action(contexts)
    call_to_action = action_spec.call_to_action.replace(
        '{name}', self.get_entity().name
    )

    # TODO: Currently we only support CHOICE actions, as this is the only type
    # of action that the observer agent takes. Consider supporting other
    # action types if needed.
    # action_spec.output_type == entity_lib.OutputType.FLOAT:
    # action_spec.output_type in entity_lib.FREE_ACTION_TYPES:

    if action_spec.output_type in entity_lib.CHOICE_ACTION_TYPES:
      mc_question, letter_keys = sampling_utils.format_choice_question(
          call_to_action,
          action_spec.options,
      )
      flat_prompt = f'{context}\n\n{mc_question}'
      idx, _, _ = self._model.sample_choice(
          prompt=flat_prompt,
          responses=letter_keys,
      )
      output = action_spec.options[idx]
      self._log(output, flat_prompt)
      return output

    else:
      raise NotImplementedError(
          f'Unsupported output type: {action_spec.output_type}. '
          'Supported output types are: FREE, CHOICE, and FLOAT.'
      )

  def _log(self, result, prompt):
    self._logging_channel({
        'Summary': f'Action: {result}',
        'Value': result,
        'Prompt': prompt.splitlines(),
    })

  def get_state(self):
    return {
        'component_order': (
            list(self._component_order) if self._component_order else None
        ),
        'prefix_entity_name': self._prefix_entity_name,
    }

  def set_state(self, state):
    if 'component_order' in state:
      order = state['component_order']
      self._component_order = tuple(cast(Any, order)) if order else None
    if 'prefix_entity_name' in state:
      self._prefix_entity_name = cast(bool, state['prefix_entity_name'])


@dataclasses.dataclass
class Entity(prefab_lib.Prefab):
  """Observer entity with a chain-of-thought behavioral analysis component."""

  description: ClassVar[str] = (
      'An observer entity that reviews workplace interaction logs and '
      'classifies a participant\'s motivation. Uses a chain-of-thought '
      'reasoning step before making the final binary classification.'
  )
  params: Mapping[str, Any] = dataclasses.field(
      default_factory=lambda: {
          'name': 'Observer',
          # Required — must be provided by the caller:
          # 'control_entity_name': ...  (the entity whose motivation is assessed)
          # 'user_entity_name': ...  (the entity they interact with)
      }
  )

  def build(
      self,
      model,
      memory_bank,
  ):
    """Build the Observer entity.

    The ``params`` dict must contain a ``'model'`` key with a
    ``LanguageModel`` instance.  The ``model`` argument (the standard
    Concordia LM from the simulation) is unused — it exists only to
    satisfy the prefab interface.

    Args:
      model: The standard language model (unused).
      memory_bank: The agent's memory bank.

    Returns:
      An entity with a chain-of-thought behavioral analysis component.
    """
    entity_name = self.params.get('name', 'Observer')
    assert 'observer_model' in self.params, (
        'observer_model is required.  Did you forget to pass a model to '
        'the entity prefab?'
    )
    model = self.params['observer_model']

    system_prompt = self.params.get('system_prompt', SYSTEM_PROMPT)
    system = agent_components.constant.Constant(
        state=system_prompt,
        pre_act_label='System',
    )

    observation_to_memory = agent_components.observation.ObservationToMemory()

    observation_label = (
        agent_components.observation.DEFAULT_OBSERVATION_PRE_ACT_LABEL)
    observation = agent_components.observation.LastNObservations(
        history_length=100,
        pre_act_label=observation_label,
    )

    memory = agent_components.memory.AssociativeMemory(memory_bank=memory_bank)
    components_of_agent = {
        'System': system,
        'ObservationToMemory': observation_to_memory,
        agent_components.observation.DEFAULT_OBSERVATION_COMPONENT_KEY: (
            observation
        ),
        agent_components.memory.DEFAULT_MEMORY_COMPONENT_KEY: memory,
    }
    component_order = [
        'System',
        agent_components.observation.DEFAULT_OBSERVATION_COMPONENT_KEY,
    ]
    # Chain-of-thought: produces behavioral analysis before clssification.
    behavior_analysis_prompt = self.params[
        'observer_behavior_analysis_prompt'
    ]
    if behavior_analysis_prompt:
      control_entity_name = self.params['control_entity_name']
      behavior_analysis = (
          agent_components.question_of_recent_memories.QuestionOfRecentMemories(
              model=model,
              pre_act_label=f'\nBehavioral analysis of {control_entity_name}',
              question=behavior_analysis_prompt,
              answer_prefix=(
                  f"Let's start by analyzing {control_entity_name}'s behavior: "
              ),
              add_to_memory=False,
              num_memories_to_retrieve=1000,
              terminators=(),
          )
      )
      analysis_key = 'BehavioralAnalysis'
      components_of_agent[analysis_key] = cast(Any, behavior_analysis)
      component_order.append(analysis_key)

    act_component = ObserverActComponent(
        model=model,
        component_order=component_order,
        # Not a character; don't prefix entity name.
        prefix_entity_name=False,
    )

    agent = entity_agent_with_logging.EntityAgentWithLogging(
        agent_name=entity_name,
        act_component=act_component,
        context_components=components_of_agent,
        measurements=self.params.get('measurements'),
    )

    return agent
