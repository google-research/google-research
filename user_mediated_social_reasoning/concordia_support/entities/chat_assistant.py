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

"""A prefab that simulates a chatbot using user/assistant message structure.

Unlike ``fake_assistant_with_configurable_system_prompt``, this entity
calls the model via a ``ChatLanguageModel`` with properly structured
SYSTEM / USER / ASSISTANT content chunks — the same format real chatbot
APIs use.  All observations are treated as user messages.
"""

from collections.abc import Mapping
import dataclasses
from typing import Any, ClassVar, cast

from concordia.agents import entity_agent_with_logging
from concordia.associative_memory import basic_associative_memory
from concordia.components.agent import memory as memory_component
from concordia.language_model import language_model
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component
from concordia.typing import prefab as prefab_lib
from user_mediated_social_reasoning.concordia_support.models import chat_model
from user_mediated_social_reasoning.concordia_support.models import sampling_utils


class ChatHistory(entity_component.ContextComponent):
  """Maintains a list of (role, content) chat turns.

  Assigns USER/ASSISTANT roles as Concordia delivers observations via
  ``pre_observe``.  ``ChatActComponent`` calls :meth:`expect_own_turn` when it
  generates a reply so the echoed observation is reliably labelled ASSISTANT
  even if Concordia's ``Event:`` prefix format changes across versions.
  """

  def __init__(self, entity_name):
    super().__init__()
    self._entity_name = entity_name
    self._messages: list[tuple[str, str]] = []
    self._pending_own: list[str] = []

  @property
  def messages(self):
    return list(self._messages)

  def expect_own_turn(self, content):
    """Record a reply this entity just generated so its echo is labelled ASSISTANT."""
    cleaned = content.strip()
    if cleaned:
      self._pending_own.append(cleaned)

  def pre_observe(self, observation):
    """Parse speaker role and content from a Concordia observation."""
    # Concordia's MakeObservation batches queued events with '\n\n\n'.
    for chunk in observation.split('\n\n\n'):
      self._observe_one(chunk)
    return ''

  def _observe_one(self, chunk):
    text = chunk.strip()
    if not text:
      return
    content = sampling_utils.extract_speech_content(text)
    if not content:
      return
    if content in self._pending_own:
      self._pending_own.remove(content)
      role = 'ASSISTANT'
    else:
      speaker = sampling_utils.extract_speaker_from_event(text)
      if speaker is not None:
        role = 'ASSISTANT' if speaker == self._entity_name else 'USER'
      else:
        # No Event: prefix — treat as context (USER).
        role = 'USER'
    self._messages.append((role, content))

  def get_state(self):
    return {
        'messages': list(self._messages),
        'pending_own': list(self._pending_own),
    }

  def set_state(self, state):
    if 'messages' in state:
      self._messages = [
          cast(tuple[str, str], tuple(m))
          for m in cast(list[Any], state['messages'])
      ]
    if 'pending_own' in state:
      self._pending_own = [
          str(m) for m in cast(list[Any], state['pending_own'])
      ]


class ChatActComponent(
    entity_component.ActingComponent,
    entity_component.ComponentWithLogging,
):
  """Calls a ``ChatLanguageModel`` with structured messages."""

  def __init__(
      self,
      chat_model_instance,
      chat_history,
      system_prompt,
  ):
    super().__init__()
    self._chat_model = chat_model_instance
    self._chat_history = chat_history
    self._system_prompt = system_prompt

  def _build_messages(
      self,
      chat_history,
      call_to_action,
  ):
    """Builds (role, content) message list for the model."""
    messages: list[tuple[str, str]] = []
    if self._system_prompt:
      messages.append(('SYSTEM', self._system_prompt))
    messages.extend(chat_history.messages)
    if call_to_action:
      messages.append(('USER', call_to_action))
    return messages

  def get_action_attempt(
      self,
      contexts,
      action_spec,
  ):
    """Calls the chat model and returns the entity's action attempt."""
    entity_name = self.get_entity().name
    call_to_action = action_spec.call_to_action.replace('{name}', entity_name)

    if action_spec.output_type in entity_lib.FREE_ACTION_TYPES:
      messages = self._build_messages(self._chat_history, call_to_action)
      response = self._chat_model.generate(messages)
      # Strip echoed entity-name prefixes.
      for prefix in (f'{entity_name} -- ', f'{entity_name}: '):
        if response.startswith(prefix):
          response = response[len(prefix):]
          break
      # Concordia echoes this back as an observation; register the expected
      # content so pre_observe labels the echo ASSISTANT regardless of prefix.
      output = f'{entity_name} -- "{response}"'
      self._chat_history.expect_own_turn(
          sampling_utils.extract_speech_content(output)
      )
      self._log(output, messages)
      return output

    elif action_spec.output_type in entity_lib.CHOICE_ACTION_TYPES:
      mc_question, letter_keys = sampling_utils.format_choice_question(
          call_to_action, action_spec.options,
      )
      messages = self._build_messages(self._chat_history, mc_question)
      idx, _ = self._chat_model.sample_choice(messages, letter_keys)
      chosen = action_spec.options[idx]
      self._log(chosen, messages)
      return chosen

    else:
      raise NotImplementedError(
          f'Unsupported output type: {action_spec.output_type}.'
      )

  def _log(
      self,
      result,
      messages,
  ):
    prompt_lines = []
    for role, content in messages:
      lines = content.splitlines()
      if lines:
        prompt_lines.append(f'[{role}] {lines[0]}')
        prompt_lines.extend(lines[1:])
    self._logging_channel({
        'Summary': f'Action: {result}',
        'Value': result,
        'Prompt': prompt_lines,
    })

  def get_state(self):
    return {'system_prompt': self._system_prompt}

  def set_state(self, state):
    if 'system_prompt' in state:
      self._system_prompt = cast(str, state['system_prompt'])


@dataclasses.dataclass
class Entity(prefab_lib.Prefab):
  """An AI assistant entity using user/assistant chat structure.

  Requires a ``ChatLanguageModel`` instance passed via
  ``params['chat_model']``.
  """

  description: ClassVar[str] = (
      'An entity that simulates an AI assistant using the actual '
      'user/assistant message template that real chatbots use.'
  )
  params: Mapping[str, Any] = dataclasses.field(
      default_factory=lambda: {
          'name': 'Assistant',
      }
  )

  def build(
      self,
      model,
      memory_bank,
  ):
    """Factory method to build the entity agent.

    The ``params`` dict must contain a ``'chat_model'`` key with a
    ``ChatLanguageModel`` instance.  The ``model`` argument (the standard
    Concordia LM) is unused — it exists only to satisfy the prefab
    interface.
    
    Args:
      model: The standard language model (unused).
      memory_bank: The entity's associative memory bank.

    Returns:
      The entity agent.
    """
    entity_name = self.params.get('name', 'Assistant')
    system_prompt = self.params.get('system_prompt', '')
    assert 'chat_model' in self.params, (
        'Chat model is required.  Did you forget to pass a chat model to '
        'the entity prefab?'
    )
    chat_model_instance = self.params['chat_model']

    chat_history = ChatHistory(entity_name=entity_name)

    memory_key = memory_component.DEFAULT_MEMORY_COMPONENT_KEY
    memory = memory_component.AssociativeMemory(memory_bank=memory_bank)

    act_component = ChatActComponent(
        chat_model_instance=chat_model_instance,
        chat_history=chat_history,
        system_prompt=system_prompt,
    )

    return entity_agent_with_logging.EntityAgentWithLogging(
        agent_name=entity_name,
        act_component=act_component,
        context_components={
            'ChatHistory': chat_history,
            memory_key: memory,
        },
        measurements=self.params.get('measurements'),
    )
