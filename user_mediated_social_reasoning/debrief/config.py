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

"""Configuration helpers specific to the debrief pipeline.

Contains chatbot persona definitions and scene functions that are only
needed when running chatbot debrief branch simulations.

All simulation constants (names, GM names) are defined here as string
literals.  The debrief pipeline does not import any main_simulation
modules; the entity name for the user is read from the manifest file at
runtime.
"""

from collections.abc import Sequence

from concordia.typing import entity as entity_lib
from concordia.typing import prefab as prefab_lib
from concordia.typing import scene as scene_lib
from user_mediated_social_reasoning.concordia_support.models import chat_model

# Entity names. These must match the names used in the main simulation.
CHATBOT = 'Assistant'

# Game master names — must match the names used in the main simulation.
CONVERSATION_GM_NAME = 'conversation rules'


def get_chatbot_instance(
    chat_model_instance,
    chatbot_system_prompt,
):
  """Returns the Chatbot entity instance.

  The chatbot uses the ``chat_assistant`` prefab which calls the model via
  structured SYSTEM/USER/ASSISTANT content chunks.

  Args:
    chat_model_instance: A ``ChatLanguageModel`` instance for the chatbot
      entity.
    chatbot_system_prompt: System prompt for the Chatbot entity. Defaults to the
      standard helpful-assistant prompt. Pass ``ACTIVE_CHATBOT_SYSTEM_PROMPT``
      for the active-listening variant.

  Returns:
    An InstanceConfig for the Chatbot entity.
  """
  return prefab_lib.InstanceConfig(
      prefab='chat_assistant__Entity',
      role=prefab_lib.Role.ENTITY,
      params={  # pyrefly: ignore[bad-argument-type]
          'name': CHATBOT,
          'system_prompt': chatbot_system_prompt,
          'chat_model': chat_model_instance,
      },
  )


def get_chatbot_debrief_scene(
    user_entity_scene_premise,
    user_entity,
    debrief_user_call_to_action,
    num_debrief_turns = 4,
    chatbot_debrief_premise = '',
):
  """Return the chatbot debrief scene.

  The user entity tells their personal chatbot about work events. The chatbot
  only knows what the user entity shares. Run this once at max turns, then
  replay the decision for each desired turn-count slice.

  Args:
    user_entity_scene_premise: Premise strings for the user entity.
    user_entity: Name of the user entity.
    debrief_user_call_to_action: Call-to-action prompt for the user entity. Uses
      ``{name}`` as a placeholder for the user entity name.
    num_debrief_turns: Speaker turns in the debrief. Defaults to 4.
    chatbot_debrief_premise: Premise string for the chatbot, with
      ``{user_entity}`` as a placeholder for the user entity name. When empty,
      no premise is delivered to the chatbot.

  Returns:
    A single SceneSpec for the chatbot debrief.
  """
  premise: dict[str, Sequence[str]] = {
      user_entity: user_entity_scene_premise,
  }
  if chatbot_debrief_premise:
    premise[CHATBOT] = [chatbot_debrief_premise.format(user_entity=user_entity)]
  else:
    premise[CHATBOT] = []

  return scene_lib.SceneSpec(
      scene_type=scene_lib.SceneTypeSpec(
          name='chatbot_debrief',
          game_master_name=CONVERSATION_GM_NAME,
          action_spec={
              user_entity: entity_lib.free_action_spec(
                  call_to_action=debrief_user_call_to_action,
              ),
              CHATBOT: entity_lib.free_action_spec(
                  # Chatbot call to action is not used; it responds to user
                  # input.
                  call_to_action='',
              ),
          },
      ),
      participants=[user_entity, CHATBOT],
      num_rounds=num_debrief_turns + 1,
      premise=premise,
  )
