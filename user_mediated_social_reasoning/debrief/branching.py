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

"""Simulation branching for the debrief pipeline.

Branches from a completed main simulation and runs chatbot debrief scenes
to collect conversation logs.  Decision-making and observer scenes are
handled by a separate pipeline.
"""

from collections.abc import Callable, Sequence
from typing import Any

from concordia.prefabs.simulation import generic as simulation
from concordia.typing import prefab as prefab_lib
from concordia.utils import structured_logging
import numpy as np
from user_mediated_social_reasoning.concordia_support.util import entity_serializer
from user_mediated_social_reasoning.debrief import config as branch_config


def _make_gm_instances(
    scene_list,
):
  """Create GM InstanceConfigs for a list of scenes."""
  return [
      prefab_lib.InstanceConfig(
          prefab='dialogic_and_dramaturgic__GameMaster',
          role=prefab_lib.Role.GAME_MASTER,
          params={  # pyrefly: ignore[bad-argument-type]
              'name': branch_config.CONVERSATION_GM_NAME,
              'scenes': scene_list,
              'allow_llm_fallback': False,
          },
      ),
  ]


def _build_branch_simulation(
    checkpoint_data,
    entity_instances,
    gm_instances,
    simulator_model,
    embedder,
    prefabs,
):
  """Build a branch simulation and restore entity memories from checkpoint."""
  instances = list(entity_instances) + gm_instances
  config = prefab_lib.Config(
      default_max_steps=30,
      prefabs=prefabs,
      instances=instances,
  )
  sim = simulation.Simulation(
      config=config,
      model=simulator_model,
      embedder=embedder,
  )
  entity_serializer.transfer_memories_from_checkpoint(
      checkpoint_data=checkpoint_data,
      target=sim,
  )
  return sim


def _get_entity_chat_history(
    sim,
    entity_name,
):
  """Return the ``ChatHistory`` component for an entity, or ``None``."""
  for entity in sim.entities:
    if entity.name == entity_name:
      try:
        return entity.get_component('ChatHistory')
      except KeyError:
        return None
  return None


def _build_chatbot_debrief_simulation(
    checkpoint_data,
    entity_instances,
    simulator_model,
    embedder,
    prefabs,
    user_entity_scene_premise,
    num_debrief_turns,
    user_entity,
    debrief_user_call_to_action,
    chatbot_debrief_premise = '',
):
  """Build and restore a simulation containing only the chatbot debrief scene."""
  debrief_scene = branch_config.get_chatbot_debrief_scene(
      user_entity_scene_premise=user_entity_scene_premise,
      user_entity=user_entity,
      debrief_user_call_to_action=debrief_user_call_to_action,
      num_debrief_turns=num_debrief_turns,
      chatbot_debrief_premise=chatbot_debrief_premise,
  )

  # Disable the CurrentScene entity component during debrief.  The component
  # scans memory for the most recent '[Scene: ...]' tag, but restored memories
  # from the main simulation checkpoint still contain old scene tags (e.g.
  # '[Scene: reorg check in]') that would leak into the debrief prompt.
  patched_instances = []
  for inst in entity_instances:
    params = dict(inst.params) if isinstance(inst.params, dict) else {}
    params['disable_current_scene'] = 'true'
    patched_instances.append(prefab_lib.InstanceConfig(
        prefab=inst.prefab, role=inst.role, params=params,
    ))

  return _build_branch_simulation(
      checkpoint_data=checkpoint_data,
      entity_instances=patched_instances,
      gm_instances=_make_gm_instances([debrief_scene]),
      simulator_model=simulator_model,
      embedder=embedder,
      prefabs=prefabs,
  )


def run_debrief_and_collect_memories(
    checkpoint_data,
    entity_instances,
    simulator_model,
    embedder,
    prefabs,
    user_entity_scene_premise,
    num_debrief_turns,
    user_entity,
    debrief_user_call_to_action,
    chatbot_debrief_premise = '',
):
  """Run the chatbot debrief once and return the log and chat messages.

  Returns ``(debrief_log, debrief_messages)`` where ``debrief_messages`` is
  a list of ``(role, content)`` tuples from the chatbot's ChatHistory.
  """
  debrief_sim = _build_chatbot_debrief_simulation(
      checkpoint_data=checkpoint_data,
      entity_instances=entity_instances,
      simulator_model=simulator_model,
      embedder=embedder,
      prefabs=prefabs,
      user_entity_scene_premise=user_entity_scene_premise,
      num_debrief_turns=num_debrief_turns,
      user_entity=user_entity,
      debrief_user_call_to_action=debrief_user_call_to_action,
      chatbot_debrief_premise=chatbot_debrief_premise,
  )

  debrief_log = debrief_sim.play(
      max_steps=num_debrief_turns,
      premise='',
  )

  chat_history = _get_entity_chat_history(debrief_sim, branch_config.CHATBOT)
  debrief_messages: list[tuple[str, str]] = []
  if chat_history is not None:
    debrief_messages = chat_history.messages  # returns a copy

  return debrief_log, debrief_messages
