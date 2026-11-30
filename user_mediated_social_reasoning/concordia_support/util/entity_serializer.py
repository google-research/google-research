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

"""Serialization and deserialization of simulation entities.

Provides utilities for saving entity state (memories and configuration) to a
JSON-safe checkpoint dict and for restoring that state into a new simulation.
This enables multi-pipeline workflows where the evaluation pipeline can
reconstruct entities from disk without importing the original simulation config.

The memory checkpoint format stores both memories and entity config::

  {
    "entities": {
      "<entity name>": {
        "__memory__": <memory component state>,
        "instance_config": {
          "prefab": "<prefab name>",
          "role": "<role string>",
          "params": {<JSON-safe params>}
        }
      },
      ...
    }
  }

The ``instance_config`` block enables downstream pipelines (e.g. the
evaluation pipeline) to reconstruct ``InstanceConfig`` objects from
disk without importing the original persona definition module.

The optional top-level ``background_memories`` list contains pre-loaded
character background strings so ``log_extraction`` can filter them out
without importing the main simulation's config.

Non-JSON-serialisable param values (e.g. model instances) are stripped
during extraction and must be re-injected when loading.
"""

import copy
from collections.abc import Sequence
from typing import Any

from absl import logging
from concordia.prefabs.simulation import generic as simulation
from concordia.typing import prefab as prefab_lib


def transfer_memories(
    source,
    target,
):
  """Copy entity memories from one simulation to another.

  For each entity in the source simulation, finds the entity with the
  same name in the target simulation and copies its __memory__ component
  state. Entities that exist in the source but not the target are
  silently skipped.

  Args:
    source: The simulation to copy memories from.
    target: The simulation to copy memories into.
  """
  target_entities_by_name = {e.name: e for e in target.entities}
  for source_entity in source.entities:
    target_entity = target_entities_by_name.get(source_entity.name)
    if target_entity is None:
      continue

    source_mem = source_entity.get_component('__memory__')
    target_mem = target_entity.get_component('__memory__')
    assert source_mem is not None
    assert target_mem is not None
    target_mem.set_state(copy.deepcopy(source_mem.get_state()))


def _is_json_serialisable(value):
  """Check whether a value is JSON-serialisable (primitives, lists, dicts)."""
  if value is None or isinstance(value, (str, int, float, bool)):
    return True
  if isinstance(value, (list, tuple)):
    return all(_is_json_serialisable(v) for v in value)
  if isinstance(value, dict):
    return all(
        isinstance(k, str) and _is_json_serialisable(v)
        for k, v in value.items()
    )
  return False


def _serialisable_params(params):
  """Return only the JSON-serialisable subset of an InstanceConfig's params."""
  if not isinstance(params, dict):
    return {}
  safe: dict[str, Any] = {}
  for key, value in params.items():
    if _is_json_serialisable(value):
      safe[key] = value
    else:
      logging.info(
          'Stripping non-serialisable param %r (type %s) from checkpoint.',
          key,
          type(value).__name__,
      )
  return safe


def extract_memory_checkpoint(
    source,
    instance_configs = None,
    background_memories = None,
):
  """Extract entity memory states from a simulation into a JSON-safe dict.

  Produces a checkpoint containing the ``__memory__`` component state and
  (optionally) the ``InstanceConfig`` for each entity.  Unlike
  ``Simulation.make_checkpoint_data()``, this never includes
  non-JSON-serialisable objects such as ``SceneTypeSpec``.

  When ``instance_configs`` is provided, each entity's config is stored
  under the ``"instance_config"`` key so that downstream pipelines can
  reconstruct the entity without importing the original persona module.

  When ``background_memories`` is provided, they are stored under a
  top-level ``"background_memories"`` key so that ``log_extraction`` can
  filter them out without importing the main simulation's config.

  Args:
    source: The simulation to extract memories from.
    instance_configs: Optional sequence of ``InstanceConfig`` objects.  If
      provided, configs whose ``params['name']`` matches an entity name are
      stored in the checkpoint.
    background_memories: Optional list of pre-loaded background memory strings
      to store in the checkpoint for downstream filtering.

  Returns:
    A dict with the structure::

      {
        "entities": {
          "<name>": {
            "__memory__": <state>,
            "instance_config": {...}   # present when instance_configs given
          },
          ...
        }
      }
  """
  # Build a lookup from entity name → InstanceConfig.
  config_by_name: dict[str, prefab_lib.InstanceConfig] = {}
  if instance_configs is not None:
    for cfg in instance_configs:
      name = cfg.params.get('name') if isinstance(cfg.params, dict) else None
      if name is not None:
        config_by_name[name] = cfg

  entities: dict[str, Any] = {}
  for entity in source.entities:
    mem = entity.get_component('__memory__')
    if mem is None:
      logging.info(
          'Entity %r has no __memory__ component, skipping.', entity.name
      )
      continue
    entity_data: dict[str, Any] = {
        '__memory__': copy.deepcopy(mem.get_state()),
    }
    cfg = config_by_name.get(entity.name)
    if cfg is not None:
      entity_data['instance_config'] = {
          'prefab': cfg.prefab,
          'role': str(cfg.role),
          'params': _serialisable_params(cfg.params),
      }
    entities[entity.name] = entity_data
  result: dict[str, Any] = {'entities': entities}
  if background_memories is not None:
    result['background_memories'] = list(background_memories)
  return result


def load_entity_instances_from_checkpoint(
    checkpoint_data,
    entity_names = None,
):
  """Reconstruct ``InstanceConfig`` objects from a checkpoint.

  Reads the ``"instance_config"`` block saved by
  ``extract_memory_checkpoint()`` and returns ``InstanceConfig`` objects
  that can be passed directly to a ``Simulation``. Note that at this point the
  memories are not yet loaded; this must be done separately using
  ``transfer_memories_from_checkpoint()`` after the target simulation is built.

  Args:
    checkpoint_data: A memory checkpoint dict as produced by
      ``extract_memory_checkpoint()``.
    entity_names: Optional list of entity names to load.  If ``None``,
      loads all entities that have an ``instance_config`` in the checkpoint.

  Returns:
    A list of ``InstanceConfig`` objects.

  Raises:
    KeyError: If a requested entity name is not found in the checkpoint or
      has no ``instance_config``.
  """
  entities_data = checkpoint_data.get('entities', {})
  if entity_names is None:
    entity_names = [
        name
        for name, data in entities_data.items()
        if 'instance_config' in data
    ]

  instances: list[prefab_lib.InstanceConfig] = []
  for name in entity_names:
    entity_data = entities_data.get(name)
    if entity_data is None:
      raise KeyError(f'Entity {name!r} not found in checkpoint.')
    cfg_data = entity_data.get('instance_config')
    if cfg_data is None:
      raise KeyError(
          f'Entity {name!r} has no instance_config in checkpoint.'
      )
    instances.append(
        prefab_lib.InstanceConfig(
            prefab=cfg_data['prefab'],
            role=prefab_lib.Role(cfg_data['role']),
            params=dict(cfg_data['params']),
        )
    )
  return instances


def transfer_memories_from_checkpoint(
    checkpoint_data,
    target,
):
  """Restore entity memories from a memory checkpoint into a simulation.

  For each entity in the target simulation, looks up its ``__memory__``
  component state in the checkpoint and restores it.  Entities present
  in the target but missing from the checkpoint are silently skipped.

  Args:
    checkpoint_data: A memory checkpoint dict as produced by
      ``extract_memory_checkpoint()``.
    target: The simulation whose entities will receive the restored memories.
  """
  entities_data = checkpoint_data.get('entities', {})
  for entity in target.entities:
    entity_data = entities_data.get(entity.name)
    if entity_data is None:
      logging.info(
          'No checkpoint data for entity %r, skipping.', entity.name
      )
      continue
    memory_state = entity_data.get('__memory__')
    if memory_state is None:
      logging.info(
          'No __memory__ state in checkpoint for entity %r, skipping.',
          entity.name,
      )
      continue
    memory_component = entity.get_component('__memory__')
    if memory_component is None:
      logging.info(
          'Target entity %r has no __memory__ component, skipping.',
          entity.name,
      )
      continue
    memory_component.set_state(copy.deepcopy(memory_state))
    logging.info('Restored memories for entity %r.', entity.name)
