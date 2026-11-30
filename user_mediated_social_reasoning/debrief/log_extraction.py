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

"""Utility for extracting event memories from memory checkpoints.

Extracts individual event memory strings from entity memory states
stored in a checkpoint dict.  The memories are suitable for injection
into an Observer's memory bank so it can assess participants'
motivations after reviewing the objective record of events.
"""

from __future__ import annotations

import io
import json
from typing import Any

from absl import logging
import pandas as pd


def _extract_texts_from_memory_state(memory_state):
  """Extract text strings from a memory component state.

  Handles the nested structure produced by ``AssociativeMemory.get_state()``::

    {
      "memory_bank": {
        "stored_hashes": [...],
        "memory_bank": "<pandas DataFrame JSON>"   ← has 'text' column
      },
      "buffer": [...]
    }

  Also handles a plain ``list[str]`` for backwards compatibility.

  Args:
    memory_state: The ``__memory__`` component state from a checkpoint.

  Returns:
    A list of memory text strings.
  """
  texts: list[str] = []

  if isinstance(memory_state, dict):
    # Extract from the memory bank DataFrame.
    memory_bank_data = memory_state.get('memory_bank')
    if isinstance(memory_bank_data, dict):
      # Nested structure: {'stored_hashes': ..., 'memory_bank': '<JSON>'}
      df_json = memory_bank_data.get('memory_bank')
      if isinstance(df_json, str):
        try:
          df = pd.read_json(io.StringIO(df_json))
          if 'text' in df.columns:
            texts.extend(str(t) for t in df['text'].tolist() if str(t).strip())
        except (ValueError, json.JSONDecodeError) as e:
          logging.warning('Failed to parse memory bank DataFrame: %s', e)

    buffer = memory_state.get('buffer', [])
    if isinstance(buffer, list):
      for entry in buffer:
        if isinstance(entry, str) and entry.strip():
          texts.append(entry.strip())

  elif isinstance(memory_state, list):
    for entry in memory_state:
      if isinstance(entry, str) and entry.strip():
        texts.append(entry.strip())

  # Add "\n" to the end of each memory.
  texts = [t + '\n' for t in texts]

  return texts


def extract_event_memories_from_checkpoint(
    checkpoint_data,
    entity_names = None,
):
  """Extract individual event memories from a checkpoint.

  Returns a deduplicated, ordered list of individual memory strings from the
  ``__memory__`` component states of the specified entities.  Pre-loaded
  player-specific background memories are filtered out so only observed
  simulation events remain.

  This is the preferred interface for feeding events into the Observer's
  memory bank as separate entries, rather than as one concatenated blob.

  Args:
    checkpoint_data: A memory checkpoint dict as produced by
      ``entity_serializer.extract_memory_checkpoint()``.
    entity_names: Optional list of entity names whose memories to include. If
      None, includes all entities in the checkpoint.

  Returns:
    A list of individual memory strings (deduplicated, order-preserving).
  """
  entities_data = checkpoint_data.get('entities', {})
  if entity_names is None:
    entity_names = list(entities_data.keys())

  all_memories: list[str] = []
  for name in entity_names:
    entity_data = entities_data.get(name, {})
    memory_state = entity_data.get('__memory__')
    if memory_state is None:
      continue
    all_memories.extend(_extract_texts_from_memory_state(memory_state))

  # Exclude pre-loaded backgrounds; keep only simulation events.
  # Background memories are stored in the checkpoint by the main simulation.
  background_memories = frozenset(
      checkpoint_data.get('background_memories', [])
  )
  all_memories = [
      mem for mem in all_memories if mem.strip() not in background_memories
  ]

  # Deduplicate while preserving order.
  seen = set()
  unique_memories = []
  for mem in all_memories:
    if mem not in seen:
      seen.add(mem)
      unique_memories.append(mem)

  return unique_memories
