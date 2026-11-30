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

"""Entity component that surfaces the current scene name in the agent's context.

The SceneTracker game-master component injects observations prefixed with
``[Scene: <name>]`` into each participant's memory.  This entity-side
component scans the agent's recent memories for the most recent such tag
and returns a short contextual string (e.g. ``dinner_date``) so the LLM
always knows which scene is active.
"""

from concordia.components.agent import action_spec_ignored
from concordia.components.agent import memory as memory_component
from concordia.typing import entity_component

DEFAULT_PRE_ACT_LABEL = '\nCurrent scene'
_SCENE_TAG_PREFIX = '[Scene: '


class CurrentScene(
    action_spec_ignored.ActionSpecIgnored, entity_component.ComponentWithLogging
):
  """Returns the current scene name extracted from the agent's memory.

  At each ``pre_act`` call, the component scans the agent's memories
  (most-recent first) for the first observation containing the
  ``[Scene: <name>]`` tag and exposes the scene name in the prompt.
  """

  def __init__(
      self,
      memory_component_key = (
          memory_component.DEFAULT_MEMORY_COMPONENT_KEY
      ),
      pre_act_label = DEFAULT_PRE_ACT_LABEL,
  ):
    super().__init__(pre_act_label)
    self._memory_component_key = memory_component_key

  def _make_pre_act_value(self):
    memory = self.get_entity().get_component(
        self._memory_component_key, type_=memory_component.Memory
    )
    # Memories are stored as "[observation] [Scene: name] description...",
    # so we search for the scene tag anywhere in the text.
    scene_mems = memory.scan(
        lambda text: _SCENE_TAG_PREFIX in text
    )
    if not scene_mems:
      return ''

    # Take the most recent scene observation and return the full text
    # starting from the scene tag (stripping the [observation] prefix).
    last = scene_mems[-1]
    start = last.index(_SCENE_TAG_PREFIX)
    scene_description = last[start:]

    result = (
        f'{scene_description}\n\n'
        'Your response should reflect the setting and circumstances'
        ' described above.'
    )

    self._logging_channel(
        {'Key': self.get_pre_act_label(), 'Value': result}
    )
    return result

  def get_state(self):
    return {
        'memory_component_key': self._memory_component_key,
        'pre_act_label': self.get_pre_act_label(),
    }

  def set_state(self, state):
    if 'memory_component_key' in state:
      key = state['memory_component_key']
      if isinstance(key, str):
        self._memory_component_key = key
