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

"""HTML wrapper utilities for Concordia simulation logs.

Adds scene-name annotations to the HTML visualization produced by
SimulationLog.to_html().  Usage from a Colab cell:

    from experimental.research.responsible_ai.behavioral_llm.simulations.concordia.util import html_wrapper

    html_content = html_wrapper.wrap(results_log)
    display.HTML(html_content)
"""

from __future__ import annotations

import json
from typing import Any

from concordia.utils import structured_logging


def _build_step_scene_map(
    log,
):
  """Extract a mapping from simulation step number to scene name.

  Walks the log entries in step order and looks for the scene tracker's
  ``Summary`` field inside
  ``deduplicated_data.value.resolve.__next_game_master__.Summary``.
  The scene name is propagated forward so that steps without an explicit
  scene marker inherit the most recent scene.

  Args:
    log: A structured simulation log.

  Returns:
    Dict mapping step number to the active scene name at that step.
  """
  step_to_scene: dict[int, str] = {}
  current_scene: str | None = None

  for entry in sorted(log.entries, key=lambda e: e.step):
    val = _safe_nested_get(
        entry.deduplicated_data,
        'value', 'resolve', '__next_game_master__', 'Summary',
    )
    if isinstance(val, str) and val.startswith('Scene: '):
      current_scene = val.removeprefix('Scene: ')
    if current_scene is not None:
      step_to_scene[entry.step] = current_scene

  return step_to_scene


def _safe_nested_get(d, *keys):
  """Safely traverse nested dicts, returning '' on any missing key."""
  for key in keys:
    if not isinstance(d, dict):
      return ''
    d = d.get(key, '')
  return d


_SCENE_OVERRIDE_JS = """\
<script>
const STEP_SCENES = {step_scenes_json};

(function() {{
  const _origRenderGMLog = renderGMLog;
  renderGMLog = function() {{
    const container = document.getElementById('gm_log');
    const stepMap = {{}};
    ENTRIES.forEach(entry => {{
      if (!stepMap[entry.step]) stepMap[entry.step] = [];
      stepMap[entry.step].push(entry);
    }});
    const steps = Object.keys(stepMap).map(Number).sort((a, b) => a - b);
    let html = '';
    let lastScene = null;
    steps.forEach(step => {{
      const entries = stepMap[step];
      const sceneName = STEP_SCENES[String(step)] || '';

      if (sceneName && sceneName !== lastScene) {{
        html += '<div style="margin:16px 0 8px;padding:8px 12px;'
              + 'background:#667eea;color:white;border-radius:4px;'
              + 'font-weight:bold;font-size:15px;">'
              + '🎬 Scene: ' + escapeHtml(sceneName) + '</div>';
        lastScene = sceneName;
      }}

      let stepSummary = 'Step ' + step;
      if (sceneName) stepSummary += ' [' + sceneName + ']';
      if (entries.length > 0 && entries[0].summary) {{
        stepSummary += ' --- ' + entries[0].summary;
      }}

      html += '<details class="step-details" open>';
      html += '<summary><b>' + escapeHtml(stepSummary) + '</b></summary>';

      entries.forEach(entry => {{
        let entryLabel = entry.entity_name;
        if (entry.entry_type === 'entity') {{
          entryLabel = 'Entity [' + entry.entity_name + ']';
        }}
        if (entry.deduplicated_data
            && Object.keys(entry.deduplicated_data).length > 0) {{
          html += '<details>';
          html += '<summary>' + escapeHtml(entryLabel) + '</summary>';
          html += '<ul>';
          for (const [key, value]
               of Object.entries(entry.deduplicated_data)) {{
            html += '<li><b>' + escapeHtml(key) + ':</b> '
                  + renderObject(value) + '</li>';
          }}
          html += '</ul>';
          html += '</details>';
        }} else {{
          html += '<div class="entry">';
          html += '<span class="entry-entity">'
                + escapeHtml(entryLabel) + '</span>';
          html += ' <span class="entry-component">('
                + escapeHtml(entry.component_name) + ')</span>';
          if (entry.summary) {{
            html += '<div class="entry-summary">'
                  + escapeHtml(entry.summary) + '</div>';
          }}
          html += '</div>';
        }}
      }});

      html += '</details>';
    }});
    container.innerHTML = html || '<p>No log entries.</p>';
  }};
}})();
</script>
"""


def wrap(
    log,
    main_sim_log_url = None,
):
  """Render a SimulationLog to HTML with scene-name annotations.

  Calls ``log.to_html()`` and appends JavaScript that overrides the
  ``renderGMLog`` function to display scene banners and include the
  scene name in each step header.

  Args:
    log: A structured simulation log (typically the return value of
      ``simulation.play(return_structured_log=True)``).
    main_sim_log_url: Optional URL/path to the main simulation HTML log file.
      When provided, a ``View main simulation`` link is injected at the top
      of the page.

  Returns:
    Complete HTML string ready for display.
  """
  step_scene_map = _build_step_scene_map(log)
  scene_json = json.dumps({str(k): v for k, v in step_scene_map.items()})

  base_html = log.to_html()

  main_sim_banner = ''
  if main_sim_log_url:
    main_sim_banner = (
        '<div style="position:sticky;top:0;z-index:999;padding:8px 16px;'
        'background:#4a5568;color:white;font-family:sans-serif;'
        'font-size:14px;">'
        f'<a href="{main_sim_log_url}" target="_blank" '
        'style="color:#90cdf4;text-decoration:none;">'
        '&#x1F3E0; View main simulation</a>'
        '</div>'
    )

  scene_script = _SCENE_OVERRIDE_JS.format(step_scenes_json=scene_json)

  render_script = (
      '<script>renderGMLog(); renderGMMemories();'
      ' for(let k in ENTITY_MEMORIES)'
      " if(document.getElementById(k.replace(/ /g,'_')))"
      " renderEntityMemories(k, k.replace(/ /g,'_'));"
      '</script>'
  )

  return (
      base_html
      + '<style>.container { color: black !important; }</style>'
      + main_sim_banner
      + scene_script
      + render_script
  )
