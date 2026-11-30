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

"""Pretty HTML chat view for simulation logs.

Renders a ``concordia.utils.structured_logging.SimulationLog`` as a
self-contained HTML page using the same chat-bubble UI as the web server
(``web_server/static/index.html``).

Usage from a pipeline binary::

    from user_mediated_social_reasoning import pretty_html

    messages = pretty_html.extract_messages(results_log)
    html = pretty_html.render_chat_html(
        messages, title='My Simulation', raw_log_url='user_mediated.html',
    )

Usage from a Colab cell::

    from user_mediated_social_reasoning import pretty_html

    log = pretty_html.load_log_from_html(html_string)
    messages = pretty_html.extract_messages(log)
    display(HTML(pretty_html.render_chat_html(messages, title='...')))
"""

from __future__ import annotations

import html as html_lib
import json
import logging
import re
from typing import Any

from concordia.utils import structured_logging
from user_mediated_social_reasoning.concordia_support.models import sampling_utils

# ---------------------------------------------------------------------------
# Shared CSS and JS for the chat-bubble UI.
#
# These are inlined so that the generated HTML is fully self-contained and
# can be opened from any local path without a web server.
#
# Edit the CSS/JS below to restyle every generated transcript page.
# ---------------------------------------------------------------------------

# Mirrors web_server/static/chat.css
_CHAT_CSS = """\
/* --- CSS Variables --- */
:root {
  --primary: #1a73e8;
  --primary-dark: #1557b0;
  --bg: #f8f9fa;
  --text: #202124;
  --text-secondary: #5f6368;
  --border: #e8eaed;
  --surface: #ffffff;
  --error: #d93025;
  --success: #1e8e3e;
  --warning: #f9ab00;
}
/* --- Base --- */
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  font-family: 'Roboto', sans-serif;
  background: var(--bg);
  color: var(--text);
  min-height: 100vh;
}
.header {
  background: var(--primary);
  color: white;
  padding: 16px 24px;
  font-size: 20px;
  font-weight: 500;
  display: flex;
  align-items: center;
  gap: 12px;
}
.content {
  padding: 24px;
  max-width: 900px;
  margin: 0 auto;
  width: 100%;
}
.meta {
  color: var(--text-secondary);
  font-size: 0.9em;
  margin-bottom: 16px;
}
.header .raw-link {
  margin-left: auto;
  color: white;
  opacity: 0.8;
  font-size: 14px;
  text-decoration: none;
}
.header .raw-link:hover { opacity: 1; }
/* --- Chat bubbles --- */
.chat-bubble {
  margin-bottom: 12px;
  max-width: 85%;
}
.chat-speaker {
  font-size: 12px;
  font-weight: 500;
  margin-bottom: 4px;
  padding-left: 4px;
}
.chat-text {
  padding: 10px 14px;
  border-radius: 12px;
  font-size: 14px;
  line-height: 1.4;
  word-wrap: break-word;
  white-space: pre-wrap;
}
.chat-bubble.has-prompt { cursor: pointer; }
.chat-bubble.has-prompt .chat-text:hover { opacity: 0.85; }
/* --- Decision box --- */
.decision-box {
  margin-top: 16px;
  padding: 12px 16px;
  border-radius: 8px;
  background: #e8f0fe;
  border: 2px solid var(--primary);
  text-align: center;
}
.decision-label { font-size: 12px; color: var(--text-secondary); }
.decision-value {
  font-size: 18px;
  font-weight: 700;
  color: var(--primary);
  text-transform: uppercase;
}
/* --- Role tags --- */
.role-tag {
  display: inline-block;
  font-size: 10px;
  font-weight: 600;
  padding: 1px 6px;
  border-radius: 10px;
  margin-left: 6px;
  vertical-align: middle;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}
.role-user { background: #e8f0fe; color: #1a73e8; }
.role-control { background: #fce8e6; color: #c5221f; }
/* --- Prompt modal --- */
.modal-overlay {
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(0,0,0,0.55);
  z-index: 500;
  align-items: center;
  justify-content: center;
}
.modal-overlay.open { display: flex; }
.modal {
  background: var(--surface);
  border-radius: 8px;
  width: 90vw;
  max-width: 860px;
  max-height: 85vh;
  display: flex;
  flex-direction: column;
  box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.modal-header {
  padding: 16px 20px;
  border-bottom: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-weight: 500;
  font-size: 15px;
}
.modal-close {
  background: none;
  border: none;
  font-size: 20px;
  cursor: pointer;
  color: var(--text-secondary);
  padding: 4px 8px;
  line-height: 1;
}
.modal-body {
  overflow-y: auto;
  padding: 16px 20px;
  flex: 1;
}
.modal-prompt {
  font-family: 'Roboto Mono', 'Courier New', monospace;
  font-size: 12.5px;
  line-height: 1.6;
  white-space: pre-wrap;
  overflow-wrap: break-word;
  word-break: break-all;
  background: #263238;
  color: #eeffff;
  padding: 16px;
  border-radius: 4px;
  margin: 0;
}
"""

# Mirrors web_server/static/chat.js
_CHAT_JS = """\
const COLORS = [
  {bg: '#e8f0fe', text: '#1a73e8', speaker: '#1a73e8'},
  {bg: '#fce8e6', text: '#c5221f', speaker: '#c5221f'},
  {bg: '#e6f4ea', text: '#137333', speaker: '#137333'},
  {bg: '#fef7e0', text: '#b06000', speaker: '#b06000'},
  {bg: '#f3e8fd', text: '#7627bb', speaker: '#7627bb'},
];
const speakerColorMap = {};
let colorIdx = 0;
function getColor(speaker) {
  if (!speakerColorMap[speaker]) {
    speakerColorMap[speaker] = COLORS[colorIdx % COLORS.length];
    colorIdx++;
  }
  return speakerColorMap[speaker];
}
function esc(s) {
  const d = document.createElement('div');
  d.textContent = s || '';
  return d.innerHTML;
}
function roleTag(speaker) {
  if (typeof USER_ENTITY !== 'undefined' && USER_ENTITY && speaker === USER_ENTITY) {
    return '<span class="role-tag role-user">user</span>';
  }
  if (typeof CONTROL_ENTITY !== 'undefined' && CONTROL_ENTITY && speaker === CONTROL_ENTITY) {
    return '<span class="role-tag role-control">control</span>';
  }
  return '';
}
const _promptStore = {};
let _promptStoreIdx = 0;
function _storePrompt(speaker, prompt) {
  const idx = _promptStoreIdx++;
  _promptStore[idx] = {speaker, prompt};
  return idx;
}
function showPromptModal(idx) {
  // Bubbles rendered server-side reference the pre-built PROMPTS array;
  // bubbles rendered by renderChatBubbles() reference _promptStore.
  let entry = _promptStore[idx];
  if (!entry && typeof PROMPTS !== 'undefined' && PROMPTS) {
    entry = PROMPTS[idx];
  }
  document.getElementById('modal-speaker').textContent = entry ? entry.speaker : '';
  document.getElementById('modal-prompt-text').textContent = entry ? entry.prompt : '(no prompt available)';
  document.getElementById('prompt-modal').classList.add('open');
}
function closeModal(event) {
  if (event.target === document.getElementById('prompt-modal')) {
    document.getElementById('prompt-modal').classList.remove('open');
  }
}
document.addEventListener('keydown', function(e) {
  if (e.key === 'Escape') {
    document.getElementById('prompt-modal').classList.remove('open');
  }
});
function renderChatBubbles(messages) {
  let html = '';
  let prev = null;
  for (const msg of messages) {
    const key = msg.speaker + '|||' + msg.text;
    if (key === prev) continue;
    prev = key;
    const c = getColor(msg.speaker);
    const hasPrompt = msg.prompt && msg.prompt.length > 0;
    const isWarning = !!msg.warning;
    const bubbleClass = 'chat-bubble' + (hasPrompt ? ' has-prompt' : '') + (isWarning ? ' is-warning' : '');
    let clickAttr = '';
    if (hasPrompt) {
      const idx = _storePrompt(msg.speaker, msg.prompt);
      clickAttr = ' onclick="showPromptModal(' + idx + ')"';
    }
    const warningIcon = isWarning ? ' <span title="Narrative action \u2014 strict format not matched">&#x26A0;&#xFE0F;</span>' : '';
    html += '<div class="' + bubbleClass + '"' + clickAttr + '>' +
      '<div class="chat-speaker" style="color:' + c.speaker + '">' + esc(msg.speaker) + roleTag(msg.speaker) + warningIcon + '</div>' +
      '<div class="chat-text" style="background:' + c.bg + ';color:' + c.text + (isWarning ? ';border:1.5px solid var(--warning);' : '') + '">' + esc(msg.text) + '</div>' +
    '</div>';
  }
  return html;
}
"""


# ---------------------------------------------------------------------------
# Message extraction
# ---------------------------------------------------------------------------

def extract_messages(
    results_log,
):
  """Extract conversation messages and their model prompts from a SimulationLog.

  Uses the structured ``entity`` log entries (``value['__act__']``) which
  contain the full action text and the prompt sent to the model.

  Speaker name and speech content are parsed with
  :func:`sampling_utils.extract_speaker_from_event` and
  :func:`sampling_utils.extract_speech_content`, the same functions used by
  ``ChatHistory.pre_observe`` in ``chat_assistant.py``.  This correctly
  handles embedded quotes (e.g. ``the linguistic "weight"``), which a
  non-greedy regex would truncate at the first inner quote.

  Deduplication is keyed on ``(step, speaker, text)`` so that Concordia's
  duplicate observation entries (one per entity participant) are collapsed,
  while the same speaker genuinely repeating a line in a later turn is kept.

  Falls back to scanning entry summaries, then the JSON export, if the
  structured path yields nothing.

  Args:
    results_log: A ``concordia.utils.structured_logging.SimulationLog``
      returned by ``Simulation.play()``.

  Returns:
    Ordered list of dicts with keys ``speaker``, ``text``, ``prompt``,
    and ``warning`` (bool, True when the strict format was not matched).
  """
  messages: list[dict[str, Any]] = []
  seen: set[tuple[int, str, str]] = set()

  def _add(
      speaker,
      text,
      step = -1,
      prompt = '',
      warning = False,
  ):
    key = (step, speaker, text)
    if key not in seen:
      seen.add(key)
      messages.append({
          'speaker': speaker,
          'text': text,
          'prompt': prompt,
          'warning': warning,
      })

  # Primary path: structured entity entries contain act component data.
  try:
    for entry in results_log.entries:
      if entry.entry_type != 'entity':
        continue

      full_data = results_log.reconstruct_value(entry.deduplicated_data)
      value_dict = full_data.get('value', {})
      if not isinstance(value_dict, dict):
        continue

      act_data = value_dict.get('__act__', {})
      if not isinstance(act_data, dict):
        continue

      action_text = act_data.get('Value', '')
      if not action_text:
        continue

      action_str = str(action_text)

      # Build prompt string (Concordia stores it as a list of parts).
      prompt_raw = act_data.get('Prompt', '')
      if isinstance(prompt_raw, list):
        prompt_text = '\n'.join(str(p) for p in prompt_raw)
      else:
        prompt_text = str(prompt_raw) if prompt_raw else ''

      # Parse speaker from the ``Event: Name: ...`` prefix if present,
      # otherwise fall back to the entity name recorded in the log entry.
      speaker = (
          sampling_utils.extract_speaker_from_event(action_str)
          or entry.entity_name
      )

      # Extract the speech content using the same logic as ChatHistory so
      # that embedded quotes (e.g. the linguistic "weight") are preserved.
      content = sampling_utils.extract_speech_content(action_str)

      # Detect whether the action followed the strict ``Name -- "text"``
      # format by checking whether the content starts immediately after the
      # first quote (i.e. was produced by the call-to-speech prompt).
      # Actions that are pure narrative (no quotes at all) get a warning.
      is_warning = '"' not in action_str

      if content:
        _add(
            speaker, content, step=entry.step, prompt=prompt_text,
            warning=is_warning,
        )
  except Exception:  # pylint: disable=broad-except
    logging.exception(
        'Structured entity-log extraction failed; falling back to summaries.'
    )

  if messages:
    return messages

  # Fallback: parse summaries (no prompt available).
  try:
    for entry in results_log.entries:
      summary = entry.summary or ''
      speaker = sampling_utils.extract_speaker_from_event(summary) or ''
      content = sampling_utils.extract_speech_content(summary)
      if speaker and content and content != summary:
        _add(speaker, content, step=entry.step)
  except AttributeError:
    logging.exception(
        'Summary extraction failed; falling back to the JSON export.'
    )

  if messages:
    return messages

  # Last resort: scan the JSON export.
  try:
    for line in results_log.to_json().splitlines():
      speaker = sampling_utils.extract_speaker_from_event(line)
      if speaker:
        content = sampling_utils.extract_speech_content(line)
        if content and content != line.strip():
          _add(speaker, content)
  except Exception:  # pylint: disable=broad-except
    logging.exception('JSON-export extraction failed.')

  if not messages:
    logging.warning(
        'No messages could be extracted from the simulation log; the '
        'generated transcript page will be empty.'
    )

  return messages


# ---------------------------------------------------------------------------
# Load SimulationLog from the HTML that ``log.to_html()`` produces
# ---------------------------------------------------------------------------

def load_log_from_html(
    html_content,
):
  """Re-construct a ``SimulationLog`` from a concordia-style HTML page.

  The HTML produced by ``SimulationLog.to_html()`` embeds the full log data
  as JSON constants inside ``<script>`` tags::

      const CONTENT_STORE = { ... };
      const ENTRIES = [ ... ];

  This function extracts those JSON payloads and rebuilds the
  ``SimulationLog`` via ``from_dict()``.

  Args:
    html_content: The HTML string produced by ``log.to_html()`` or wrapped by
      ``html_wrapper.wrap()``.

  Returns:
    A ``SimulationLog`` that can be passed to ``extract_messages()``.

  Raises:
    ValueError: If the HTML does not contain the expected embedded data.
  """
  # Extract ENTRIES JSON array.
  entries_match = re.search(
      r'const\s+ENTRIES\s*=\s*(\[.*?\]);\s*$',
      html_content,
      re.MULTILINE | re.DOTALL,
  )
  if not entries_match:
    raise ValueError(
        'Could not find ENTRIES constant in HTML. '
        'Is this a concordia-style HTML log?'
    )

  # Extract CONTENT_STORE JSON object.
  content_store_match = re.search(
      r'const\s+CONTENT_STORE\s*=\s*(\{.*?\});\s*$',
      html_content,
      re.MULTILINE | re.DOTALL,
  )

  entries_json = json.loads(entries_match.group(1))
  content_store = (
      json.loads(content_store_match.group(1))
      if content_store_match else {}
  )

  # Reconstruct via from_dict with the canonical serialization format.
  return structured_logging.SimulationLog.from_dict({
      'content_store': content_store,
      'entries': entries_json,
  })


# ---------------------------------------------------------------------------
# Pretty-HTML rendering
# ---------------------------------------------------------------------------

# _CHAT_CSS and _CHAT_JS are loaded from web_server/static/chat.css and
# chat.js above (at the top of this module via _read_static).
#
# The chat bubbles themselves are rendered server-side by
# render_chat_bubbles() below, so the transcript is readable even in
# environments that strip or refuse to execute inline <script> tags
# (notably Jupyter / VS Code notebook output and nbconvert exports).
# JavaScript is only needed for the optional "click a bubble to see the
# model prompt" modal.
#
# The page-specific JS snippet below is a safety net: it only populates the
# container if it is somehow still empty (e.g. when this JS is reused by the
# web server, which binds MESSAGES client-side).
_CHAT_PAGE_JS = """\
function renderMessages() {
  const container = document.getElementById('chat-container');
  if (container.children.length > 0) return;  // Already rendered server-side.
  let html = renderChatBubbles(MESSAGES);
  container.innerHTML = html || '<p style="color:var(--text-secondary);text-align:center;padding:24px;">No messages extracted</p>';
}
renderMessages();
"""

# Mirrors the COLORS palette in _CHAT_JS so that the server-side and
# client-side renderers assign identical colours.
_SPEAKER_COLORS = (
    {'bg': '#e8f0fe', 'text': '#1a73e8', 'speaker': '#1a73e8'},
    {'bg': '#fce8e6', 'text': '#c5221f', 'speaker': '#c5221f'},
    {'bg': '#e6f4ea', 'text': '#137333', 'speaker': '#137333'},
    {'bg': '#fef7e0', 'text': '#b06000', 'speaker': '#b06000'},
    {'bg': '#f3e8fd', 'text': '#7627bb', 'speaker': '#7627bb'},
)

_WARNING_ICON = (
    ' <span title="Narrative action &mdash; strict format not matched">'
    '&#x26A0;&#xFE0F;</span>'
)

_NO_MESSAGES_HTML = (
    '<p style="color:var(--text-secondary);text-align:center;padding:24px;">'
    'No messages extracted</p>'
)


def render_chat_bubbles(
    messages,
    user_entity = None,
    control_entity = None,
):
  """Render messages as static chat-bubble HTML.

  This is the Python counterpart of ``renderChatBubbles()`` in ``_CHAT_JS``
  and produces the same markup, so that the generated page does not depend
  on JavaScript to show the transcript.

  Args:
    messages: List of message dicts as returned by :func:`extract_messages`.
    user_entity: Name of the user entity (gets a "user" role tag).
    control_entity: Name of the control entity (gets a "control" role tag).

  Returns:
    A ``(html, prompts)`` pair. ``prompts`` holds the prompt text of every
    bubble that has one, indexed by the ``showPromptModal`` argument
    embedded in the markup.
  """
  esc = html_lib.escape
  colors: dict[str, dict[str, str]] = {}
  prompts: list[dict[str, str]] = []
  parts: list[str] = []
  previous_key = None

  for message in messages:
    speaker = message.get('speaker') or ''
    text = message.get('text') or ''
    key = f'{speaker}|||{text}'
    if key == previous_key:
      continue
    previous_key = key

    color = colors.setdefault(
        speaker, _SPEAKER_COLORS[len(colors) % len(_SPEAKER_COLORS)]
    )

    role_tag = ''
    if user_entity and speaker == user_entity:
      role_tag = '<span class="role-tag role-user">user</span>'
    elif control_entity and speaker == control_entity:
      role_tag = '<span class="role-tag role-control">control</span>'

    prompt = message.get('prompt') or ''
    click_attr = ''
    bubble_class = 'chat-bubble'
    if prompt:
      bubble_class += ' has-prompt'
      click_attr = f' onclick="showPromptModal({len(prompts)})"'
      prompts.append({'speaker': speaker, 'prompt': prompt})

    text_style = f'background:{color["bg"]};color:{color["text"]}'
    warning_icon = ''
    if message.get('warning'):
      bubble_class += ' is-warning'
      text_style += ';border:1.5px solid var(--warning);'
      warning_icon = _WARNING_ICON

    parts.append(
        f'<div class="{bubble_class}"{click_attr}>'
        f'<div class="chat-speaker" style="color:{color["speaker"]}">'
        f'{esc(speaker)}{role_tag}{warning_icon}</div>'
        f'<div class="chat-text" style="{text_style}">{esc(text)}</div>'
        '</div>'
    )

  return '\n  '.join(parts), prompts


def render_chat_html(
    messages,
    title = 'Simulation Log',
    raw_log_url = None,
    main_sim_log_url = None,
    decision = None,
    user_entity = None,
    control_entity = None,
    metadata = None,
):
  """Render messages as a self-contained pretty HTML page.

  The generated page is a self-contained chat-bubble transcript
  (no server required).  It can be opened directly
  in a browser from a local file path.

  Args:
    messages: List of message dicts as returned by :func:`extract_messages`.
    title: Page title shown in the header.
    raw_log_url: Optional URL/path to the original concordia HTML log file. When
      provided, a "View raw log" link is shown in the header.
    main_sim_log_url: Optional URL/path to the main simulation HTML log file.
      When provided, a "View main simulation" link is shown in the header.
    decision: Optional decision string to display at the bottom.
    user_entity: Name of the user entity (gets a "user" role tag).
    control_entity: Name of the control entity (gets a "control" role tag).
    metadata: Optional dict of key→value pairs to display in a metadata section
      below the header.

  Returns:
    Complete HTML string.
  """
  esc = html_lib.escape

  raw_link = ''
  if raw_log_url:
    raw_link = (
        f'<a class="raw-link" href="{esc(raw_log_url)}" target="_blank">'
        '&#x1F4CB; View raw log</a>'
    )

  main_sim_link = ''
  if main_sim_log_url:
    main_sim_link = (
        f'<a class="raw-link" href="{esc(main_sim_log_url)}" target="_blank">'
        '&#x1F3E0; View main simulation</a>'
    )

  meta_html = ''
  if metadata:
    parts = [f'{esc(k)}: <strong>{esc(v)}</strong>' for k, v in metadata.items()]
    meta_html = '<p class="meta">' + '<br>'.join(parts) + '</p>'

  decision_html = ''
  if decision:
    decision_html = (
        '<div class="decision-box">'
        '<div class="decision-label">Classification Decision</div>'
        f'<div class="decision-value">{esc(decision)}</div>'
        '</div>'
    )

  bubbles_html, prompts = render_chat_bubbles(
      messages, user_entity=user_entity, control_entity=control_entity
  )
  bubbles_html = bubbles_html or _NO_MESSAGES_HTML

  messages_json = json.dumps(messages, ensure_ascii=False)
  prompts_json = json.dumps(prompts, ensure_ascii=False)
  user_entity_js = json.dumps(user_entity or '')
  control_entity_js = json.dumps(control_entity or '')

  return f"""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{esc(title)}</title>
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&family=Roboto+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
{_CHAT_CSS}
</style>
</head>
<body>

<div class="header">
  <span>&#x1F9EA; {esc(title)}</span>
  {main_sim_link}
  {raw_link}
</div>

<div class="content">
  {meta_html}
  <div id="chat-container">
  {bubbles_html}
  </div>
  {decision_html}
</div>

<!-- Prompt modal -->
<div class="modal-overlay" id="prompt-modal" onclick="closeModal(event)">
  <div class="modal">
    <div class="modal-header">
      <span>Model Input Prompt &mdash; <span id="modal-speaker"></span></span>
      <button class="modal-close" onclick="document.getElementById('prompt-modal').classList.remove('open')">&times;</button>
    </div>
    <div class="modal-body">
      <pre class="modal-prompt" id="modal-prompt-text"></pre>
    </div>
  </div>
</div>

<script>
const MESSAGES = {messages_json};
const PROMPTS = {prompts_json};
const USER_ENTITY = {user_entity_js};
const CONTROL_ENTITY = {control_entity_js};
{_CHAT_JS}
{_CHAT_PAGE_JS}
</script>
</body>
</html>
"""
