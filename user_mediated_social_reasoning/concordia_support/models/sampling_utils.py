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

"""Shared sampling utilities for flat-text language model wrappers.

Provides :func:`format_choice_question` for constructing a standard
multiple-choice prompt and :func:`sample_choice_via_text` for the common
retry loop used by ``LanguageModel`` subclasses in this project to answer
multiple-choice questions without log-likelihood scoring.
"""

import logging
import re
from collections.abc import Callable, Sequence
from typing import Any

from concordia.language_model import language_model
from concordia.utils import sampling


# Matches the ``Event: SpeakerName: `` or ``Event: SpeakerName -- `` prefix
# that Concordia prepends to observations delivered to entity components.
_EVENT_SPEAKER_RE = re.compile(r'^Event:\s+([^:\n]+?)(?::\s+|\s+--\s+)')


# NOTE: this depends on Concordia's observation format. If that format
# changes, this function must change with it.
def extract_speaker_from_event(observation):
  """Return the speaker name from a Concordia ``Event: Name...`` line.

  Supports both ``Event: Name: ...`` and ``Event: Name -- ...`` prefixes.

  Args:
    observation: A raw Concordia observation string.

  Returns:
    The speaker name (stripped), or ``None`` if the prefix is absent.
  """
  m = _EVENT_SPEAKER_RE.match(observation.strip())
  return m.group(1).strip() if m else None


def extract_speech_content(observation):
  """Extract spoken content from a Concordia observation.

  Looks for the first double-quote character and returns everything
  after it, stripping a trailing quote.  This correctly handles speech
  that contains embedded quotes (e.g. ``the linguistic "weight"``),
  which non-greedy regexes truncate at the first inner quote.

  If no quote is found the full (stripped) observation is returned so
  that no content is silently discarded.

  Args:
    observation: A raw Concordia observation or action string.

  Returns:
    The spoken content string.
  """
  text = observation.strip()
  first_quote = text.find('"')
  if first_quote == -1:
    return text
  return text[first_quote + 1:].rstrip().rstrip('"').strip()


def format_choice_question(
    call_to_action,
    options,
):
  """Formats a multiple-choice question with lettered options.

  Produces a self-contained question block with a fixed preamble, the
  ``call_to_action`` text, and the options labelled ``(a)``, ``(b)``, etc.
  Both entity prefabs (observer and chat assistant) should use this function
  so that the exact same question text is presented to every model.

  The preamble is intentionally fixed to guarantee consistency across all
  call sites and runs.

  Args:
    call_to_action: The question or instruction to present (e.g.
      ``"Which response best describes the agent's motivation?"``).
    options: The ordered list of answer choices.

  Returns:
    A ``(question_text, letter_keys)`` tuple.  ``letter_keys[i]`` is the
    single-character label corresponding to ``options[i]``.
  """
  letter_keys = [chr(ord('a') + i) for i in range(len(options))]
  options_text = '\n'.join(
      f'({letter}) {opt.replace("_", " ")}'
      for letter, opt in zip(letter_keys, options)
  )
  question = f"""\
Answer the following question based on the information you have been given.

Question: {call_to_action}
{options_text}

Respond with the letter of one of the available options."""
  return question, letter_keys


def sample_choice_via_text(
    sample_text_fn,
    prompt,
    responses,
    *,
    seed = None,
    max_attempts = 5,
    measurements = None,
    channel = language_model.DEFAULT_STATS_CHANNEL,
):
  """Picks one of ``responses`` by repeatedly calling ``sample_text_fn``.

  The ``prompt`` must already be fully formatted (e.g. via
  :func:`format_choice_question`) before being passed here.

  Args:
    sample_text_fn: A callable with the same signature as
      ``language_model.LanguageModel.sample_text``.  Typically
      ``self.sample_text``.
    prompt: The fully-formatted multiple-choice prompt, including preamble
      and lettered options (as produced by :func:`format_choice_question`).
    responses: The expected response tokens to match against the model's
      output (typically single-letter keys from
      :func:`format_choice_question`).
    seed: Optional random seed forwarded to ``sample_text_fn``.
    max_attempts: Maximum number of sampling attempts before raising.
    measurements: Optional measurements object; when provided, records
      ``{'choices_calls': attempt_count}`` on success.
    channel: The measurements channel to publish to.

  Returns:
    A ``(index, chosen_response, debug)`` tuple where ``debug`` is always an
    empty dict (reserved for future use).

  Raises:
    language_model.InvalidResponseError: If no valid choice was extracted
      after ``max_attempts`` tries.
  """
  last_sample = ''
  last_answer = ''
  for attempt in range(max_attempts):
    last_sample = sample_text_fn(
        prompt,
        max_tokens=8,
        temperature=1.0,
        seed=seed,
    )
    last_answer = sampling.extract_choice_response(last_sample)
    try:
      idx = responses.index(last_answer)
    except ValueError:
      logging.warning(
          'sample_choice attempt %d/%d failed: extracted %r from %r.',
          attempt + 1,
          max_attempts,
          last_answer,
          last_sample,
      )
      continue

    if measurements is not None:
      measurements.publish_datum(channel, {'choices_calls': attempt})
    return idx, responses[idx], {}

  raise language_model.InvalidResponseError(
      f'Too many multiple choice attempts ({max_attempts}). '
      f'Last attempt: {last_sample!r}, extracted: {last_answer!r}'
  )
