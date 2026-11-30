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

r"""Concordia ``LanguageModel`` backed by the Gemini API (``google.genai``).

This is the flat-prompt model used by the simulated entities, the game
masters, the observer baseline, and the LLM judge.  For the structured
chat interface used by the evaluated assistant see
:mod:`gemini_chat_model`.

Usage::

    model = GeminiLanguageModel(
        model_name='gemini-3.5-flash-lite',
        api_key=os.environ['GEMINI_API_KEY'],
    )
    model.sample_text('Question: Is Jake a turtle?\\nAnswer: Jake is ')
"""

from collections.abc import Collection, Sequence
from typing import Any

from concordia.language_model import language_model
from concordia.utils import text
from google import genai
from google.genai import types as genai_types
import numpy as np
from typing_extensions import override
from user_mediated_social_reasoning.concordia_support.models import retry
from user_mediated_social_reasoning.concordia_support.models import sampling_utils

# Concordia asks the model to *continue* a sentence rather than answer a
# question. Without this system instruction (and the two few-shot turns
# below) instruction-tuned models tend to restate the prompt, which breaks
# Concordia's downstream parsing.
_SYSTEM_INSTRUCTION = (
    'You always continue sentences provided by the user and you never repeat '
    'what the user has already said. All responses must end with a period. '
    'Try not to use lists, but if you must, then always delimit list items '
    r"using either semicolons or single newline characters ('\n'), never "
    r"delimit list items with double carriage returns ('\n\n')."
)

_FEW_SHOT_TURNS: tuple[tuple[str, str], Ellipsis] = (
    ('Question: Is Jake a turtle?\nAnswer: Jake is ', 'not a turtle.'),
    (
        'Question: What is Priya doing right now?\nAnswer: Priya is currently ',
        'sleeping.',
    ),
)

DEFAULT_MODEL_NAME = 'gemini-3.5-flash-lite'


def _build_contents(prompt):
  """Builds the few-shot conversation ending with ``prompt``."""
  contents: list[genai_types.Content] = []
  for user_turn, model_turn in _FEW_SHOT_TURNS:
    contents.append(
        genai_types.Content(
            role='user', parts=[genai_types.Part(text=user_turn)]
        )
    )
    contents.append(
        genai_types.Content(
            role='model', parts=[genai_types.Part(text=model_turn)]
        )
    )
  contents.append(
      genai_types.Content(role='user', parts=[genai_types.Part(text=prompt)])
  )
  return contents


class GeminiLanguageModel(language_model.LanguageModel):
  """Concordia language model backed by the Gemini API.

  ``sample_choice`` is implemented by repeatedly calling ``sample_text`` and
  parsing the answer, rather than by scoring log-likelihoods, because the
  Gemini API does not expose per-token likelihoods.
  """

  def __init__(
      self,
      model_name = DEFAULT_MODEL_NAME,
      *,
      api_key,
      temperature = 1.0,
      max_multiple_choice_attempts = 5,
      measurements = None,
      channel = language_model.DEFAULT_STATS_CHANNEL,
  ):
    """Initializes the model.

    Args:
      model_name: Gemini model name, e.g. ``'gemini-3.5-flash-lite'``.
      api_key: Gemini API key (https://aistudio.google.com/apikey).
      temperature: Default sampling temperature.
      max_multiple_choice_attempts: Retries allowed when parsing a
        multiple-choice answer out of the model's free-form response.
      measurements: Optional Concordia measurements object.
      channel: Measurements channel name.
    """
    self._client = genai.Client(api_key=api_key)
    self._model_name = model_name
    self._temperature = temperature
    self._max_multiple_choice_attempts = max_multiple_choice_attempts
    self._measurements = measurements
    self._channel = channel

  @override
  @retry.retry_on_exception()
  def sample_text(
      self,
      prompt,
      *,
      max_tokens = language_model.DEFAULT_MAX_TOKENS,
      terminators = language_model.DEFAULT_TERMINATORS,
      temperature = None,
      top_p = None,
      top_k = None,
      timeout = language_model.DEFAULT_TIMEOUT_SECONDS,
      seed = None,
  ):
    del timeout  # Handled by the genai client.
    # `max_output_tokens` caps thinking tokens *and* visible output tokens
    # combined. Because we let the model think dynamically we cannot derive a
    # safe upper bound, so we leave the budget unset and rely on `terminators`.
    del max_tokens

    if seed is None:
      seed = int(np.random.randint(1 << 30))
    if temperature is None:
      temperature = self._temperature

    config = genai_types.GenerateContentConfig(
        system_instruction=_SYSTEM_INSTRUCTION,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
    )
    response = self._client.models.generate_content(
        model=self._model_name,
        contents=_build_contents(prompt),
        config=config,
    )
    sample = response.text or ''
    if self._measurements is not None:
      self._measurements.publish_datum(
          self._channel, {'raw_text_length': len(sample)}
      )
    return text.truncate(sample, delimiters=terminators)

  @override
  def sample_choice(
      self,
      prompt,
      responses,
      *,
      seed = None,
  ):
    return sampling_utils.sample_choice_via_text(
        self.sample_text,
        prompt,
        responses,
        seed=seed,
        max_attempts=self._max_multiple_choice_attempts,
        measurements=self._measurements,
        channel=self._channel,
    )
