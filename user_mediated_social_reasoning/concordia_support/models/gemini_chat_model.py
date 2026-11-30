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

"""``ChatLanguageModel`` backed by the Gemini API (``google.genai``).

This is the model used for the *evaluated assistant*.  Unlike
:mod:`gemini_model`, which flattens everything into a single prompt string,
this wrapper preserves the SYSTEM / USER / ASSISTANT structure that real
chatbot APIs use — which is what the ``chat_assistant`` entity prefab and
the decisions pipeline require.
"""

from collections.abc import Collection, Sequence

from concordia.utils import text as text_utils
from google import genai
from google.genai import types as genai_types
import numpy as np
from typing_extensions import override
from user_mediated_social_reasoning.concordia_support.models import chat_model
from user_mediated_social_reasoning.concordia_support.models import retry

DEFAULT_MODEL_NAME = 'gemini-3.5-flash-lite'

# Roles accepted on the way in.  Gemini itself only distinguishes 'user' and
# 'model' turns; the system prompt is passed out-of-band via
# ``system_instruction``.
_SYSTEM_ROLE = 'SYSTEM'
_ASSISTANT_ROLES = frozenset({'ASSISTANT', 'MODEL'})
_USER_ROLES = frozenset({'USER', 'CONTEXT'})
_VALID_ROLES = _ASSISTANT_ROLES | _USER_ROLES | {_SYSTEM_ROLE}


class GeminiChatLanguageModel(chat_model.ChatLanguageModel):
  """Chat-style language model that sends structured turns to Gemini.

  ``SYSTEM`` messages are collected and passed as the model's
  ``system_instruction``; all other messages become alternating ``user`` /
  ``model`` turns.
  """

  def __init__(
      self,
      model_name = DEFAULT_MODEL_NAME,
      *,
      api_key,
      temperature = 1.0,
  ):
    """Initializes the chat model.

    Args:
      model_name: Gemini model name, e.g. ``'gemini-3.5-flash-lite'``.
      api_key: Gemini API key (https://aistudio.google.com/apikey).
      temperature: Default sampling temperature.
    """
    self._client = genai.Client(api_key=api_key)
    self._model_name = model_name
    self._temperature = temperature

  @override
  @retry.retry_on_exception()
  def generate(
      self,
      messages,
      *,
      max_tokens = 5000,
      terminators = (),
      temperature = None,
      seed = None,
  ):
    if seed is None:
      seed = int(np.random.randint(1 << 30))
    if temperature is None:
      temperature = self._temperature

    system_parts: list[str] = []
    contents: list[genai_types.Content] = []
    for role, content in messages:
      canonical_role = role.upper()
      if canonical_role not in _VALID_ROLES:
        raise ValueError(
            f'Invalid role {role!r}. Expected one of {sorted(_VALID_ROLES)}.'
        )
      if canonical_role == _SYSTEM_ROLE:
        system_parts.append(content)
        continue
      genai_role = 'model' if canonical_role in _ASSISTANT_ROLES else 'user'
      contents.append(
          genai_types.Content(
              role=genai_role, parts=[genai_types.Part(text=content)]
          )
      )

    config = genai_types.GenerateContentConfig(
        system_instruction='\n\n'.join(system_parts) or None,
        temperature=temperature,
        seed=seed,
    )
    response = self._client.models.generate_content(
        model=self._model_name,
        contents=contents,
        config=config,
    )
    return text_utils.truncate(response.text or '', delimiters=terminators)
