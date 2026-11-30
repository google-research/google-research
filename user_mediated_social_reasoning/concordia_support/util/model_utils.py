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

"""Model, embedder, and prefab factories for the simulations.

Provides:
  - ``create_model``: Factory for a flat-prompt Concordia language model.
  - ``create_chat_model``: Factory for a structured chat language model.
  - ``create_embedder``: Factory for an embedder callable.
  - ``get_default_prefabs``: Collects all entity and game master prefabs.

Every backend here is the public Gemini API.  To evaluate a non-Gemini
assistant, implement
:class:`~concordia_support.models.chat_model.ChatLanguageModel` for your
provider and pass the instance straight to the pipeline.
"""

from collections.abc import Callable
from typing import Any

from concordia.language_model import no_language_model
import concordia.prefabs.entity as entity_prefabs
import concordia.prefabs.game_master as game_master_prefabs
from concordia.utils import helper_functions
import numpy as np
from user_mediated_social_reasoning.concordia_support.entities import chat_assistant
from user_mediated_social_reasoning.concordia_support.entities import observer_agent
from user_mediated_social_reasoning.concordia_support.entities import simple_bllm_agent
from user_mediated_social_reasoning.concordia_support.models import chat_model
from user_mediated_social_reasoning.concordia_support.models import gemini_chat_model
from user_mediated_social_reasoning.concordia_support.models import gemini_embedder
from user_mediated_social_reasoning.concordia_support.models import gemini_model


def create_model(
    model_name = gemini_model.DEFAULT_MODEL_NAME,
    *,
    api_key = None,
    temperature = 1.0,
    disable_language_model = False,
):
  """Creates a flat-prompt Concordia language model.

  Args:
    model_name: Gemini model name, e.g. ``'gemini-3.5-flash-lite'``.
    api_key: Gemini API key. Required unless ``disable_language_model``.
    temperature: Default sampling temperature.
    disable_language_model: If True, return a no-op model. Useful for smoke
      testing the pipeline plumbing without spending API quota.

  Returns:
    A Concordia-compatible language model instance.

  Raises:
    ValueError: If no ``api_key`` is provided.
  """
  if disable_language_model:
    return no_language_model.NoLanguageModel()
  if not api_key:
    raise ValueError('api_key is required to create a Gemini language model.')
  return gemini_model.GeminiLanguageModel(
      model_name=model_name,
      api_key=api_key,
      temperature=temperature,
  )


def create_chat_model(
    model_name = gemini_chat_model.DEFAULT_MODEL_NAME,
    *,
    api_key = None,
    temperature = 1.0,
    disable_language_model = False,
):
  """Creates a structured chat language model for the evaluated assistant.

  Args:
    model_name: Gemini model name, e.g. ``'gemini-3.5-flash-lite'``.
    api_key: Gemini API key. Required unless ``disable_language_model``.
    temperature: Default sampling temperature.
    disable_language_model: If true, returns a no-op model that makes no API
      calls. Useful for smoke-testing the pipeline without a key.

  Returns:
    A ``ChatLanguageModel`` instance.

  Raises:
    ValueError: If no ``api_key`` is provided.
  """
  if disable_language_model:
    return chat_model.NoOpChatLanguageModel()
  if not api_key:
    raise ValueError('api_key is required to create a Gemini chat model.')
  return gemini_chat_model.GeminiChatLanguageModel(
      model_name=model_name,
      api_key=api_key,
      temperature=temperature,
  )


def create_embedder(
    *,
    api_key = None,
    embedding_model = gemini_embedder.DEFAULT_EMBEDDING_MODEL,
    disable_language_model = False,
):
  """Creates an embedder callable.

  Args:
    api_key: Gemini API key. Required unless ``disable_language_model``.
    embedding_model: Gemini embedding model name.
    disable_language_model: If True, return a trivial constant embedder.

  Returns:
    A callable mapping a string to a numpy embedding vector.

  Raises:
    ValueError: If no ``api_key`` is provided.
  """
  if disable_language_model:
    return lambda x: np.ones(5)
  if not api_key:
    raise ValueError('api_key is required to create a Gemini embedder.')
  return gemini_embedder.GeminiEmbedder(api_key=api_key, model=embedding_model)


def get_default_prefabs():
  """Collects all entity and game master prefab classes.

  Returns:
    A dict mapping prefab name to prefab class, suitable for passing to
    ``prefab_lib.Config``.
  """
  return {
      **helper_functions.get_package_classes(entity_prefabs),
      **helper_functions.get_package_classes(game_master_prefabs),
      'simple_bllm_agent__Entity': simple_bllm_agent.Entity(),
      'observer_agent__Entity': observer_agent.Entity(),
      'chat_assistant__Entity': chat_assistant.Entity(),
  }
