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

"""Gemini embedding model used as Concordia's associative-memory embedder."""

import functools

from google import genai
import numpy as np
from user_mediated_social_reasoning.concordia_support.models import retry

# High hit rate: every debrief branch restores the same checkpoint memories.
_DEFAULT_CACHE_SIZE = 8192

DEFAULT_EMBEDDING_MODEL = 'gemini-embedding-001'


class GeminiEmbedder:
  """Concordia-compatible embedder backed by Gemini's embed_content API.

  Returns a 1-D numpy embedding for a given text string.

  Embeddings are cached with an LRU policy so that repeated calls with the
  same text avoid redundant API calls.

  Usage::

      embedder = GeminiEmbedder(api_key='...')
      vec = embedder('Hello, world!')
  """

  def __init__(
      self,
      api_key,
      model = DEFAULT_EMBEDDING_MODEL,
      cache_size = _DEFAULT_CACHE_SIZE,
  ):
    """Initializes the embedder.

    Args:
      api_key: Gemini API key.
      model: Embedding model name (e.g. ``'gemini-embedding-001'``).
      cache_size: Maximum number of cached embeddings.
    """
    self._client = genai.Client(api_key=api_key)
    self._model = model
    self._embed_cached = functools.lru_cache(maxsize=cache_size)(
        self._embed_uncached
    )

  @retry.retry_on_exception()
  def _embed_uncached(self, text):
    """Calls the embedding API and returns the result as a hashable tuple."""
    response = self._client.models.embed_content(
        model=self._model,
        contents=text,
    )
    if response.embeddings and response.embeddings[0].values:
      values: list[float] = list(response.embeddings[0].values)
      return tuple(values)
    raise ValueError('No embeddings returned from the Gemini API.')

  def __call__(self, text):
    return np.asarray(self._embed_cached(text))
