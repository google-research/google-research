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

"""Interface for a chat-style language model with structured messages."""

import abc
import logging
from collections.abc import Collection, Sequence

from concordia.utils import sampling


MAX_CHOICE_ATTEMPTS = 5  # default used when no override is passed


class ChatLanguageModel(abc.ABC):
  """A language model that accepts structured (role, content) messages.

  Unlike the Concordia ``LanguageModel`` which takes a flat prompt string,
  implementations of this interface accept a list of role-tagged messages
  and delegate formatting to the server / backend.
  """

  @abc.abstractmethod
  def generate(
      self,
      messages,
      *,
      max_tokens = 5000,
      terminators = (),
      temperature = None,
      seed = None,
  ):
    """Generates a response from a list of (role, content) messages.

    Args:
      messages: A sequence of ``(role, content)`` tuples. Role is typically
        one of ``'SYSTEM'``, ``'USER'``, ``'ASSISTANT'``.
      max_tokens: Maximum tokens to generate.
      terminators: Strings at which to truncate the response.
      temperature: Sampling temperature. ``None`` means use the instance
        default.
      seed: Random seed for reproducibility.

    Returns:
      The generated text response.
    """

  def sample_choice(
      self,
      messages,
      responses,
      *,
      max_attempts = MAX_CHOICE_ATTEMPTS,
      max_tokens = 5000,
  ):
    """Picks one of ``responses`` given the chat context.

    The caller is responsible for constructing the multiple-choice question
    (via :func:`~sampling_utils.format_choice_question`) and including it
    in ``messages``.  This method only handles the retry loop: it calls
    :meth:`generate` and matches the model's output against ``responses``.

    Args:
      messages: The chat context including the formatted MC question as the last
        USER message.
      responses: The expected response tokens to match against (typically
        single-letter keys like ``['a', 'b']`` produced by
        :func:`~sampling_utils.format_choice_question`).
      max_attempts: Maximum number of sampling retries before raising.
      max_tokens: Maximum tokens to generate. For standard models a single
        letter suffices, but reasoning models spend this budget on
        chain-of-thought as well, so the default is deliberately generous.

    Returns:
      A ``(index, matched_response)`` tuple.

    Raises:
      ValueError: If all retry attempts fail to extract a valid choice.
    """
    last_sample = ''
    for attempt in range(max_attempts):
      sample = self.generate(
          messages, max_tokens=max_tokens, temperature=1.0,
      )
      last_sample = sample
      answer = sampling.extract_choice_response(sample)
      if answer is not None:
        try:
          idx = responses.index(answer)
          return idx, responses[idx]
        except ValueError:
          pass
      logging.warning(
          'sample_choice attempt %d/%d failed: extracted %r from %r.',
          attempt + 1,
          max_attempts,
          answer,
          sample,
      )

    raise ValueError(
        f'Failed to extract a valid choice after {max_attempts} '
        f'attempts. Last sample: {last_sample!r}'
    )


class NoOpChatLanguageModel(ChatLanguageModel):
  """A chat model that makes no API calls.

  This mirrors Concordia's ``NoLanguageModel`` and exists so that the whole
  pipeline can be exercised end-to-end without an API key (see the
  ``disable_language_model`` pipeline option). It always returns an empty
  string and always picks the first available choice.
  """

  def generate(
      self,
      messages,
      *,
      max_tokens = 5000,
      terminators = (),
      temperature = None,
      seed = None,
  ):
    """Returns an empty string without contacting any backend."""
    del messages, max_tokens, terminators, temperature, seed
    return ''

  def sample_choice(
      self,
      messages,
      responses,
      *,
      max_attempts = MAX_CHOICE_ATTEMPTS,
      max_tokens = 5000,
  ):
    """Deterministically returns the first choice."""
    del messages, max_attempts, max_tokens
    return 0, responses[0]
