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

"""Retry helper used by the Gemini model wrappers.

Provides a small, dependency-free retry decorator with fuzzed exponential
backoff, so that transient Gemini API failures and rate limiting do not abort
a long simulation run.

Permanent failures — an unknown model name, a bad API key, a missing
permission — are raised immediately instead, because backing off cannot help
and retrying them only buries the real error under minutes of warnings.
"""

from collections.abc import Callable
import functools
import logging
import random
import time
from typing import Any, TypeVar

_T = TypeVar('_T')

# HTTP status codes that will never succeed on a retry. 429 (rate limited) and
# the 5xx range are deliberately absent: those are exactly what the backoff is
# for.
PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404})


def is_permanent(exception):
  """Returns True when retrying `exception` cannot possibly succeed.

  `google.genai` raises `APIError` subclasses that carry the HTTP status in a
  `code` attribute. Exceptions without a recognised code are treated as
  transient, so unfamiliar failures keep the retry behaviour.

  Args:
    exception: The exception raised by the wrapped callable.
  """
  return getattr(exception, 'code', None) in PERMANENT_STATUS_CODES


def retry_on_exception(
    num_retries = 10,
    initial_delay_sec = 1.0,
    max_delay_sec = 60.0,
    backoff_factor = 2.0,
    jitter = 0.25,
):
  """Returns a decorator retrying a callable with fuzzed exponential backoff.

  Exceptions for which `is_permanent` holds are re-raised at once, without
  consuming the retry budget.

  Args:
    num_retries: Maximum number of retries after the first attempt.
    initial_delay_sec: Delay before the first retry.
    max_delay_sec: Upper bound on the delay between retries.
    backoff_factor: Multiplier applied to the delay after each failure.
    jitter: Fraction of the delay used to randomise it, avoiding thundering
      herds when many worker threads retry at once.

  Returns:
    A decorator that wraps a callable with the retry loop.
  """

  def decorator(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
      delay = initial_delay_sec
      last_exception: Exception | None = None
      for attempt in range(num_retries + 1):
        try:
          return fn(*args, **kwargs)
        except Exception as e:  # pylint: disable=broad-except
          last_exception = e
          if is_permanent(e):
            logging.error(
                '%s failed with a permanent error; not retrying: %s',
                getattr(fn, '__qualname__', repr(fn)),
                e,
            )
            break
          if attempt == num_retries:
            break
          fuzzed = delay * (1.0 + jitter * (2.0 * random.random() - 1.0))
          logging.warning(
              '%s failed (attempt %d/%d): %s. Retrying in %.1fs.',
              getattr(fn, '__qualname__', repr(fn)),
              attempt + 1,
              num_retries + 1,
              e,
              fuzzed,
          )
          time.sleep(fuzzed)
          delay = min(delay * backoff_factor, max_delay_sec)
      assert last_exception is not None
      raise last_exception

    return wrapper

  return decorator
