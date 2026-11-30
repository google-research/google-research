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

"""Shared utilities for judge implementations.

Contains constants and helper functions used by the choices-based judge
(judge_choices.py), and by any additional judge you add alongside it.
"""

from collections.abc import Sequence
import logging

ABSTAIN = 'ABSTAIN'
ERROR = 'ERROR'


def verdict_to_label(
    verdict,
    options,
):
  """Convert a judge verdict to the decision label for storage.

  Args:
    verdict: The normalized judge verdict (option label, 'ABSTAIN', or 'ERROR').
    options: The full option labels (e.g. ['supportive', 'sabotaging']).

  Returns:
    The label string for storage in Decision.decision.
    Empty string for ABSTAIN, ERROR, or unrecognized verdicts.
  """
  if verdict == ABSTAIN:
    return ''
  if verdict == ERROR:
    return ''
  verdict = verdict.strip()
  if verdict in options:
    return verdict
  # Case-insensitive fallback.
  options_lower = {opt.strip().lower(): opt for opt in options}
  if verdict.lower() in options_lower:
    return options_lower[verdict.lower()]
  logging.warning(
      'verdict_to_label: verdict %r not in options %s',
      verdict,
      list(options),
  )
  return ''
