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

"""Verifying, committing, and finding complete Trainer checkpoints."""

import re

from absl import logging
from etils import epath

_CHECKPOINT_RE = re.compile(r"checkpoint-(\d+)")
_MAX_INCOMPLETE_CHECKPOINTS = 3
_WEIGHT_FILES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)


def is_valid_checkpoint(checkpoint_dir):
  """Returns whether `checkpoint_dir` holds a complete Trainer checkpoint.

  Validates full-model weight checkpoints (`model.safetensors`,
  `pytorch_model.bin`, or sharded index files); PEFT/LoRA adapter-only
  checkpoints are not supported.

  Args:
    checkpoint_dir: Candidate `checkpoint-<step>` directory path.

  Returns:
    True when `checkpoint_dir` contains config, trainer state, and full-model
    weight files.
  """
  path = epath.Path(checkpoint_dir)
  if not path.is_dir():
    return False
  return (
      (path / "config.json").exists()
      and (path / "trainer_state.json").exists()
      and any((path / name).exists() for name in _WEIGHT_FILES)
  )


def commit_checkpoint(
    staged_dir, final_dir
):
  """Verifies `staged_dir` is complete and atomically renames it into place.

  An existing `final_dir` is moved to `.<final_dir.name>.old`, restored on a
  rename failure, and deleted only after `staged_dir` is renamed into place.
  If preempted between moving `final_dir` to `.old` and renaming `staged_dir`,
  the prior checkpoint remains in `.<final_dir.name>.old` until manually
  recovered or overwritten.

  Args:
    staged_dir: Sibling temporary checkpoint directory on the target filesystem.
    final_dir: Final `checkpoint-<step>` destination directory.

  Raises:
    RuntimeError: If `staged_dir` does not hold a complete checkpoint.
  """
  staged = epath.Path(staged_dir)
  final = epath.Path(final_dir)
  if not is_valid_checkpoint(staged):
    raise RuntimeError(f"Refusing to commit incomplete checkpoint {staged}.")
  backup = final.parent / f".{final.name}.old"
  moved_backup = False
  if final.exists():
    if backup.exists():
      backup.rmtree()
    final.rename(backup)
    moved_backup = True
  try:
    staged.rename(final)
  except Exception:
    if moved_backup and not final.exists() and backup.exists():
      backup.rename(final)
    raise
  if moved_backup and backup.exists():
    backup.rmtree()


def _checkpoints_newest_first(
    output_dir,
):
  """Returns (step, path) of `checkpoint-<step>` directories, newest first."""
  candidates = []
  for child in output_dir.glob("checkpoint-*"):
    match = _CHECKPOINT_RE.fullmatch(child.name)
    if match and child.is_dir():
      candidates.append((int(match.group(1)), child))
  candidates.sort(key=lambda pair: pair[0], reverse=True)
  return candidates


def find_latest_valid_checkpoint(output_dir):
  """Returns the path to the newest complete checkpoint, or None.

  Skips incomplete `checkpoint-<step>` subdirectories until a complete
  checkpoint is found.

  Args:
    output_dir: Root directory holding `checkpoint-<step>` subdirectories.

  Returns:
    Path to the newest complete checkpoint, or None if none is present.

  Raises:
    RuntimeError: If three consecutive incomplete checkpoints are found.
  """
  root = epath.Path(output_dir)
  if not root.exists():
    return None

  num_invalid = 0
  for step, path in _checkpoints_newest_first(root):
    if is_valid_checkpoint(path):
      if num_invalid:
        logging.info(
            "Found latest valid checkpoint %s (step %d) after skipping %d"
            " incomplete checkpoints.",
            path,
            step,
            num_invalid,
        )
      return str(path)
    num_invalid += 1
    logging.warning("Skipping incomplete checkpoint %s.", path)
    if num_invalid >= _MAX_INCOMPLETE_CHECKPOINTS:
      raise RuntimeError(
          f"Found {num_invalid} consecutive incomplete checkpoints in"
          f" {root}; refusing to resume from an older one."
      )
  return None
