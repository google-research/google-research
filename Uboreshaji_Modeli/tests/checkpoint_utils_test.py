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

"""Tests for checkpoint verification, atomic commit, and discovery."""

from unittest import mock

from absl.testing import absltest
from etils import epath

from Uboreshaji_Modeli.common import checkpoint_utils


def _write_checkpoint(path, *, complete = True):
  path.mkdir(parents=True, exist_ok=True)
  (path / "config.json").write_text("{}")
  (path / "trainer_state.json").write_text("{}")
  if complete:
    (path / "model.safetensors").write_text("weights")


class IsValidCheckpointTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = epath.Path(self.create_tempdir().full_path)
    self.ckpt = self.root / "checkpoint-10"

  def test_complete_checkpoint(self):
    _write_checkpoint(self.ckpt)
    self.assertTrue(checkpoint_utils.is_valid_checkpoint(self.ckpt))

  def test_sharded_weights_count_as_weights(self):
    _write_checkpoint(self.ckpt, complete=False)
    (self.ckpt / "model.safetensors.index.json").write_text("{}")
    self.assertTrue(checkpoint_utils.is_valid_checkpoint(self.ckpt))

  def test_pytorch_model_bin_counts_as_weights(self):
    _write_checkpoint(self.ckpt, complete=False)
    (self.ckpt / "pytorch_model.bin").write_text("weights")
    self.assertTrue(checkpoint_utils.is_valid_checkpoint(self.ckpt))

  def test_rejects_missing_config_json(self):
    self.ckpt.mkdir(parents=True, exist_ok=True)
    (self.ckpt / "trainer_state.json").write_text("{}")
    (self.ckpt / "model.safetensors").write_text("weights")
    self.assertFalse(checkpoint_utils.is_valid_checkpoint(self.ckpt))

  def test_rejects_training_args_bin_without_trainer_state(self):
    self.ckpt.mkdir(parents=True, exist_ok=True)
    (self.ckpt / "config.json").write_text("{}")
    (self.ckpt / "training_args.bin").write_text("args")
    (self.ckpt / "model.safetensors").write_text("weights")
    self.assertFalse(checkpoint_utils.is_valid_checkpoint(self.ckpt))

  def test_missing_weights(self):
    _write_checkpoint(self.ckpt, complete=False)
    self.assertFalse(checkpoint_utils.is_valid_checkpoint(self.ckpt))

  def test_missing_directory(self):
    self.assertFalse(checkpoint_utils.is_valid_checkpoint(self.root / "nope"))


class CommitCheckpointTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = epath.Path(self.create_tempdir().full_path)

  def test_renames_complete_checkpoint_into_place(self):
    staged = self.root / ".checkpoint-10.tmp" / "checkpoint-10"
    final = self.root / "checkpoint-10"
    _write_checkpoint(staged)

    checkpoint_utils.commit_checkpoint(staged, final)

    self.assertTrue(checkpoint_utils.is_valid_checkpoint(final))
    self.assertFalse(staged.exists())

  def test_replaces_existing_checkpoint_atomically(self):
    final = self.root / "checkpoint-10"
    _write_checkpoint(final)
    (final / "model.safetensors").write_text("old")
    stale_backup = self.root / ".checkpoint-10.old"
    _write_checkpoint(stale_backup)
    staged = self.root / ".checkpoint-10.tmp" / "checkpoint-10"
    _write_checkpoint(staged)
    (staged / "model.safetensors").write_text("new")

    checkpoint_utils.commit_checkpoint(staged, final)

    self.assertEqual((final / "model.safetensors").read_text(), "new")
    self.assertFalse(stale_backup.exists())

  def test_rolls_back_existing_checkpoint_when_rename_fails(self):
    final = self.root / "checkpoint-10"
    _write_checkpoint(final)
    (final / "model.safetensors").write_text("old")
    staged = self.root / ".checkpoint-10.tmp" / "checkpoint-10"
    _write_checkpoint(staged)
    (staged / "model.safetensors").write_text("new")

    real_rename = type(staged).rename

    def flaky_rename(path_self, target):
      if path_self == staged:
        raise OSError("simulated rename failure")
      return real_rename(path_self, target)

    with mock.patch.object(
        type(staged), "rename", autospec=True, side_effect=flaky_rename
    ):
      with self.assertRaisesRegex(OSError, "simulated rename failure"):
        checkpoint_utils.commit_checkpoint(staged, final)

    self.assertEqual((final / "model.safetensors").read_text(), "old")
    self.assertFalse((self.root / ".checkpoint-10.old").exists())

  def test_refuses_incomplete_checkpoint_without_clobbering_final(self):
    final = self.root / "checkpoint-10"
    _write_checkpoint(final)
    staged = self.root / ".checkpoint-10.tmp" / "checkpoint-10"
    _write_checkpoint(staged, complete=False)

    with self.assertRaisesRegex(RuntimeError, "incomplete checkpoint"):
      checkpoint_utils.commit_checkpoint(staged, final)

    self.assertTrue(checkpoint_utils.is_valid_checkpoint(final))

  def test_rename_failure_without_existing_final_does_not_promote_stale_backup(
      self,
  ):
    final = self.root / "checkpoint-10"
    stale_backup = self.root / ".checkpoint-10.old"
    _write_checkpoint(stale_backup)
    (stale_backup / "model.safetensors").write_text("stale")
    staged = self.root / ".checkpoint-10.tmp" / "checkpoint-10"
    _write_checkpoint(staged)

    real_rename = type(staged).rename

    def flaky_rename(path_self, target):
      if path_self == staged:
        raise OSError("simulated rename failure")
      return real_rename(path_self, target)

    with mock.patch.object(
        type(staged), "rename", autospec=True, side_effect=flaky_rename
    ):
      with self.assertRaisesRegex(OSError, "simulated rename failure"):
        checkpoint_utils.commit_checkpoint(staged, final)

    self.assertFalse(final.exists())
    self.assertTrue(stale_backup.exists())

  def test_commit_without_existing_final_leaves_stale_backup_untouched(self):
    final = self.root / "checkpoint-10"
    stale_backup = self.root / ".checkpoint-10.old"
    _write_checkpoint(stale_backup)
    (stale_backup / "model.safetensors").write_text("stale")
    staged = self.root / ".checkpoint-10.tmp" / "checkpoint-10"
    _write_checkpoint(staged)
    (staged / "model.safetensors").write_text("new")

    checkpoint_utils.commit_checkpoint(staged, final)

    self.assertEqual((final / "model.safetensors").read_text(), "new")
    self.assertTrue(stale_backup.exists())


class FindLatestValidCheckpointTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = epath.Path(self.create_tempdir().full_path)

  def test_returns_newest_by_step_not_name(self):
    for step in (900, 1000, 200):
      _write_checkpoint(self.root / f"checkpoint-{step}")
    self.assertEqual(
        checkpoint_utils.find_latest_valid_checkpoint(self.root),
        str(self.root / "checkpoint-1000"),
    )

  def test_skips_incomplete_without_deleting(self):
    _write_checkpoint(self.root / "checkpoint-2000")
    _write_checkpoint(self.root / "checkpoint-3000", complete=False)
    self.assertEqual(
        checkpoint_utils.find_latest_valid_checkpoint(self.root),
        str(self.root / "checkpoint-2000"),
    )
    self.assertTrue((self.root / "checkpoint-3000").exists())

  def test_returns_none_when_fewer_than_max_incomplete_and_no_complete(self):
    for step in (1000, 2000):
      _write_checkpoint(self.root / f"checkpoint-{step}", complete=False)
    self.assertIsNone(checkpoint_utils.find_latest_valid_checkpoint(self.root))

  def test_raises_after_max_invalid(self):
    _write_checkpoint(self.root / "checkpoint-1000")
    for step in (2000, 3000, 4000):
      _write_checkpoint(self.root / f"checkpoint-{step}", complete=False)
    with self.assertRaisesRegex(
        RuntimeError, "consecutive incomplete checkpoints"
    ):
      checkpoint_utils.find_latest_valid_checkpoint(self.root)

  def test_ignores_non_checkpoint_entries(self):
    _write_checkpoint(self.root / "checkpoint-5.tmp")
    (self.root / "checkpoint-7").write_text("not a dir")
    self.assertIsNone(checkpoint_utils.find_latest_valid_checkpoint(self.root))

  def test_missing_output_dir(self):
    self.assertIsNone(
        checkpoint_utils.find_latest_valid_checkpoint(self.root / "missing")
    )


if __name__ == "__main__":
  absltest.main()
