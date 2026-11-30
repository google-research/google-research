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

"""Tests for Poly-Sense2 trainer logic."""

import json
import os
import types
import unittest

from absl.testing import absltest
from etils import epath
import torch
from torch import distributed as dist
import transformers
from transformers import trainer_utils

from Uboreshaji_Modeli.common import box_utils
from Uboreshaji_Modeli.common import checkpoint_utils
from Uboreshaji_Modeli.common import losses
from Uboreshaji_Modeli.common import trainer


class SimpleMockCriterion(losses.SetCriterion):

  def __init__(self):
    torch.nn.Module.__init__(self)

  def __call__(self, outputs, samples):
    del outputs, samples
    return {"loss_sigmoid_focal": torch.tensor(1.0)}


class TrainerTest(absltest.TestCase):

  def test_rescale_bboxes(self):
    bboxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.float32)
    size = (1000.0, 800.0)
    rescaled = box_utils.rescale_bboxes(bboxes, size)
    # cxcywh [0.5, 0.5, 0.2, 0.2] -> xyxy [0.4, 0.4, 0.6, 0.6]
    # [0.4*800, 0.4*1000, 0.6*800, 0.6*1000] = [320, 400, 480, 600]
    expected = torch.tensor([[320, 400, 480, 600]], dtype=torch.float32)
    torch.testing.assert_close(rescaled, expected)

  def test_box_iou(self):
    boxes1 = torch.tensor([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=torch.float32)
    boxes2 = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    iou, _ = box_utils.box_iou(boxes1=boxes1, boxes2=boxes2)
    self.assertEqual(iou.shape, (2, 1))
    self.assertEqual(iou[0, 0], 1.0)
    self.assertAlmostEqual(iou[1, 0].item(), 1 / 7)

  def test_generalized_box_iou(self):
    boxes1 = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    boxes2 = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    giou = box_utils.generalized_box_iou(boxes1=boxes1, boxes2=boxes2)
    self.assertAlmostEqual(giou[0, 0].item(), 1.0)

  def test_custom_trainer_compute_loss(self):
    class DummyOutputs:
      def __init__(self):
        self.logits = torch.randn(1, 10, 2)
        self.pred_boxes = torch.randn(1, 10, 4)

    class DummyModel(torch.nn.Module):
      def forward(self, **kwargs):
        return DummyOutputs()

    model = DummyModel()

    criterion = SimpleMockCriterion()

    class DummyArgs:
      pass
    args = DummyArgs()

    with unittest.mock.patch(
        "transformers.Trainer.__init__",
        return_value=None,
        autospec=True,
    ):
      custom_trainer = trainer.CustomTrainer(
          model=model,
          args=args,
          criterion=criterion,
          weight_dict={"loss_sigmoid_focal": 1.0},
      )

    # Manually set attributes that __init__ would have set
    custom_trainer.model = model
    custom_trainer.args = args
    custom_trainer.criterion = criterion
    custom_trainer.weight_dict = {"loss_sigmoid_focal": 1.0}

    inputs = {
        "labels": [{
            "class_labels": torch.tensor([0]),
            "boxes": torch.tensor([[0, 0, 1, 1]]),
        }],
        "pixel_values": torch.randn(1, 3, 960, 960),
        "input_ids": torch.zeros(1, 10, dtype=torch.long),
        "attention_mask": torch.zeros(1, 10, dtype=torch.long),
    }

    loss = custom_trainer.compute_loss(model, inputs)
    self.assertEqual(loss.item(), 1.0)  # pyrefly: ignore[missing-attribute]
    self.assertIn("labels", inputs)
    self.assertLen(custom_trainer._loss_components_buffer, 1)

  def test_custom_trainer_run_forward(self):
    class DummyOutputs:
      def __init__(self):
        self.logits = torch.randn(1, 10, 2)
        self.pred_boxes = torch.randn(1, 10, 4)

    class DummyModel(torch.nn.Module):
      def forward(self, **kwargs):
        return DummyOutputs()

    model = DummyModel()

    class DummyArgs:
      pass
    args = DummyArgs()

    with unittest.mock.patch(
        "transformers.Trainer.__init__",
        return_value=None,
        autospec=True,
    ):
      custom_trainer = trainer.CustomTrainer(
          model=model,
          args=args,
      )

    inputs = {
        "pixel_values": torch.randn(1, 3, 960, 960),
        "input_ids": torch.zeros(1, 10, dtype=torch.long),
        "attention_mask": torch.zeros(1, 10, dtype=torch.long),
    }

    outputs = custom_trainer._run_forward(model, inputs)
    self.assertIn("logits", outputs)
    self.assertIn("pred_boxes", outputs)

  def test_custom_trainer_logging(self):
    model = torch.nn.Module()
    criterion = SimpleMockCriterion()

    class DummyArgs:
      pass
    args = DummyArgs()

    with unittest.mock.patch(
        "transformers.Trainer.__init__",
        return_value=None,
        autospec=True,
    ):
      custom_trainer = trainer.CustomTrainer(
          model=model,
          args=args,
          criterion=criterion,
          weight_dict={"loss_sigmoid_focal": 1.0},
      )

    # Manually set attributes that __init__ would have set
    custom_trainer.model = model
    custom_trainer.args = args
    custom_trainer.criterion = criterion
    custom_trainer.weight_dict = {"loss_sigmoid_focal": 1.0}
    # Populate the buffer directly with known values to test averaging.
    custom_trainer._loss_components_buffer = [
        {"loss_sigmoid_focal": torch.tensor(2.0)},
        {"loss_sigmoid_focal": torch.tensor(4.0)},
    ]

    logs = {"loss": 1.0}
    start_time = 123.45
    with unittest.mock.patch("transformers.Trainer.log") as mock_log:
      custom_trainer.log(logs, start_time)
      mock_log.assert_called_once_with(logs, start_time)

    self.assertIn("train_loss_sigmoid_focal", logs)
    # Average of 2.0 and 4.0
    self.assertEqual(logs["train_loss_sigmoid_focal"], 3.0)
    self.assertEmpty(custom_trainer._loss_components_buffer)

  def test_custom_trainer_tpu_monkey_patch(self):
    from accelerate.utils import operations  # pylint: disable=g-import-not-at-top
    import accelerate.accelerator as acc_mod  # pylint: disable=g-import-not-at-top

    original_operations_gather = operations.gather
    original_acc_mod_gather = getattr(acc_mod, "gather", None)

    # Mock dist
    self.enter_context(
        unittest.mock.patch(
            "torch.distributed.is_initialized", return_value=True
        )
    )
    self.enter_context(
        unittest.mock.patch(
            "torch.distributed.get_backend", return_value="tpu_dist"
        )
    )
    self.enter_context(
        unittest.mock.patch("torch.distributed.get_world_size", return_value=2)
    )
    mock_all_gather = self.enter_context(
        unittest.mock.patch("torch.distributed.all_gather")
    )

    try:
      model = torch.nn.Module()

      class DummyArgs:
        pass
      args = DummyArgs()
      criterion = SimpleMockCriterion()

      with unittest.mock.patch(
          "transformers.Trainer.__init__", return_value=None
      ):
        _ = trainer.CustomTrainer(
            model=model,
            args=args,
            criterion=criterion,
            weight_dict={"loss_sigmoid_focal": 1.0},
        )

      # Verify patched
      self.assertNotEqual(operations.gather, original_operations_gather)

      # Test standard patched function
      tensor = torch.tensor([1, 2])
      def fake_all_gather(output_tensors, t):
        output_tensors[0] = t.clone()
        output_tensors[1] = t.clone() * 2

      mock_all_gather.side_effect = fake_all_gather

      result = operations.gather(tensor)

      # Verify result
      expected = torch.tensor([1, 2, 2, 4])
      torch.testing.assert_close(result, expected)

    finally:
      # Restore
      operations.gather = original_operations_gather
      if original_acc_mod_gather is not None:
        acc_mod.gather = original_acc_mod_gather


class AtomicSaveCheckpointTest(absltest.TestCase):

  def _make_trainer(
      self,
      output_dir,
      *,
      global_step = 10,
      best_global_step = None,
      should_save = True,
      save_total_limit = None,
  ):
    with unittest.mock.patch.object(
        transformers.Trainer, "__init__", autospec=True, return_value=None
    ):
      custom_trainer = trainer.CustomTrainer(
          model=torch.nn.Module(),
          args=None,
          criterion=SimpleMockCriterion(),
          weight_dict={"loss_sigmoid_focal": 1.0},
      )
    custom_trainer.args = types.SimpleNamespace(
        output_dir=str(output_dir),
        should_save=should_save,
        save_total_limit=save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_map_50",
    )
    custom_trainer.state = transformers.TrainerState(
        global_step=global_step,
        best_global_step=(
            global_step if best_global_step is None else best_global_step
        ),
    )
    return custom_trainer

  def _write_fake_super_checkpoint(self, trainer_self, step):
    ckpt = epath.Path(trainer_self.args.output_dir) / f"checkpoint-{step}"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_text(f"weights-{step}")
    if trainer_self.state.best_global_step == step:
      trainer_self.state.best_model_checkpoint = str(ckpt)
    trainer_self.state.save_to_json(str(ckpt / "trainer_state.json"))

  def test_writes_sibling_temp_verifies_and_renames_into_place(self):
    run_dir = epath.Path(self.create_tempdir().full_path)
    stale_tmp = run_dir / ".checkpoint-20.tmp"
    stale_tmp.mkdir()
    (stale_tmp / "stale.txt").write_text("old")
    custom_trainer = self._make_trainer(run_dir, global_step=20)
    seen_dirs = []

    def fake_super_save(trainer_self, model, trial):
      del model, trial
      seen_dirs.append(trainer_self.args.output_dir)
      self.assertFalse((stale_tmp / "stale.txt").exists())
      self._write_fake_super_checkpoint(trainer_self, 20)

    with unittest.mock.patch.object(
        transformers.Trainer,
        "_save_checkpoint",
        autospec=True,
        side_effect=fake_super_save,
    ):
      custom_trainer._save_checkpoint(torch.nn.Module(), trial=None)

    self.assertEqual(seen_dirs, [str(run_dir / ".checkpoint-20.tmp")])
    self.assertEqual(custom_trainer.args.output_dir, str(run_dir))
    final = run_dir / "checkpoint-20"
    self.assertTrue((final / "model.safetensors").exists())
    self.assertFalse(stale_tmp.exists())
    state_json = json.loads((final / "trainer_state.json").read_text())
    self.assertEqual(state_json["best_model_checkpoint"], str(final))
    self.assertEqual(custom_trainer.state.best_model_checkpoint, str(final))

  def test_rotation_protects_older_best_checkpoint(self):
    run_dir = epath.Path(self.create_tempdir().full_path)
    custom_trainer = self._make_trainer(
        run_dir,
        global_step=10,
        best_global_step=10,
        save_total_limit=2,
    )

    def fake_super_save(trainer_self, model, trial):
      del model, trial
      self._write_fake_super_checkpoint(
          trainer_self, trainer_self.state.global_step
      )

    with unittest.mock.patch.object(
        transformers.Trainer,
        "_save_checkpoint",
        autospec=True,
        side_effect=fake_super_save,
    ):
      for idx, step in enumerate((10, 20, 30), start=1):
        custom_trainer.state.global_step = step
        custom_trainer._save_checkpoint(torch.nn.Module(), trial=None)
        mtime = 1_700_000_000 + idx * 10
        os.utime(run_dir / f"checkpoint-{step}", (mtime, mtime))

    self.assertTrue((run_dir / "checkpoint-10").exists())
    self.assertFalse((run_dir / "checkpoint-20").exists())
    self.assertTrue((run_dir / "checkpoint-30").exists())
    self.assertEqual(
        custom_trainer.state.best_model_checkpoint,
        str(run_dir / "checkpoint-10"),
    )

  def test_non_main_rank_skips_commit_and_restores_output_dir(self):
    run_dir = epath.Path(self.create_tempdir().full_path)
    preexisting_tmp = run_dir / ".checkpoint-40.tmp"
    preexisting_tmp.mkdir()
    sentinel = preexisting_tmp / "keep.txt"
    sentinel.write_text("from_rank_0")
    custom_trainer = self._make_trainer(
        run_dir, global_step=40, should_save=False
    )

    with unittest.mock.patch.object(
        transformers.Trainer, "_save_checkpoint", autospec=True
    ) as mock_super_save:
      custom_trainer._save_checkpoint(torch.nn.Module(), trial=None)

    mock_super_save.assert_called_once()
    self.assertEqual(custom_trainer.args.output_dir, str(run_dir))
    self.assertFalse((run_dir / "checkpoint-40").exists())
    self.assertTrue(sentinel.exists())
    self.assertEqual(
        custom_trainer.state.best_model_checkpoint,
        str(run_dir / "checkpoint-40"),
    )

  def test_distributed_barriers_order_around_cleanup_save_and_commit(self):
    run_dir = epath.Path(self.create_tempdir().full_path)
    stale_tmp = run_dir / ".checkpoint-50.tmp"
    stale_tmp.mkdir()
    (stale_tmp / "stale.txt").write_text("stale")
    custom_trainer = self._make_trainer(run_dir, global_step=50)
    events = []

    real_rmtree = type(stale_tmp).rmtree

    def recording_rmtree(path_self):
      if path_self == stale_tmp:
        events.append("rmtree_tmp")
      return real_rmtree(path_self)

    def recording_super_save(trainer_self, model, trial):
      del model, trial
      events.append("super_save")
      self._write_fake_super_checkpoint(trainer_self, 50)

    real_commit = checkpoint_utils.commit_checkpoint

    def recording_commit(staged, final):
      events.append("commit")
      return real_commit(staged, final)

    with (
        unittest.mock.patch.object(
            dist, "is_available", autospec=True, return_value=True
        ),
        unittest.mock.patch.object(
            dist, "is_initialized", autospec=True, return_value=True
        ),
        unittest.mock.patch.object(
            dist,
            "barrier",
            autospec=True,
            side_effect=lambda: events.append("barrier"),
        ),
        unittest.mock.patch.object(
            type(stale_tmp),
            "rmtree",
            autospec=True,
            side_effect=recording_rmtree,
        ),
        unittest.mock.patch.object(
            transformers.Trainer,
            "_save_checkpoint",
            autospec=True,
            side_effect=recording_super_save,
        ),
        unittest.mock.patch.object(
            checkpoint_utils,
            "commit_checkpoint",
            autospec=True,
            side_effect=recording_commit,
        ),
    ):
      custom_trainer._save_checkpoint(torch.nn.Module(), trial=None)

    self.assertEqual(
        events,
        [
            "rmtree_tmp",
            "barrier",
            "super_save",
            "barrier",
            "commit",
            "rmtree_tmp",
            "barrier",
        ],
    )

    worker_events = []
    worker_trainer = self._make_trainer(
        run_dir, global_step=60, should_save=False
    )
    with (
        unittest.mock.patch.object(
            dist, "is_available", autospec=True, return_value=True
        ),
        unittest.mock.patch.object(
            dist, "is_initialized", autospec=True, return_value=True
        ),
        unittest.mock.patch.object(
            dist,
            "barrier",
            autospec=True,
            side_effect=lambda: worker_events.append("barrier"),
        ),
        unittest.mock.patch.object(
            transformers.Trainer,
            "_save_checkpoint",
            autospec=True,
            side_effect=lambda *args, **kwargs: worker_events.append(
                "super_save"
            ),
        ),
    ):
      worker_trainer._save_checkpoint(torch.nn.Module(), trial=None)

    self.assertEqual(
        worker_events, ["barrier", "super_save", "barrier", "barrier"]
    )

  def test_rotation_falls_back_when_trainer_utils_rotate_unavailable(self):
    run_dir = epath.Path(self.create_tempdir().full_path)
    recorded_calls = []

    class LegacyRotateTrainer(trainer.CustomTrainer):

      def _rotate_checkpoints(self, use_mtime=False, output_dir=None):
        recorded_calls.append((use_mtime, output_dir))

    with unittest.mock.patch.object(
        transformers.Trainer, "__init__", autospec=True, return_value=None
    ):
      custom_trainer = LegacyRotateTrainer(
          model=torch.nn.Module(),
          args=None,
          criterion=SimpleMockCriterion(),
          weight_dict={"loss_sigmoid_focal": 1.0},
      )
    custom_trainer.args = types.SimpleNamespace(
        output_dir=str(run_dir),
        should_save=True,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_map_50",
    )
    custom_trainer.state = transformers.TrainerState(
        global_step=25, best_global_step=25
    )
    fake_trainer_utils = types.SimpleNamespace(
        PREFIX_CHECKPOINT_DIR=trainer_utils.PREFIX_CHECKPOINT_DIR
    )

    def fake_super_save(trainer_self, model, trial):
      del model, trial
      self._write_fake_super_checkpoint(trainer_self, 25)

    with (
        unittest.mock.patch.object(
            trainer, "trainer_utils", fake_trainer_utils
        ),
        unittest.mock.patch.object(
            transformers.Trainer,
            "_save_checkpoint",
            autospec=True,
            side_effect=fake_super_save,
        ),
    ):
      custom_trainer._save_checkpoint(torch.nn.Module(), trial=None)

    self.assertEqual(recorded_calls, [(False, str(run_dir))])

  def test_incomplete_save_raises_without_exposing_partial_checkpoint(self):
    run_dir = epath.Path(self.create_tempdir().full_path)
    custom_trainer = self._make_trainer(run_dir, global_step=30)

    def fake_incomplete_save(trainer_self, model, trial):
      del model, trial
      ckpt = epath.Path(trainer_self.args.output_dir) / "checkpoint-30"
      ckpt.mkdir(parents=True)
      (ckpt / "config.json").write_text("{}")

    with unittest.mock.patch.object(
        transformers.Trainer,
        "_save_checkpoint",
        autospec=True,
        side_effect=fake_incomplete_save,
    ):
      with self.assertRaisesRegex(RuntimeError, "incomplete checkpoint"):
        custom_trainer._save_checkpoint(torch.nn.Module(), trial=None)

    self.assertEqual(custom_trainer.args.output_dir, str(run_dir))
    self.assertFalse((run_dir / "checkpoint-30").exists())
    self.assertFalse((run_dir / ".checkpoint-30.tmp").exists())


if __name__ == "__main__":
  absltest.main()
