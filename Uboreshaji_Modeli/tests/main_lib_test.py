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

"""Tests for main_lib training orchestration."""

import datetime
import os
from unittest import mock

from absl.testing import absltest
import torch

from Uboreshaji_Modeli import main_lib
from Uboreshaji_Modeli.common import config
from Uboreshaji_Modeli.engines import base as engines_base
from Uboreshaji_Modeli.trainers import base as trainers_base


class RunTrainingTest(absltest.TestCase):

  def test_run_training_dispatches_to_engine_and_trainer_on_cpu(self):
    cfg = config.get_base_config()
    cfg.model_flavor = config.ModelFlavor.GEMMA_3N_ASR
    cfg.task_modality = config.TaskModality.AUDIO
    cfg.task_type = config.TaskType.ASR
    cfg.model_id = "google/gemma-3n-E2B-it"
    cfg.training.device = "cpu"
    cfg.training.seed = 7

    fake_model = torch.nn.Linear(2, 2)
    fake_processor = object()
    fake_dataset = {"train": []}

    mock_engine = mock.create_autospec(engines_base.ModelEngine, instance=True)
    mock_engine.load_model_and_processor.return_value = (
        fake_model,
        fake_processor,
    )
    mock_engine_factory = mock.Mock(return_value=mock_engine)
    mock_dataset_getter = mock.Mock(return_value=fake_dataset)
    mock_strategy = mock.create_autospec(
        trainers_base.TrainerStrategy, instance=True
    )
    mock_trainer_factory = mock.Mock(return_value=mock_strategy)

    fixed_now = datetime.datetime(2026, 11, 2, 12, 30, 45)
    output_dir = self.create_tempdir().full_path

    main_lib.run_training(
        cfg,
        output_path=output_dir,
        engine_factory=mock_engine_factory,
        dataset_getter=mock_dataset_getter,
        trainer_factory=mock_trainer_factory,
        now_fn=lambda: fixed_now,
    )

    self.assertEqual(cfg.run_timestamp, "20261102_123045")
    mock_engine_factory.assert_called_once_with(config.ModelFlavor.GEMMA_3N_ASR)
    mock_engine.load_model_and_processor.assert_called_once_with(
        "google/gemma-3n-E2B-it",
        torch.device("cpu"),
        cfg=cfg,
        output_path=output_dir,
    )
    mock_dataset_getter.assert_called_once_with(cfg)
    mock_trainer_factory.assert_called_once_with(config.TaskType.ASR)
    mock_strategy.train.assert_called_once_with(
        mock_engine,
        fake_dataset,
        cfg,
        model=fake_model,
        processor=fake_processor,
        device=torch.device("cpu"),
        output_path=output_dir,
    )

  def test_run_training_initializes_distributed_before_probing_accelerator(
      self,
  ):
    cfg = config.get_base_config()
    cfg.model_flavor = config.ModelFlavor.GEMMA_3
    cfg.task_modality = config.TaskModality.VISION
    cfg.task_type = config.TaskType.VISION_DETECTION
    cfg.model_id = "google/gemma-3-4b-it"
    cfg.training.device = "tpu"
    cfg.training.seed = 11

    fake_model = torch.nn.Linear(2, 2)
    fake_processor = object()
    fake_dataset = {"train": []}
    fake_device = torch.device("meta")

    mock_engine = mock.create_autospec(engines_base.ModelEngine, instance=True)
    mock_engine.load_model_and_processor.return_value = (
        fake_model,
        fake_processor,
    )
    mock_strategy = mock.create_autospec(
        trainers_base.TrainerStrategy, instance=True
    )

    backend_loaded = False

    def fake_init_distributed(seed):
      nonlocal backend_loaded
      self.assertEqual(seed, 11)
      backend_loaded = True

    def fake_is_available():
      return backend_loaded

    def fake_current_accelerator():
      self.assertTrue(backend_loaded)
      return fake_device

    self.enter_context(
        mock.patch.object(
            main_lib.distributed_training,
            "init_distributed",
            side_effect=fake_init_distributed,
            autospec=True,
            spec_set=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            torch.accelerator,
            "is_available",
            side_effect=fake_is_available,
            autospec=True,
            spec_set=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            torch.accelerator,
            "current_accelerator",
            side_effect=fake_current_accelerator,
            autospec=True,
            spec_set=True,
        )
    )

    output_dir = self.create_tempdir().full_path
    main_lib.run_training(
        cfg,
        output_path=output_dir,
        engine_factory=mock.Mock(return_value=mock_engine),
        dataset_getter=mock.Mock(return_value=fake_dataset),
        trainer_factory=mock.Mock(return_value=mock_strategy),
        now_fn=lambda: datetime.datetime(2026, 12, 14, 10, 0, 0),
    )

    mock_engine.load_model_and_processor.assert_called_once_with(
        "google/gemma-3-4b-it",
        fake_device,
        cfg=cfg,
        output_path=output_dir,
    )
    mock_strategy.train.assert_called_once_with(
        mock_engine,
        fake_dataset,
        cfg,
        model=fake_model,
        processor=fake_processor,
        device=fake_device,
        output_path=output_dir,
    )

  def test_run_training_honors_explicit_cpu_when_accelerator_available(self):
    cfg = config.get_base_config()
    cfg.model_flavor = config.ModelFlavor.GEMMA_3
    cfg.task_modality = config.TaskModality.VISION
    cfg.task_type = config.TaskType.VISION_DETECTION
    cfg.model_id = "google/gemma-3-4b-it"
    cfg.training.device = "cpu"
    cfg.training.seed = 3

    fake_model = torch.nn.Linear(2, 2)
    fake_processor = object()
    fake_dataset = {"train": []}
    mock_engine = mock.create_autospec(engines_base.ModelEngine, instance=True)
    mock_engine.load_model_and_processor.return_value = (
        fake_model,
        fake_processor,
    )
    mock_strategy = mock.create_autospec(
        trainers_base.TrainerStrategy, instance=True
    )

    self.enter_context(
        mock.patch.object(
            main_lib.distributed_training,
            "init_distributed",
            autospec=True,
            spec_set=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            torch.accelerator,
            "is_available",
            return_value=True,
            autospec=True,
            spec_set=True,
        )
    )

    output_dir = self.create_tempdir().full_path
    main_lib.run_training(
        cfg,
        output_path=output_dir,
        engine_factory=mock.Mock(return_value=mock_engine),
        dataset_getter=mock.Mock(return_value=fake_dataset),
        trainer_factory=mock.Mock(return_value=mock_strategy),
        now_fn=lambda: datetime.datetime(2026, 12, 14, 10, 0, 0),
    )

    mock_engine.load_model_and_processor.assert_called_once_with(
        "google/gemma-3-4b-it",
        torch.device("cpu"),
        cfg=cfg,
        output_path=output_dir,
    )
    mock_strategy.train.assert_called_once_with(
        mock_engine,
        fake_dataset,
        cfg,
        model=fake_model,
        processor=fake_processor,
        device=torch.device("cpu"),
        output_path=output_dir,
    )

  def test_run_training_broadcasts_run_timestamp_to_nonzero_rank(self):
    cfg = config.get_base_config()
    cfg.model_flavor = config.ModelFlavor.GEMMA_3
    cfg.task_modality = config.TaskModality.VISION
    cfg.task_type = config.TaskType.VISION_DETECTION
    cfg.model_id = "google/gemma-3-4b-it"
    cfg.training.device = "tpu"
    cfg.training.seed = 5
    cfg.run_timestamp = "stale_timestamp"

    fake_model = torch.nn.Linear(2, 2)
    fake_processor = object()
    fake_dataset = {"train": []}
    mock_engine = mock.create_autospec(engines_base.ModelEngine, instance=True)
    mock_engine.load_model_and_processor.return_value = (
        fake_model,
        fake_processor,
    )
    mock_strategy = mock.create_autospec(
        trainers_base.TrainerStrategy, instance=True
    )
    mock_now_fn = mock.Mock(return_value=datetime.datetime(2026, 12, 14, 10, 0))

    init_called = False
    broadcast_called = False

    def fake_init_distributed(seed):
      nonlocal init_called
      self.assertEqual(seed, 5)
      init_called = True

    def fake_broadcast_object_list(object_list, src=0):
      nonlocal broadcast_called
      self.assertTrue(init_called)
      self.assertEqual(src, 0)
      self.assertEqual(object_list, [""])
      object_list[0] = "20261214_090000"
      broadcast_called = True

    def fake_is_available():
      self.assertTrue(broadcast_called)
      return False

    self.enter_context(mock.patch.dict(os.environ, {"LOCAL_RANK": "1"}))
    self.enter_context(
        mock.patch.object(
            main_lib.distributed_training,
            "init_distributed",
            side_effect=fake_init_distributed,
            autospec=True,
            spec_set=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            main_lib.dist,
            "is_initialized",
            side_effect=lambda: init_called,
            autospec=True,
            spec_set=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            main_lib.dist,
            "broadcast_object_list",
            side_effect=fake_broadcast_object_list,
            autospec=True,
            spec_set=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            torch.accelerator,
            "is_available",
            side_effect=fake_is_available,
            autospec=True,
            spec_set=True,
        )
    )

    output_dir = self.create_tempdir().full_path
    main_lib.run_training(
        cfg,
        output_path=output_dir,
        engine_factory=mock.Mock(return_value=mock_engine),
        dataset_getter=mock.Mock(return_value=fake_dataset),
        trainer_factory=mock.Mock(return_value=mock_strategy),
        now_fn=mock_now_fn,
    )

    self.assertTrue(broadcast_called)
    self.assertEqual(cfg.run_timestamp, "20261214_090000")
    mock_now_fn.assert_not_called()


if __name__ == "__main__":
  absltest.main()
