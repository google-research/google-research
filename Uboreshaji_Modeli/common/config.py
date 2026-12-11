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

"""Unified configuration system for Poly-Sense2 experiments."""

import enum

import ml_collections

from Uboreshaji_Modeli.common import config_utils


class ModelFlavor(str, enum.Enum):
  OWL_V2_TORCH = "OWL_V2_TORCH"
  GEMMA_3 = "GEMMA_3"
  GEMMA_3_TEXT = "GEMMA_3_TEXT"
  GEMMA_4 = "GEMMA_4"
  GEMMA_4_TEXT = "GEMMA_4_TEXT"
  WHISPER = "WHISPER"
  MMS = "MMS"
  GEMMA_3N_ASR = "GEMMA_3N_ASR"


class Precision(str, enum.Enum):
  BF16 = "bf16"
  FP32 = "fp32"


class TaskModality(str, enum.Enum):
  VISION = "VISION"
  TEXT = "TEXT"
  AUDIO = "AUDIO"


class TaskType(str, enum.Enum):
  DETECTION = "DETECTION"
  VISION_DETECTION = "VISION_DETECTION"
  VISION_SEGMENTATION = "VISION_SEGMENTATION"
  TEXT_SFT = "TEXT_SFT"
  ASR = "ASR"
  AST = "AST"
  CTC_ASR = "CTC_ASR"


class MatcherType(str, enum.Enum):
  GREEDY = "GREEDY"
  HUNGARIAN = "HUNGARIAN"


def get_base_config():
  """Returns the minimal base experiment configuration."""
  config = ml_collections.ConfigDict()

  config.experiment_name = "experiment"
  config.model_flavor = ModelFlavor.OWL_V2_TORCH
  config.task_modality = TaskModality.VISION
  config.task_type = TaskType.DETECTION
  config.model_id = ""
  config.output_dir = "/path/to/output"

  # Training hyperparameters
  config.training = ml_collections.ConfigDict()
  config.training.learning_rate = 1e-5
  config.training.batch_size = 1
  config.training.num_train_epochs = 150
  config.training.gradient_accumulation_steps = 16
  config.training.seed = 42
  config.training.data_seed = 42
  config.training.gradient_checkpointing = True
  config.training.weight_decay = 1e-4
  config.training.precision = Precision.BF16
  config.training.device = "cuda"  # Options: "cuda", "tpu", "cpu"
  config.training.tpu_num_devices = None  # Auto-detected if None
  config.training.logging_steps = 100
  config.training.eval_steps = 200
  config.training.save_steps = 200
  config.training.save_total_limit = 2
  config.training.save_strategy = "steps"
  config.training.lr_scheduler_type = "linear"
  config.training.warmup_ratio = 0.0
  config.training.max_grad_norm = 1.0
  config.training.max_steps = -1
  config.training.resume_from_checkpoint = "auto"
  # Enables (True) or disables (False) TF32 matmuls; None keeps the backend
  # default. True requires an Ampere or newer GPU.
  config.training.tf32 = None

  # Data settings
  config.dataset = ml_collections.ConfigDict()
  config.dataset.dataset_uri = "/path/to/huggingface_dataset"
  config.dataset.dataset_version = "dataset_version"
  config.dataset.dataset_base = ""
  config.dataset.dataset_path = ""
  config.dataset.train_split = "train"
  config.dataset.eval_split = "valid"
  # None = the model processor's native image size (e.g. 1008 for Large, 960
  # for Base).
  config.dataset.image_size = None
  config.dataset.exclude_classes = []
  # Load saved datasets into RAM instead of memory-mapping them.
  config.dataset.keep_in_memory = False

  config.augmentation = ml_collections.ConfigDict()
  config.augmentation.enabled = True
  config.augmentation.horizontal_flip_p = 0.5
  config.augmentation.vertical_flip_p = 0.5
  config.augmentation.rotate90_p = 0.5
  config.augmentation.color_jitter_p = 0.8
  config.augmentation.color_jitter_brightness = 0.4
  config.augmentation.color_jitter_contrast = 0.4
  config.augmentation.color_jitter_saturation = 0.3
  config.augmentation.color_jitter_hue = 0.1
  config.augmentation.gaussian_blur_p = 0.3
  config.augmentation.random_crop_enabled = True
  config.augmentation.random_crop_p = 0.5
  config.augmentation.random_crop_scale = (0.6, 1.0)
  # How the random crop treats non-square images: "legacy" stretches most crops
  # to a square; "pad_then_square_crop" never stretches objects and is meant to
  # be used with scale_aware_visibility = True.
  config.augmentation.crop_geometry = "legacy"
  # Compare box areas before and after the crop in the same pixel frame. False
  # keeps the legacy filter, which drops every box (and so skips the crop)
  # when the crop shrinks the image by more than about 1.8x per side.
  config.augmentation.scale_aware_visibility = False

  config.eval = ml_collections.ConfigDict()
  config.eval.run_eval_only = False
  config.eval.split = "test"
  config.eval.eval_batch_size = 4
  config.eval.confidence_threshold = 0.3
  # COCOeval.evaluateImg implementation used for mAP: "fast" (vectorized) or
  # "reference" (pycocotools debugging escape hatch). Both produce identical
  # metrics.
  config.eval.coco_eval_impl = "fast"
  # IoU threshold of the class-aware NMS applied to predictions before mAP is
  # computed. None disables NMS.
  config.eval.nms_threshold = None
  # COCO maxDets (3 values). None derives them from
  # formats.coco.splits.TOTAL.max_annotations_per_image (or max across splits)
  # in dataset_stats.json next to or up to two levels above
  # dataset.dataset_path, and otherwise uses [10, 100, 1000].
  config.eval.max_detection_thresholds = None
  config.eval.eval_json = ""

  # Platform and Hardware settings
  config.platform = ml_collections.ConfigDict()

  config.sweeps = ml_collections.ConfigDict()
  return config


def get_detection_base_config():
  """Returns the base configuration for detection experiments."""
  config = get_base_config()
  config.experiment_name = "owl_finetune"
  config.model_flavor = ModelFlavor.OWL_V2_TORCH
  config.task_modality = TaskModality.VISION
  config.task_type = TaskType.DETECTION
  config.model_id = "/path/to/models/owlv2"
  config.output_dir = "/path/to/models/owl_hf"

  # Matcher specialized settings
  config.matcher = ml_collections.ConfigDict()
  config.matcher.matcher_type = MatcherType.HUNGARIAN
  config.matcher.cost_class = 2.459
  config.matcher.cost_bbox = 2.406
  config.matcher.cost_giou = 1.848

  # Detection specialized settings
  config.detection = ml_collections.ConfigDict()
  config.detection.weight_sigmoid_focal = 1.233
  config.detection.weight_bbox = 2.671
  config.detection.weight_giou = 1.045
  config.detection.eos_coef = 0.3153
  config.detection.losses = ["labels", "boxes", "cardinality"]
  config.detection.focal_loss_alpha = 0.25
  config.detection.focal_loss_gamma = 5.0

  return config


def get_asr_base_config():
  """Returns the base configuration for ASR/speech experiments."""
  config = get_base_config()
  config.experiment_name = "asr_finetune"
  config.task_modality = TaskModality.AUDIO
  config.task_type = TaskType.ASR
  config.model_flavor = ModelFlavor.WHISPER
  config.dataset.load_from_hub = True
  config.training.audio_sample_rate = 16000
  return config


def get_text_sft_base_config():
  """Returns the base configuration for Text SFT experiments."""
  config = get_base_config()
  config.experiment_name = "text_sft_finetune"
  config.task_modality = TaskModality.TEXT
  config.task_type = TaskType.TEXT_SFT
  config.model_flavor = ModelFlavor.GEMMA_3_TEXT
  config.dataset.load_from_hub = True
  config.training.max_seq_length = 1024
  config.training.use_lora = True
  config.training.merge_lora_on_save = False
  return config
