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

"""Detection-aware data augmentation using torchvision v2."""

import ml_collections
import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

# TODO: b/529787903 - Make these configurable.
# Match albumentations: min_visibility=0.3, min_area=1.0.
_MAX_AUG_RETRIES = 3
_MIN_VISIBILITY = 0.3
_MIN_AREA = 1.0
_EPSILON = 1e-8

# Values of `augmentation.crop_geometry`:
#   "legacy": RandomResizedCrop with aspect ratios in [0.75, 1.333], resized to
#     a square, so most crops are stretched.
#   "pad_then_square_crop": pad to a square like the OWLv2 processor, then take
#     a square crop, so objects are scaled but never stretched.
_CROP_GEOMETRIES = ("legacy", "pad_then_square_crop")
# The OWLv2 processor (transformers v5 Owlv2ImageProcessor) pads to a square
# with 0.0 after rescaling pixels to [0, 1], i.e. black.
_OWLV2_PAD_FILL = 0


class RandomRotate90(v2.Transform):
  """Randomly rotates the input by 90, 180, or 270 degrees."""

  def __init__(self, p: float = 0.5):
    super().__init__()
    self.p = p

  def make_params(self, flat_inputs: list[torch.Tensor]) -> dict[str, int]:
    apply = torch.rand(1).item() < self.p
    k = torch.randint(1, 4, (1,)).item() if apply else 0
    return dict(angle=k * 90)

  def transform(
      self, inpt: torch.Tensor, params: dict[str, int]
  ) -> torch.Tensor:
    angle = params["angle"]
    if angle == 0:
      return inpt
    rotated = self._call_kernel(
        v2.functional.rotate, inpt, angle=angle, expand=True
    )
    if isinstance(inpt, tv_tensors.BoundingBoxes) and angle in (90, 270):
      # Workaround for torchvision (observed in v0.29.2):
      # rotate_bounding_boxes returns canvas_size unchanged when boxes are
      # empty, which makes later transforms (e.g. RandomResizedCrop) fail on
      # images without annotations.
      height, width = inpt.canvas_size
      rotated = tv_tensors.wrap(rotated, like=inpt, canvas_size=(width, height))
    return rotated


class RandomGaussianBlur(v2.Transform):
  """Randomly applies Gaussian Blur with varying kernel sizes."""

  def __init__(self, kernel_sizes: list[int], p: float = 0.5):
    super().__init__()
    self.kernel_sizes = kernel_sizes
    self.p = p

  def make_params(self, flat_inputs: list[torch.Tensor]) -> dict[str, int]:
    apply = torch.rand(1).item() < self.p
    if not apply:
      return dict(kernel_size=0)
    idx = torch.randint(0, len(self.kernel_sizes), (1,)).item()
    return dict(kernel_size=self.kernel_sizes[idx])

  def transform(
      self, inpt: torch.Tensor, params: dict[str, int]
  ) -> torch.Tensor:
    kernel_size = params["kernel_size"]
    if kernel_size == 0:
      return inpt
    return self._call_kernel(
        v2.functional.gaussian_blur,
        inpt,
        kernel_size=[kernel_size, kernel_size],
    )


class _PadToSquare(v2.Transform):
  """Pads the bottom and right edges to a square, as the OWLv2 processor does.

  Box coordinates are unchanged; only their canvas grows.
  """

  def make_params(
      self, flat_inputs: list[torch.Tensor]
  ) -> dict[str, list[int]]:
    height, width = v2.query_size(flat_inputs)
    side = max(height, width)
    return dict(padding=[0, 0, side - width, side - height])

  def transform(
      self, inpt: torch.Tensor, params: dict[str, list[int]]
  ) -> torch.Tensor:
    padding = params["padding"]
    if not any(padding):
      return inpt
    return self._call_kernel(
        v2.functional.pad, inpt, padding=padding, fill=_OWLV2_PAD_FILL
    )


def _random_crop(cfg: ml_collections.ConfigDict, crop_dim: int) -> v2.Transform:
  """Builds the random crop selected by `augmentation.crop_geometry`."""
  scale_min, scale_max = cfg.augmentation.random_crop_scale
  geometry = cfg.augmentation.get("crop_geometry", "legacy")
  match geometry:
    case "legacy":
      return v2.RandomResizedCrop(
          size=(crop_dim, crop_dim),
          scale=(scale_min, scale_max),
          ratio=(0.75, 1.333),
      )
    case "pad_then_square_crop":
      return v2.Compose([
          _PadToSquare(),
          v2.RandomResizedCrop(
              size=(crop_dim, crop_dim),
              scale=(scale_min, scale_max),
              ratio=(1.0, 1.0),
          ),
      ])
    case _:
      raise ValueError(
          f"augmentation.crop_geometry must be one of {_CROP_GEOMETRIES}, got"
          f" {geometry!r}."
      )


def get_train_augmentation(
    cfg: ml_collections.ConfigDict,
    *,
    image_size: int,
) -> v2.Compose | None:
  """Builds a detection-aware augmentation pipeline from config.

  Args:
    cfg: Experiment config with `augmentation` section.
    image_size: Target crop canvas size in pixels.

  Returns:
    A torchvision v2 Compose pipeline, or None if augmentation is disabled.

  Raises:
    ValueError: If `random_crop_enabled` is True and
      `augmentation.crop_geometry` is not one of `"legacy"` or
      `"pad_then_square_crop"`.
  """
  if not cfg.augmentation.enabled:
    return None

  transforms = []
  transforms.append(
      v2.RandomHorizontalFlip(p=cfg.augmentation.horizontal_flip_p)
  )
  transforms.append(v2.RandomVerticalFlip(p=cfg.augmentation.vertical_flip_p))
  transforms.append(RandomRotate90(p=cfg.augmentation.rotate90_p))

  color_jitter = v2.ColorJitter(
      brightness=cfg.augmentation.color_jitter_brightness,
      contrast=cfg.augmentation.color_jitter_contrast,
      saturation=cfg.augmentation.color_jitter_saturation,
      hue=cfg.augmentation.color_jitter_hue,
  )
  if cfg.augmentation.color_jitter_p < 1.0:
    transforms.append(
        v2.RandomApply([color_jitter], p=cfg.augmentation.color_jitter_p)
    )
  else:
    transforms.append(color_jitter)

  transforms.append(
      RandomGaussianBlur(
          kernel_sizes=[3, 5, 7],
          p=cfg.augmentation.gaussian_blur_p,
      )
  )

  if cfg.augmentation.random_crop_enabled:
    crop = _random_crop(cfg, image_size)
    if cfg.augmentation.random_crop_p < 1.0:
      transforms.append(
          v2.RandomApply([crop], p=cfg.augmentation.random_crop_p)
      )
    else:
      transforms.append(crop)

  return v2.Compose(transforms)


def _apply_augmentation_once(
    augmentation: v2.Compose,
    image: np.ndarray,
    bboxes: list[list[float]],
    category_ids: list[int],
) -> tuple[np.ndarray, list[list[float]], list[int]]:
  """Applies torchvision v2 transforms, handling conversion and bbox filtering."""
  image_tensor = torch.from_numpy(image).permute(2, 0, 1)
  image_tv = tv_tensors.Image(image_tensor)

  if bboxes:
    bbox_tensor = torch.tensor(bboxes, dtype=torch.float32)
    h, w = image.shape[:2]
    boxes_tv = tv_tensors.BoundingBoxes(
        bbox_tensor,
        format=tv_tensors.BoundingBoxFormat.XYWH,
        canvas_size=(h, w),
    )
    orig_areas = boxes_tv[:, 2] * boxes_tv[:, 3]
  else:
    boxes_tv = tv_tensors.BoundingBoxes(
        torch.empty((0, 4), dtype=torch.float32),
        format=tv_tensors.BoundingBoxFormat.XYWH,
        canvas_size=(image.shape[0], image.shape[1]),
    )
    orig_areas = torch.empty((0,), dtype=torch.float32)

  category_tensor = torch.tensor(category_ids, dtype=torch.int64)

  inputs = {
      "image": image_tv,
      "boxes": boxes_tv,
      "labels": category_tensor,
  }
  outputs = augmentation(inputs)

  aug_image = outputs["image"]
  aug_boxes = outputs["boxes"]
  aug_categories = outputs["labels"]

  if bboxes:
    new_areas = aug_boxes[:, 2] * aug_boxes[:, 3]
    visibility = new_areas / (orig_areas + _EPSILON)
    # Ensure width and height remain > 0 (non-degenerate).
    keep = (
        (visibility >= _MIN_VISIBILITY)
        & (new_areas >= _MIN_AREA)
        & (aug_boxes[:, 2] > 0)
        & (aug_boxes[:, 3] > 0)
    )
  else:
    keep = torch.empty((0,), dtype=torch.bool)

  final_boxes = aug_boxes[keep]
  final_categories = aug_categories[keep]

  out_image = aug_image.permute(1, 2, 0).numpy()
  out_boxes = final_boxes.tolist()
  out_categories = final_categories.tolist()

  return out_image, out_boxes, out_categories


def apply_augmentation(
    augmentation: v2.Compose,
    image: np.ndarray,
    bboxes: list[list[float]],
    category_ids: list[int],
) -> tuple[np.ndarray, list[list[float]], list[int]]:
  """Applies augmentation, retrying if all bboxes are lost.

  Args:
    augmentation: A torchvision v2 Compose pipeline.
    image: Input image as a numpy array.
    bboxes: COCO-format bounding boxes.
    category_ids: Class id for each bbox.

  Returns:
    Tuple of (augmented_image, augmented_bboxes, augmented_category_ids).
    Falls back to the original inputs after max retries.
  """
  if not bboxes:
    return _apply_augmentation_once(augmentation, image, bboxes, category_ids)

  for _ in range(_MAX_AUG_RETRIES):
    out_img, out_boxes, out_cats = _apply_augmentation_once(
        augmentation, image, bboxes, category_ids
    )
    if out_boxes:
      return out_img, out_boxes, out_cats
  return image, bboxes, category_ids
