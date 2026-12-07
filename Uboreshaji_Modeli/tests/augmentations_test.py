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

"""Tests for the detection-aware augmentation pipeline."""

from absl.testing import absltest
from absl.testing import parameterized
import ml_collections
import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from Uboreshaji_Modeli.common import augmentations


def _make_test_cfg(enabled=True, crop=False):
  cfg = ml_collections.ConfigDict()
  cfg.augmentation = ml_collections.ConfigDict()
  cfg.augmentation.enabled = enabled
  cfg.augmentation.horizontal_flip_p = 0.5
  cfg.augmentation.vertical_flip_p = 0.5
  cfg.augmentation.rotate90_p = 0.5
  cfg.augmentation.color_jitter_p = 0.8
  cfg.augmentation.color_jitter_brightness = 0.2
  cfg.augmentation.color_jitter_contrast = 0.25
  cfg.augmentation.color_jitter_saturation = 0.25
  cfg.augmentation.color_jitter_hue = 0.05
  cfg.augmentation.gaussian_blur_p = 0.3
  cfg.augmentation.random_crop_enabled = crop
  cfg.augmentation.random_crop_p = 0.5
  cfg.augmentation.random_crop_scale = (0.5, 1.0)
  return cfg


def _random_resized_crops(pipeline):
  """Returns the RandomResizedCrops wrapped in RandomApply in `pipeline`."""
  crops = []
  for transform in pipeline.transforms:
    if isinstance(transform, v2.RandomApply):
      crops.extend(
          sub
          for sub in transform.transforms
          if isinstance(sub, v2.RandomResizedCrop)
      )
  return crops


class AugmentationTest(parameterized.TestCase):

  def test_disabled_returns_none(self):
    cfg = _make_test_cfg(enabled=False)
    self.assertIsNone(augmentations.get_train_augmentation(cfg, image_size=960))

  def test_flip_mirrors_boxes(self):
    cfg = _make_test_cfg()
    aug = augmentations.get_train_augmentation(cfg, image_size=960)
    self.assertIsNotNone(aug)
    image = np.zeros((500, 800, 3), dtype=np.uint8)
    bboxes = [[10, 20, 100, 50]]
    cats = [0]
    aug_flip = v2.Compose([v2.RandomHorizontalFlip(p=1.0)])
    out_img, out_boxes, out_cats = augmentations.apply_augmentation(
        aug_flip, image, bboxes, cats  # pyrefly: ignore[bad-argument-type]
    )
    self.assertLen(out_cats, 1)
    self.assertEqual(out_img.shape, (500, 800, 3))
    self.assertLen(out_boxes, 1)
    out_x, out_y, out_w, out_h = out_boxes[0]
    self.assertAlmostEqual(out_x, 800 - 10 - 100, places=0)
    self.assertAlmostEqual(out_y, 20, places=0)
    self.assertAlmostEqual(out_w, 100, places=0)
    self.assertAlmostEqual(out_h, 50, places=0)

  def test_color_jitter_preserves_boxes(self):
    image = np.zeros((500, 800, 3), dtype=np.uint8)
    bboxes = [[10, 20, 100, 50], [200, 300, 80, 60]]
    cats = [0, 1]
    aug = v2.Compose([
        v2.ColorJitter(brightness=0.2, contrast=0.25, saturation=0.25, hue=0.05)
    ])
    out_img, out_boxes, out_cats = augmentations.apply_augmentation(
        aug, image, bboxes, cats  # pyrefly: ignore[bad-argument-type]
    )
    self.assertEqual(out_img.shape, (500, 800, 3))
    self.assertLen(out_boxes, 2)
    self.assertLen(out_cats, 2)
    for orig, out in zip(bboxes, out_boxes):
      for a, b in zip(orig, out):
        self.assertAlmostEqual(a, b, places=0)

  def test_full_pipeline_preserves_box_count(self):
    cfg = _make_test_cfg(crop=False)
    aug = augmentations.get_train_augmentation(cfg, image_size=960)
    image = np.zeros((500, 800, 3), dtype=np.uint8)
    bboxes = [[10, 20, 100, 50], [200, 300, 80, 60], [400, 100, 120, 90]]
    cats = [0, 1, 0]
    kept = 0
    total = 0
    for _ in range(50):
      _, out_boxes, _ = augmentations.apply_augmentation(
          aug, image, bboxes, cats  # pyrefly: ignore[bad-argument-type]
      )
      kept += len(out_boxes)
      total += len(bboxes)
    retention = kept / total
    self.assertGreater(retention, 0.95)

  def test_apply_augmentation_return_types(self):
    cfg = _make_test_cfg(crop=False)
    aug = augmentations.get_train_augmentation(cfg, image_size=960)
    image = np.zeros((800, 800, 3), dtype=np.uint8)
    bboxes = [[10, 20, 100, 50]]
    cats = [0]
    out_img, out_boxes, out_cats = augmentations.apply_augmentation(
        aug, image, bboxes, cats  # pyrefly: ignore[bad-argument-type]
    )
    self.assertIsInstance(out_img, np.ndarray)
    self.assertEqual(out_img.shape, (800, 800, 3))
    self.assertIsInstance(out_boxes, list)
    self.assertIsInstance(out_cats, list)

  def test_empty_boxes_through_full_pipeline(self):
    cfg = _make_test_cfg(crop=True)
    cfg.augmentation.rotate90_p = 1.0
    cfg.augmentation.random_crop_p = 1.0
    aug = augmentations.get_train_augmentation(cfg, image_size=960)
    image = np.zeros((481, 640, 3), dtype=np.uint8)

    for seed in range(10):
      with self.subTest(seed=seed):
        torch.manual_seed(seed)
        _, out_boxes, out_cats = augmentations.apply_augmentation(
            aug, image, [], []
        )
        self.assertEmpty(out_boxes)
        self.assertEmpty(out_cats)

  def test_get_train_augmentation_uses_image_size(self):
    cfg = _make_test_cfg(crop=True)
    aug = augmentations.get_train_augmentation(cfg, image_size=1008)
    crops = _random_resized_crops(aug)
    self.assertLen(crops, 1)
    self.assertEqual(tuple(crops[0].size), (1008, 1008))


class RandomRotate90Test(parameterized.TestCase):

  def test_zero_probability_returns_identical(self):
    transform = augmentations.RandomRotate90(p=0.0)
    inpt = torch.rand(3, 100, 100)
    res = transform(inpt)
    self.assertIs(res, inpt)

  def test_one_probability_returns_different(self):
    transform = augmentations.RandomRotate90(p=1.0)
    inpt = torch.rand(3, 100, 100)
    res = transform(inpt)
    self.assertIsNot(res, inpt)
    self.assertFalse(torch.allclose(res, inpt))

  def test_make_params_angle_range(self):
    transform = augmentations.RandomRotate90(p=1.0)
    params = transform.make_params([])
    self.assertIn(params["angle"], [90, 180, 270])

  def test_transform_zero_angle_returns_identical(self):
    transform = augmentations.RandomRotate90()
    inpt = torch.rand(3, 100, 100)
    res = transform.transform(inpt, {"angle": 0})
    self.assertIs(res, inpt)

  def test_transform_non_zero_angle_returns_different(self):
    transform = augmentations.RandomRotate90()
    inpt = torch.rand(3, 100, 100)
    res = transform.transform(inpt, {"angle": 90})
    self.assertIsNot(res, inpt)

  @parameterized.named_parameters(
      ("rot90", 90, (3, 481, 640), (3, 640, 481)),
      ("rot180", 180, (3, 481, 640), (3, 481, 640)),
      ("rot270", 270, (3, 481, 640), (3, 640, 481)),
  )
  def test_image_shape_after_rotation(self, angle, in_shape, expected_shape):
    transform = augmentations.RandomRotate90()

    res = transform.transform(torch.rand(*in_shape), {"angle": angle})

    self.assertEqual(res.shape, torch.Size(expected_shape))

  @parameterized.named_parameters(
      # (testcase_name, angle, expected XYWH) for an XYWH box [10, 20, 50, 60]
      # on a 481 x 640 (H x W) canvas, rotated counter-clockwise with expand.
      ("rot90", 90, [20, 580, 60, 50]),
      ("rot180", 180, [580, 401, 50, 60]),
      ("rot270", 270, [401, 10, 60, 50]),
  )
  def test_boxes_and_canvas_follow_rotation(self, angle, expected_box):
    transform = augmentations.RandomRotate90()
    height, width = 481, 640
    image = tv_tensors.Image(torch.rand(3, height, width))
    boxes = tv_tensors.BoundingBoxes(
        torch.tensor([[10.0, 20.0, 50.0, 60.0]]),
        format=tv_tensors.BoundingBoxFormat.XYWH,
        canvas_size=(height, width),
    )

    out_image = transform.transform(image, {"angle": angle})
    out_boxes = transform.transform(boxes, {"angle": angle})

    self.assertEqual(tuple(out_image.shape[-2:]), tuple(out_boxes.canvas_size))
    np.testing.assert_allclose(out_boxes[0].tolist(), expected_box, atol=1.0)

  def test_empty_boxes_rotation(self):
    transform = augmentations.RandomRotate90()
    boxes = tv_tensors.BoundingBoxes(
        torch.empty((0, 4), dtype=torch.float32),
        format=tv_tensors.BoundingBoxFormat.XYWH,
        canvas_size=(481, 640),
    )

    out = transform.transform(boxes, {"angle": 90})

    self.assertEqual(out.shape[0], 0)
    self.assertEqual(tuple(out.canvas_size), (640, 481))

  @parameterized.named_parameters(
      ("square_640", 640, 640),
      ("portrait_481x640", 481, 640),
      ("landscape_640x481", 640, 481),
      ("wide_300x1024", 300, 1024),
  )
  def test_rotate_then_crop_pipeline(self, height, width):
    pipeline = v2.Compose([
        augmentations.RandomRotate90(p=1.0),
        v2.RandomResizedCrop(size=(640, 640), scale=(0.5, 1.0)),
    ])
    inputs = {
        "image": tv_tensors.Image(torch.rand(3, height, width)),
        "boxes": tv_tensors.BoundingBoxes(
            torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
            format=tv_tensors.BoundingBoxFormat.XYWH,
            canvas_size=(height, width),
        ),
        "labels": torch.tensor([1]),
    }

    for seed in range(20):
      with self.subTest(seed=seed):
        torch.manual_seed(seed)
        out = pipeline(inputs)
        self.assertEqual(tuple(out["image"].shape[-2:]), (640, 640))
        self.assertEqual(tuple(out["boxes"].canvas_size), (640, 640))

  @parameterized.named_parameters(
      ("square_640", 640, 640),
      ("portrait_481x640", 481, 640),
      ("landscape_640x481", 640, 481),
  )
  def test_apply_augmentation_with_rotation_and_crop(self, height, width):
    cfg = _make_test_cfg(crop=True)
    cfg.augmentation.rotate90_p = 1.0
    cfg.augmentation.random_crop_p = 1.0
    cfg.augmentation.random_crop_scale = (0.75, 1.0)
    aug = augmentations.get_train_augmentation(cfg, image_size=960)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    bboxes = [[width / 2 - 40.0, height / 2 - 40.0, 80.0, 80.0]]

    for seed in range(20):
      with self.subTest(seed=seed):
        torch.manual_seed(seed)
        out_img, out_boxes, out_cats = augmentations.apply_augmentation(
            aug, image, bboxes, [1]
        )
        self.assertEqual(out_img.shape, (960, 960, 3))
        self.assertEqual(out_cats, [1])
        self.assertLen(out_boxes, 1)
        x, y, box_w, box_h = out_boxes[0]
        self.assertGreaterEqual(x, 0.0)
        self.assertGreaterEqual(y, 0.0)
        self.assertLessEqual(x + box_w, 960.0 + 1e-3)
        self.assertLessEqual(y + box_h, 960.0 + 1e-3)


class RandomGaussianBlurTest(absltest.TestCase):

  def test_zero_probability_returns_identical(self):
    transform = augmentations.RandomGaussianBlur(kernel_sizes=[3, 5], p=0.0)
    inpt = torch.rand(3, 100, 100)
    res = transform(inpt)
    self.assertIs(res, inpt)

  def test_one_probability_returns_different(self):
    transform = augmentations.RandomGaussianBlur(kernel_sizes=[3, 5], p=1.0)
    inpt = torch.rand(3, 100, 100)
    res = transform(inpt)
    self.assertIsNot(res, inpt)
    self.assertFalse(torch.allclose(res, inpt))

  def test_make_params_kernel_size(self):
    transform = augmentations.RandomGaussianBlur(kernel_sizes=[3, 5], p=1.0)
    params = transform.make_params([])
    self.assertIn(params["kernel_size"], [3, 5])

  def test_transform_zero_kernel_size_returns_identical(self):
    transform = augmentations.RandomGaussianBlur(kernel_sizes=[3, 5])
    inpt = torch.rand(3, 100, 100)
    res = transform.transform(inpt, {"kernel_size": 0})
    self.assertIs(res, inpt)

  def test_transform_non_zero_kernel_size_returns_different(self):
    transform = augmentations.RandomGaussianBlur(kernel_sizes=[3, 5])
    inpt = torch.rand(3, 100, 100)
    res = transform.transform(inpt, {"kernel_size": 3})
    self.assertIsNot(res, inpt)


if __name__ == "__main__":
  absltest.main()
