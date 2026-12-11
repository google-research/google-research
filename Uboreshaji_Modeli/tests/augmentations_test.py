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

import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import ml_collections
import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2
import transformers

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
        aug_flip, image, bboxes, cats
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
        aug, image, bboxes, cats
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


# Larger than every test image: the visibility filter compares box areas
# before and after resizing, so downscaling would drop small boxes.
_CROP_SIZE = 512


def _crop_only_cfg(geometry=None):
  """Config whose pipeline is only the random crop, always applied."""
  cfg = _make_test_cfg(crop=True)
  cfg.augmentation.horizontal_flip_p = 0.0
  cfg.augmentation.vertical_flip_p = 0.0
  cfg.augmentation.rotate90_p = 0.0
  cfg.augmentation.color_jitter_p = 0.0
  cfg.augmentation.gaussian_blur_p = 0.0
  cfg.augmentation.random_crop_p = 1.0
  cfg.augmentation.random_crop_scale = (0.75, 1.0)
  if geometry is not None:
    cfg.augmentation.crop_geometry = geometry
  return cfg


def _image(height, width):
  return np.random.RandomState(0).randint(
      0, 255, (height, width, 3), dtype=np.uint8
  )


class CropGeometryTest(parameterized.TestCase):

  @parameterized.parameters(None, "legacy")
  def test_legacy_matches_previous_crop(self, geometry):
    image = _image(300, 400)
    boxes = [[150.0, 100.0, 60.0, 40.0]]
    previous = v2.Compose([
        v2.RandomHorizontalFlip(p=0.0),
        v2.RandomVerticalFlip(p=0.0),
        augmentations.RandomRotate90(p=0.0),
        v2.RandomApply([v2.ColorJitter(0.2, 0.25, 0.25, 0.05)], p=0.0),
        augmentations.RandomGaussianBlur(kernel_sizes=[3, 5, 7], p=0.0),
        v2.RandomResizedCrop(
            size=(_CROP_SIZE, _CROP_SIZE),
            scale=(0.75, 1.0),
            ratio=(0.75, 1.333),
        ),
    ])
    current = augmentations.get_train_augmentation(
        _crop_only_cfg(geometry), image_size=_CROP_SIZE
    )
    for seed in range(5):
      torch.manual_seed(seed)
      want = augmentations._apply_augmentation_once(previous, image, boxes, [1])
      torch.manual_seed(seed)
      got = augmentations._apply_augmentation_once(current, image, boxes, [1])
      np.testing.assert_array_equal(got[0], want[0])
      self.assertEqual(got[1], want[1])
      self.assertEqual(got[2], want[2])

  @parameterized.parameters((300, 400), (270, 480), (400, 300))
  def test_pad_then_square_crop_does_not_stretch_boxes(self, height, width):
    image = _image(height, width)
    # A square box at the image center; every crop covers it fully.
    box = [width / 2 - 20.0, height / 2 - 20.0, 40.0, 40.0]
    aug = augmentations.get_train_augmentation(
        _crop_only_cfg("pad_then_square_crop"), image_size=_CROP_SIZE
    )
    for seed in range(10):
      torch.manual_seed(seed)
      out_image, out_boxes, _ = augmentations._apply_augmentation_once(
          aug, image, [box], [1]
      )
      self.assertEqual(out_image.shape[:2], (_CROP_SIZE, _CROP_SIZE))
      self.assertLen(out_boxes, 1)
      _, _, box_w, box_h = out_boxes[0]
      self.assertAlmostEqual(box_w / box_h, 1.0, delta=0.03)

  @parameterized.parameters((300, 400), (270, 480), (400, 300))
  def test_boxes_stay_in_bounds(self, height, width):
    image = _image(height, width)
    boxes = [
        [0.0, 0.0, 50.0, 30.0],
        [width - 60.0, height - 40.0, 60.0, 40.0],
        [width / 3, height / 3, 80.0, 50.0],
    ]
    aug = augmentations.get_train_augmentation(
        _crop_only_cfg("pad_then_square_crop"), image_size=_CROP_SIZE
    )
    for seed in range(10):
      torch.manual_seed(seed)
      out_image, out_boxes, out_labels = augmentations._apply_augmentation_once(
          aug, image, boxes, [1, 2, 3]
      )
      out_h, out_w = out_image.shape[:2]
      self.assertLen(out_labels, len(out_boxes))
      for x, y, box_w, box_h in out_boxes:
        self.assertGreaterEqual(x, 0.0)
        self.assertGreaterEqual(y, 0.0)
        self.assertGreater(box_w, 0.0)
        self.assertGreater(box_h, 0.0)
        self.assertLessEqual(x + box_w, out_w + 1e-3)
        self.assertLessEqual(y + box_h, out_h + 1e-3)

  def test_empty_boxes(self):
    aug = augmentations.get_train_augmentation(
        _crop_only_cfg("pad_then_square_crop"), image_size=_CROP_SIZE
    )
    out_image, out_boxes, out_labels = augmentations.apply_augmentation(
        aug, _image(270, 480), [], []
    )
    self.assertEqual(max(out_image.shape[:2]), _CROP_SIZE)
    self.assertEmpty(out_boxes)
    self.assertEmpty(out_labels)

  def test_pad_to_square_empty_boxes_updates_canvas_size(self):
    image = tv_tensors.Image(torch.zeros((3, 270, 480), dtype=torch.uint8))
    boxes = tv_tensors.BoundingBoxes(
        torch.empty((0, 4), dtype=torch.float32),
        format=tv_tensors.BoundingBoxFormat.XYWH,
        canvas_size=(270, 480),
    )
    out = augmentations._PadToSquare()({"image": image, "boxes": boxes})
    self.assertEqual(out["boxes"].shape[0], 0)
    self.assertEqual(
        tuple(out["boxes"].canvas_size), tuple(out["image"].shape[-2:])
    )

  def test_unknown_geometry_raises(self):
    with self.assertRaisesRegex(ValueError, "crop_geometry"):
      augmentations.get_train_augmentation(
          _crop_only_cfg("stretch"), image_size=_CROP_SIZE
      )

  def test_pad_to_square_pads_bottom_right(self):
    image = tv_tensors.Image(torch.full((3, 300, 400), 200, dtype=torch.uint8))
    boxes = tv_tensors.BoundingBoxes(
        torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
        format=tv_tensors.BoundingBoxFormat.XYWH,
        canvas_size=(300, 400),
    )
    out = augmentations._PadToSquare()({"image": image, "boxes": boxes})
    self.assertEqual(tuple(out["image"].shape), (3, 400, 400))
    self.assertTrue(bool((out["image"][:, 300:, :] == 0).all()))
    self.assertTrue(bool((out["image"][:, :300, :] == 200).all()))
    self.assertEqual(out["boxes"].tolist(), [[10.0, 20.0, 30.0, 40.0]])
    self.assertEqual(tuple(out["boxes"].canvas_size), (400, 400))

  def test_pad_to_square_leaves_square_input_unchanged(self):
    image = tv_tensors.Image(torch.full((3, 400, 400), 200, dtype=torch.uint8))
    boxes = tv_tensors.BoundingBoxes(
        torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
        format=tv_tensors.BoundingBoxFormat.XYWH,
        canvas_size=(400, 400),
    )
    out = augmentations._PadToSquare()({"image": image, "boxes": boxes})
    self.assertIs(out["image"], image)
    self.assertIs(out["boxes"], boxes)


class ScaleAwareVisibilityTest(parameterized.TestCase):

  def _cut_boxes_fixture(self):
    image = np.zeros((1500, 2000, 3), dtype=np.uint8)
    boxes = [
        [900.0, 100.0, 200.0, 100.0],  # Half inside the crop.
        [960.0, 300.0, 200.0, 100.0],  # A fifth inside: below 0.3.
        [100.0, 100.0, 100.0, 100.0],  # Fully inside.
    ]
    # Left half of the image, resized from 1500x1000 to 500x500.
    self.enter_context(
        mock.patch.object(
            v2.RandomResizedCrop,
            "make_params",
            autospec=True,
            return_value=dict(top=0, left=0, height=1500, width=1000),
        )
    )
    crop = augmentations._ScaleRecordingRandomResizedCrop(size=(500, 500))
    return image, boxes, [1, 2, 3], crop

  def test_cut_boxes_scale_aware_reports_kept_fraction(self):
    image, boxes, labels, crop = self._cut_boxes_fixture()
    pipeline = augmentations.DetectionCompose(
        [crop], scale_aware_visibility=True
    )
    _, out_boxes, out_labels = augmentations._apply_augmentation_once(
        pipeline, image, boxes, labels
    )
    self.assertEqual(out_labels, [1, 3])
    self.assertAlmostEqual(out_boxes[0][2], 50.0, places=3)

  def test_cut_boxes_legacy_drops_shrunk_boxes(self):
    image, boxes, labels, crop = self._cut_boxes_fixture()
    pipeline = augmentations.DetectionCompose(
        [crop], scale_aware_visibility=False
    )
    _, _, out_labels = augmentations._apply_augmentation_once(
        pipeline, image, boxes, labels
    )
    # Legacy: resizing shrinks areas 6x, so every box looks < 0.3 visible.
    self.assertEmpty(out_labels)

  @parameterized.parameters(
      (3000, 4000, False),
      (3000, 4000, True),
      (1080, 1920, True),
  )
  def test_crop_applies_to_large_images(self, height, width, scale_aware):
    cfg = _crop_only_cfg("legacy")
    cfg.augmentation.scale_aware_visibility = scale_aware
    aug = augmentations.get_train_augmentation(cfg, image_size=1008)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    # Boxes near the center, inside every crop of at least 75% of the area.
    cx, cy = width / 2, height / 2
    boxes = [[cx - 30.0, cy - 30.0, 60.0, 60.0]]
    torch.manual_seed(0)
    out_image, out_boxes, _ = augmentations.apply_augmentation(
        aug, image, boxes, [1]
    )
    if scale_aware:
      self.assertEqual(out_image.shape[:2], (1008, 1008))
      self.assertLen(out_boxes, 1)
    else:
      self.assertEqual(out_image.shape[:2], (height, width))

  def test_skipped_random_apply_resets_area_scale(self):
    # First crop upscales 10x10 -> 40x40 (area_scale=16); a missing reset before
    # the skipped RandomApply would shrink apparent visibility by 16x (< 0.3).
    crop = augmentations._ScaleRecordingRandomResizedCrop(
        size=(40, 40), scale=(1.0, 1.0), ratio=(1.0, 1.0)
    )
    boxes = [[2.0, 4.0, 4.0, 4.0]]
    augmentations._apply_augmentation_once(
        augmentations.DetectionCompose([crop], scale_aware_visibility=True),
        np.zeros((10, 10, 3), dtype=np.uint8),
        boxes,
        [1],
    )

    _, out_boxes, out_labels = augmentations._apply_augmentation_once(
        augmentations.DetectionCompose(
            [v2.RandomApply([crop], p=0.0)], scale_aware_visibility=True
        ),
        np.zeros((40, 40, 3), dtype=np.uint8),
        boxes,
        [1],
    )
    self.assertEqual(out_boxes, boxes)
    self.assertEqual(out_labels, [1])

  def test_get_train_augmentation_defaults_scale_aware_visibility_to_false(
      self,
  ):
    aug = augmentations.get_train_augmentation(
        _make_test_cfg(crop=True), image_size=960
    )
    self.assertIsNotNone(aug)
    self.assertEmpty(aug.scale_recorders)


class PadMatchesOwlv2ProcessorTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="landscape_300x400", height=300, width=400),
      dict(testcase_name="portrait_400x300", height=400, width=300),
      dict(testcase_name="wide_270x480", height=270, width=480),
      dict(testcase_name="square_400x400", height=400, width=400),
  )
  def test_pad_to_square_matches_processor_pad(self, height, width):
    pixels = torch.randint(0, 256, (3, height, width), dtype=torch.uint8)
    padded = augmentations._PadToSquare()(tv_tensors.Image(pixels))
    processor = transformers.Owlv2ImageProcessor()
    expected = processor.pad([pixels.float() / 255.0], disable_grouping=True)[0]
    torch.testing.assert_close(padded.float() / 255.0, expected)


class AreaScaleRecorderTest(absltest.TestCase):

  def test_area_scale_is_per_thread(self):
    crop = augmentations._ScaleRecordingRandomResizedCrop(
        size=(10, 10), scale=(1.0, 1.0), ratio=(1.0, 1.0)
    )
    barrier = threading.Barrier(2)
    seen = {}

    def record(name, side):
      crop(tv_tensors.Image(torch.zeros((3, side, side))))
      barrier.wait(
          timeout=10
      )  # Both threads have recorded before either reads.
      seen[name] = crop.area_scale()

    threads = [
        threading.Thread(target=record, args=("a", 10)),
        threading.Thread(target=record, args=("b", 20)),
    ]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()
    self.assertAlmostEqual(seen["a"], 1.0)
    self.assertAlmostEqual(seen["b"], 0.25)


if __name__ == "__main__":
  absltest.main()
