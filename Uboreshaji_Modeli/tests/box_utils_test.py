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

"""Simple tests for box_utils to verify coverage."""

from absl.testing import absltest
from absl.testing import parameterized
import torch
from Uboreshaji_Modeli.common import box_utils


class BoxUtilsTest(absltest.TestCase):

  def test_rescale_bboxes(self):
    bboxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.float32)
    size = (1000.0, 800.0)
    rescaled = box_utils.rescale_bboxes(bboxes, size)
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

  def test_elementwise_generalized_box_iou_matches_pairwise_diagonal(self):
    generator = torch.Generator().manual_seed(42)
    centers1 = torch.rand((64, 2), generator=generator)
    sizes1 = torch.rand((64, 2), generator=generator) * 0.4 + 0.05
    centers2 = torch.rand((64, 2), generator=generator)
    sizes2 = torch.rand((64, 2), generator=generator) * 0.4 + 0.05
    boxes1 = box_utils.box_cxcywh_to_xyxy(torch.cat([centers1, sizes1], dim=-1))
    boxes2 = box_utils.box_cxcywh_to_xyxy(torch.cat([centers2, sizes2], dim=-1))

    expected = torch.diag(
        box_utils.generalized_box_iou(boxes1=boxes1, boxes2=boxes2)
    )
    actual = box_utils.elementwise_generalized_box_iou(
        boxes1=boxes1, boxes2=boxes2
    )
    self.assertEqual(actual.shape, (64,))
    torch.testing.assert_close(actual, expected)

  def test_elementwise_generalized_box_iou_handles_empty_and_zero_area(self):
    with self.subTest("empty_boxes"):
      empty = torch.zeros((0, 4), dtype=torch.float32)
      giou = box_utils.elementwise_generalized_box_iou(
          boxes1=empty, boxes2=empty
      )
      self.assertEqual(giou.shape, (0,))

    with self.subTest("degenerate_zero_area_boxes"):
      zero_box = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
      giou = box_utils.elementwise_generalized_box_iou(
          boxes1=zero_box, boxes2=zero_box
      )
      self.assertFalse(torch.isnan(giou).any())

  def test_elementwise_generalized_box_iou_clamps_inverted_boxes(self):
    boxes1 = torch.tensor(
        [
            [10, 10, 0, 0],  # doubly inverted
            [10, 0, 0, 10],  # singly inverted in x
            [0, 0, 1, 1],  # valid, paired with inverted boxes2
            [10, 10, 0, 0],  # both inverted
        ],
        dtype=torch.float32,
    )
    boxes2 = torch.tensor(
        [
            [0, 0, 10, 10],
            [0, 0, 1, 1],
            [0, 10, 10, 0],
            [5, 5, 1, 1],
        ],
        dtype=torch.float32,
    )
    giou = box_utils.elementwise_generalized_box_iou(
        boxes1=boxes1, boxes2=boxes2
    )
    expected = torch.tensor([0.0, -0.99, -0.99, -1.0], dtype=torch.float32)
    torch.testing.assert_close(giou, expected)

  def test_elementwise_generalized_box_iou_upcasts_low_precision_inputs(self):
    with self.subTest("float16_pixel_space_no_overflow"):
      boxes1 = torch.tensor(
          [[0, 0, 500, 500], [0, 0, 500, 500]],
          dtype=torch.float16,
          requires_grad=True,
      )
      boxes2 = torch.tensor(
          [[0, 0, 500, 500], [250, 250, 750, 750]], dtype=torch.float16
      )
      giou = box_utils.elementwise_generalized_box_iou(
          boxes1=boxes1, boxes2=boxes2
      )
      expected = torch.diag(
          box_utils.generalized_box_iou(
              boxes1=boxes1.detach().to(torch.float32),
              boxes2=boxes2.to(torch.float32),
          )
      )
      self.assertEqual(giou.dtype, torch.float32)
      torch.testing.assert_close(giou, expected)
      giou.sum().backward()
      self.assertIsNotNone(boxes1.grad)
      self.assertEqual(boxes1.grad.dtype, torch.float16)
      self.assertTrue(torch.isfinite(boxes1.grad).all())

    with self.subTest("bfloat16_matches_float32_precision"):
      boxes1 = torch.tensor(
          [[0.0, 0.0, 1.0, 1.0]], dtype=torch.bfloat16, requires_grad=True
      )
      boxes2 = torch.tensor([[0.001, 0.001, 1.0, 1.0]], dtype=torch.bfloat16)
      giou = box_utils.elementwise_generalized_box_iou(
          boxes1=boxes1, boxes2=boxes2
      )
      expected = torch.diag(
          box_utils.generalized_box_iou(
              boxes1=boxes1.detach().to(torch.float32),
              boxes2=boxes2.to(torch.float32),
          )
      )
      self.assertEqual(giou.dtype, torch.float32)
      torch.testing.assert_close(giou, expected)
      giou.sum().backward()
      self.assertIsNotNone(boxes1.grad)
      self.assertEqual(boxes1.grad.dtype, torch.bfloat16)

    with self.subTest("float64_preserved"):
      boxes1 = torch.tensor([[0.0, 0.0, 10.0, 10.0]], dtype=torch.float64)
      boxes2 = torch.tensor([[5.0, 5.0, 15.0, 15.0]], dtype=torch.float64)
      giou = box_utils.elementwise_generalized_box_iou(
          boxes1=boxes1, boxes2=boxes2
      )
      self.assertEqual(giou.dtype, torch.float64)

  def test_elementwise_generalized_box_iou_rejects_mismatched_shapes(self):
    boxes1 = torch.tensor([[0, 0, 10, 10], [1, 1, 2, 2]], dtype=torch.float32)
    boxes2 = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    with self.assertRaisesRegex(ValueError, "Expected matching"):
      box_utils.elementwise_generalized_box_iou(boxes1=boxes1, boxes2=boxes2)

  def test_is_valid_box(self):
    self.assertTrue(box_utils.is_valid_box([10, 20, 30, 40]))
    self.assertFalse(box_utils.is_valid_box([10, 20, 0, 40]))
    self.assertFalse(box_utils.is_valid_box([10, 20, 30, 0]))
    self.assertFalse(box_utils.is_valid_box([10, 20, -1, 40]))
    self.assertFalse(box_utils.is_valid_box([10, 20, 30]))

    self.assertTrue(box_utils.is_valid_box([10, 20, 30, 40], "xyxy"))
    self.assertFalse(box_utils.is_valid_box([10, 20, 10, 40], "xyxy"))
    self.assertFalse(box_utils.is_valid_box([10, 20, 30, 20], "xyxy"))
    self.assertFalse(box_utils.is_valid_box([10, 20, 5, 40], "xyxy"))


class CocoToXyxyTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="basic_conversion",
          coco_box=[10, 20, 100, 200],
          expected_xyxy=[10, 20, 110, 220],
      ),
      dict(
          testcase_name="zero_size",
          coco_box=[50, 50, 0, 0],
          expected_xyxy=[50, 50, 50, 50],
      ),
  )
  def test_coco_to_xyxy(self, coco_box, expected_xyxy):
    result = box_utils.coco_to_xyxy(coco_box)
    self.assertEqual(result, expected_xyxy)


if __name__ == "__main__":
  absltest.main()
