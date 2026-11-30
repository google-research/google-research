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

import collections
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from pycocotools import coco as pycoco
from pycocotools import cocoeval

from Uboreshaji_Modeli.common import metrics

EvalPrediction = collections.namedtuple(
    "EvalPrediction", ["predictions", "label_ids"]
)


class MetricsTest(absltest.TestCase):

  def _create_eval_prediction(
      self,
      logits,
      boxes,
      num_gt_boxes,
      gt_boxes,
      class_labels,
  ):
    """Helper to create EvalPrediction objects with correct numpy shapes."""
    boxes_arr = np.array([boxes], dtype=np.float32)

    if num_gt_boxes == 0:
      gt_boxes_arr = np.array([[]], dtype=np.float32).reshape(1, 0, 4)
      gt_classes_arr = np.array([[]], dtype=np.int64).reshape(1, 0)
    else:
      gt_boxes_arr = np.array([gt_boxes], dtype=np.float32)
      gt_classes_arr = np.array([class_labels], dtype=np.int64)

    return EvalPrediction(
        predictions=(np.array([logits], dtype=np.float32), boxes_arr),
        label_ids={
            "num_boxes": np.array([num_gt_boxes]),
            "boxes": gt_boxes_arr,
            "class_labels": gt_classes_arr,
        },
    )

  def test_perfect_match_single_box(self):
    compute_metrics = metrics.create_compute_metrics_fn(
        resize_to=100, score_threshold=0.5
    )
    eval_pred = self._create_eval_prediction(
        logits=[[10.0, -10.0]],
        boxes=[[0.5, 0.5, 0.2, 0.2]],
        num_gt_boxes=1,
        gt_boxes=[[0.5, 0.5, 0.2, 0.2]],
        class_labels=[0],
    )

    result = compute_metrics(eval_pred)

    self.assertAlmostEqual(result["map_50"], 1.0)
    self.assertAlmostEqual(result["map"], 1.0)
    self.assertAlmostEqual(result["mar_100"], 1.0)

  def test_perfect_match_multiple_boxes(self):
    compute_metrics = metrics.create_compute_metrics_fn(
        resize_to=100, score_threshold=0.5
    )
    eval_pred = self._create_eval_prediction(
        logits=[[10.0, -10.0], [-10.0, 10.0]],
        boxes=[[0.5, 0.5, 0.2, 0.2], [0.8, 0.8, 0.1, 0.1]],
        num_gt_boxes=2,
        gt_boxes=[[0.5, 0.5, 0.2, 0.2], [0.8, 0.8, 0.1, 0.1]],
        class_labels=[0, 1],
    )

    result = compute_metrics(eval_pred)

    self.assertAlmostEqual(result["map_50"], 1.0)
    self.assertAlmostEqual(result["map"], 1.0)
    self.assertAlmostEqual(result["mar_100"], 1.0)

  def test_zero_match_wrong_class(self):
    compute_metrics = metrics.create_compute_metrics_fn(
        resize_to=100, score_threshold=0.5
    )
    eval_pred = self._create_eval_prediction(
        logits=[[10.0, -10.0]],
        boxes=[[0.5, 0.5, 0.2, 0.2]],
        num_gt_boxes=1,
        gt_boxes=[[0.5, 0.5, 0.2, 0.2]],
        class_labels=[1],
    )

    result = compute_metrics(eval_pred)

    self.assertAlmostEqual(result["map_50"], 0.0)

  def test_low_confidence_predictions_filtered_out(self):
    compute_metrics = metrics.create_compute_metrics_fn(
        resize_to=100, score_threshold=0.9
    )
    eval_pred = self._create_eval_prediction(
        logits=[[1.0, -1.0]],
        boxes=[[0.5, 0.5, 0.2, 0.2]],
        num_gt_boxes=1,
        gt_boxes=[[0.5, 0.5, 0.2, 0.2]],
        class_labels=[0],
    )

    result = compute_metrics(eval_pred)

    self.assertAlmostEqual(result["map_50"], 0.0)

  def test_empty_ground_truth_returns_undefined(self):
    compute_metrics = metrics.create_compute_metrics_fn(
        resize_to=100, score_threshold=0.5
    )
    eval_pred = self._create_eval_prediction(
        logits=[[10.0, -10.0]],
        boxes=[[0.5, 0.5, 0.2, 0.2]],
        num_gt_boxes=0,
        gt_boxes=[],
        class_labels=[],
    )

    result = compute_metrics(eval_pred)

    self.assertAlmostEqual(result["map_50"], -1.0)

  @mock.patch("evaluate.load")
  def test_asr_wer(self, mock_load):
    tokenizer = mock.Mock()
    tokenizer.batch_decode.side_effect = [
        ["predicted string"],
        ["reference string"],
    ]
    tokenizer.pad_token_id = 0

    mock_wer = mock.Mock()
    mock_wer.compute.return_value = 0.5
    mock_load.return_value = mock_wer

    compute_metrics = metrics.create_asr_compute_metrics_fn(tokenizer)

    eval_pred = EvalPrediction(
        predictions=np.array([[1, 2]]), label_ids=np.array([[3, 4]])
    )

    result = compute_metrics(eval_pred)

    self.assertEqual(result["wer"], 0.5)
    mock_wer.compute.assert_called_once_with(
        predictions=["predicted string"], references=["reference string"]
    )

    # Verify skip_special_tokens=True was passed to batch_decode
    self.assertEqual(tokenizer.batch_decode.call_count, 2)
    for _, kwargs in tokenizer.batch_decode.call_args_list:
      self.assertTrue(kwargs.get("skip_special_tokens"))

  @mock.patch("evaluate.load")
  def test_ast_bleu(self, mock_load):
    tokenizer = mock.Mock()
    tokenizer.batch_decode.side_effect = [
        ["predicted string"],
        ["reference string"],
    ]
    tokenizer.pad_token_id = 0

    mock_bleu = mock.Mock()
    mock_bleu.compute.return_value = {"score": 42.0}
    mock_load.return_value = mock_bleu

    compute_metrics = metrics.create_ast_compute_metrics_fn(tokenizer)

    eval_pred = EvalPrediction(
        predictions=np.array([[1, 2]]), label_ids=np.array([[3, 4]])
    )

    result = compute_metrics(eval_pred)

    self.assertEqual(result["bleu"], 42.0)
    mock_bleu.compute.assert_called_once_with(
        predictions=["predicted string"], references=[["reference string"]]
    )

    # Verify skip_special_tokens=True was passed to batch_decode
    self.assertEqual(tokenizer.batch_decode.call_count, 2)
    for _, kwargs in tokenizer.batch_decode.call_args_list:
      self.assertTrue(kwargs.get("skip_special_tokens"))

  def test_create_compute_metrics_fn_sync_on_compute_false(self):
    fn = metrics.create_compute_metrics_fn(resize_to=100)
    map_metric = [
        c.cell_contents
        for c in fn.__closure__
        if hasattr(c.cell_contents, "sync_on_compute")
    ][0]
    self.assertFalse(map_metric.sync_on_compute)


class FormatForPublisherTest(absltest.TestCase):
  """Tests for format_for_publisher."""

  def test_overall_uses_prefix(self):
    result = metrics.format_for_publisher(
        eval_results={
            "best_eval_map": 0.5,
            "best_eval_map_50": 0.7,
        },
        label_names=["a"],
        model_label2id={"a": 0},
        prefix="best_eval",
    )
    results = result["evaluation_metrics"]["detection_metrics"]

    self.assertAlmostEqual(
        results["overall_metrics"]["ap_overall"], 0.5)
    self.assertAlmostEqual(
        results["overall_metrics"]["ap_50"], 0.7)

  def test_overall_skips_missing_keys(self):
    result = metrics.format_for_publisher(
        eval_results={"eval_map_50": 0.7},
        label_names=["a"],
        model_label2id={"a": 0},
        prefix="eval",
    )
    results = result["evaluation_metrics"]["detection_metrics"]

    self.assertIn("ap_50", results["overall_metrics"])
    self.assertNotIn("ap_overall", results["overall_metrics"])

  def test_per_label_extraction(self):
    result = metrics.format_for_publisher(
        eval_results={
            "eval_map_50_class_0": 0.8,
            "eval_map_50_class_1": 0.6,
        },
        label_names=["a", "b"],
        model_label2id={"a": 0, "b": 1},
        prefix="eval",
    )
    results = result["evaluation_metrics"]["detection_metrics"]

    self.assertAlmostEqual(
        results["per_label_metrics"]["a"]["ap_50"], 0.8)
    self.assertAlmostEqual(
        results["per_label_metrics"]["b"]["ap_50"], 0.6)

  def test_per_label_skips_missing_classes(self):
    result = metrics.format_for_publisher(
        eval_results={"eval_map_50_class_0": 0.9},
        label_names=["a", "b"],
        model_label2id={"a": 0, "b": 1},
        prefix="eval",
    )
    results = result["evaluation_metrics"]["detection_metrics"]

    self.assertIn("a", results["per_label_metrics"])
    self.assertNotIn("b", results["per_label_metrics"])

  def test_train_metrics_merged(self):
    result = metrics.format_for_publisher(
        eval_results={"eval_map": 0.5},
        label_names=["a"],
        model_label2id={"a": 0},
        train_metrics={
            "status": "COMPLETED",
            "total_steps": 100,
        },
    )

    self.assertEqual(result["status"], "COMPLETED")
    self.assertEqual(result["total_steps"], 100)

  def test_train_metrics_none(self):
    result = metrics.format_for_publisher(
        eval_results={"eval_map": 0.5},
        label_names=["a"],
        model_label2id={"a": 0},
        train_metrics=None,
    )

    self.assertNotIn("status", result)

  def test_flat_numeric_results_forwarded(self):
    result = metrics.format_for_publisher(
        eval_results={
            "eval_map": 0.5,
            "eval_runtime": 12.3,
        },
        label_names=["a"],
        model_label2id={"a": 0},
    )

    self.assertAlmostEqual(result["eval_map"], 0.5)
    self.assertAlmostEqual(result["eval_runtime"], 12.3)

  def test_non_numeric_results_excluded(self):
    result = metrics.format_for_publisher(
        eval_results={  # pyrefly: ignore[bad-argument-type]
            "eval_map": 0.5,
            "eval_note": "some string",
        },
        label_names=["a"],
        model_label2id={"a": 0},
    )

    self.assertIn("eval_map", result)
    self.assertNotIn("eval_note", result)

  def test_label_names_forwarded(self):
    result = metrics.format_for_publisher(
        eval_results={},
        label_names=["a", "b", "c"],
        model_label2id={
            "a": 0, "b": 1, "c": 2,
        },
    )

    self.assertEqual(result["label_names"], ["a", "b", "c"])


def _random_coco(seed, num_images=6, num_cats=3, max_gt=40, max_dt=80):
  """Builds random COCO gt/dt dicts with score ties, crowds and varied areas."""
  rng = np.random.default_rng(seed)
  images, anns, dets = [], [], []
  ann_id = 1
  for img_id in range(1, num_images + 1):
    images.append({"id": img_id, "width": 640, "height": 640})
    gt_boxes = []
    for _ in range(rng.integers(0, max_gt)):
      w, h = rng.uniform(4, 150, size=2)
      x, y = rng.uniform(0, 640 - w), rng.uniform(0, 640 - h)
      box = [float(x), float(y), float(w), float(h)]
      gt_boxes.append(box)
      anns.append({
          "id": ann_id,
          "image_id": img_id,
          "category_id": int(rng.integers(1, num_cats + 1)),
          "bbox": box,
          "area": float(w * h),
          "iscrowd": int(rng.random() < 0.05),
      })
      ann_id += 1
    for _ in range(rng.integers(0, max_dt)):
      if gt_boxes and rng.random() < 0.7:
        box = np.array(gt_boxes[rng.integers(len(gt_boxes))])
        box = box + rng.normal(0, 3, size=4)
        box[2:] = np.abs(box[2:]) + 1
      else:
        w, h = rng.uniform(4, 150, size=2)
        box = np.array([rng.uniform(0, 600), rng.uniform(0, 600), w, h])
      # Coarse scores create exact ties.
      dets.append({
          "image_id": img_id,
          "category_id": int(rng.integers(1, num_cats + 1)),
          "bbox": [float(coord) for coord in box],
          "score": float(np.round(rng.random(), 1)),
      })
  cats = [
      {"id": cat_id, "name": f"c{cat_id}"} for cat_id in range(1, num_cats + 1)
  ]
  return {"images": images, "annotations": anns, "categories": cats}, dets


def _run_coco_eval(
    gt_dict, dets, eval_cls, max_dets, use_cats=True, iou_thrs=None
):
  """Runs the full pycocotools bbox evaluation with the given COCOeval class."""
  gt = pycoco.COCO()
  gt.dataset = gt_dict
  gt.createIndex()
  dt = gt.loadRes(dets) if dets else pycoco.COCO()
  ev = eval_cls(gt, dt, "bbox")
  ev.params.maxDets = max_dets
  ev.params.useCats = int(use_cats)
  if iou_thrs is not None:
    ev.params.iouThrs = np.asarray(iou_thrs, dtype=np.float64)
  ev.evaluate()
  ev.accumulate()
  ev.summarize()
  return ev


class FastEvaluateImgTest(parameterized.TestCase):
  """The vectorized COCOeval.evaluateImg must match pycocotools exactly."""

  def _assert_coco_eval_equal(self, ref, fast):
    np.testing.assert_array_equal(ref.stats, fast.stats)
    self.assertLen(fast.evalImgs, len(ref.evalImgs))
    for ref_img, fast_img in zip(ref.evalImgs, fast.evalImgs, strict=True):
      if ref_img is None:
        self.assertIsNone(fast_img)
        continue
      for key in ("dtMatches", "gtMatches", "dtIgnore", "gtIgnore"):
        np.testing.assert_array_equal(ref_img[key], fast_img[key], err_msg=key)
      self.assertEqual(ref_img["dtIds"], fast_img["dtIds"])
      self.assertEqual(ref_img["gtIds"], fast_img["gtIds"])

  @parameterized.product(
      seed=tuple(range(8)),
      use_cats=(True, False),
      max_dets=((10, 50, 100), (1, 5, 1000)),
  )
  def test_matches_reference(self, seed, use_cats, max_dets):
    gt_dict, dets = _random_coco(seed)

    ref = _run_coco_eval(
        gt_dict, dets, cocoeval.COCOeval, list(max_dets), use_cats
    )
    fast = _run_coco_eval(
        gt_dict, dets, metrics._FastCOCOeval, list(max_dets), use_cats
    )

    self._assert_coco_eval_equal(ref, fast)

  def test_matches_reference_with_empty_detections(self):
    gt_dict, _ = _random_coco(0)
    max_dets = [10, 50, 100]

    ref = _run_coco_eval(gt_dict, [], cocoeval.COCOeval, max_dets)
    fast = _run_coco_eval(gt_dict, [], metrics._FastCOCOeval, max_dets)

    self._assert_coco_eval_equal(ref, fast)

  def test_matches_reference_exact_iou_ties(self):
    gt_dict = {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "c1"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0.0, 0.0, 10.0, 10.0],
                "area": 100.0,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10.0, 0.0, 10.0, 10.0],
                "area": 100.0,
                "iscrowd": 0,
            },
            {
                "id": 3,
                "image_id": 1,
                "category_id": 1,
                "bbox": [30.0, 0.0, 10.0, 10.0],
                "area": 100.0,
                "iscrowd": 0,
            },
        ],
    }
    dets = [
        # Exact IoU tie (1/3) with GT 1 and GT 2.
        {
            "image_id": 1,
            "category_id": 1,
            "bbox": [5.0, 0.0, 10.0, 10.0],
            "score": 0.9,
        },
        # Exact IoU=1.0 match with GT 3.
        {
            "image_id": 1,
            "category_id": 1,
            "bbox": [30.0, 0.0, 10.0, 10.0],
            "score": 0.8,
        },
    ]
    max_dets = [1, 10, 100]

    ref = _run_coco_eval(gt_dict, dets, cocoeval.COCOeval, max_dets)
    fast = _run_coco_eval(gt_dict, dets, metrics._FastCOCOeval, max_dets)

    self._assert_coco_eval_equal(ref, fast)

  @parameterized.parameters(True, False)
  def test_matches_reference_with_empty_image(self, use_cats):
    gt_dict = {
        "images": [
            {"id": 1, "width": 100, "height": 100},
            {"id": 2, "width": 100, "height": 100},
        ],
        "categories": [
            {"id": 1, "name": "c1"},
            {"id": 2, "name": "c2"},
        ],
        "annotations": [{
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": [0.0, 0.0, 10.0, 10.0],
            "area": 100.0,
            "iscrowd": 0,
        }],
    }
    dets = [{
        "image_id": 1,
        "category_id": 1,
        "bbox": [0.0, 0.0, 10.0, 10.0],
        "score": 0.9,
    }]
    max_dets = [1, 10, 100]

    ref = _run_coco_eval(
        gt_dict, dets, cocoeval.COCOeval, max_dets, use_cats=use_cats
    )
    fast = _run_coco_eval(
        gt_dict, dets, metrics._FastCOCOeval, max_dets, use_cats=use_cats
    )

    self._assert_coco_eval_equal(ref, fast)
    self.assertIn(None, fast.evalImgs)

  def test_matches_reference_with_three_overlapping_candidates(self):
    gt_dict = {
        "images": [
            {"id": 1, "width": 100, "height": 100},
            {"id": 2, "width": 100, "height": 100},
        ],
        "categories": [{"id": 1, "name": "c1"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0.0, 0.0, 10.0, 10.0],
                "area": 100.0,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [2.0, 0.0, 10.0, 10.0],
                "area": 100.0,
                "iscrowd": 0,
            },
            {
                "id": 3,
                "image_id": 1,
                "category_id": 1,
                "bbox": [4.0, 0.0, 10.0, 10.0],
                "area": 100.0,
                "iscrowd": 0,
            },
            {
                "id": 4,
                "image_id": 2,
                "category_id": 1,
                "bbox": [20.0, 0.0, 10.0, 10.0],
                "area": 100.0,
                "iscrowd": 0,
            },
            {
                "id": 5,
                "image_id": 2,
                "category_id": 1,
                "bbox": [20.0, 0.0, 10.0, 10.0],
                "area": 100.0,
                "iscrowd": 0,
            },
            {
                "id": 6,
                "image_id": 2,
                "category_id": 1,
                "bbox": [20.0, 0.0, 10.0, 10.0],
                "area": 100.0,
                "iscrowd": 0,
            },
        ],
    }
    dets = [
        {
            "image_id": 1,
            "category_id": 1,
            "bbox": [2.0, 0.0, 10.0, 10.0],
            "score": 0.9,
        },
        {
            "image_id": 2,
            "category_id": 1,
            "bbox": [20.0, 0.0, 10.0, 10.0],
            "score": 0.9,
        },
    ]
    max_dets = [1, 10, 100]

    ref = _run_coco_eval(gt_dict, dets, cocoeval.COCOeval, max_dets)
    fast = _run_coco_eval(gt_dict, dets, metrics._FastCOCOeval, max_dets)

    self._assert_coco_eval_equal(ref, fast)

  def test_matches_reference_at_iou_threshold_one_with_rounding_jitter(self):
    gt_dict = {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "c1"}],
        "annotations": [{
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": [0.0, 0.0, 10.0, 10.0],
            "area": 100.0,
            "iscrowd": 0,
        }],
    }
    dets = [{
        "image_id": 1,
        "category_id": 1,
        "bbox": [0.0, 0.0, 10.0, 10.0 - 5e-10],
        "score": 0.9,
    }]
    max_dets = [1, 10, 100]
    iou_thrs = [0.5, 1.0]

    ref = _run_coco_eval(
        gt_dict, dets, cocoeval.COCOeval, max_dets, iou_thrs=iou_thrs
    )
    fast = _run_coco_eval(
        gt_dict, dets, metrics._FastCOCOeval, max_dets, iou_thrs=iou_thrs
    )

    self._assert_coco_eval_equal(ref, fast)
    self.assertEqual(fast.evalImgs[0]["dtMatches"].tolist(), [[1.0], [1.0]])


def _dense_eval_prediction(seed, n_img=4, n_q=300, n_cls=3, n_gt=12):
  """Builds a random EvalPrediction with score ties and real matches."""
  rng = np.random.default_rng(seed)
  logits = rng.normal(-1, 2, (n_img, n_q, n_cls)).astype(np.float32)
  # Force score ties so the stable-order tie-breaking is exercised.
  logits[:, : n_q // 4] = np.round(logits[:, : n_q // 4])
  boxes = rng.uniform(0.1, 0.9, (n_img, n_q, 4)).astype(np.float32)
  boxes[Ellipsis, 2:] = rng.uniform(0.02, 0.2, (n_img, n_q, 2))
  gt_boxes = rng.uniform(0.1, 0.9, (n_img, n_gt, 4)).astype(np.float32)
  gt_boxes[Ellipsis, 2:] = rng.uniform(0.02, 0.2, (n_img, n_gt, 2))
  # Put some predictions right on top of ground truths.
  boxes[:, :n_gt] = gt_boxes + rng.normal(0, 0.005, gt_boxes.shape)
  labels = {
      "num_boxes": np.full((n_img, 1), n_gt),
      "boxes": gt_boxes,
      "class_labels": rng.integers(0, n_cls, (n_img, n_gt)),
  }
  return EvalPrediction((logits, boxes), labels)


class CreateComputeMetricsFnTest(parameterized.TestCase):

  def test_fast_and_reference_impls_agree(self):
    pred = _dense_eval_prediction(3)

    with mock.patch.object(
        metrics._FastCOCOeval,
        "evaluateImg",
        autospec=True,
        wraps=metrics._FastCOCOeval.evaluateImg,
    ) as fast_eval_spy:
      fast = metrics.create_compute_metrics_fn(100, coco_eval_impl="fast")(pred)
      self.assertGreater(fast_eval_spy.call_count, 0)

      fast_eval_spy.reset_mock()
      reference = metrics.create_compute_metrics_fn(
          100, coco_eval_impl="reference"
      )(pred)
      fast_eval_spy.assert_not_called()

    self.assertEqual(fast, reference)

  def test_unknown_impl_raises(self):
    invalid_impl: Any = "x"
    with self.assertRaisesRegex(ValueError, "coco_eval_impl"):
      metrics.create_compute_metrics_fn(
          resize_to=100, coco_eval_impl=invalid_impl
      )


if __name__ == "__main__":
  absltest.main()
