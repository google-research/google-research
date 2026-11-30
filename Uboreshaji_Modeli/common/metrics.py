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

"""Metrics for object detection."""

from collections.abc import Callable, Mapping, MutableMapping, Sequence
import itertools
from typing import Any, Literal

import evaluate
import immutabledict
import numpy as np
from pycocotools import cocoeval
import torch
from torchmetrics.detection import helpers as tm_helpers
from torchmetrics.detection import mean_ap

from Uboreshaji_Modeli.common import box_utils

_TORCHMETRICS_TO_PUBLISHER = immutabledict.immutabledict({
    "map": "ap_overall",
    "map_50": "ap_50",
    "map_75": "ap_75",
    "map_small": "ap_s",
    "map_medium": "ap_m",
    "map_large": "ap_l",
    "mar_100": "ar_100",
    "mar_small": "ar_s",
    "mar_medium": "ar_m",
    "mar_large": "ar_l",
})

DEFAULT_COCO_EVAL_IMPL = "fast"
_COCO_EVAL_IMPLS = ("fast", "reference")


def _match_detections(
    ious,
    iou_thresholds,
    gt_ig,
    iscrowd,
    gt_ids,
    dt,
):
  """Vectorized greedy score-ordered matching across all IoU thresholds.

  Short variable names (`gtm`, `dtm`, `dt_ig`, `gt_ig`, `dind`) mirror
  `pycocotools.cocoeval.COCOeval.evaluateImg`.

  Args:
    ious: `[D, G]` IoU matrix sorted by descending detection score.
    iou_thresholds: `[T]` evaluation IoU thresholds.
    gt_ig: `[G]` ground-truth ignore flags.
    iscrowd: `[G]` boolean crowd flags.
    gt_ids: `[G]` ground-truth annotation ids.
    dt: Score-sorted detection dicts (capped at `maxDet`).

  Returns:
    Tuple `(gtm, dtm, dt_ig)` of ground-truth matches, detection matches, and
    detection ignore flags.
  """
  num_t = len(iou_thresholds)
  num_g = len(gt_ig)
  num_d = len(dt)
  gtm = np.zeros((num_t, num_g))
  dtm = np.zeros((num_t, num_d))
  dt_ig = np.zeros((num_t, num_d))
  if np.size(ious) == 0:
    return gtm, dtm, dt_ig

  # Match pycocotools' `min(t, 1 - 1e-10)` cap so IoU=1.0 still matches exact
  # overlaps.
  thr = np.minimum(iou_thresholds, 1 - 1e-10)
  thr_min = thr.min()
  regular = gt_ig == 0  # [G]
  t_idx = np.arange(num_t)
  ious_d = np.asarray(ious[:num_d], dtype=np.float64)  # [D, G]
  for dind in np.nonzero(ious_d.max(axis=1) >= thr_min)[0]:
    row = ious_d[dind]
    cols = np.nonzero(row >= thr_min)[0]  # Ascending GT indices.
    cand_ious = row[cols]
    reg = regular[cols]
    available = ~((gtm[:, cols] > 0) & ~iscrowd[cols][None, :])  # [T, k]
    cand = available & (cand_ious[None, :] >= thr[:, None])
    cand_reg = cand & reg[None, :]
    has_reg = cand_reg.any(axis=1)  # [T]
    use = np.where(has_reg[:, None], cand_reg, cand & ~reg[None, :])
    has_any = use.any(axis=1)
    if not has_any.any():
      # NOMUTANTS -- Fast-path skip; empty ts/matched slices below are no-ops.
      continue
    vals = np.where(use, cand_ious[None, :], -np.inf)
    # Last index attaining the maximum, as in the reference loop.
    best = cols[(len(cols) - 1) - np.argmax(vals[:, ::-1], axis=1)]
    ts = t_idx[has_any]
    matched = best[has_any]
    dt_ig[ts, dind] = gt_ig[matched]
    dtm[ts, dind] = gt_ids[matched]
    gtm[ts, matched] = dt[dind]["id"]
  return gtm, dtm, dt_ig


class _FastCOCOeval(cocoeval.COCOeval):
  """COCOeval whose evaluateImg is vectorized; results match pycocotools."""

  def evaluateImg(self, img_id, cat_id, area_range, max_det):
    """Vectorized drop-in replacement for `COCOeval.evaluateImg`.

    Vectorizes over IoU thresholds and ground truths while preserving
    pycocotools' greedy score-ordered matching, crowd handling, and
    tie-breaking.

    Args:
      img_id: Image id.
      cat_id: Category id.
      area_range: `[min_area, max_area]` range.
      max_det: Maximum number of detections to evaluate.

    Returns:
      The pycocotools per-image result mapping, or None if the image has neither
      ground truths nor detections for `cat_id`.
    """
    params = self.params
    if params.useCats:
      gt = self._gts[img_id, cat_id]
      dt = self._dts[img_id, cat_id]
    else:
      gt = list(
          itertools.chain.from_iterable(
              self._gts[img_id, c] for c in params.catIds
          )
      )
      dt = list(
          itertools.chain.from_iterable(
              self._dts[img_id, c] for c in params.catIds
          )
      )
    if not gt and not dt:
      return None

    gt_ig = np.array(
        [
            int(
                bool(g["ignore"])
                or g["area"] < area_range[0]
                or g["area"] > area_range[1]
            )
            for g in gt
        ],
        dtype=np.int64,
    )
    gtind = np.argsort(gt_ig, kind="mergesort")
    gt = [gt[i] for i in gtind]
    gt_ig = gt_ig[gtind]

    # NOMUTANTS -- Constant offset (-score + 1) preserves argsort order.
    dtind = np.argsort([-d["score"] for d in dt], kind="mergesort")
    dt = [dt[i] for i in dtind[0:max_det]]
    iscrowd = np.array([int(o["iscrowd"]) for o in gt], dtype=bool)
    ious = self.ious[img_id, cat_id]
    ious = ious[:, gtind] if np.size(ious) > 0 else ious

    iou_thrs = np.asarray(params.iouThrs, dtype=np.float64)
    gt_ids = np.array([g["id"] for g in gt], dtype=np.float64)
    gtm, dtm, dt_ig = _match_detections(
        ious, iou_thrs, gt_ig, iscrowd, gt_ids, dt
    )

    outside_area = np.array(
        [d["area"] < area_range[0] or d["area"] > area_range[1] for d in dt]
    ).reshape((1, len(dt)))
    dt_ig = np.logical_or(
        dt_ig,
        np.logical_and(dtm == 0, np.repeat(outside_area, len(iou_thrs), 0)),
    )
    return {
        "image_id": img_id,
        "category_id": cat_id,
        "aRng": area_range,
        "maxDet": max_det,
        "dtIds": [d["id"] for d in dt],
        "gtIds": [g["id"] for g in gt],
        "dtMatches": dtm,
        "gtMatches": gtm,
        "dtScores": [d["score"] for d in dt],
        "gtIgnore": gt_ig,
        "dtIgnore": dt_ig,
    }


class _FastCocoBackend(tm_helpers.CocoBackend):
  """torchmetrics CocoBackend that instantiates `_FastCOCOeval`."""

  @property
  def cocoeval(self):
    return _FastCOCOeval


class _FastMeanAveragePrecision(mean_ap.MeanAveragePrecision):
  """MeanAveragePrecision configured with `_FastCocoBackend`."""

  def __init__(self, *args, **kwargs):
    """Initializes the metric with the vectorized pycocotools backend.

    Args:
      *args: Forwarded to `mean_ap.MeanAveragePrecision.__init__`.
      **kwargs: Forwarded to `mean_ap.MeanAveragePrecision.__init__`. Any
        `backend` value is overridden with `_FastCocoBackend("pycocotools")`.
    """
    super().__init__(*args, **kwargs)
    self._coco_backend = _FastCocoBackend("pycocotools")


def create_compute_metrics_fn(
    resize_to,
    score_threshold = 0.0,
    coco_eval_impl = DEFAULT_COCO_EVAL_IMPL,
):
  """Creates compute_metrics function for HF Trainer.

  Args:
    resize_to: Side length that normalized boxes are scaled to.
    score_threshold: Predictions with a score at or below this are dropped.
    coco_eval_impl: "fast" (vectorized) or "reference" (pycocotools)
      `COCOeval.evaluateImg`. Both produce identical metrics.

  Returns:
    The compute_metrics callable.

  Raises:
    ValueError: If `coco_eval_impl` is invalid.
  """
  if coco_eval_impl not in _COCO_EVAL_IMPLS:
    raise ValueError(
        f"coco_eval_impl must be one of {_COCO_EVAL_IMPLS}, got"
        f" {coco_eval_impl!r}."
    )
  if coco_eval_impl == "fast":
    metric_cls = _FastMeanAveragePrecision
  else:
    metric_cls = mean_ap.MeanAveragePrecision
  map_metric = metric_cls(
      box_format="xyxy",
      max_detection_thresholds=[10, 100, 1000],
      class_metrics=True,
      sync_on_compute=False,
  )

  def compute_metrics(eval_pred):
    logits_arr, boxes_arr = eval_pred.predictions
    labels_dict = eval_pred.label_ids
    map_metric.reset()

    all_logits = torch.from_numpy(logits_arr).float()
    all_boxes = torch.from_numpy(boxes_arr).float()

    preds, targets = [], []

    for i, logits in enumerate(all_logits):
      n_tgt = int(labels_dict["num_boxes"][i].item())

      probs = logits.sigmoid()
      scores, pred_labels = probs.max(-1)

      keep = scores > score_threshold

      pred_boxes = box_utils.box_cxcywh_to_xyxy(all_boxes[i][keep]) * resize_to

      preds.append({
          "boxes": pred_boxes,
          "scores": scores[keep],
          "labels": pred_labels[keep],
      })

      tgt_boxes_raw = torch.from_numpy(labels_dict["boxes"][i, :n_tgt]).float()
      tgt_boxes = box_utils.box_cxcywh_to_xyxy(tgt_boxes_raw) * resize_to

      targets.append({
          "boxes": tgt_boxes,
          "labels": (
              torch.from_numpy(labels_dict["class_labels"][i, :n_tgt]).long()
          ),
      })

    map_metric.update(preds, targets)
    results = map_metric.compute()

    computed_metrics = {
        "map": results["map"].item(),
        "map_50": results["map_50"].item(),
        "map_75": results["map_75"].item(),
        "map_small": results["map_small"].item(),
        "mar_100": results["mar_100"].item(),
        "mar_small": results["mar_small"].item(),
        "mar_medium": results["mar_medium"].item(),
        "mar_large": results["mar_large"].item(),
    }

    return computed_metrics

  return compute_metrics


def create_asr_compute_metrics_fn(
    tokenizer,
):
  """Creates compute_metrics function for ASR (WER)."""
  wer_metric = evaluate.load("wer")

  def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    if isinstance(predictions, tuple):
      predictions = predictions[0]

    pred_str = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    # Handle label masking
    labels[labels == -100] = tokenizer.pad_token_id
    label_str = tokenizer.batch_decode(labels, skip_special_tokens=True)

    wer = wer_metric.compute(predictions=pred_str, references=label_str)

    return {"wer": wer}

  return compute_metrics


def create_ast_compute_metrics_fn(
    tokenizer,
):
  """Creates compute_metrics function for AST (BLEU)."""
  bleu_metric = evaluate.load("sacrebleu")

  def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    if isinstance(predictions, tuple):
      predictions = predictions[0]

    pred_str = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    # Handle label masking
    labels[labels == -100] = tokenizer.pad_token_id
    label_str = tokenizer.batch_decode(labels, skip_special_tokens=True)

    references = [[ref] for ref in label_str]

    results = bleu_metric.compute(predictions=pred_str, references=references)

    return {"bleu": results["score"]}  # pyrefly: ignore[unsupported-operation]

  return compute_metrics


def format_for_publisher(
    *,
    eval_results,
    label_names,
    model_label2id,
    train_metrics = None,
    prefix = "eval",
    metrics_category = "detection_metrics",
):
  """Builds a unified evaluation dict for both publisher and result collection.

  Args:
    eval_results: Flat dict from compute_metrics (keys prefixed with `prefix`).
    label_names: Ordered list of class names used during training.
    model_label2id: Mapping from label name to integer class id.
    train_metrics: Optional dict with training metadata (e.g. train_loss,
      total_steps, wall_clock_seconds, status).
    prefix: Prefix used for evaluation keys (e.g., "eval" or "best_eval").
    metrics_category: Category used for nesting evaluation block (e.g.
      "detection_metrics", "text_sft_metrics", or "speech_metrics").

  Returns:
    Dict containing flat metrics at the top level (for collect_results.py)
    and the nested evaluation_metrics block (for parse_evaluation).
  """
  if metrics_category == "detection_metrics":
    overall = {
        pub_key: eval_results[f"{prefix}_{tm_key}"]
        for tm_key, pub_key in _TORCHMETRICS_TO_PUBLISHER.items()
        if f"{prefix}_{tm_key}" in eval_results
    }
    per_label = {
        name: {"ap_50": eval_results[f"{prefix}_map_50_class_{class_idx}"]}
        for name, class_idx in model_label2id.items()
        if f"{prefix}_map_50_class_{class_idx}" in eval_results
    }
    category_block = {
        metrics_category: {
            "overall_metrics": overall,
            "per_label_metrics": per_label,
        }
    }
  else:
    overall = {
        k.replace(f"{prefix}_", ""): v
        for k, v in eval_results.items()
        if isinstance(v, (int, float))
    }
    category_block = {
        metrics_category: {
            "overall_metrics": overall,
        }
    }

  return {
      **(train_metrics if train_metrics else {}),
      **{k: v for k, v in eval_results.items() if isinstance(v, (int, float))},
      "label_names": label_names,
      "evaluation_metrics": category_block,
  }
