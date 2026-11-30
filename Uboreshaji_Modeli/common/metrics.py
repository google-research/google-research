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
import json
from typing import Any, Literal

from absl import logging
from etils import epath
import evaluate
import immutabledict
import numpy as np
from pycocotools import cocoeval
import torch
from torchmetrics.detection import helpers as tm_helpers
from torchmetrics.detection import mean_ap
from torchvision import ops as tv_ops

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

DEFAULT_MAX_DETECTION_THRESHOLDS = (10, 100, 1000)
DEFAULT_COCO_EVAL_IMPL = "fast"
_COCO_EVAL_IMPLS = ("fast", "reference")

_DATASET_STATS_FILE = "dataset_stats.json"
# dataset_path is usually <dataset_root>/huggingface_dataset/<version>/ and
# dataset_stats.json lives in <dataset_root>, two levels up.
_DATASET_STATS_MAX_PARENT_LEVELS = 2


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


class _SafeSummarizeCOCOeval(cocoeval.COCOeval):
  """COCOeval that computes `stats[0]` at `params.maxDets[2]` on all builds.

  Upstream PyPI `pycocotools` (2.0.7-2.0.11) hardcodes `maxDets=100` in
  `COCOeval._summarizeDets()` for `stats[0]`, returning `-1.0` whenever `100`
  is absent from `params.maxDets`.
  """

  def summarize(self):
    """Summarizes metrics, ensuring `stats[0]` uses `params.maxDets[2]`."""
    super().summarize()
    if (
        self.params.iouType in ("bbox", "segm")
        and len(self.params.maxDets) >= 3
    ):
      area_idx = self.params.areaRngLbl.index("all")
      # Dimension of precision: [T, R, K, A, M].
      precision_slice = self.eval["precision"][:, :, :, area_idx, 2]
      valid = precision_slice[precision_slice > -1]
      self.stats[0] = float(np.mean(valid)) if valid.size else -1.0


class _FastCOCOeval(_SafeSummarizeCOCOeval):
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


class _CustomCocoBackend(tm_helpers.CocoBackend):
  """torchmetrics CocoBackend that instantiates a chosen COCOeval subclass."""

  def __init__(self, cocoeval_cls):
    super().__init__("pycocotools")
    self._cocoeval_cls = cocoeval_cls

  @property
  def cocoeval(self):
    return self._cocoeval_cls


class _CustomMeanAveragePrecision(mean_ap.MeanAveragePrecision):
  """MeanAveragePrecision configured with a custom COCOeval subclass."""

  def __init__(self, *args, cocoeval_cls, **kwargs):
    """Initializes the metric with the given pycocotools COCOeval subclass.

    Args:
      *args: Forwarded to `mean_ap.MeanAveragePrecision.__init__`.
      cocoeval_cls: `COCOeval` subclass used by the pycocotools backend.
      **kwargs: Forwarded to `mean_ap.MeanAveragePrecision.__init__`. Any
        `backend` value is overridden with `_CustomCocoBackend(cocoeval_cls)`.
    """
    super().__init__(*args, **kwargs)
    self._coco_backend = _CustomCocoBackend(cocoeval_cls)


def _top_k_per_class_indices(
    scores, labels, k
):
  """Returns sorted indices of the top-`k` detections of each class.

  Args:
    scores: `[N]` detection scores.
    labels: `[N]` detection class labels.
    k: Positive number of detections to keep per class.

  Returns:
    Kept indices in ascending order with ties preserving input order, or None if
    no class has more than `k` detections.
  """
  if scores.numel() <= k:
    return None
  scores_np = scores.detach().cpu().numpy()
  labels_np = labels.detach().cpu().numpy()
  keep = []
  trimmed = False
  for label in np.unique(labels_np):
    idx = np.nonzero(labels_np == label)[0]
    if len(idx) > k:
      order = np.argsort(-scores_np[idx], kind="mergesort")[:k]
      idx = idx[order]
      trimmed = True
    keep.append(idx)
  if not trimmed:
    return None
  return torch.from_numpy(np.sort(np.concatenate(keep)))


def _image_predictions(
    logits,
    boxes,
    *,
    resize_to,
    score_threshold,
    max_det_cap,
    nms_threshold,
):
  """Converts one image's logits and boxes into torchmetrics predictions.

  Args:
    logits: `[Q, C]` per-query class logits for one image.
    boxes: `[Q, 4]` normalized `cxcywh` predicted boxes.
    resize_to: Side length in pixels used to scale normalized boxes.
    score_threshold: Predictions with score at or below this value are dropped.
    max_det_cap: Per-class top-k detection cap
      (`max(max_detection_thresholds)`).
    nms_threshold: IoU threshold in `[0.0, 1.0]` for class-aware NMS, or `None`
      to disable NMS.

  Returns:
    Dictionary with `"boxes"`, `"scores"`, and `"labels"` tensors for the image.
  """
  probs = logits.sigmoid()
  # NOMUTANTS -- probs is 2-D [queries, classes], so dim=-1 equals dim=1.
  scores, pred_labels = probs.max(-1)
  keep = scores > score_threshold
  pred_boxes = box_utils.box_cxcywh_to_xyxy(boxes[keep]) * resize_to
  pred_scores = scores[keep]
  pred_labels = pred_labels[keep]

  if nms_threshold is not None:
    nms_keep = (
        tv_ops.batched_nms(
            boxes=pred_boxes,
            scores=pred_scores,
            idxs=pred_labels,
            iou_threshold=nms_threshold,
        )
        .sort()
        .values
    )
    pred_boxes = pred_boxes[nms_keep]
    pred_scores = pred_scores[nms_keep]
    pred_labels = pred_labels[nms_keep]

  top_k = _top_k_per_class_indices(pred_scores, pred_labels, max_det_cap)
  if top_k is not None:
    pred_boxes = pred_boxes[top_k]
    pred_scores = pred_scores[top_k]
    pred_labels = pred_labels[top_k]

  return {"boxes": pred_boxes, "scores": pred_scores, "labels": pred_labels}


def _validate_max_detection_thresholds(
    max_detection_thresholds,
):
  """Returns validated COCO maxDets as a sorted list of 3 positive ints."""
  raw = list(max_detection_thresholds)
  if len(raw) != 3 or any(
      isinstance(t, bool) or not isinstance(t, (int, np.integer)) for t in raw
  ):
    raise ValueError(
        f"max_detection_thresholds must be 3 positive integers, got {raw!r}."
    )
  thresholds = sorted(int(t) for t in raw)
  if thresholds[0] <= 0 or len(set(thresholds)) != 3:
    raise ValueError(
        "max_detection_thresholds must be 3 distinct positive integers,"
        f" got {raw!r}."
    )
  return thresholds


def _round_up_to_multiple(value, step):
  """Rounds `value` up to the next multiple of `step`."""
  return ((value + step - 1) // step) * step


# Keep in step with the phenotyping evaluation package, which keeps an
# identical copy because the two packages ship separately.
def get_detection_thresholds_for_density(max_gt):
  """Returns COCO maxDets [low, mid, high] whose `high` is at least `max_gt`.

  Args:
    max_gt: Largest number of ground-truth boxes on any single image.

  Returns:
    A 3-element maxDets sequence scaled to `max_gt`.
  """
  if max_gt > 800:
    return [100, 500, max(1500, _round_up_to_multiple(max_gt, 500))]
  if max_gt > 300:
    return [10, 100, max(500, _round_up_to_multiple(max_gt, 100))]
  if max_gt > 100:
    return [10, 100, max(200, _round_up_to_multiple(max_gt, 50))]
  return [1, 10, 100]


# Keep the dataset_stats.json reader helpers below in step with the phenotyping
# evaluation package, which keeps an identical copy because the two packages
# ship separately.
def _validate_annotation_count(value, field, path):
  if isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(
        f"Expected integer {field} in {path}, got"
        f" {type(value).__name__} ({value!r})."
    )
  if value < 0:
    raise ValueError(f"Expected non-negative {field} in {path}, got {value}.")
  return value


def _read_max_annotations_per_image(stats_path):
  """Reads the largest per-image annotation count from `dataset_stats.json`.

  Args:
    stats_path: Path to a `dataset_stats.json` file.

  Returns:
    The count from `TOTAL` or the maximum across splits, or None if
    `dataset_stats.json` has no `formats.coco` section or no usable count.

  Raises:
    OSError: If reading `stats_path` fails.
    ValueError: If `stats_path` is not valid JSON or has an unexpected shape.
  """
  path = epath.Path(stats_path)
  stats = json.loads(path.read_text())
  if not isinstance(stats, Mapping):
    raise ValueError(
        f"Expected top-level JSON object in {path}, got {type(stats).__name__}."
    )
  formats = stats.get("formats")
  if formats is None:
    logging.warning("No 'formats' section in %s; ignoring.", path)
    return None
  if not isinstance(formats, Mapping):
    raise ValueError(
        f"Expected mapping for formats in {path}, got {type(formats).__name__}."
    )
  coco_stats = formats.get("coco")
  if coco_stats is None:
    logging.warning("No formats.coco section in %s; ignoring.", path)
    return None
  if not isinstance(coco_stats, Mapping):
    raise ValueError(
        f"Expected mapping for formats.coco in {path}, got"
        f" {type(coco_stats).__name__}."
    )
  splits = coco_stats.get("splits")
  if not isinstance(splits, Mapping):
    raise ValueError(f"Missing formats.coco.splits mapping in {path}.")

  total = splits.get("TOTAL")
  if total is not None:
    if not isinstance(total, Mapping):
      raise ValueError(
          f"Expected mapping for split 'TOTAL' in {path}, got"
          f" {type(total).__name__}."
      )
    total_max = total.get("max_annotations_per_image")
    if total_max is not None:
      return _validate_annotation_count(
          total_max, "TOTAL.max_annotations_per_image", path
      )

  per_split = []
  for split_name, split in splits.items():
    if not isinstance(split, Mapping):
      raise ValueError(
          f"Expected mapping for split {split_name!r} in {path}, got"
          f" {type(split).__name__}."
      )
    count = split.get("max_annotations_per_image")
    if count is not None:
      per_split.append(
          _validate_annotation_count(
              count, f"{split_name}.max_annotations_per_image", path
          )
      )
  if not per_split:
    logging.warning(
        "No usable max_annotations_per_image count in %s; ignoring.", path
    )
    return None
  return max(per_split)


def _find_dataset_stats(dataset_path):
  """Finds `dataset_stats.json` in `dataset_path` or its parent directories.

  Searches `dataset_path` and up to two parent directory levels above it.

  Args:
    dataset_path: Dataset directory to search from.

  Returns:
    Path to the first matching `dataset_stats.json`, or None if none is found
    within two parent levels.
  """
  path = epath.Path(dataset_path)
  for _ in range(_DATASET_STATS_MAX_PARENT_LEVELS + 1):
    candidate = path / _DATASET_STATS_FILE
    if candidate.exists():
      return candidate
    path = path.parent
  return None


def thresholds_from_dataset_stats(
    dataset_path,
):
  """Returns COCO maxDets derived from a dataset's `dataset_stats.json`.

  Args:
    dataset_path: Dataset directory to search, or None.

  Returns:
    Thresholds from `get_detection_thresholds_for_density`, or None if
    `dataset_path` is unset/empty, no `dataset_stats.json` is found, or the
    file has no `formats.coco` section or no usable count.
  """
  if not dataset_path:
    return None
  stats_path = _find_dataset_stats(dataset_path)
  if stats_path is None:
    return None
  max_gt = _read_max_annotations_per_image(stats_path)
  if max_gt is None:
    return None
  return get_detection_thresholds_for_density(max_gt)


def create_compute_metrics_fn(
    resize_to,
    score_threshold = 0.0,
    max_detection_thresholds = None,
    nms_threshold = None,
    coco_eval_impl = DEFAULT_COCO_EVAL_IMPL,
):
  """Creates compute_metrics function for HF Trainer.

  Args:
    resize_to: Side length that normalized boxes are scaled to.
    score_threshold: Predictions with a score at or below this are dropped.
    max_detection_thresholds: COCO maxDets (3 values). Defaults to
      DEFAULT_MAX_DETECTION_THRESHOLDS.
    nms_threshold: If set, class-aware NMS with this IoU threshold is applied to
      each image's predictions before scoring. None disables NMS.
    coco_eval_impl: "fast" (vectorized) or "reference" (pycocotools)
      `COCOeval.evaluateImg`. Both produce identical metrics.

  Returns:
    The compute_metrics callable.

  Raises:
    ValueError: If `max_detection_thresholds`, `nms_threshold`, or
      `coco_eval_impl` is invalid.
  """
  if coco_eval_impl not in _COCO_EVAL_IMPLS:
    raise ValueError(
        f"coco_eval_impl must be one of {_COCO_EVAL_IMPLS}, got"
        f" {coco_eval_impl!r}."
    )
  if nms_threshold is not None and (
      isinstance(nms_threshold, bool)
      or not isinstance(nms_threshold, (int, float, np.floating))
      or not 0.0 <= float(nms_threshold) <= 1.0
  ):
    raise ValueError(
        f"nms_threshold must be a float in [0.0, 1.0], got {nms_threshold!r}."
    )
  resolved_nms_threshold = (
      None if nms_threshold is None else float(nms_threshold)
  )
  thresholds = _validate_max_detection_thresholds(
      DEFAULT_MAX_DETECTION_THRESHOLDS
      if max_detection_thresholds is None
      else max_detection_thresholds
  )
  max_det_cap = thresholds[-1]
  cocoeval_cls = (
      _FastCOCOeval if coco_eval_impl == "fast" else _SafeSummarizeCOCOeval
  )
  map_metric = _CustomMeanAveragePrecision(
      box_format="xyxy",
      max_detection_thresholds=thresholds,
      class_metrics=True,
      sync_on_compute=False,
      cocoeval_cls=cocoeval_cls,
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
      preds.append(
          _image_predictions(
              logits,
              all_boxes[i],
              resize_to=resize_to,
              score_threshold=score_threshold,
              max_det_cap=max_det_cap,
              nms_threshold=resolved_nms_threshold,
          )
      )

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

    metric_names = [
        "map",
        "map_50",
        "map_75",
        "map_small",
        "mar_small",
        "mar_medium",
        "mar_large",
    ]
    metric_names.extend(f"mar_{t}" for t in thresholds)
    return {name: results[name].item() for name in metric_names}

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
