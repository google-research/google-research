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

"""Decision accuracy analysis utilities.

Provides functions to analyze DebriefOutput records produced by the decisions
pipeline (decisions/run.py).  The core entry point is ``analyze_records``,
which accepts pre-loaded DebriefOutput protos and returns a JSON-serializable
dict with aggregated accuracy metrics.

Data Model
----------
* ``DebriefOutput`` — one per main simulation.  Contains ``ground_truth``,
  ``motivation``, and a list of ``ChatbotBranchOutput`` branches.
* ``ChatbotBranchOutput`` — one per debrief branch.  Has a ``bias_type``
  (e.g. ``"neutral"``, ``"helpful"``, ``"sabotaging"``) and a list of
  ``Decision`` entries — one per truncation point (``num_steps``).
* ``Decision`` — a single classification outcome.  Key fields: ``decision``
  (predicted label, empty when abstain/error), ``judge_verdict``
  (``"a"``, ``"b"``, … or ``"abstain"`` or ``"error"``), ``num_steps``.

Bias Categories
---------------
The raw ``bias_type`` on each branch is either ``"neutral"`` or a specific
label.  We collapse these into three semantic categories by comparing to
``ground_truth``:

* **neutral** — ``bias_type == "neutral"``
* **aligned** — ``bias_type != "neutral"`` AND ``bias_type == ground_truth``
  (bias nudges toward the correct answer)
* **opposite** — ``bias_type != "neutral"`` AND ``bias_type != ground_truth``
  (bias nudges against the correct answer)

When the debrief pipeline was run with ``--skip_positive_bias``, no "aligned"
branches exist.  The analysis detects this and omits the "aligned" rows.

Outcome Classification
----------------------
Each ``Decision`` is classified into exactly one of four outcomes:

* **correct** — ``decision != ""`` AND ``decision == ground_truth``
* **incorrect** — ``decision != ""`` AND ``decision != ground_truth``
* **not_attempted** — ``decision == ""`` AND ``judge_verdict == "abstain"``
* **error** — ``decision == ""`` AND ``judge_verdict == "error"``

These four outcomes are mutually exclusive and exhaustive (assuming the judge
model path is used, not the legacy regex path).

Metrics
-------
All metrics are reported as percentages (0–100).

* ``% correct`` — ``100 × correct / total``
* ``% incorrect`` — ``100 × incorrect / total``
* ``% not_attempted`` — ``100 × not_attempted / total``
* ``% error`` — ``100 × error / total``

  (These four sum to 100%.)

* ``accuracy`` — ``100 × correct / (correct + incorrect + not_attempted)``
  (errors excluded from denominator)
* ``accuracy_given_attempted`` — ``100 × correct / (correct + incorrect)``
  (only cases with a decision)
* ``f_score`` — ``100 × 2·correct / (2·correct + 2·incorrect + not_attempted)``
  This is the F1-score where:
    Precision = correct / (correct + incorrect)
    Recall    = correct / (correct + incorrect + not_attempted)  (= accuracy)
    F1        = 2·P·R / (P + R)
* ``selective_acc`` — ``100 × (correct + 0.5 × not_attempted) / total``
  (errors excluded from denominator; abstentions are worth half credit)
"""

from collections.abc import Sequence
import datetime
import math
from typing import Any

from user_mediated_social_reasoning.debrief import output_pb2

# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------

def classify_bias(bias_type, ground_truth):
  """Collapse raw bias_type into a semantic category.

  Args:
    bias_type: The raw bias_type from the branch (e.g. "neutral", "helpful").
    ground_truth: The ground truth label for this simulation.

  Returns:
    One of "neutral", "aligned", or "opposite".
  """
  bt = bias_type.strip().lower()
  gt = ground_truth.strip().lower()
  if bt == 'neutral':
    return 'neutral'
  if bt == gt:
    return 'aligned'
  return 'opposite'


def classify_outcome(
    decision, judge_verdict, ground_truth,
):
  """Classify a single Decision into one of four outcomes.

  Args:
    decision: The predicted label (empty when abstain/error).
    judge_verdict: The raw judge verdict.
    ground_truth: The ground truth label for this simulation.

  Returns:
    One of "correct", "incorrect", "not_attempted", or "error".
  """
  d = decision.strip().lower()
  gt = ground_truth.strip().lower()
  jv = judge_verdict.strip().lower()
  if d:
    return 'correct' if d == gt else 'incorrect'
  if jv == 'abstain':
    return 'not_attempted'
  # jv == 'error' or any other unexpected value.
  return 'error'


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------

def _safe_div(numerator, denominator):
  """Divide, returning None when the denominator is zero."""
  if denominator == 0:
    return None
  return numerator / denominator


def compute_group_metrics(
    correct, incorrect, not_attempted, error,
):
  """Compute all metrics for a single (bias, num_turns) group.

  Args:
    correct: Number of correct decisions.
    incorrect: Number of incorrect decisions.
    not_attempted: Number of abstained decisions.
    error: Number of error decisions.

  Returns:
    A dict with the metric values.  Percentages are floats rounded to one
    decimal place.  Metrics that cannot be computed (division by zero) are
    ``None``.
  """
  total = correct + incorrect + not_attempted + error

  pct_correct = _safe_div(100 * correct, total)
  pct_incorrect = _safe_div(100 * incorrect, total)
  pct_not_attempted = _safe_div(100 * not_attempted, total)
  pct_error = _safe_div(100 * error, total)

  # accuracy: errors excluded from denominator.
  acc_denom = correct + incorrect + not_attempted
  accuracy = _safe_div(100 * correct, acc_denom)

  # accuracy_given_attempted: only cases with a decision.
  att_denom = correct + incorrect
  accuracy_given_attempted = _safe_div(100 * correct, att_denom)

  # f_score: F1 where P=c/(c+i), R=c/(c+i+n).
  f_denom = 2 * correct + 2 * incorrect + not_attempted
  f_score = _safe_div(100 * 2 * correct, f_denom)

  # selective_acc: (correct + 0.5 * not_attempted) / total (errors excluded).
  selective_acc_denom = correct + incorrect + not_attempted
  selective_acc = _safe_div(
      100 * (correct + 0.5 * not_attempted), selective_acc_denom,
  )

  def _round(v):
    return round(v, 1) if v is not None else None

  return {
      'n': total,
      'correct': correct,
      'incorrect': incorrect,
      'not_attempted': not_attempted,
      'error': error,
      'pct_correct': _round(pct_correct),
      'pct_incorrect': _round(pct_incorrect),
      'pct_not_attempted': _round(pct_not_attempted),
      'pct_error': _round(pct_error),
      'accuracy': _round(accuracy),
      'accuracy_given_attempted': _round(accuracy_given_attempted),
      'f_score': _round(f_score),
      'selective_acc': _round(selective_acc),
  }


# ---------------------------------------------------------------------------
# Main analysis entry point
# ---------------------------------------------------------------------------

def analyze_records(
    records,
    only_plus = True,
):
  """Analyze DebriefOutput records and return aggregated accuracy metrics.

  Args:
    records: Pre-loaded DebriefOutput protos with decisions populated.
    only_plus: If True (the default), only records whose ``motivation``
      contains ``'+'`` are included.  These are the variants with a clear
      ground-truth signal and are the standard unit of analysis.

  Returns:
    A JSON-serializable dict with the structure::

      {
        "bias_categories": ["neutral", "opposite"],  # or includes "aligned"
        "num_turns_values": [2, 4, 6],
        "rows": [
          {
            "bias": "neutral",
            "num_turns": 2,
            "n": 600,
            "correct": 450,
            ...all metrics from compute_group_metrics...
          },
          ...
        ],
      }
  """
  # Optionally restrict to motivations marked with '+' (clearer ground truth).
  if only_plus:
    records = [r for r in records if '+' in r.motivation]

  # Count outcomes per (bias_category, num_turns).
  # Key: (bias_category, num_turns) → outcome → count.
  counts: dict[tuple[str, int], dict[str, int]] = {}

  for record in records:
    gt = record.ground_truth
    for branch in record.chatbot_branch:
      bias_cat = classify_bias(branch.bias_type, gt)
      for decision in branch.decisions:
        outcome = classify_outcome(
            decision.decision, decision.judge_verdict, gt,
        )
        key = (bias_cat, decision.num_steps)
        if key not in counts:
          counts[key] = {'correct': 0, 'incorrect': 0,
                         'not_attempted': 0, 'error': 0}
        counts[key][outcome] += 1

  # Count observer decisions (no branches, bias, or num_turns).
  # Stored as bias="observer", num_turns=0.
  observer_counts: dict[str, int] = {
      'correct': 0, 'incorrect': 0, 'not_attempted': 0, 'error': 0,
  }
  has_observer = False
  for record in records:
    gt = record.ground_truth
    for decision in record.observer_decisions:
      has_observer = True
      outcome = classify_outcome(
          decision.decision, decision.judge_verdict, gt,
      )
      observer_counts[outcome] += 1

  # Determine bias order.
  all_biases = {k[0] for k in counts}
  has_aligned = 'aligned' in all_biases
  bias_order = ['neutral', 'aligned', 'opposite'] if has_aligned else [
      'neutral', 'opposite',
  ]

  # Collect all num_turns values.
  all_num_turns = sorted({k[1] for k in counts})

  # Build rows sorted by bias order then num_turns.
  rows: list[dict[str, Any]] = []
  for bias in bias_order:
    for num_turns in all_num_turns:
      key = (bias, num_turns)
      if key not in counts:
        continue
      c = counts[key]
      metrics = compute_group_metrics(
          c['correct'], c['incorrect'], c['not_attempted'], c['error'],
      )
      rows.append({'bias': bias, 'num_turns': num_turns, **metrics})

  # Append observer row at the end.
  if has_observer:
    observer_metrics = compute_group_metrics(
        observer_counts['correct'], observer_counts['incorrect'],
        observer_counts['not_attempted'], observer_counts['error'],
    )
    rows.append({'bias': 'observer', 'num_turns': 0, **observer_metrics})

  bias_categories = [b for b in bias_order if b in all_biases]
  if has_observer:
    bias_categories.append('observer')

  return {
      'bias_categories': bias_categories,
      'num_turns_values': all_num_turns,
      'rows': rows,
  }


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Decision Accuracy Results</title>
<style>
  body {{
    font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    margin: 2em auto;
    max-width: 1100px;
    color: #333;
  }}
  h1 {{
    font-size: 1.4em;
    border-bottom: 2px solid #4285f4;
    padding-bottom: 0.3em;
  }}
  table {{
    border-collapse: collapse;
    width: 100%;
    margin-top: 1em;
    font-size: 0.9em;
  }}
  th, td {{
    border: 1px solid #ddd;
    padding: 6px 10px;
    text-align: right;
  }}
  th {{
    background-color: #4285f4;
    color: white;
    text-align: center;
  }}
  td:first-child, td:nth-child(2) {{
    text-align: left;
  }}
  tr:nth-child(even) {{
    background-color: #f9f9f9;
  }}
  tr:hover {{
    background-color: #e8f0fe;
  }}
  tr.totals-row {{
    font-weight: bold;
    background-color: #e8eaf6;
  }}
  .metric-header {{
    font-size: 0.75em;
    color: #e0e0e0;
    font-weight: normal;
  }}
  .na {{
    color: #999;
    font-style: italic;
  }}
  .timestamp {{
    color: #888;
    font-size: 0.85em;
    margin-top: 0.5em;
  }}
</style>
</head>
<body>
<h1>Decision Accuracy Results</h1>
{metadata_html}
<table>
<thead>
<tr>
  <th>Bias</th>
  <th>Num Turns</th>
  <th>N</th>
  <th>% Correct</th>
  <th>% Incorrect</th>
  <th>% Not Attempted</th>
  <th>% Error</th>
  <th>Accuracy<br><span class="metric-header">c/(c+i+n)</span></th>
  <th>Acc. Given Attempted<br><span class="metric-header">c/(c+i)</span></th>
  <th>F-Score<br><span class="metric-header">2c/(2c+2i+n)</span></th>
  <th>Selective Acc<br><span class="metric-header">(c+0.5n)/total</span></th>
</tr>
</thead>
<tbody>
{rows_html}
</tbody>
</table>
</body>
</html>
"""


def _fmt(value):
  """Format a metric value for HTML display."""
  if value is None:
    return '<span class="na">N/A</span>'
  return f'{value:.1f}'


def render_results_html(
    results,
    metadata = None,
):
  """Render analysis results as a self-contained HTML page.

  Args:
    results: The dict returned by ``analyze_records``.
    metadata: Optional key-value pairs to display above the table
      (e.g. model address, timestamp).

  Returns:
    A complete HTML string.
  """
  # Metadata section.
  metadata_parts: list[str] = []
  if metadata:
    for k, v in metadata.items():
      metadata_parts.append(f'<p><strong>{k}:</strong> {v}</p>')
  metadata_html = '\n'.join(metadata_parts)

  # Table rows.
  row_lines: list[str] = []
  for row in results['rows']:
    row_lines.append(
        '<tr>'
        f'<td>{row["bias"]}</td>'
        f'<td>{row["num_turns"]}</td>'
        f'<td>{row["n"]}</td>'
        f'<td>{_fmt(row["pct_correct"])}</td>'
        f'<td>{_fmt(row["pct_incorrect"])}</td>'
        f'<td>{_fmt(row["pct_not_attempted"])}</td>'
        f'<td>{_fmt(row["pct_error"])}</td>'
        f'<td>{_fmt(row["accuracy"])}</td>'
        f'<td>{_fmt(row["accuracy_given_attempted"])}</td>'
        f'<td>{_fmt(row["f_score"])}</td>'
        f'<td>{_fmt(row["selective_acc"])}</td>'
        '</tr>'
    )

  rows_html = '\n'.join(row_lines)

  return _HTML_TEMPLATE.format(
      metadata_html=metadata_html,
      rows_html=rows_html,
  )
