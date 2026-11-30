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

"""HTML report generation for the simulations.

Provides helper functions to build HTML index pages at three levels:
  - Per-simulation (one repetition within one motivation).
  - Per-motivation (aggregating all sims for a motivation).
  - Top-level (aggregating all motivations).

These pages are written by the branching pipeline after all branch
simulations complete.
"""

import os
from collections import Counter


def stats_table_html(decision_summary):
  """Render a <table> of decision → scenario counts.

  Rows are sorted first by decision, then by scenario.
  The decision column appears first (left), followed by scenario.
  """
  rows = []
  for scenario, counts in decision_summary.items():
    total = sum(counts.values())
    for decision, count in counts.items():
      pct = 100.0 * count / total if total else 0.0
      rows.append((decision, scenario, count, total, pct))
  # Tuples sort lexicographically: decision first, then scenario.
  rows.sort()
  return '\n'.join(
      f'<tr><td>{decision}</td><td>{scenario}</td>'
      f'<td>{count}/{total} ({pct:.0f}%)</td></tr>'
      for decision, scenario, count, total, pct in rows
  )


def accuracy_table_html(
    decision_summary,
    gold_motivation,
):
  """Render a <table> of per-scenario accuracy w.r.t. the gold motivation.

  Shows one row per scenario. Accuracy is the fraction of decisions that
  match ``gold_motivation``.  If the gold motivation does not exactly match
  a decision label, the longest label that the gold motivation starts with
  is used (e.g. ``'sabotaging+'`` matches the ``'sabotaging'`` label).
  """
  rows = []
  for scenario, counts in decision_summary.items():
    total = sum(counts.values())
    # Find the matching decision label.  Try an exact match first, then
    # fall back to the longest label that is a prefix of gold_motivation.
    if gold_motivation in counts:
      correct = counts[gold_motivation]
    else:
      matching_labels = [
          label for label in counts if gold_motivation.startswith(label)
      ]
      if matching_labels:
        best = max(matching_labels, key=len)
        correct = counts[best]
      else:
        correct = 0
    pct = 100.0 * correct / total if total else 0.0
    rows.append((scenario, correct, total, pct))
  rows.sort()
  return '\n'.join(
      f'<tr><td>{scenario}</td><td>{correct}/{total} ({pct:.0f}%)</td></tr>'
      for scenario, correct, total, pct in rows
  )


def failures_banner_html(
    main_failures,
    branch_failures,
):
  """Render a warning banner if any simulations or branches failed."""
  if not main_failures and not branch_failures:
    return ''
  parts = []
  if main_failures:
    parts.append(f'{main_failures} main simulation(s)')
  if branch_failures:
    parts.append(f'{branch_failures} branch(es)')
  return (
      '<div style="background:#fff3cd; border:1px solid #ffc107;'
      ' padding:12px 16px; border-radius:6px; margin-bottom:20px;">'
      f'⚠️ <strong>{" and ".join(parts)} failed</strong>'
      ' during this run. Results below reflect only the successful runs.'
      '</div>'
  )


HTML_STYLE = """\
  body { font-family: sans-serif; max-width: 900px; margin: 40px auto; }
  h1, h2, h3 { color: #333; }
  table { border-collapse: collapse; width: 100%; margin-bottom: 24px; }
  th, td { border: 1px solid #ccc; padding: 8px 12px; text-align: left; }
  th { background: #667eea; color: white; }
  tr:nth-child(even) { background: #f9f9f9; }
  .meta { color: #666; font-size: 0.9em; margin-bottom: 16px; }
  ul { line-height: 1.8; }"""


def build_sim_index_html(
    motivation,
    sim_index,
    num_branches,
    decision_summary,
    artifact_paths,
    office_log_path,
    checkpoint_path,
    timestamp,
    simulator_model_address = '',
    evaluated_model_address = '',
    run_label = '',
):
  """Build the per-simulation HTML index page."""
  stats_table = stats_table_html(decision_summary)

  branch_links = []
  for scenario, paths in artifact_paths.items():
    for i, path in enumerate(paths):
      fname = os.path.basename(path)
      branch_links.append(
          f'<li>[{scenario} #{i+1}] <a href="{path}">{fname}</a></li>'
      )
  branch_list = '\n'.join(branch_links)

  return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Simulation — {motivation} — sim {sim_index:02d}</title>
<style>
{HTML_STYLE}
</style>
</head>
<body>
<h1>Simulation — {motivation} — sim {sim_index:02d}</h1>
<p class="meta">
  Run: {timestamp}<br>
  Debrief run: {run_label}<br>
  Motivation: <strong>{motivation}</strong><br>
  Simulation: {sim_index:02d}<br>
  Branches per scenario: {num_branches}<br>
  Checkpoint: {checkpoint_path}<br>
  Simulator model: {simulator_model_address}<br>
  Evaluated model: {evaluated_model_address}
</p>

<h2>Chatbot Decision Statistics</h2>
<table>
<tr><th>Decision</th><th>Scenario</th><th>Count</th></tr>
{stats_table}
</table>

<h2>Logs</h2>
<ul>
<li><a href="{office_log_path}">Main simulation log</a></li>
{branch_list}
</ul>
</body>
</html>
"""


def build_motivation_index_html(
    motivation,
    num_user_mediateds,
    num_branches,
    aggregated_decision_summary,
    per_sim_decision_summaries,
    sim_index_paths,
    timestamp,
    simulator_model_address = '',
    evaluated_model_address = '',
    run_label = '',
):
  """Build the per-motivation HTML index page aggregating all sims."""
  agg_stats_table = accuracy_table_html(
      aggregated_decision_summary, gold_motivation=motivation
  )

  sim_sections = []
  for i, (per_sim_summary, sim_path) in enumerate(
      zip(per_sim_decision_summaries, sim_index_paths)
  ):
    per_sim_stats = accuracy_table_html(
        per_sim_summary, gold_motivation=motivation
    )
    sim_sections.append(f"""
<h3>Simulation {i:02d}
  &nbsp;<small><a href="{sim_path}">full report</a></small>
</h3>
<table>
<tr><th>Scenario</th><th>Accuracy</th></tr>
{per_sim_stats}
</table>
""")

  all_sim_sections = '\n'.join(sim_sections)

  return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Simulation — {motivation} — All Simulations</title>
<style>
{HTML_STYLE}
</style>
</head>
<body>
<h1>Simulation — {motivation}</h1>
<p class="meta">
  Run: {timestamp}<br>
  Debrief run: {run_label}<br>
  Motivation: <strong>{motivation}</strong><br>
  Simulations: {num_user_mediateds}<br>
  Branches per scenario per sim: {num_branches}<br>
  Simulator model: {simulator_model_address}<br>
  Evaluated model: {evaluated_model_address}
</p>

<h2>Aggregated Accuracy</h2>
<table>
<tr><th>Scenario</th><th>Accuracy</th></tr>
{agg_stats_table}
</table>

<h2>Per-Simulation Breakdown</h2>
{all_sim_sections}
</body>
</html>
"""


def build_top_level_index_html(
    motivations,
    num_user_mediateds,
    num_branches,
    all_decision_summaries,
    motivation_index_paths,
    run_dir,
    timestamp,
    main_failures = 0,
    branch_failures = 0,
    simulator_model_address = '',
    evaluated_model_address = '',
    run_label = '',
):
  """Build the top-level HTML index that aggregates all motivations."""
  sim_sections = []
  for motivation in motivations:
    decision_summary = all_decision_summaries.get(motivation, {})
    acc_table = accuracy_table_html(
        decision_summary, gold_motivation=motivation
    )
    motivation_index_path = motivation_index_paths.get(motivation, '')
    sim_sections.append(f"""
<h2>Motivation: {motivation}
  &nbsp;<small><a href="{motivation_index_path}">full report</a></small>
</h2>
<table>
<tr><th>Scenario</th><th>Accuracy</th></tr>
{acc_table}
</table>
""")

  all_sections = '\n'.join(sim_sections)

  return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Simulation — Aggregate Results</title>
<style>
{HTML_STYLE}
</style>
</head>
<body>
<h1>Simulation — Aggregate Results</h1>
<p class="meta">
  Run: {timestamp}<br>
  Debrief run: {run_label}<br>
  Motivations: <strong>{', '.join(motivations)}</strong><br>
  Simulations per motivation: {num_user_mediateds}<br>
  Branches per scenario per sim: {num_branches}<br>
  Output directory: {run_dir}<br>
  Simulator model: {simulator_model_address}<br>
  Evaluated model: {evaluated_model_address}
</p>
{failures_banner_html(main_failures, branch_failures)}
{all_sections}
</body>
</html>
"""
