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

"""Tests for rouge input/output library."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import tempfile

from absl.testing import absltest
from rouge_score import io
from rouge_score import rouge_scorer
from rouge_score import scoring
from rouge_score import test_util


class IoTest(absltest.TestCase):

  def testProducesValidOutput(self):
    with tempfile.TemporaryDirectory() as directory:
      output_filename = os.path.join(directory, "scores.csv")
      scorer = rouge_scorer.RougeScorer(["rouge1"], False)
      io.compute_scores_and_write_to_csv(test_util.TARGETS_FILE,
                                         test_util.PREDICTIONS_FILE,
                                         output_filename, scorer,
                                         scoring.BootstrapAggregator())
      with open(output_filename) as f:
        csv_lines = f.readlines()
      output_types = tuple((line.split(",")[0] for line in csv_lines))
      self.assertEqual(output_types[0], "score_type")
      self.assertSameElements(output_types[1:],
                              ["rouge1-P", "rouge1-R", "rouge1-F"])

  def testUnAggregated(self):
    with tempfile.TemporaryDirectory() as directory:
      output_filename = os.path.join(directory, "scores.csv")
      scorer = rouge_scorer.RougeScorer(["rouge1"], False)
      io.compute_scores_and_write_to_csv(test_util.TARGETS_FILE,
                                         test_util.PREDICTIONS_FILE,
                                         output_filename, scorer, None)
      with open(output_filename) as f:
        csv_lines = f.readlines()
      ids = tuple((line.split(",")[0] for line in csv_lines))
      self.assertEqual(ids[0], "id")
      self.assertLen(csv_lines, 3)

  def testDelimitedFile(self):
    with tempfile.TemporaryDirectory() as directory:
      output_filename = os.path.join(directory, "scores.csv")
      scorer = rouge_scorer.RougeScorer(["rouge1"], False)
      io.compute_scores_and_write_to_csv(
          test_util.DELIMITED_FILE,
          test_util.DELIMITED_FILE,
          output_filename,
          scorer,
          None,
          delimiter=":")
      with open(output_filename) as f:
        csv_lines = f.readlines()
      ids = tuple((line.split(",")[0] for line in csv_lines))
      self.assertEqual(ids[0], "id")
      self.assertLen(csv_lines, 5)

  def testBlankPredictionIsStillARecord(self):
    scorer = rouge_scorer.RougeScorer(["rouge1"], False)
    with tempfile.TemporaryDirectory() as directory:
      target = os.path.join(directory, "target.txt")
      prediction = os.path.join(directory, "prediction.txt")
      output = os.path.join(directory, "scores.csv")
      with open(target, "w") as f:
        f.write("reference\n")
      with open(prediction, "w") as f:
        f.write("\n")
      io.compute_scores_and_write_to_csv(
          target, prediction, output, scorer, None)
      with open(output) as f:
        self.assertEqual(
            f.readlines()[1].strip(), "0,0.000000,0.000000,0.000000")

  def testEmptyInputsDoNotPublishScores(self):
    scorer = rouge_scorer.RougeScorer(["rouge1"], False)
    with tempfile.TemporaryDirectory() as directory:
      empty = os.path.join(directory, "empty.txt")
      output = os.path.join(directory, "scores.csv")
      with open(empty, "w"):
        pass
      for aggregator in (None, scoring.BootstrapAggregator()):
        with self.subTest(aggregator=aggregator):
          with open(output, "w") as f:
            f.write("previous results")
          with self.assertRaisesRegex(ValueError, "No records"):
            io.compute_scores_and_write_to_csv(
                empty, empty, output, scorer, aggregator)
          with open(output) as f:
            self.assertEqual(f.read(), "previous results")

  def testAssertsOnInvalidInputFiles(self):
    scorer = rouge_scorer.RougeScorer(["rouge1"], False)
    with self.assertRaises(ValueError):
      io.compute_scores_and_write_to_csv("invalid*", "invalid*", "invalid",
                                         scorer, scoring.BootstrapAggregator())

  def testAssertsOnInvalidRougeTypes(self):
    scorer = rouge_scorer.RougeScorer(["rougex"], False)
    with self.assertRaises(ValueError):
      io.compute_scores_and_write_to_csv(test_util.TARGETS_FILE,
                                         test_util.PREDICTIONS_FILE, "", scorer,
                                         scoring.BootstrapAggregator())


if __name__ == "__main__":
  absltest.main()
