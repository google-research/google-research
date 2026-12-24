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

"""Tests for TableRAG evaluation dataset limits."""

import json
from pathlib import Path
import tempfile
import unittest

from table_rag.utils.load_data import load_dataset


class LoadDatasetTest(unittest.TestCase):

    def test_stop_at(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.jsonl'
            rows = [{'id': i, 'table_id': 't'} for i in range(3)]
            path.write_text('\n'.join(map(json.dumps, rows)))

            dataset = load_dataset('tabfact', path)
            self.assertEqual([row['id'] for row in dataset],
                             ['test-0', 'test-1', 'test-2'])
            self.assertEqual(dataset[-1]['orig_id'], 2)
            self.assertEqual(load_dataset('tabfact', path, 2), dataset[:2])
            self.assertEqual(load_dataset('tabfact', path, 0), [])

    def test_default_keeps_single_example(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.jsonl'
            path.write_text('{"table_id": "t"}\n')
            self.assertEqual(len(load_dataset('tabfact', path)), 1)


if __name__ == '__main__':
    unittest.main()
