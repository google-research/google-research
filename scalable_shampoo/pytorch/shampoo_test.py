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

"""Tests for PyTorch Shampoo optimizer."""

import unittest

import torch

from scalable_shampoo.pytorch import shampoo


class ShampooTest(unittest.TestCase):

  def test_cpu_1d_parameter_step(self):
    for graft_type in (
        shampoo.LayerwiseGrafting.ADAGRAD,
        shampoo.LayerwiseGrafting.SGD,
        shampoo.LayerwiseGrafting.NONE,
    ):
      p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
      p.grad = torch.tensor([0.1, 0.2])
      hps = shampoo.ShampooHyperParams(graft_type=graft_type)
      opt = shampoo.Shampoo([p], hyperparams=hps)
      opt.step()
      self.assertEqual(p.device.type, 'cpu')
      self.assertTrue(torch.isfinite(p).all())

  def test_cpu_2d_parameter_step_with_preconditioning(self):
    p = torch.nn.Parameter(torch.ones(4, 4))
    p.grad = torch.arange(16, dtype=torch.float32).reshape(4, 4) * 0.01
    hps = shampoo.ShampooHyperParams(
        start_preconditioning_step=1,
        preconditioning_compute_steps=1,
        statistics_compute_steps=1,
    )
    opt = shampoo.Shampoo([p], hyperparams=hps)
    opt.step()
    opt.step()
    self.assertEqual(p.device.type, 'cpu')
    self.assertTrue(torch.isfinite(p).all())


if __name__ == '__main__':
  unittest.main()
