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

"""Self-contained synthetic-data smoke test for Global MetNet.

Verifies model initialization, forward inference across all configured output
heads (including 5 km CORRA and radar heads via 2x upsampling and the 10 km
IMERG head), and a single optax training step on CPU using synthetic inputs.
"""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax
import tensorflow as tf

from global_metnet import config as config_lib
from global_metnet import geo_tensor
from global_metnet import model as metnet_model
from global_metnet import normalizers


def _build_small_config():
  """Builds a small CPU-friendly config preserving all default inputs/heads."""
  hps = config_lib.get_config()
  hps.dtype = 'float32'
  hps.batch_size = 2
  hps.target_features = 16
  hps.encoder_channels = [16, 16]
  hps.encoder_num_blocks = [1, 1]
  hps.encoder_crops = [1, 1]
  hps.space_to_depth_factor = 2
  hps.learning_rate = 1e-3
  hps.weight_decay = 0.0
  return hps


def _make_synthetic_batch(
    hps,
    height = 8,
    width = 8,
    seed = 0,
):
  """Generates synthetic inputs, discretized targets, and masks for all heads."""
  rng = np.random.default_rng(seed)
  batch_size = hps.batch_size

  inputs = {
      key: jnp.asarray(
          rng.standard_normal((batch_size, 1, height, width, 2)).astype(
              np.float32
          )
      )
      for key in hps.inputs
  }
  inputs['target_index'] = jnp.zeros((batch_size,), dtype=jnp.int32)
  inputs['lonlat_e6'] = jnp.zeros((batch_size, 2), dtype=jnp.int32)

  targets = {}
  masks = {}
  for head_name, head in hps.heads.items():
    scale = hps.input_resolution_km // head.resolution_km
    out_h = height * scale
    out_w = width * scale
    disc_target = jnp.asarray(
        rng.integers(
            0, head.num_bins, size=(batch_size, 1, out_h, out_w, 1)
        ).astype(np.int32)
    )
    real_target = jnp.asarray(
        rng.uniform(0.0, 5.0, size=(batch_size, 1, out_h, out_w, 1)).astype(
            np.float32
        )
    )
    targets[head_name] = (disc_target, real_target)
    masks[head_name] = jnp.ones((batch_size, 1, out_h, out_w, 1), jnp.float32)

  return inputs, targets, masks


class GlobalMetNetSmokeTest(absltest.TestCase):

  def test_forward_pass_emits_all_configured_heads(self):
    hps = _build_small_config()
    height, width = 8, 8
    inputs, _, _ = _make_synthetic_batch(hps, height=height, width=width)

    net = metnet_model.GlobalMetNet(hps=ml_collections.FrozenConfigDict(hps))
    expected_input_keys = set(hps.inputs.keys()) | {'target_index', 'lonlat_e6'}
    self.assertEqual(set(net.input_keys), expected_input_keys)

    variables = net.init(jax.random.PRNGKey(0), **inputs, train=False)
    outputs = net.apply(variables, **inputs, train=False)

    expected_heads = {
        'GPM_2B_15_MIN_RES_target',
        'imerg_final_target',
        'radar_target',
    }
    self.assertEqual(set(outputs.keys()), expected_heads)

    for head_name, head in hps.heads.items():
      scale = hps.input_resolution_km // head.resolution_km
      expected_shape = (
          hps.batch_size,
          1,
          height * scale,
          width * scale,
          head.num_output_channels,
      )
      self.assertEqual(outputs[head_name].shape, expected_shape)
      self.assertEqual(outputs[head_name].dtype, jnp.float32)
      self.assertTrue(bool(jnp.all(jnp.isfinite(outputs[head_name]))))

  def test_single_training_step_updates_params(self):
    hps = _build_small_config()
    inputs, targets, masks = _make_synthetic_batch(hps, height=8, width=8)

    net = metnet_model.GlobalMetNet(hps=ml_collections.FrozenConfigDict(hps))
    variables = net.init(jax.random.PRNGKey(0), **inputs, train=False)
    params = variables['params']

    optimizer = optax.adam(learning_rate=hps.learning_rate)
    opt_state = optimizer.init(params)

    def loss_fn(current_params):
      outputs = net.apply({'params': current_params}, **inputs, train=True)
      per_head_losses = {}
      for head_name, head in hps.heads.items():
        postprocessed = head.postprocess_output(outputs[head_name])
        per_head_losses[head_name] = head.compute_loss(
            postprocessed, targets[head_name], masks[head_name]
        )
      total_loss = sum(
          hps.heads[k].loss_weight * v for k, v in per_head_losses.items()
      ) / len(per_head_losses)
      return total_loss, per_head_losses

    (loss, per_head_losses), grads = jax.value_and_grad(
        loss_fn, has_aux=True
    )(params)
    updates, _ = optimizer.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)

    self.assertTrue(np.isfinite(float(loss)))
    for head_name in hps.heads:
      self.assertTrue(np.isfinite(float(per_head_losses[head_name])))

    for prefix in ('10km_conv_prefinal', '5km_conv_prefinal'):
      self.assertIn(prefix, params)
      delta = jnp.linalg.norm(
          new_params[prefix]['kernel'] - params[prefix]['kernel']
      )
      self.assertGreater(float(delta), 0.0)

    for head_name, head in hps.heads.items():
      final_key = f'{head_name}_{head.resolution_km}km_conv_final'
      self.assertIn(final_key, params)
      delta = jnp.linalg.norm(
          new_params[final_key]['kernel'] - params[final_key]['kernel']
      )
      self.assertGreater(float(delta), 0.0)

  def test_geo_tensor_sum_channels_and_radar_preprocessor(self):
    norm1 = normalizers.Normalizer(center=[0.0], scale=[1.0])
    # Denormalized t2 values (t2.data * 3.0 + 2.0): [[8.0, 14.0], [nan, nan]].
    norm2 = normalizers.Normalizer(center=[2.0], scale=[3.0])
    t1 = geo_tensor.GeoTensor(
        data=tf.constant([[[[1.0], [np.nan]], [[np.nan], [3.0]]]], tf.float32),
        channels=['rate'],
        resolution_km=5,
        normalizer=norm1,
    )
    t2 = geo_tensor.GeoTensor(
        data=tf.constant([[[[2.0], [4.0]], [[np.nan], [np.nan]]]], tf.float32),
        channels=['rate'],
        resolution_km=5,
        normalizer=norm2,
    )

    summed = geo_tensor.GeoTensor.sum_channels([t1, t2], op='sum')
    np.testing.assert_allclose(
        summed.denormalize().data.numpy(),
        np.array([[[[9.0], [14.0]], [[np.nan], [3.0]]]], dtype=np.float32),
        equal_nan=True,
    )
    np.testing.assert_allclose(summed.normalizer.center, np.array([0.0]))
    np.testing.assert_allclose(summed.normalizer.scale, np.array([1.0]))

    averaged = geo_tensor.GeoTensor.sum_channels([t1, t2], op='mean')
    np.testing.assert_allclose(
        averaged.denormalize().data.numpy(),
        np.array([[[[4.5], [14.0]], [[np.nan], [3.0]]]], dtype=np.float32),
        equal_nan=True,
    )

    with self.assertRaises(ValueError):
      geo_tensor.GeoTensor.sum_channels([t1, t2], op='invalid')

    hps = _build_small_config()
    radar_prep = hps.heads['radar_target'].preprocessor(is_eval=False)
    radar_grid = np.array([[[[1.0], [2.0]], [[np.nan], [3.0]]]], np.float32)
    raw_inputs = {
        key: geo_tensor.GeoTensor(
            data=tf.constant(
                radar_grid
                if i == 0
                else np.full((1, 2, 2, 1), np.nan, np.float32)
            ),
            channels=['precipitation_rate'],
            resolution_km=5,
            normalizer=norm1,
        )
        for i, key in enumerate(radar_prep.dataset_keys)
    }
    combined = radar_prep.preprocess(
        size_km=10, resolution_km=5, is_eval=False, **raw_inputs
    )
    np.testing.assert_allclose(
        combined.data.numpy(), radar_grid, equal_nan=True
    )


if __name__ == '__main__':
  absltest.main()
