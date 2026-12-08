import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import cw3


class BlurPoolTests(unittest.TestCase):
    def test_filter_is_normalised_fixed_and_in_state_dict(self):
        layer = cw3.BlurPool(3)
        torch.testing.assert_close(layer.kernel.sum(dim=(-2, -1)), torch.ones(3, 1))
        self.assertEqual(list(layer.parameters()), [])
        self.assertFalse(layer.kernel.requires_grad)
        self.assertIn('kernel', layer.state_dict())

    def test_channel_constants_are_preserved_including_borders(self):
        constants = torch.tensor([-2., 0., 7.]).reshape(1, 3, 1, 1)
        images = constants.expand(2, 3, 8, 10)
        result = cw3.build_downsample('blur', 3)(images)
        torch.testing.assert_close(result, constants.expand(2, 3, 4, 5))

    def test_numerical_values_match_independent_numpy_reference(self):
        images = np.random.default_rng(4).normal(size=(2, 3, 7, 8))
        dense = np.maximum.reduce([images[..., :-1, :-1], images[..., 1:, :-1],
                                   images[..., :-1, 1:], images[..., 1:, 1:]])
        padded = np.pad(dense, ((0, 0), (0, 0), (1, 1), (1, 1)), mode='reflect')
        h, w = dense.shape[-2:]
        expected = np.zeros((2, 3, (h + 1) // 2, (w + 1) // 2))
        coefficients = (1, 2, 1)
        for row in range(3):
            for col in range(3):
                expected += (coefficients[row] * coefficients[col] / 16
                             * padded[..., row:row + h:2, col:col + w:2])
        actual = cw3.build_downsample('blur', 3).double()(torch.from_numpy(images))
        np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-12, atol=1e-12)

    def test_filter_suppresses_a_nyquist_checkerboard(self):
        rows, cols = torch.meshgrid(torch.arange(12), torch.arange(14), indexing='ij')
        images = ((rows + cols) % 2 * 2 - 1).float()[None, None]
        # Test the filter itself: dense max-pooling would turn this into a constant.
        result = cw3.BlurPool(1)(images)
        torch.testing.assert_close(result, torch.zeros_like(result))

    def test_output_shapes_match_max_pool_on_even_odd_and_rectangular_inputs(self):
        for h, w in [(3, 3), (4, 5), (7, 8), (16, 17), (32, 32), (33, 35)]:
            with self.subTest(height=h, width=w):
                images = torch.randn(2, 3, h, w)
                ordinary = cw3.build_downsample('max', 3)(images)
                antialiased = cw3.build_downsample('blur', 3)(images)
                self.assertEqual(antialiased.shape, ordinary.shape)

    def test_float64_input_gradients_are_finite_and_filter_has_no_gradient(self):
        layer = cw3.build_downsample('blur', 2).double()
        images = torch.randn(2, 2, 9, 10, dtype=torch.float64, requires_grad=True)
        result = layer(images)
        self.assertEqual(result.dtype, torch.float64)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(images.grad).all())
        self.assertGreater(images.grad.abs().sum().item(), 0)
        self.assertIsNone(layer[1].kernel.grad)

    def test_invalid_inputs_are_rejected(self):
        for channels in [0, -1, True, 1.5]:
            with self.subTest(channels=channels), self.assertRaises(ValueError):
                cw3.BlurPool(channels)
        layer = cw3.BlurPool(2)
        for images in [torch.zeros(2, 5, 5), torch.zeros(1, 3, 5, 5),
                       torch.zeros(1, 2, 1, 5)]:
            with self.subTest(shape=images.shape), self.assertRaises(ValueError):
                layer(images)
        with self.assertRaises(TypeError):
            layer(torch.zeros(1, 2, 5, 5, dtype=torch.int64))


class ModelIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.device_patch = patch.object(cw3, 'DEVICE', torch.device('cpu'))
        self.device_patch.start()
        self.addCleanup(self.device_patch.stop)

    def test_both_conditions_start_with_identical_learnable_weights(self):
        ordinary = cw3.build_model(pool='max', seed=17, width=4)
        antialiased = cw3.build_model(pool='blur', seed=17, width=4)
        left, right = dict(ordinary.named_parameters()), dict(antialiased.named_parameters())
        self.assertEqual(left.keys(), right.keys())
        for name in left:
            with self.subTest(parameter=name):
                torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)

    def test_three_and_four_block_models_keep_expected_spatial_sizes(self):
        images = torch.randn(2, 3, 32, 32)
        for pool in ['max', 'blur']:
            for depth in [3, 4]:
                with self.subTest(pool=pool, depth=depth):
                    model = cw3.build_model(pool=pool, seed=0, n_blocks=depth).eval()
                    features = images
                    with torch.no_grad():
                        for block in range(depth):
                            for layer in model.features[3 * block:3 * block + 3]:
                                features = layer(features)
                            self.assertEqual(features.shape[-2:], (32 // 2**(block + 1),) * 2)
                        scores = model(images)
                    self.assertEqual(scores.shape, (2, 10))
                    self.assertTrue(torch.isfinite(scores).all())

    def test_existing_max_checkpoint_still_loads(self):
        checkpoint = Path(cw3.__file__).parent / 'results' / 'max_noaug_d3_lr0.05_e1_seed0.pt'
        settings = json.loads(checkpoint.with_suffix('.json').read_text(encoding='utf-8'))['settings']
        model = cw3.build_model(pool=settings['pool'], seed=settings['seed'],
                                n_blocks=settings['n_blocks'])
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model.eval()
        with torch.no_grad():
            scores = model(torch.zeros(1, 3, 32, 32))
        self.assertEqual(scores.shape, (1, 10))
        self.assertTrue(torch.isfinite(scores).all())

    def test_blur_checkpoint_roundtrip_preserves_predictions(self):
        model = cw3.build_model(pool='blur', seed=9, width=4).eval()
        images = torch.randn(2, 3, 32, 32)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = cw3.build_model(pool='blur', seed=3, width=4).eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(model(images), restored(images), rtol=0, atol=0)

    def test_training_and_shared_consistency_work_with_blur_model(self):
        model = cw3.build_model(pool='blur', seed=3, width=4)
        loader = DataLoader(TensorDataset(torch.randn(8, 3, 32, 32),
                                         torch.arange(8) % 10), batch_size=4)
        before = model.features[0][0].weight.detach().clone()
        kernels = {name: value.clone() for name, value in model.named_buffers() if 'kernel' in name}
        with patch('sys.stdout', new_callable=io.StringIO):
            history = cw3.train(model, loader, loader, lr=0.01, n_epochs=1)
        self.assertTrue(np.isfinite(history['train_loss']).all())
        self.assertFalse(torch.equal(before, model.features[0][0].weight))
        for name, value in model.named_buffers():
            if name in kernels:
                torch.testing.assert_close(value, kernels[name], rtol=0, atol=0)
        consistency = cw3.shift_consistency(model, loader, ks=(0, 1, 8))
        self.assertEqual(consistency[0], 1.0)
        self.assertTrue(all(0 <= value <= 1 for value in consistency.values()))


class AcceleratorTests(unittest.TestCase):
    def test_available_accelerators_preserve_device_and_allow_backprop(self):
        devices = []
        if torch.cuda.is_available():
            devices.append('cuda')
        if torch.backends.mps.is_available():
            devices.append('mps')
        if not devices:
            self.skipTest('No supported accelerator available in this process')
        for device in devices:
            with self.subTest(device=device):
                layer = cw3.build_downsample('blur', 3).to(device)
                images = torch.randn(2, 3, 8, 10, device=device, requires_grad=True)
                result = layer(images)
                self.assertEqual(result.device.type, device)
                result.square().mean().backward()
                self.assertTrue(torch.isfinite(images.grad).all())


if __name__ == '__main__':
    unittest.main()
