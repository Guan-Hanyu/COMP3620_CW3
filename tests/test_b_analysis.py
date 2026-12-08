import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import b_analysis as analysis
import cw3


class ProbeNet(nn.Module):
    def __init__(self, features=None, constant=False):
        super().__init__()
        self.features = features if features is not None else nn.Identity()
        self.constant = constant

    def forward(self, images):
        features = self.features(images)
        value = features[:, 0, features.shape[-2] // 2, features.shape[-1] // 2]
        if self.constant:
            return torch.stack((torch.ones_like(value), torch.zeros_like(value)), 1)
        return torch.stack((value, -value), 1)


def loader(images=None, labels=None, batch_size=2):
    if images is None:
        images = torch.arange(1., 51.).reshape(2, 1, 5, 5)
    if labels is None:
        labels = torch.arange(len(images)) % 2
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size)


def report(model=None, **kwargs):
    return analysis.analyse_shifts(model or ProbeNet(), loader(), training_shift=0,
                                   fill=0., ks=(0, 1), **kwargs)


class PredictionTests(unittest.TestCase):
    def test_fill_reuses_shared_geometry(self):
        images = torch.arange(48.).reshape(2, 2, 3, 4)
        for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (8, -5)]:
            with self.subTest(dx=dx, dy=dy):
                torch.testing.assert_close(analysis.shift_with_fill(images, dx, dy, 0.),
                                           cw3.shift_images(images, dx, dy))

    def test_black_fill_in_normalized_coordinates(self):
        mean = torch.tensor(cw3.CIFAR10_MEAN).reshape(1, 3, 1, 1)
        std = torch.tensor(cw3.CIFAR10_STD).reshape(1, 3, 1, 1)
        raw = torch.arange(60.).reshape(1, 3, 4, 5) / 60
        normalized = (raw - mean) / std
        moved = analysis.shift_with_fill(normalized, 1, -1, (-mean / std).flatten())
        expected_raw = torch.zeros_like(raw)
        expected_raw[..., :-1, 1:] = raw[..., 1:, :-1]
        torch.testing.assert_close(moved * std + mean, expected_raw, atol=1e-7, rtol=1e-6)

    def test_accuracy_and_consistency_match_hand_count(self):
        images = torch.tensor([[[[1., -1., 1.], [-1., 1., -1.], [1., -1., 1.]]],
                               [[[-1., 1., -1.], [1., -1., 1.], [-1., 1., -1.]]]])
        result = analysis.analyse_shifts(ProbeNet(), loader(images, torch.tensor([0, 1])),
                                         training_shift=0, fill=0., ks=(0, 1))
        self.assertEqual(result['clean_accuracy'], 1.)
        for row in result['shifts']:
            expected = 1. if row['k'] == 0 else 0.
            self.assertEqual(row['accuracy'], expected)
            self.assertEqual(row['consistency'], expected)
            self.assertEqual(row['outside_training_range'], row['k'] > 0)

    def test_constant_classifier_can_be_consistent_and_inaccurate(self):
        result = report(ProbeNet(constant=True))
        self.assertEqual(result['clean_accuracy'], .5)
        self.assertTrue(all(row['consistency'] == 1. for row in result['shifts']))
        self.assertTrue(all(row['accuracy'] == .5 for row in result['shifts']))

    def test_sample_fingerprint_and_metrics_do_not_depend_on_batch_size(self):
        images = torch.arange(125.).reshape(5, 1, 5, 5)
        results = [analysis.analyse_shifts(ProbeNet(constant=True), loader(images, batch_size=size),
                                           training_shift=0, fill=0., ks=(0, 1)) for size in [2, 3]]
        self.assertEqual(results[0]['sample_count'], 5)
        self.assertEqual(results[0]['sample_fingerprint'], results[1]['sample_fingerprint'])
        self.assertEqual(results[0]['shifts'], results[1]['shifts'])

    def test_invalid_inputs_are_rejected(self):
        for ks in [(), (1, 1), (-1,), (True,)]:
            with self.subTest(ks=ks), self.assertRaises(ValueError):
                analysis.analyse_shifts(ProbeNet(), loader(), training_shift=0, fill=0., ks=ks)
        for fill in [[0., 1.], float('nan')]:
            with self.subTest(fill=fill), self.assertRaises(ValueError):
                analysis.analyse_shifts(ProbeNet(), loader(), training_shift=0, fill=fill, ks=(0,))
        with self.assertRaises(ValueError):
            analysis.analyse_shifts(ProbeNet(), [], training_shift=0, fill=0.)
        with self.assertRaises(ValueError):
            analysis.analyse_shifts(ProbeNet(), loader(labels=torch.tensor([0., 1.])),
                                     training_shift=0, fill=0.)

    def test_mixed_training_modes_and_batchnorm_state_are_preserved(self):
        model = ProbeNet(nn.Sequential(nn.BatchNorm2d(1), nn.Identity()))
        model.train()
        model.features[0].eval()
        modes = [module.training for module in model.modules()]
        running = model.features[0].running_mean.clone()
        report(model, layer_specs=[analysis.LayerSpec('features', 1, 1, 0.)])
        self.assertEqual(modes, [module.training for module in model.modules()])
        torch.testing.assert_close(running, model.features[0].running_mean)
        self.assertEqual(len(model.features._forward_hooks), 0)

    def test_hooks_and_modes_are_restored_after_model_failure(self):
        class Failing(ProbeNet):
            def forward(self, images):
                super().forward(images)
                raise RuntimeError('deliberate test failure')
        model = Failing().train()
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            report(model, layer_specs=[analysis.LayerSpec('features', 1, 1, 0.)])
        self.assertTrue(model.training)
        self.assertEqual(len(model.features._forward_hooks), 0)


class FeatureTests(unittest.TestCase):
    def test_identity_has_zero_aligned_error_but_nonzero_raw_error(self):
        result = report(layer_specs=[analysis.LayerSpec('features', 1, 1, 0.)])
        selected = [row for row in result['features'] if row['k'] == 1]
        self.assertTrue(any(row['relative_l2'] > 0 for row in selected if row['scope'] == 'raw'))
        for row in selected:
            if row['scope'] != 'raw':
                self.assertEqual(row['status'], 'ok')
                self.assertAlmostEqual(row['relative_l2'], 0., places=7)
                self.assertAlmostEqual(row['cosine_distance'], 0., places=6)

    def test_conv_boundary_error_is_removed_only_on_valid_support(self):
        conv = nn.Conv2d(1, 1, 3, padding=1, bias=False)
        with torch.no_grad():
            conv.weight.fill_(1.)
        result = analysis.analyse_shifts(ProbeNet(conv), loader(torch.arange(1., 99.).reshape(2, 1, 7, 7)),
                                         training_shift=0, fill=0., ks=(1,),
                                         layer_specs=[analysis.LayerSpec('features', 1, 3, 0.)])
        aligned = [row for row in result['features'] if row['scope'] == 'aligned']
        self.assertTrue(any(row['relative_l2'] > 0 for row in aligned))
        for row in result['features']:
            if row['scope'] == 'interior':
                self.assertEqual(row['status'], 'ok')
                self.assertAlmostEqual(row['relative_l2'], 0., places=7)

    def test_fractional_grid_is_not_rounded_and_even_shift_aligns(self):
        model = ProbeNet(nn.AvgPool2d(2, 2))
        result = analysis.analyse_shifts(model, loader(torch.arange(1., 129.).reshape(2, 1, 8, 8)),
                                         training_shift=1, fill=0., ks=(1, 2),
                                         layer_specs=[analysis.LayerSpec('features', 2, 2, .5)])
        for row in result['features']:
            if row['scope'] == 'raw':
                continue
            if row['k'] == 1:
                self.assertEqual(row['status'], 'fractional_grid')
                self.assertIsNone(row['cosine_distance'])
                self.assertEqual(row['samples'], 0)
            else:
                self.assertEqual(row['status'], 'ok')
                self.assertAlmostEqual(row['relative_l2'], 0., places=7)

    def test_no_interior_or_overlap_is_null_not_zero(self):
        result = analysis.analyse_shifts(ProbeNet(), loader(), training_shift=0, fill=0., ks=(0, 8),
                                         layer_specs=[analysis.LayerSpec('features', 1, 99, 0.)])
        for row in result['features']:
            if row['scope'] == 'raw':
                continue
            if row['k'] == 8:
                self.assertEqual(row['status'], 'no_overlap')
            elif row['scope'] == 'interior':
                self.assertEqual(row['status'], 'no_interior')
            else:
                continue
            self.assertIsNone(row['relative_l2'])
            self.assertIsNone(row['cosine_distance'])

    def test_identical_zero_and_tiny_features_have_zero_distance(self):
        for scale in [0., 1e-20]:
            with self.subTest(scale=scale):
                a = torch.ones(2, 1, 5, 5) * scale
                cosine, relative = analysis._feature_sums(a, a)
                self.assertAlmostEqual(cosine, 0., places=6)
                self.assertEqual(relative, 0.)

    def test_actual_poolnet_grids_and_deep_boundary_limitation(self):
        for pool, expected in [('max', [6, 16, 36]), ('blur', [8, 22, 50])]:
            model = cw3.PoolNet(pool=pool, width=4)
            specs = analysis.poolnet_layer_specs(model)
            self.assertEqual([x.receptive_field for x in specs[1::2]], expected)
            self.assertEqual([x.stride for x in specs[1::2]], [2, 4, 8])
            self.assertEqual([x.offset for x in specs[1::2]], [.5, 1.5, 3.5])
            result = analysis.analyse_shifts(model, loader(torch.randn(2, 3, 32, 32)),
                                             training_shift=4, fill=0., ks=(1, 8), layer_specs=specs)
            deepest = [row for row in result['features'] if row['layer'] == 'features.8']
            self.assertTrue(all(row['status'] == 'fractional_grid' for row in deepest
                                if row['k'] == 1 and row['scope'] != 'raw'))
            self.assertTrue(all(row['status'] == 'no_interior' for row in deepest
                                if row['k'] == 8 and row['scope'] == 'interior'))

    def test_unknown_architecture_and_duplicate_specs_are_rejected(self):
        with self.assertRaises(ValueError):
            analysis.poolnet_layer_specs(ProbeNet())
        spec = analysis.LayerSpec('features', 1, 1, 0.)
        with self.assertRaises(ValueError):
            report(layer_specs=[spec, spec])

    def test_pooling_conditions_use_identical_conservative_interior_regions(self):
        images = torch.randn(2, 3, 32, 32)
        supports = []
        for pool in ['max', 'blur']:
            model = cw3.PoolNet(pool=pool, width=4)
            specs = analysis.poolnet_layer_specs(model)
            self.assertEqual([spec.interior_field for spec in specs[1::2]], [8, 22, 50])
            result = analysis.analyse_shifts(model, loader(images), training_shift=4, fill=0.,
                                             ks=(0, 2, 8), layer_specs=specs)
            supports.append({(row['layer'], row['k'], row['direction']):
                             (row['status'], row['positions_per_image'])
                             for row in result['features'] if row['scope'] == 'interior'})
        self.assertEqual(supports[0], supports[1])


def summary_fixtures():
    base = report(ProbeNet(constant=True), layer_specs=[analysis.LayerSpec('features', 1, 99, 0.)])
    reports = []
    for augment in [False, True]:
        for pool in ['max', 'blur']:
            for seed in range(3):
                item = copy.deepcopy(base)
                item['kind'] = 'unit_test_fixture'
                item['settings'] = {'pool': pool, 'augment': augment, 'seed': seed,
                                    'max_shift': 4, 'n_blocks': 3, 'n_epochs': 30, 'lr': .01}
                item['protocol']['training_shift'] = 4 if augment else 0
                score = (.75 + seed * .05 if augment else .6 + seed * .1)
                score += (.05 if augment else .1) if pool == 'blur' else 0
                item['clean_accuracy'] = score
                for row in item['shifts']:
                    row['accuracy'] = score
                    row['outside_training_range'] = row['k'] > item['protocol']['training_shift']
                reports.append(item)
    return reports


class SummaryAndCLITests(unittest.TestCase):
    def test_three_seed_means_sample_sd_and_paired_differences(self):
        result = analysis.summarise_runs(summary_fixtures())
        self.assertTrue(result['four_conditions_present'])
        ordinary = next(row for row in result['conditions'] if row['pool'] == 'max' and not row['augment'])
        self.assertAlmostEqual(ordinary['metrics']['clean_accuracy']['mean'], .7)
        self.assertAlmostEqual(ordinary['metrics']['clean_accuracy']['sample_sd'], .1)
        for row in result['paired_comparisons']:
            self.assertAlmostEqual(row['metrics']['clean_accuracy']['mean'], .05 if row['augment'] else .1)
            self.assertAlmostEqual(row['metrics']['clean_accuracy']['sample_sd'], 0.)
        missing = next(value for key, value in ordinary['metrics'].items() if '/interior/' in key)
        self.assertEqual(missing['n'], 0)
        self.assertEqual(missing['missing'], 3)
        self.assertIsNone(missing['mean'])

    def test_duplicate_insufficient_or_mismatched_seeds_are_rejected(self):
        fixtures = summary_fixtures()
        for reports in [fixtures + [fixtures[0]], fixtures[1:]]:
            with self.assertRaises(ValueError):
                analysis.summarise_runs(reports)
        fixtures[3]['settings']['seed'] = 9
        with self.assertRaisesRegex(ValueError, 'same seed'):
            analysis.summarise_runs(fixtures)

    def test_different_data_or_padding_and_demo_results_are_rejected(self):
        for field in ['data', 'padding', 'support', 'demo']:
            fixtures = summary_fixtures()
            if field == 'data':
                fixtures[0]['sample_fingerprint'] = 'different images'
            elif field == 'padding':
                fixtures[0]['protocol']['fill'] = [-2.]
            elif field == 'support':
                fixtures[0]['protocol']['feature_layers'][0]['interior_field'] = 101
            else:
                fixtures[0]['kind'] = 'synthetic_demo'
            with self.subTest(field=field), self.assertRaises(ValueError):
                analysis.summarise_runs(fixtures)

    def test_incomplete_or_nonfinite_prediction_rows_are_rejected(self):
        for invalid in ['missing', 'duplicate', 'nonfinite']:
            fixtures = summary_fixtures()
            if invalid == 'missing':
                fixtures[0]['shifts'].pop()
            elif invalid == 'duplicate':
                fixtures[0]['shifts'].append(copy.deepcopy(fixtures[0]['shifts'][0]))
            else:
                fixtures[0]['clean_accuracy'] = float('nan')
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                analysis.summarise_runs(fixtures)

    def test_invalid_feature_directions_are_rejected(self):
        for direction, error in (('right', 'Duplicate feature direction'),
                                 ('unknown', 'Invalid feature direction')):
            fixtures = summary_fixtures()
            row = next(row for row in fixtures[0]['features'] if row['direction'] == 'up')
            row['direction'] = direction
            with self.subTest(direction=direction), self.assertRaisesRegex(ValueError, error):
                analysis.summarise_runs(fixtures)

    def test_checkpoint_reports_require_the_full_test_split(self):
        fixtures = summary_fixtures()
        fixtures[0]['kind'] = 'checkpoint_evaluation'
        with self.assertRaisesRegex(ValueError, 'CIFAR-10 test split'):
            analysis.summarise_runs(fixtures)

    def test_json_keeps_missing_values_and_preserves_existing_files(self):
        result = report(layer_specs=[analysis.LayerSpec('features', 1, 99, 0.)])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'test.json'
            analysis.write_report(result, output)
            self.assertIsNone(next(row for row in json.loads(output.read_text())['features']
                                   if row['scope'] == 'interior')['relative_l2'])
            self.assertEqual(list(Path(directory).iterdir()), [output])
            with self.assertRaises(FileExistsError):
                analysis.write_report(result, output)

    def test_study_matches_the_four_conditions_and_summarises_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / 'weights'
            weights.mkdir()
            for fixture in summary_fixtures():
                settings = {**fixture['settings'], 'lr': 0.1, 'width': 4}
                pool, seed = settings['pool'], settings['seed']
                tag = 'aug4' if settings['augment'] else 'noaug'
                stem = f'valsplit42_{pool}_{tag}_d3_lr0.1_e30_seed{seed}'
                (root / f'{stem}.json').write_text(json.dumps({'settings': settings}))
                torch.save(cw3.build_model(pool=pool, seed=seed, width=4).state_dict(), weights / f'{stem}.pt')

            dataset = TensorDataset(torch.randn(2, 3, 32, 32), torch.tensor([0, 1]))
            output = root / 'analysis.json'
            with patch.object(analysis, 'CIFAR10_TEST_SIZE', len(dataset)), \
                    patch('torchvision.datasets.CIFAR10', return_value=dataset) as dataset_class:
                analysis.main(['study', '--results-dir', str(root), '--checkpoints-dir', str(weights),
                               '--data-root', str(root), '--device', 'cpu', '--output', str(output)])
            self.assertFalse(dataset_class.call_args.kwargs['train'])
            self.assertFalse(dataset_class.call_args.kwargs['download'])

            summary = json.loads(output.read_text())
            self.assertEqual(summary['sample_count'], len(dataset))
            self.assertEqual(summary['shift_distances'], [6, 8])
            self.assertEqual(len(summary['runs']), 12)
            self.assertTrue(summary['four_conditions_present'])
            for comparison in summary['paired_comparisons']:
                self.assertEqual(comparison['seeds'], [0, 1, 2])
                metrics = comparison['metrics']
                self.assertIsNone(metrics['feature/features.8/k=6/aligned/relative_l2']['mean'])
                self.assertEqual(metrics['feature/features.8/k=8/aligned/relative_l2']['n'], 3)

    def test_study_requires_matching_files_before_loading_data(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(analysis, '_test_loader') as load_data:
                with self.assertRaisesRegex(FileNotFoundError, 'valsplit42_max_aug4_d3_lr0.1_e30_seed0.pt'):
                    analysis.analyse_study(directory, directory, directory)
                load_data.assert_not_called()

    def test_study_rejects_existing_output_before_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'summary.json'
            output.write_text('{}')
            with patch.object(analysis, 'analyse_study') as evaluate:
                with self.assertRaises(FileExistsError):
                    analysis.main(['study', '--output', str(output)])
                evaluate.assert_not_called()
            self.assertEqual(output.read_text(), '{}')

    def test_run_command_does_not_download_missing_test_data_or_write_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = {'pool': 'blur', 'seed': 0, 'width': 4, 'n_blocks': 3,
                        'augment': False, 'max_shift': 0, 'n_epochs': 1, 'lr': .01}
            result, weights, output = root/'run.json', root/'model.pt', root/'analysis.json'
            result.write_text(json.dumps({'settings': settings}))
            torch.save(cw3.PoolNet(pool='blur', width=4).state_dict(), weights)
            run = subprocess.run([sys.executable, 'b_analysis.py', 'run', '--padding', 'mean',
                                  '--result', str(result), '--checkpoint', str(weights),
                                  '--data-root', str(root/'missing-data'), '--output', str(output)],
                                 cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=45)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('Dataset not found', run.stderr)
            self.assertNotIn('Saved ', run.stdout)
            self.assertFalse(output.exists())

    def test_summary_command_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root, inputs = Path(directory), []
            for index, fixture in enumerate(summary_fixtures()):
                path = root/f'run{index}.json'
                path.write_text(json.dumps(fixture))
                inputs.append(str(path))
            output = root/'summary.json'
            run = subprocess.run([sys.executable, 'b_analysis.py', 'summarise', '--inputs', *inputs,
                                  '--output', str(output)], cwd=Path(__file__).parents[1],
                                 capture_output=True, text=True, timeout=45)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertTrue(json.loads(output.read_text())['four_conditions_present'])


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
