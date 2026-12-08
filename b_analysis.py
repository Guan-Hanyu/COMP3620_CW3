"""Evaluate predictions and feature alignment under image shifts."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
from itertools import product
import json
import math
from numbers import Integral
from pathlib import Path
import statistics

import torch
from torch import nn

import cw3


DIRECTIONS = (('right', 1, 0), ('left', -1, 0), ('down', 0, 1), ('up', 0, -1))
CIFAR10_TEST_SIZE = 10_000


@dataclass(frozen=True)
class LayerSpec:
    """Spatial grid in input-pixel coordinates, with the first pixel at zero."""

    name: str
    stride: int
    receptive_field: int
    offset: float
    interior_field: int | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('A layer needs a nonempty module path')
        _integer(self.stride, 'stride', minimum=1)
        _integer(self.receptive_field, 'receptive_field', minimum=1)
        if not math.isfinite(self.offset):
            raise ValueError('offset must be finite')
        if self.interior_field is not None:
            _integer(self.interior_field, 'interior_field', minimum=self.receptive_field)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def poolnet_layer_specs(model):
    """Derive pre- and post-pooling feature grids for PoolNet."""
    if not isinstance(getattr(model, 'features', None), nn.Sequential):
        raise ValueError('Expected PoolNet.features to be an nn.Sequential')
    if not len(model.features) or len(model.features) % 3:
        raise ValueError('The inspected architecture has three modules per block')
    specs, stride, field, shared_field, offset = [], 1, 1, 1, 0.0
    for start in range(0, len(model.features), 3):
        for unit in model.features[start:start + 2]:
            if not (isinstance(unit, nn.Sequential) and len(unit) == 3
                    and isinstance(unit[0], nn.Conv2d)
                    and isinstance(unit[1], nn.BatchNorm2d)
                    and isinstance(unit[2], nn.ReLU)):
                raise ValueError('Unexpected convolution block layout')
            conv = unit[0]
            if not (conv.kernel_size == (3, 3) and conv.stride == (1, 1)
                    and conv.padding == (1, 1) and conv.dilation == (1, 1)):
                raise ValueError('Unexpected convolution geometry')
            field += 2 * stride
            shared_field += 2 * stride
        specs.append(LayerSpec(f'features.{start + 1}', stride, field, offset, shared_field))
        down = model.features[start + 2]
        if isinstance(down, nn.MaxPool2d):
            dense, extra_field, expected_stride = down, 0, 2
        elif (isinstance(down, nn.Sequential) and len(down) == 2
              and isinstance(down[0], nn.MaxPool2d) and isinstance(down[1], cw3.BlurPool)):
            dense, extra_field, expected_stride = down[0], 2 * stride, 1
        else:
            raise ValueError('Unexpected downsampling block')
        if not (dense.kernel_size == 2 and dense.stride == expected_stride
                and dense.padding == 0 and dense.dilation == 1 and not dense.ceil_mode):
            raise ValueError('Unexpected pooling geometry')
        field += stride + extra_field
        # Compare both conditions on the same crop using the larger receptive field.
        shared_field += 3 * stride
        offset += stride / 2
        stride *= 2
        specs.append(LayerSpec(f'features.{start + 2}', stride, field, offset, shared_field))
    return specs


def shift_with_fill(images, dx, dy, fill):
    """Shift images with scalar or per-channel fill in normalized coordinates."""
    if images.ndim != 4 or not images.is_floating_point():
        raise ValueError('Expected floating-point NCHW images')
    for value in (dx, dy):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError('Pixel displacements must be integers')
    value = torch.as_tensor(fill, device=images.device, dtype=images.dtype)
    if value.ndim > 1 or value.numel() not in (1, images.shape[1]) or not torch.isfinite(value).all():
        raise ValueError('fill must be finite and scalar or one value per channel')
    value = value.reshape(1, -1, 1, 1)
    return cw3.shift_images(images - value, int(dx), int(dy)) + value


@contextmanager
def _capture_features(model, specs):
    states = [(module, module.training) for module in model.modules()]
    outputs, handles = {}, []

    def capture(name):
        def hook(module, inputs, output):
            if name in outputs:
                raise ValueError(f'Layer {name} ran more than once in a forward pass')
            if not isinstance(output, torch.Tensor) or output.ndim != 4:
                raise ValueError(f'Layer {name} must return an NCHW tensor')
            if not torch.isfinite(output).all():
                raise ValueError(f'Layer {name} produced nonfinite features')
            outputs[name] = output.detach().clone()
        return hook

    try:
        for spec in specs:
            handles.append(model.get_submodule(spec.name).register_forward_hook(capture(spec.name)))
        model.eval()
        yield outputs
    finally:
        for handle in handles:
            handle.remove()
        # Restore mixed modes too, e.g. a frozen BatchNorm inside a training model.
        for module, training in states:
            module.training = training


def _forward(model, images, captured, specs):
    captured.clear()
    logits = model(images)
    if not (isinstance(logits, torch.Tensor) and logits.ndim == 2
            and logits.shape[0] == len(images) and logits.shape[1] >= 2
            and torch.isfinite(logits).all()):
        raise ValueError('Model must return finite (batch, classes) scores')
    if set(captured) != {spec.name for spec in specs}:
        raise ValueError('A requested feature layer was not executed')
    return logits.argmax(1), dict(captured), logits.shape[1]


def _feature_sums(a, b):
    if a.shape != b.shape or not len(a):
        raise ValueError('Feature comparisons require matching nonempty batches')
    dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
    a, b = a.to(dtype).flatten(1), b.to(dtype).flatten(1)
    # Pair-wise rescaling avoids underflow for very small, nonzero features.
    scale = torch.maximum(a.abs().amax(1), b.abs().amax(1))
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    a, b = a / scale[:, None], b / scale[:, None]
    na, nb = torch.linalg.vector_norm(a, dim=1), torch.linalg.vector_norm(b, dim=1)
    product = na * nb
    cosine = (a * b).sum(1) / torch.where(product > 0, product, torch.ones_like(product))
    distance = 1 - cosine.clamp(-1, 1)
    distance = torch.where((na == 0) & (nb == 0), torch.zeros_like(distance), distance)
    total_norm = na + nb
    relative = torch.linalg.vector_norm(a - b, dim=1) / torch.where(
        total_norm > 0, total_norm, torch.ones_like(total_norm))
    if not torch.isfinite(distance).all() or not torch.isfinite(relative).all():
        raise ValueError('Feature metric produced a nonfinite value')
    return distance.sum().item(), relative.sum().item()


def _overlap(height, width, sx, sy):
    if abs(sx) >= width or abs(sy) >= height:
        return None
    return ((slice(max(0, -sy), min(height, height - sy)),
             slice(max(0, -sx), min(width, width - sx))),
            (slice(max(0, sy), min(height, height + sy)),
             slice(max(0, sx), min(width, width + sx))))


def _interior_mask(spec, slices, input_shape, dx, dy, device):
    a, b = slices
    radius = ((spec.interior_field or spec.receptive_field) - 1) / 2
    masks = []
    for axis, length, delta in [(0, input_shape[0], dy), (1, input_shape[1], dx)]:
        ca = spec.offset + torch.arange(a[axis].start, a[axis].stop, device=device) * spec.stride
        cb = spec.offset + torch.arange(b[axis].start, b[axis].stop, device=device) * spec.stride
        masks.append((ca - radius >= 0) & (ca + radius <= length - 1)
                     & (cb - radius >= max(0, delta))
                     & (cb + radius <= min(length - 1, length - 1 + delta)))
    return masks[0][:, None] & masks[1][None, :]


def _add_feature(rows, key, a=None, b=None, status='ok', positions=0):
    row = rows.setdefault(key, {'status': status, 'cosine_sum': 0., 'l2_sum': 0.,
                                'samples': 0, 'positions_per_image': positions})
    if row['status'] != status or row['positions_per_image'] != positions:
        raise ValueError('Feature geometry changed between batches')
    if status == 'ok':
        cosine, relative = _feature_sums(a, b)
        row['cosine_sum'] += cosine
        row['l2_sum'] += relative
        row['samples'] += len(a)


@torch.no_grad()
def analyse_shifts(model, loader, *, training_shift, fill, ks=tuple(range(9)),
                   layer_specs=(), max_batches=None, settings=None, kind='evaluation'):
    """Measure accuracy, consistency and feature distances; invalid pairs return null."""
    training_shift = _integer(training_shift, 'training_shift')
    ks = tuple(_integer(k, 'k') for k in ks)
    if not ks or len(set(ks)) != len(ks):
        raise ValueError('ks must be nonempty with no duplicates')
    if max_batches is not None:
        _integer(max_batches, 'max_batches', minimum=1)
    specs = tuple(layer_specs)
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError('Feature module paths must be unique')
    tensor = next(iter(model.parameters()), None)
    if tensor is None:
        tensor = next(iter(model.buffers()), None)
    device = tensor.device if tensor is not None else None
    counts = {(k, name): [0, 0] for k in ks for name, _, _ in DIRECTIONS}
    feature_rows, n, correct, shape, fill_values = {}, 0, 0, None, None
    image_hash, label_hash = hashlib.sha256(), hashlib.sha256()

    with _capture_features(model, specs) as captured:
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                raise ValueError('Loader must yield (images, integer class labels)')
            images, labels = batch
            if not (isinstance(images, torch.Tensor) and images.ndim == 4
                    and images.is_floating_point() and len(images) > 0
                    and torch.isfinite(images).all()):
                raise ValueError('Expected a nonempty finite floating-point NCHW batch')
            if not (isinstance(labels, torch.Tensor) and labels.ndim == 1 and len(labels) == len(images)
                    and labels.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
                raise ValueError('Labels must be a matching vector of integer class indices')
            batch_shape = (tuple(images.shape[1:]), str(images.dtype))
            if shape is None:
                shape = batch_shape
                image_hash.update(json.dumps(shape).encode())
                value = torch.as_tensor(fill).flatten()
                fill_values = [float(x) for x in value]
            elif shape != batch_shape:
                raise ValueError('Input shape or dtype changed between batches')
            hashed = images.detach().cpu()
            if hashed.dtype not in (torch.float32, torch.float64):
                hashed = hashed.float()
            image_hash.update(hashed.contiguous().numpy().tobytes())
            label_hash.update(labels.detach().cpu().to(torch.int64).contiguous().numpy().tobytes())
            images = images.to(device) if device is not None else images
            labels = labels.to(images.device)
            predicted, original_features, classes = _forward(model, images, captured, specs)
            if (labels < 0).any() or (labels >= classes).any():
                raise ValueError('Class label outside model output range')
            n += len(images)
            correct += (predicted == labels).sum().item()
            for k in ks:
                for name, vx, vy in DIRECTIONS:
                    dx, dy = k * vx, k * vy
                    shifted = shift_with_fill(images, dx, dy, fill)
                    moved, moved_features, _ = _forward(model, shifted, captured, specs)
                    counts[k, name][0] += (moved == labels).sum().item()
                    counts[k, name][1] += (moved == predicted).sum().item()
                    for spec in specs:
                        a, b = original_features[spec.name], moved_features[spec.name]
                        if a.shape != b.shape or len(a) != len(images):
                            raise ValueError('Shifted feature shapes must match the original batch')
                        key = (spec.name, k, name)
                        _add_feature(feature_rows, (*key, 'raw'), a, b,
                                     positions=a.shape[-2] * a.shape[-1])
                        if dx % spec.stride or dy % spec.stride:
                            for scope in ['aligned', 'interior']:
                                _add_feature(feature_rows, (*key, scope), status='fractional_grid')
                            continue
                        slices = _overlap(*a.shape[-2:], dx // spec.stride, dy // spec.stride)
                        if slices is None:
                            for scope in ['aligned', 'interior']:
                                _add_feature(feature_rows, (*key, scope), status='no_overlap')
                            continue
                        av = a[..., slices[0][0], slices[0][1]]
                        bv = b[..., slices[1][0], slices[1][1]]
                        _add_feature(feature_rows, (*key, 'aligned'), av, bv,
                                     positions=av.shape[-2] * av.shape[-1])
                        mask = _interior_mask(spec, slices, images.shape[-2:], dx, dy, a.device)
                        positions = int(mask.sum().item())
                        if positions:
                            _add_feature(feature_rows, (*key, 'interior'), av[..., mask], bv[..., mask],
                                         positions=positions)
                        else:
                            _add_feature(feature_rows, (*key, 'interior'), status='no_interior')
    if not n:
        raise ValueError('The loader contained no examples')

    features = []
    for (layer, k, direction, scope), row in feature_rows.items():
        samples = row['samples']
        features.append({'layer': layer, 'k': k, 'direction': direction, 'scope': scope,
                         'status': row['status'], 'positions_per_image': row['positions_per_image'],
                         'samples': samples,
                         'cosine_distance': row['cosine_sum'] / samples if samples else None,
                         'relative_l2': row['l2_sum'] / samples if samples else None})
    shifts = [{'k': k, 'direction': name, 'dx': k * vx, 'dy': k * vy,
               'outside_training_range': k > training_shift,
               'accuracy': counts[k, name][0] / n, 'consistency': counts[k, name][1] / n,
               'samples': n} for k in ks for name, vx, vy in DIRECTIONS]
    return {'schema_version': 1, 'kind': kind, 'settings': settings,
            'protocol': {'ks': list(ks), 'directions': [list(x) for x in DIRECTIONS],
                         'fill': fill_values, 'training_shift': training_shift,
                         'feature_layers': [asdict(spec) for spec in specs],
                         'feature_relative_l2': 'norm(a-b)/(norm(a)+norm(b)); both zero gives zero'},
            'sample_count': n, 'input_shape': list(shape[0]),
            'sample_fingerprint': image_hash.hexdigest() + ':' + label_hash.hexdigest(),
            'clean_accuracy': correct / n, 'shifts': shifts, 'features': features}


def _model_metrics(report):
    metrics, grouped = {'clean_accuracy': report['clean_accuracy']}, {}
    for row in report['shifts']:
        for metric in ['accuracy', 'consistency']:
            grouped.setdefault(f'{metric}/k={row["k"]}', []).append(row[metric])
    valid_directions = {name for name, _, _ in DIRECTIONS}
    seen_feature_rows = set()
    for row in report['features']:
        layer, shift, scope, direction = row['layer'], row['k'], row['scope'], row['direction']
        if not isinstance(direction, str) or direction not in valid_directions:
            raise ValueError(f'Invalid feature direction {direction!r}')
        feature_row = (layer, shift, scope, direction)
        if feature_row in seen_feature_rows:
            raise ValueError(f'Duplicate feature direction {direction!r} for {layer}, k={shift}, {scope}')
        seen_feature_rows.add(feature_row)
        for metric in ['cosine_distance', 'relative_l2']:
            key = f'feature/{layer}/k={shift}/{scope}/{metric}'
            grouped.setdefault(key, []).append(row[metric])
    for key, values in grouped.items():
        metrics[key] = (statistics.mean(values)
                        if len(values) == len(DIRECTIONS) and all(x is not None for x in values) else None)
    return metrics


def _spread(values):
    present = [value for value in values if value is not None]
    return {'n': len(present), 'missing': len(values) - len(present),
            'mean': statistics.mean(present) if present else None,
            'sample_sd': statistics.stdev(present) if len(present) >= 2 else None,
            'values': present}


def summarise_runs(reports):
    """Summarise >=3 seeds per condition and paired blur-minus-max differences."""
    if not reports:
        raise ValueError('No reports supplied')
    groups, reference = {}, None
    for report in reports:
        if report.get('schema_version') != 1 or report.get('sample_count', 0) <= 0:
            raise ValueError('Expected a nonempty schema-version-1 analysis report')
        if report.get('kind') == 'synthetic_demo':
            raise ValueError('Invalid report kind')
        if report.get('kind') == 'checkpoint_evaluation' and report['sample_count'] != CIFAR10_TEST_SIZE:
            raise ValueError('Checkpoint report does not cover the CIFAR-10 test split')
        settings = report.get('settings')
        required = ('pool', 'augment', 'seed', 'max_shift', 'n_blocks', 'n_epochs', 'lr')
        if not isinstance(settings, dict) or any(key not in settings for key in required):
            raise ValueError('Every report needs the actual saved run settings')
        if settings['pool'] not in ('max', 'blur') or type(settings['augment']) is not bool:
            raise ValueError('Expected max/blur and a boolean augment setting')
        seed = _integer(settings['seed'], 'seed')
        _integer(settings['n_blocks'], 'n_blocks', minimum=1)
        _integer(settings['n_epochs'], 'n_epochs', minimum=1)
        if not isinstance(settings['lr'], (int, float)) or not math.isfinite(settings['lr']) or settings['lr'] <= 0:
            raise ValueError('The saved learning rate must be finite and positive')
        extent = _integer(settings['max_shift'], 'max_shift') if settings['augment'] else 0
        if report['protocol']['training_shift'] != extent:
            raise ValueError('Reported training range disagrees with saved augmentation settings')
        protocol = report['protocol']
        expected = {(k, direction) for k in protocol['ks'] for direction, _, _ in DIRECTIONS}
        observed = {(row['k'], row['direction']) for row in report['shifts']}
        if observed != expected or len(report['shifts']) != len(expected):
            raise ValueError('Prediction rows must contain each distance/direction exactly once')
        probabilities = [report['clean_accuracy']]
        for row in report['shifts']:
            if row['samples'] != report['sample_count']:
                raise ValueError('A prediction row has a different sample count')
            probabilities.extend([row['accuracy'], row['consistency']])
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1
               for x in probabilities):
            raise ValueError('Accuracy and consistency must be finite probabilities')
        provenance = report.get('provenance', {})
        comparable = (report['sample_count'], report['sample_fingerprint'], report['input_shape'],
                      protocol['ks'], protocol['directions'], protocol['fill'],
                      [(x['name'], x['stride'], x['offset'], x.get('interior_field') or x['receptive_field'])
                       for x in protocol['feature_layers']],
                      settings['n_blocks'], settings['n_epochs'], settings.get('width', 64),
                      provenance.get('analysis_source_sha256'), provenance.get('evaluation_model_source_sha256'))
        if reference is None:
            reference = comparable
        elif comparable != reference:
            raise ValueError('Reports differ in data, shift protocol, feature grid, width, depth or training length')
        condition = (settings['pool'], settings['augment'], extent)
        runs = groups.setdefault(condition, {})
        if seed in runs:
            raise ValueError('Duplicate seed within a condition')
        runs[seed] = _model_metrics(report)
    if any(len(runs) < 3 for runs in groups.values()):
        raise ValueError('Need at least three distinct seeds per supplied condition')
    summaries, paired = [], []
    for (pool, augment, extent), runs in sorted(groups.items()):
        seeds = sorted(runs)
        keys = runs[seeds[0]].keys()
        summaries.append({'pool': pool, 'augment': augment, 'training_shift': extent, 'seeds': seeds,
                          'metrics': {key: _spread([runs[seed][key] for seed in seeds]) for key in keys}})
        if pool != 'blur' or ('max', augment, extent) not in groups:
            continue
        baseline = groups['max', augment, extent]
        if set(baseline) != set(runs):
            raise ValueError('Paired comparisons require the same seed identifiers')
        differences = {}
        for key in keys:
            values = [runs[seed][key] - baseline[seed][key]
                      if runs[seed][key] is not None and baseline[seed][key] is not None else None
                      for seed in seeds]
            differences[key] = _spread(values)
        paired.append({'augment': augment, 'training_shift': extent, 'seeds': seeds,
                       'difference': 'blur minus max', 'metrics': differences})
    augmented_extents = {extent for _, augment, extent in groups if augment}
    complete = any(all(condition in groups for condition in
                       [('max', False, 0), ('blur', False, 0), ('max', True, extent), ('blur', True, extent)])
                   for extent in augmented_extents)
    return {'schema_version': 1, 'kind': 'seed_summary', 'conditions': summaries,
            'paired_comparisons': paired, 'four_conditions_present': complete}


def _output_file(output):
    output = Path(output)
    if output.suffix.lower() != '.json':
        raise ValueError('Output must have a .json extension')
    if output.exists():
        raise FileExistsError(output)
    return output


def write_report(report, output):
    """Save the analysis as JSON."""
    output = _output_file(output)
    body = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + '\n'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        handle.write(body)


def _test_loader(data_root):
    from torch.utils.data import DataLoader
    from torchvision.datasets import CIFAR10

    dataset = CIFAR10(root=data_root, train=False, download=False,
                      transform=cw3.build_test_transform())
    if len(dataset) != CIFAR10_TEST_SIZE:
        raise ValueError(f'Expected {CIFAR10_TEST_SIZE} CIFAR-10 test images, found {len(dataset)}')
    return DataLoader(dataset, batch_size=128, shuffle=False)


def _evaluate_checkpoint(record_bytes, checkpoint, loader, *, device, ks, fill):
    settings = json.loads(record_bytes)['settings']
    weight_bytes = checkpoint.read_bytes()
    model = cw3.build_model(pool=settings['pool'], seed=settings['seed'],
                            width=settings.get('width', 64), n_blocks=settings['n_blocks']).to(device)
    model.load_state_dict(torch.load(BytesIO(weight_bytes), map_location=device, weights_only=True))
    report = analyse_shifts(model, loader, training_shift=settings['max_shift'] if settings['augment'] else 0,
                            fill=fill, ks=ks, layer_specs=poolnet_layer_specs(model),
                            settings=settings, kind='checkpoint_evaluation')
    report['provenance'] = {
        'checkpoint': checkpoint.name,
        'checkpoint_sha256': hashlib.sha256(weight_bytes).hexdigest(),
        'settings_sha256': hashlib.sha256(record_bytes).hexdigest(),
        'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'evaluation_model_source_sha256': hashlib.sha256(Path(cw3.__file__).read_bytes()).hexdigest(),
        'dataset': 'CIFAR-10 test split',
    }
    return report


def analyse_study(results_dir, checkpoints_dir, data_root, *, device=cw3.DEVICE):
    """Compare feature stability at 6 and 8 pixels across the four main conditions."""
    results_dir, checkpoints_dir = Path(results_dir), Path(checkpoints_dir)
    inputs = []
    missing = []
    for pool, augment, seed in product(('max', 'blur'), (False, True), range(3)):
        tag = 'aug4' if augment else 'noaug'
        stem = f'valsplit42_{pool}_{tag}_d3_lr0.1_e30_seed{seed}'
        record_path = results_dir / f'{stem}.json'
        checkpoint = checkpoints_dir / f'{stem}.pt'
        inputs.append((record_path, checkpoint, pool, augment, seed))
        missing.extend(str(path) for path in (record_path, checkpoint) if not path.is_file())
    if missing:
        raise FileNotFoundError('\n'.join(missing))

    runs = []
    for record_path, checkpoint, pool, augment, seed in inputs:
        record_bytes = record_path.read_bytes()
        settings = json.loads(record_bytes)['settings']
        expected = {'pool': pool, 'augment': augment, 'seed': seed, 'max_shift': 4,
                    'n_blocks': 3, 'n_epochs': 30, 'lr': 0.1}
        if any(settings.get(name) != value for name, value in expected.items()):
            raise ValueError(f'Unexpected training settings in {record_path.name}')
        runs.append((record_bytes, checkpoint))

    loader = _test_loader(data_root)
    shifts = (6, 8)
    reports = [_evaluate_checkpoint(record, checkpoint, loader, device=device, ks=shifts, fill=0.)
               for record, checkpoint in runs]
    summary = summarise_runs(reports)
    summary['sample_count'] = len(loader.dataset)
    summary['shift_distances'] = list(shifts)
    summary['runs'] = [{'settings': report['settings'], **report['provenance']} for report in reports]
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    run.add_argument('--output', required=True)
    run.add_argument('--padding', choices=['mean', 'black'], required=True)
    run.add_argument('--ks', nargs='+', type=int, default=list(range(9)))
    run.add_argument('--device', default='cpu')
    run.add_argument('--result', required=True, type=Path)
    run.add_argument('--checkpoint', required=True, type=Path)
    run.add_argument('--data-root', required=True)
    study = commands.add_parser('study')
    study.add_argument('--results-dir', default='results')
    study.add_argument('--checkpoints-dir', default='results')
    study.add_argument('--data-root', default='data')
    study.add_argument('--device', default=str(cw3.DEVICE))
    study.add_argument('--output', required=True)
    summary = commands.add_parser('summarise')
    summary.add_argument('--inputs', nargs='+', required=True)
    summary.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = _output_file(args.output)
    if args.command == 'summarise':
        report = summarise_runs([json.loads(Path(path).read_text()) for path in args.inputs])
    elif args.command == 'study':
        report = analyse_study(args.results_dir, args.checkpoints_dir, args.data_root, device=args.device)
    else:
        torch.set_num_threads(2)
        fill = 0. if args.padding == 'mean' else [-m / s for m, s in zip(cw3.CIFAR10_MEAN, cw3.CIFAR10_STD)]
        report = _evaluate_checkpoint(args.result.read_bytes(), args.checkpoint, _test_loader(args.data_root),
                                      device=args.device, ks=args.ks, fill=fill)
        report['protocol']['padding_name'] = args.padding
    write_report(report, output)
    print(f'Saved {output}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError, KeyError) as error:
        raise SystemExit(f'Analysis failed: {error}')
