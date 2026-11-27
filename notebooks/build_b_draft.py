"""Build the B-only notebook from inspected, tested source definitions."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path)
    args = parser.parse_args()
    target = Path(__file__).resolve().parent
    source_root = args.source_root or target.parent
    analysis_source = (source_root / 'b_analysis.py').read_text()
    model_source = (source_root / 'cw3.py').read_text()
    analysis_nodes = {n.name: n for n in ast.parse(analysis_source).body
                      if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    model_nodes = {n.name: n for n in ast.parse(model_source).body
                   if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    cells = []

    def markdown(value):
        cells.append({'cell_type': 'markdown', 'metadata': {},
                      'source': textwrap.dedent(value).strip() + '\n'})

    def code(value):
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                      'outputs': [], 'source': textwrap.dedent(value).strip() + '\n'})

    def definitions(names, source=analysis_source, nodes=analysis_nodes):
        # Include decorators as well as the function/class body.
        lines = source.splitlines()
        selected = []
        for name in names:
            node = nodes[name]
            start = min([node.lineno] + [x.lineno for x in getattr(node, 'decorator_list', [])])
            selected.append('\n'.join(lines[start - 1:node.end_lineno]))
        code('\n\n\n'.join(selected))

    markdown('''
    # NB2: B contribution draft — anti-aliased pooling and shift analysis

    This is the B contribution for integration into the group experiment notebook.
    It contains executable key code, diagnostic checks and the formal-analysis entry point.
    The complete group training experiment and final findings are not yet supplied.

    The default quick run uses synthetic diagnostics and a real, attributed
    learning-rate table from C. Synthetic outputs are labelled and cannot establish the
    answer to the research question. No four-condition result is claimed here.
    ''')
    code('''
    QUICK = True

    import argparse
    from contextlib import contextmanager
    import csv
    from dataclasses import asdict, dataclass
    import hashlib
    import json
    import math
    from numbers import Integral
    from pathlib import Path
    import statistics
    import sys

    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    candidates = [Path.cwd(), Path.cwd().parent]
    PROJECT_ROOT = next((p for p in candidates if (p / 'cw3.py').is_file()
                         and (p / 'b_analysis.py').is_file()), None)
    if PROJECT_ROOT is None:
        raise FileNotFoundError('Open this notebook from the repository root or notebooks directory')
    sys.path.insert(0, str(PROJECT_ROOT))
    import cw3
    import b_analysis as io_helpers

    torch.set_num_threads(2)
    DEVICE = torch.device('cpu')
    DIRECTIONS = (('right', 1, 0), ('left', -1, 0), ('down', 0, 1), ('up', 0, -1))
    FORMAL_MANIFEST = PROJECT_ROOT / 'analysis' / 'b_formal_manifest.json'
    ''')
    markdown('''
    ## Question and planned comparison

    The group question is whether anti-aliased downsampling still improves
    small-shift robustness after translation augmentation. The four planned conditions
    combine ordinary/anti-aliased pooling with augmentation off/on, using at least three
    training seeds per condition. Learning rates are tuned separately by condition.

    The mechanism-based expectation is that filtering before subsampling
    may retain an advantage outside the augmentation range. This is an expectation to test,
    not a finding or a claim of exact translation invariance.

    Method reference: [Zhang (2019), Section 3.2](https://proceedings.mlr.press/v97/zhang19a.html).
    The following implementation retains a dense maximum before filtering and decimation.

    I filter before subsampling because striding keeps only one sampling grid and can alias
    high-frequency patterns. Low-pass filtering reduces this effect, but does not guarantee
    exact invariance for every shift. I also use [Azulay and Weiss (2019)](https://www.jmlr.org/papers/v20/19-519.html)
    to motivate checking the limits of translation augmentation.
    ''')
    definitions(['BlurPool'], model_source, model_nodes)
    code('''
    # Execute the visible component on a diagnostic input.
    dense_max = nn.MaxPool2d(2, stride=1)
    diagnostic_pool = nn.Sequential(dense_max, BlurPool(1))
    diagnostic_input = torch.arange(64., dtype=torch.float32).reshape(1, 1, 8, 8)
    diagnostic_output = diagnostic_pool(diagnostic_input)
    assert diagnostic_output.shape == (1, 1, 4, 4)
    assert list(diagnostic_pool[1].parameters()) == []
    assert torch.allclose(diagnostic_pool[1].kernel.sum(), torch.tensor(1.))
    print('Component diagnostic:', tuple(diagnostic_output.shape), 'fixed normalized filter')
    ''')
    markdown('''
    ## Metrics and spatial grids

    Accuracy compares a prediction with its label; consistency compares it
    with the prediction on the unshifted input. A constant classifier can be perfectly
    consistent while inaccurate, so both measures are needed.

    Feature outputs are compared on the original grid, on integer-aligned
    overlap, and on a common conservative interior region. Noninteger grid shifts and
    missing support yield null values with reasons. They are not rounded or treated as zero.
    The paired conditions use the same interior bound to avoid comparing different crops.
    ''')
    definitions(['LayerSpec', '_integer', 'poolnet_layer_specs'])
    definitions(['shift_with_fill', '_overlap', '_interior_mask', '_feature_sums', '_add_feature'])
    markdown('''
    The next cell handles feature snapshots and evaluation state. The following
    cell performs the actual accuracy, consistency and feature computations with the
    definitions visible above; it is not just an import of the analysis module.
    ''')
    definitions(['_capture_features', '_forward'])
    definitions(['analyse_shifts'])
    markdown('''
    ## Diagnostic execution — untrained model, synthetic inputs

    This check exercises all distances 0–8 and the inspected model geometry.
    Scores below describe a diagnostic run only; no robustness advantage is inferred.
    ''')
    code('''
    cw3.set_random_seed(0)
    diagnostic_model = cw3.PoolNet(pool='blur', width=4, n_blocks=3).to(DEVICE)
    images = torch.randn(4, 3, 32, 32)
    diagnostic_loader = DataLoader(TensorDataset(images, torch.arange(4)), batch_size=2)
    diagnostic_report = analyse_shifts(
        diagnostic_model, diagnostic_loader, training_shift=0, fill=0.,
        ks=tuple(range(9)), layer_specs=poolnet_layer_specs(diagnostic_model),
        kind='synthetic_demo')
    assert diagnostic_report['sample_count'] == 4
    assert len(diagnostic_report['shifts']) == 36
    assert len(diagnostic_report['features']) == 648
    deepest_interior = [row for row in diagnostic_report['features']
                        if row['layer'] == 'features.8' and row['scope'] == 'interior']
    assert all(row['relative_l2'] is None for row in deepest_interior)
    print('Diagnostic kind:', diagnostic_report['kind'])
    print('Prediction rows:', len(diagnostic_report['shifts']))
    print('Feature rows:', len(diagnostic_report['features']))
    print('Deepest-layer interior statuses:', sorted({row['status'] for row in deepest_interior}))
    ''')
    markdown('''
    ## Existing real record: C's initial learning-rate table

    The bundled CSV is attributed to C branch commit
    `d1aec070b579fca1f5c49772c8cb26a5a8614973` and is a snapshot, not newly generated results.
    It reports ordinary pooling without augmentation at three learning rates. It contains
    validation accuracy, not shifted accuracy or intermediate features, and does not record
    seed/width/epoch fields. It therefore does not supply the four-condition evidence below.
    ''')
    code('''
    tuning_path = PROJECT_ROOT / 'notebooks' / 'records' / 'c_lr_tuning_20261126.csv'
    with tuning_path.open(newline='') as handle:
        recorded_tuning = list(csv.DictReader(handle))
    assert len(recorded_tuning) == 3
    for row in recorded_tuning:
        print(row)
    ''')
    markdown('''
    ## Across-seed statistics

    Each trained model is the unit of replication. Directions are averaged
    inside each model before computing seed means, sample standard deviations and paired
    blur-minus-max differences. Synthetic demo reports are rejected by the summariser.
    Missing comparisons stay missing. A sample standard deviation is not a significance test.
    ''')
    definitions(['_model_metrics', '_spread', 'summarise_runs'])
    markdown('''
    ## Formal evidence entry point

    Quick mode loads actual cached analysis reports when a manifest is supplied.
    Without it, the draft reports the missing evidence explicitly. Full mode reruns B's
    analysis from real checkpoints and local test data; it does not train C's models or
    download data. C's training cells must be integrated for the complete group's NB2.
    ''')
    code('''
    def collect_formal_reports(manifest_path, quick):
        manifest = json.loads(manifest_path.read_text())
        runs = manifest.get('runs', [])
        if not runs:
            raise ValueError('The formal manifest must list actual trained runs')
        reports = []
        test_loader = None
        for run in runs:
            report_path = PROJECT_ROOT / run['analysis_report']
            if quick:
                report = json.loads(report_path.read_text())
            else:
                from torchvision import datasets
                if test_loader is None:
                    dataset = datasets.CIFAR10(
                        root=str(PROJECT_ROOT / manifest['data_root']), train=False,
                        download=False, transform=cw3.build_test_transform())
                    test_loader = DataLoader(dataset, batch_size=128, shuffle=False)
                settings_path = PROJECT_ROOT / run['settings']
                checkpoint = PROJECT_ROOT / run['checkpoint']
                settings = json.loads(settings_path.read_text())['settings']
                model = cw3.PoolNet(pool=settings['pool'], width=settings.get('width', 64),
                                   n_blocks=settings['n_blocks']).to(DEVICE)
                model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
                padding = manifest['padding']
                if padding not in ('mean', 'black'):
                    raise ValueError('Manifest padding must explicitly be mean or black')
                fill = 0. if padding == 'mean' else [-m/s for m, s in zip(cw3.CIFAR10_MEAN, cw3.CIFAR10_STD)]
                report = analyse_shifts(
                    model, test_loader, training_shift=settings['max_shift'] if settings['augment'] else 0,
                    fill=fill, ks=manifest['ks'], layer_specs=poolnet_layer_specs(model),
                    settings=settings, kind='checkpoint_evaluation')
                report['provenance'] = {'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
                io_helpers.write_report(report, report_path)
            if report.get('kind') != 'checkpoint_evaluation':
                raise ValueError('Formal evidence requires actual checkpoint evaluation reports')
            reports.append(report)
        return reports, summarise_runs(reports)

    if FORMAL_MANIFEST.exists():
        formal_reports, formal_summary = collect_formal_reports(FORMAL_MANIFEST, QUICK)
        print(json.dumps(formal_summary, indent=2))
    elif QUICK:
        formal_reports, formal_summary = [], None
        print('Formal trained-model evidence was not supplied. No empirical conclusion is produced.')
    else:
        raise FileNotFoundError('Full analysis requires analysis/b_formal_manifest.json and real trained inputs')
    ''')
    code('''
    # Negative diagnostic: a synthetic report must never be accepted as formal evidence.
    import tempfile
    synthetic_cache_rejected = False
    with tempfile.TemporaryDirectory() as temporary:
        cache = Path(temporary) / 'synthetic.json'
        manifest = Path(temporary) / 'manifest.json'
        cache.write_text(json.dumps(diagnostic_report, allow_nan=False))
        manifest.write_text(json.dumps({'runs': [{'analysis_report': str(cache)}]}))
        try:
            collect_formal_reports(manifest, quick=True)
        except ValueError as error:
            assert 'actual checkpoint' in str(error)
            synthetic_cache_rejected = True
        else:
            raise AssertionError('Synthetic output was incorrectly accepted as formal evidence')
    print('Synthetic cache rejected:', synthetic_cache_rejected)
    ''')
    markdown('''
    ## Interpretation to complete with actual evidence

    The final B section must explain the effects inside and outside the agreed
    augmentation range, where feature changes appear, seed variability and alternative
    explanations. Current synthetic checks and the one-condition learning-rate table do not
    answer those questions. D supplies the coordinated plots; A receives the explanation for NB3.

    C/D must confirm the final range, padding and directions. C then supplies
    tuned checkpoints and complete settings for matched seeds. If A changes model geometry,
    feature grids must be checked again. No finding is prewritten in this draft.
    ''')
    code('''
    notebook_state = {
        'quick': QUICK,
        'diagnostic_kind': diagnostic_report['kind'],
        'formal_reports_loaded': len(formal_reports),
        'four_condition_evidence_present': bool(formal_summary and formal_summary['four_conditions_present']),
        'synthetic_cache_rejected': synthetic_cache_rejected,
    }
    print(json.dumps(notebook_state, indent=2))
    ''')

    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python', 'version': '3.12'},
                             'b_draft': {'formal_results_supplied': False,
                                         'analysis_source_sha256': hashlib.sha256(analysis_source.encode()).hexdigest(),
                                         'model_source_sha256': hashlib.sha256(model_source.encode()).hexdigest(),
                                         'c_tuning_commit': 'd1aec070b579fca1f5c49772c8cb26a5a8614973'}}}
    for i, cell in enumerate(cells):
        cell['id'] = f'b-{i:02d}'
    output = target / 'NB2_B_analysis_draft.ipynb'
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    print(f'Built {output.name}: {len(cells)} cells')


if __name__ == '__main__':
    main()
