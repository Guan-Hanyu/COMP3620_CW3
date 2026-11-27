"""Execute the B draft in a fresh isolated kernel and record its actual scope."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager


def named_nodes(text):
    return {node.name: ast.dump(node) for node in ast.parse(text).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', required=True, type=Path)
    parser.add_argument('--work-root', required=True, type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    notebook_path = here / 'NB2_B_analysis_draft.ipynb'
    nb = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(nb)
    code_cells = [cell for cell in nb.cells if cell.cell_type == 'code']
    assert code_cells[0].source.startswith('QUICK = True')
    visible = {}
    for cell in code_cells:
        visible.update(named_nodes(cell.source))
    source_text = (args.source_root / 'b_analysis.py').read_text()
    expected = named_nodes(source_text)
    for name in set(expected) - {'main', 'write_report'}:
        assert visible.get(name) == expected[name], f'Visible source differs: {name}'
    model_expected = named_nodes((args.source_root / 'cw3.py').read_text())
    assert visible['BlurPool'] == model_expected['BlurPool']
    assert nb.metadata.b_draft.analysis_source_sha256 == hashlib.sha256(source_text.encode()).hexdigest()

    root = args.work_root
    root.mkdir(parents=True, exist_ok=True)
    for name in ['cw3.py', 'b_analysis.py']:
        shutil.copyfile(args.source_root / name, root / name)
    data = root / 'notebooks' / 'records'
    data.mkdir(parents=True, exist_ok=True)
    for path in (here / 'records').iterdir():
        shutil.copyfile(path, data / path.name)
    kernels = root / 'kernels'
    spec = kernels / 'b-draft-verification'
    spec.mkdir(parents=True, exist_ok=True)
    (spec / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'B draft verification', 'language': 'python'}))
    os.environ.setdefault('IPYTHONDIR', str(root / 'ipython'))
    os.environ.setdefault('JUPYTER_RUNTIME_DIR', str(root / 'runtime'))
    manager = KernelManager(kernel_name='b-draft-verification',
                            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]))
    client = NotebookClient(nb, km=manager, timeout=180, allow_errors=False,
                            resources={'metadata': {'path': str(root)}})
    started = time.perf_counter()
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    elapsed = time.perf_counter() - started
    errors = [output for cell in nb.cells if cell.cell_type == 'code'
              for output in cell.outputs if output.output_type == 'error']
    assert not errors
    assert all(cell.execution_count is not None for cell in nb.cells if cell.cell_type == 'code')
    text = '\n'.join(output.get('text', '') for cell in nb.cells if cell.cell_type == 'code'
                     for output in cell.outputs if output.output_type == 'stream')
    assert 'No empirical conclusion is produced.' in text
    assert '"formal_reports_loaded": 0' in text
    assert '"four_condition_evidence_present": false' in text
    assert '"synthetic_cache_rejected": true' in text
    assert elapsed < 300, 'The diagnostic draft exceeded five minutes'
    nbformat.write(nb, notebook_path)
    record = {
        'verification_date': '2026-11-27',
        'notebook': notebook_path.name,
        'executed_code_cells': len(code_cells),
        'total_cells': len(nb.cells),
        'elapsed_seconds': round(elapsed, 3),
        'fresh_kernel': True,
        'visible_core_source_matches_tested_module': True,
        'quick': True,
        'diagnostic_kind': 'synthetic_demo',
        'formal_reports_loaded': 0,
        'four_condition_evidence_present': False,
        'synthetic_cache_guard_verified': True,
        'full_group_training_included': False,
        'school_kernel_verified': False,
        'notebook_sha256': hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
        'analysis_source_sha256': hashlib.sha256(source_text.encode()).hexdigest(),
        'note': 'B-only executable draft; not a completed final NB2 or evidence of model robustness.'
    }
    (here / 'B_NOTEBOOK_VERIFICATION.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
