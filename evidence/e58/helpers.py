"""Secondary HumanEval check: supply the original prompt helpers to the tests.

Run from the recipe root with one or more bench-humaneval.py output directories.
Never run generated Python on the host. Leave the original scores untouched.
"""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


def check(directory, problems, scorer):
    raw = json.loads((directory / 'results.json').read_text())
    samples = {s['task_id']: s for s in map(json.loads, (directory / 'samples.jsonl').read_text().splitlines())}
    assert len(samples) == len(raw) == len(problems) == 164
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / 'programs').mkdir()
        (work / 'runner.py').write_text(scorer['RUNNER'])
        for problem in problems:
            name = problem['entry_point']
            prefix, target, _ = problem['prompt'].partition(f'def {name}(')
            assert target
            if not any(isinstance(node, ast.FunctionDef) for node in ast.parse(prefix).body):
                continue
            task = problem['task_id']
            key = f"{scorer['task_index'](task):03d}"
            program = samples[task]['program']
            # Restore the fixture's helpers for the checks, even if the model
            # supplied its own version. Never replace the function being tested.
            source = f"{program}\n\n{prefix}\nimport random\nrandom.seed(58)\n{problem['test']}\n\ncheck({name})\n"
            (work / 'programs' / f'{key}.py').write_text(source)
        subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--entrypoint', 'python3',
                        '-v', f'{work}:/work:ro', '-v', f'{work}:/out', 'dsv41-kt:recipe',
                        '/work/runner.py', '20', '58'], check=True)
        checked = json.loads((work / 'results.json').read_text())
    assert set(checked) == {'010', '032', '038', '050'}
    return {k: [raw[k]['passed'], checked[k]['passed']] for k in sorted(checked)}


if __name__ == '__main__':
    scorer = runpy.run_path('scripts/bench-humaneval.py')
    dataset = scorer['DEFAULT_DATASET']
    problems = scorer['load_problems'](dataset)
    for directory in map(Path, sys.argv[1:]):
        report = json.loads((directory / 'report.json').read_text())
        assert report['dataset_sha256'] == hashlib.sha256(dataset.read_bytes()).hexdigest()
        print(json.dumps({'run': str(directory), 'original_and_restored': check(directory, problems, scorer)}))
