#!/usr/bin/env python3
"""Run only our own grading fixtures, never generated programs, on the host."""
import io
import json
import os
import random
import runpy
import string
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def test_greedy_benchmark_uses_the_served_model_contract():
    bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'bench-humaneval.py'))
    model = {'id': 'shared-alias'}
    sent = []

    def serve(req, timeout):
        if req.full_url.endswith('/v1/models'):
            return io.BytesIO(json.dumps({'data': [model]}).encode())
        sent.append(json.loads(req.data))
        return io.BytesIO(b'data: {"choices":[{"delta":{"content":"def f(): return 3"},"finish_reason":"stop"}],'
                          b'"usage":{"prompt_tokens":50,"completion_tokens":6}}\n\ndata: [DONE]\n')

    with tempfile.TemporaryDirectory() as directory, patch('urllib.request.urlopen', serve), \
            patch.dict(os.environ, EVIDENCE_MANIFEST='none', API_KEY='', API_KEY_FILE=''):
        root = Path(directory)
        data = root / 'problems.jsonl'
        data.write_text(json.dumps(dict(task_id='HumanEval/0', prompt='def f():', test='', entry_point='f')) + '\n')

        def generate(label):
            with patch.object(sys, 'argv', ['bench', '--phase', 'generate', '--model', model['id'],
                                             '--dataset', str(data), '--output-dir', str(root / label)]):
                bench['main']()

        generate('sglang')
        assert sent.pop()['chat_template_kwargs'] == {'thinking': False}
        limits = {'min': 0.2, 'max': 1.0}
        model['flare'] = {'sampling_ranges': {'temperature': limits}}
        try:
            generate('sample-only')
        except SystemExit as exc:
            assert 'greedy' in str(exc)
        else:
            raise AssertionError('reported greedy results from a sampling-only model')
        assert not sent
        limits['min'] = 0
        generate('fresh')
        generate('repeat')
        assert all(b['temperature'] == b['seed'] == 0 and b['chat_template_kwargs'] == {'enable_thinking': False}
                   for b in sent)
        assert len({b['cache_salt'] for b in sent}) == 2
        link = root / 'linked'
        link.mkdir()
        original = root / 'original'
        original.write_text('{}')
        (link / 'report.json').symlink_to(original)
        try:
            generate('linked')
        except SystemExit as exc:
            assert 'report.json' in str(exc)
        assert original.read_text() == '{}'


def test_default_dataset_matches_the_qualified_bytes():
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, HOME=directory):
        bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'bench-humaneval.py'))
        data = bench['DEFAULT_DATASET']
        data.parent.mkdir(parents=True)
        data.write_bytes(bench['gzip'].compress(b'{"task_id":"HumanEval/0"}\n'))
        try:
            bench['load_problems'](data)
        except SystemExit as exc:
            assert 'SHA256' in str(exc)
        else:
            raise AssertionError('accepted a different dataset at the default path')


def test_repeatable_grading():
    bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'bench-humaneval.py'))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        programs = root / 'programs'
        programs.mkdir()
        (programs / '038.py').write_text('''
from random import choice, randint
import string
import sys
print(''.join(choice(string.ascii_lowercase) for _ in range(randint(10, 20))),
      hash('HumanEval'), file=sys.stderr)
''')
        (programs / '130.py').write_text('assert 6 == 8\n')
        run = subprocess.run

        def grade(cmd, **kwargs):
            assert cmd[:2] == ['docker', 'run']
            assert not {'-v', '--mount', '--volume', '--privileged'} & set(cmd)
            assert {'--rm', '--read-only', '--pids-limit', '--memory'} <= set(cmd)
            for opt, value in [('--user', '65534:65534'), ('--network', 'none'), ('--pull', 'never'),
                               ('--cap-drop', 'ALL'), ('--security-opt', 'no-new-privileges')]:
                assert cmd[cmd.index(opt) + 1] == value
            assert str(root) not in ' '.join(cmd)
            with tempfile.TemporaryDirectory() as scratch:
                runner = bench['RUNNER'].replace('/work/programs', scratch)
                return run([sys.executable, '-c', runner, *cmd[cmd.index(bench['RUNNER']) + 1:]], **kwargs)

        draws = []
        for seed, parent_hash in ((0, '17'), (7, '19'), (0, '23')):
            with patch.dict(os.environ, PYTHONHASHSEED=parent_hash), patch('subprocess.run', grade):
                score = bench['score'](SimpleNamespace(image='fixture', timeout=5), root, test_seed=seed)
            assert score['failed'] == [130] and score['passed'] == 1
            assert score['excluding_mlx_stream_fails'] == {'n': 2, 'passed': 1}
            results = json.loads((root / 'results.json').read_text())
            assert results['038']['passed'] and not results['130']['passed']
            word, hashed = results['038']['stderr_tail'].split()
            rng = random.Random(seed)
            assert word == ''.join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(10, 20)))
            draws.append((word, hashed))
        assert draws[0] == draws[2] and draws[0][0] != draws[1][0]
        assert len({hashed for _, hashed in draws}) == 1


if __name__ == '__main__':
    test_greedy_benchmark_uses_the_served_model_contract()
    test_default_dataset_matches_the_qualified_bytes()
    test_repeatable_grading()
