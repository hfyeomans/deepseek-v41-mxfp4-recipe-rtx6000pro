#!/usr/bin/env python3
"""A correct intermediate number or an unchanged total must not hide a failure."""
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

scripts = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(scripts))
bench = runpy.run_path(str(scripts / 'bench-gsm8k.py'))


def test_final_integer():
    answer = bench['final_integer']
    assert answer('A total of 32.\n#### -1,234\n') == '-1234'
    assert answer('6 + 8 = 14\n#### 0') == '0'
    for text in ('', '14', '#### 14.5', '#### 1,4', '#### 14\n#### 12', '#### 14\nActually 12'):
        assert answer(text) is None, text


def test_paired_results():
    grade = bench['grade']
    expected = ['4', '7', '5']
    rows = [dict(index=i, text=text, finish='stop', inputs=8, outputs=2)
            for i, text in enumerate(('#### 4', '#### 6', '#### 5'))]
    a = grade(expected, rows)
    b = grade(expected, [dict(rows[2], text='Answer:\n#### 5', outputs=5), dict(rows[1], text='#### 7'),
                         dict(rows[0], finish='length')])
    assert a['failed'] == [1] and b['failed'] == [0]
    assert bench['compare'](a, b) == dict(changed_text=[1, 2], changed_answer=[1], changed_verdict=[0, 1],
                                          changed_usage=[2], changed_finish=[0])
    c = grade(expected, [dict(rows[0], inputs=9), dict(rows[1], inputs=7, finish='length'), rows[2]])
    assert bench['compare'](a, c) == dict(changed_text=[], changed_answer=[], changed_verdict=[],
                                          changed_usage=[0, 1], changed_finish=[1])
    for bad in (rows[:-1], [rows[0], rows[0], rows[1]], rows + [rows[0]]):
        try:
            grade(expected, bad)
        except ValueError:
            continue
        raise AssertionError('accepted a missing or repeated item')


def test_sampled_export_requires_explicit_temperature():
    generate = bench['generate']
    model = dict(id=bench['MODEL'], flare={'sampling_ranges': {'temperature': {'min': .2, 'max': 1.}}})
    sent = []

    def reply(url, model, messages, **kwargs):
        sent.append((kwargs['temperature'], kwargs['seed']))
        return SimpleNamespace(reasoning='', prompt_tokens=8, completion_tokens=3, finish_reason='stop',
                               raw_usage={}, text='#### 8', ttft_s=.1, total_s=.2)

    with TemporaryDirectory() as d, patch.dict(generate.__globals__, get_json=lambda url: {'data': [model]},
                                              chat_stream=reply):
        output = Path(d) / 'capture.jsonl'
        try:
            generate('local', ['4+4'], False, output)
        except ValueError:
            pass
        else:
            raise AssertionError('silently sampled a greedy benchmark')
        assert not output.exists() and not sent
        generate('local', ['4+4'], False, output, temperature=1, seed=37)
        assert sent == [(1, 37)]


if __name__ == '__main__':
    test_final_integer()
    test_paired_results()
    test_sampled_export_requires_explicit_temperature()
