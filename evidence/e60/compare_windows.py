"""Compare two nll-score.py runs on E60d windows, clustering by source document."""
import argparse
import json
import math
from pathlib import Path
import runpy


def compare(cutoff, control, candidate, refs=None):
    docs = sorted((refs or Path('evidence/e52/a/nll/baseline')).glob('0*.json'))
    assert len(docs) == (12 if refs else 8)
    pairs = []
    for doc in docs:
        reference = json.loads(doc.read_text())['token_ids']
        files = sorted(control.glob(f'{doc.stem}-*.json'))
        assert files and [p.name for p in files] == sorted(p.name for p in candidate.glob(f'{doc.stem}-*.json'))
        before, after = [], []
        offset = 0
        for path in files:
            a, b = (json.loads(p.read_text()) for p in (path, candidate/path.name))
            n = len(a['token_ids'])
            assert cutoff <= n <= 1023
            assert a['token_ids'] == b['token_ids'] == reference[offset:offset+n], path.name
            for row, scores in ((a, before), (b, after)):
                assert row['cached_tokens'] == 0 and row['prompt_tokens'] == n, path.name
                assert len(row['logprobs']) == n-1 and all(map(math.isfinite, row['logprobs'])), path.name
                scores.extend(row['logprobs'])
            offset += n
        assert offset == len(reference), doc.name
        pairs.append((after, before, len(before)))
    return runpy.run_path('scripts/nll-score.py')['pooled_stats'](pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cutoff', type=int)
    parser.add_argument('control', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--refs', type=Path, help='Reference IDs from natural.py instead of E52')
    args = parser.parse_args()
    print(json.dumps(compare(args.cutoff, args.control, args.candidate, args.refs), allow_nan=False))
