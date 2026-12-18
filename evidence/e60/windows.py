"""Build a changed-path corpus for nll-score.py without changing E52's fixtures."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer


def windows(ids, cutoff):
    # Exercise both edges per document. Split the interior evenly so that
    # no short tail falls back onto the unchanged CPU path.
    upper = 1023
    parts = round(len(ids) / ((cutoff + upper) / 2)) - 2
    middle = ids[cutoff:-upper]
    yield ids[:cutoff]
    for i in range(parts):
        yield middle[i*len(middle)//parts:(i+1)*len(middle)//parts]
    yield ids[-upper:]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer', help='Local Flash-1214 tokenizer.json')
    parser.add_argument('cutoff', type=int)
    parser.add_argument('output', type=Path, help='New directory outside the source corpus')
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    docs = sorted(Path('evidence/e52/a/nll/baseline').glob('0*.json'))
    assert len(docs) == 8
    files = {}
    for doc in docs:
        ids = json.loads(doc.read_text())['token_ids']
        pieces = list(windows(ids, args.cutoff))
        assert sum(pieces, []) == ids
        for i, part in enumerate(pieces):
            assert args.cutoff <= len(part) <= 1023, (doc.name, len(part))
            text = tokenizer.decode(part, skip_special_tokens=False)
            assert tokenizer.encode(text, add_special_tokens=False).ids == part
            files[f'{doc.stem}-{i:02d}.txt'] = text
    args.output.mkdir()
    for name, text in files.items():
        (args.output/name).write_text(text)
