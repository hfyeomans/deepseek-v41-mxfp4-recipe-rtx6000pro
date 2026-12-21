"""Emit the seven E69a.3 continuation controls. Pass the local Flash-1214 snapshot directory."""
import json
import random
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

from audit_replay import digest


END = 12288
REV = 'f9b5a5761fc8baf7223446708b67de7f30993d2d'
SOURCES = {
    'new-e58': ['evidence/e58/README.md'],
    'new-e60': ['evidence/e60/README.md'],
    'new-e61': ['evidence/e61/README.md'],
    'config': ['scripts/serve_config.py'],
    'generator': ['recipe-generator/emit_recipe.py', 'recipe-generator/placement_calc.py'],
    'placement': ['scripts/kt-export-bench.py', 'scripts/expert_placement.py'],
    'tests': ['scripts/tests/test_serve_config.py', 'scripts/tests/test_evidence_manifest.py'],
}


def prompts(snapshot):
    here = Path(__file__).resolve().parent
    prior = {r['doc']: r['ids_hash'] for r in map(json.loads, (here / 'graph-scores.jsonl').read_text().splitlines())
             if r.get('arm') == 'native-obs1' and r.get('replicates') == 3}
    tokenizer = Tokenizer.from_file(str(snapshot / 'tokenizer.json'))
    rng = random.Random(6914)
    for name, files in SOURCES.items():
        text = '\n\n'.join(subprocess.check_output(['git', 'show', f'{REV}:{f}'], text=True,
                                                   cwd=here.parents[1]) for f in files)
        # Appending text can change the last prompt token. Split the ID stream, never the source text.
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        start = 0 if name in prior else rng.randrange(len(tokens) - END)
        ids, target = tokens[start:start + END], tokens[start + END]
        if name in prior:
            assert digest(ids) == prior[name]
        yield name, dict(ids=ids, offset=start, target=target)


if __name__ == '__main__':
    print(json.dumps(dict(prompts(Path(sys.argv[1])))))
