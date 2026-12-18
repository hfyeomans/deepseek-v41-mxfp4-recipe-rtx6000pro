"""Build the E60d 896-row inputs in the pinned a79fd89 checkout, then stream them."""
import argparse
import json
from pathlib import Path
import random
from statistics import median


SCORED = (
    'scripts/bench-b2-uva-moe.py', 'scripts/evidence_manifest.py',
    'scripts/expert_placement.py', 'scripts/kt-export-bench.py',
    'docs/CONFIG.md', 'docs/FEASIBILITY.md', 'docs/HARDWARE.md',
    'docs/research/BINDER-RESEARCH-2026-10.md',
    'docs/research/EXTERNAL-RECIPE-EVALUATION-MLX-STREAM-EXL3.md',
    'docs/research/HETEROGENEOUS-ROUTING-AND-OPTIMIZATION-NOTES.md',
    'docs/research/OPEN-SOURCE-PLAN.md', 'docs/research/TENSORFOLD-ASSESSMENT-2026-10.md',
)
TIMED = {
    'code': ('scripts/serve_config.py', 'scripts/tests/test_serve_config.py',
             'scripts/nll-score.py', 'scripts/tests/test_indexer_row_tiling.py'),
    'prose': ('docs/research/MAINTAINABILITY-REVIEW-2026-09.md',
              'docs/research/MIGRATION-ROADMAP-PYTHON-TO-NATIVE-HYBRID.md',
              'docs/research/BIOS-TIER3-OVERCLOCK-RESEARCH.md'),
}


def build(root, tokenizer):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    def take(ids, count, prefix=''):
        # Avoid a partial UTF-8 character or a BPE merge at a cut.
        length = count - len(encode(prefix))
        while len(ids) >= length:
            part = ids[:length]
            text = prefix + tok.decode(part, skip_special_tokens=False)
            if '\ufffd' not in text and encode(text) == encode(prefix) + part:
                del ids[:length]
                return text
            del ids[0]
        raise ValueError(f'Not enough tokens for {count} rows')

    (root/'refs').mkdir(parents=True)
    (root/'windows').mkdir()
    for i, name in enumerate(SCORED):
        ids = encode(Path(name).read_text())
        reference = []
        for j, n in enumerate((896, 920, 944, 960, 992, 1023)):
            text = take(ids, n)
            (root/'windows'/f'0{i:02d}-{j:02d}.txt').write_text(text)
            reference.extend(encode(text))
        (root/'refs'/f'0{i:02d}.json').write_text(json.dumps(dict(source=name, token_ids=reference)))

    prompts = {family: encode('\n\n'.join(Path(p).read_text() for p in files))
               for family, files in TIMED.items()}
    rng = random.Random(6044)
    batches = []
    for i in range(3):
        order = [(f, n, w) for f in TIMED for n in (895, 896, 960, 1023, 1024) for w in (1, 4)]
        rng.shuffle(order)
        for family, n, width in order:
            q, r = divmod(n, 3)
            lengths = [n] if width == 1 else [48] + [q + (j < r) for j in range(3)]
            prefix = ('Explain what this code does and give a test case:\n\n' if family == 'code'
                      else 'Summarize the main point and the supporting evidence:\n\n')
            # The non-thinking single-user 1214 template contributes four IDs.
            texts = [take(prompts[family], length-4, prefix) for length in lengths]
            batches.append(dict(size=n, width=width, family=family, index=i, lengths=lengths, texts=texts))
    (root/'batches.json').write_text(json.dumps(batches))


def stream(root, output):
    from evidence_manifest import stamp_or_exit
    from short import check_shape, run_batch
    report = {'runs': []}
    stamp_or_exit(report, output, 'e60/natural.py')
    cfg = json.loads(output.with_name('manifest.json').read_text())['config']
    cutoff = int(cfg['KT_GPU_PREFILL_MIN_TOKENS'])
    assert cfg['KT_GPU_PREFILL_LOG'] == '1' and cutoff in (896, 1024)
    for batch in json.loads((root/'batches.json').read_text()):
        prompts = [(s, False) for s in batch.pop('texts')]
        rows, seconds, trace = run_batch(report['evidence']['container_id'], prompts, batch['index'])
        report['runs'].append(dict(**batch, requests=rows, seconds=seconds, trace=trace))
        output.write_text(json.dumps(report)+'\n')
        actual = [row['prompt_tokens'] for row in rows]
        assert actual == batch['lengths'], (actual, batch['lengths'])
        check_shape(actual, '\n'.join(trace), threshold=cutoff)
        print(batch['family'], batch['size'], batch['width'], batch['index'],
              round(median(row['ttft_ms'] for row in rows[-3:]), 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--tokenizer', type=Path, help='Build inputs using the local 1214 tokenizer.json')
    mode.add_argument('--output', type=Path, help='Stream existing inputs and record the run')
    args = parser.parse_args()
    if args.tokenizer:
        build(args.fixtures, args.tokenizer)
    else:
        stream(args.fixtures, args.output)
