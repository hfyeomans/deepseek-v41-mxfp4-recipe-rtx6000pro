"""E60d: compare the same prefill rows on CPU and GPU. PYTHONPATH=scripts."""
import argparse
import json
from pathlib import Path
import random
from statistics import median

from evidence_manifest import stamp_or_exit
from short import check_shape, run_batch


def schedule(held_out):
    rng = random.Random(6041 if held_out else 6040)
    for i in range(3):
        sizes = [255, 256, 384, 448, 512, 576, 640, 768, 896, 1023, 1024, 1280]
        rng.shuffle(sizes)
        for index, size in enumerate(sizes):
            for width in ((1, 4) if (i+index) % 2 else (4, 1)):
                yield size, width, i


def inputs(size, width, i, held_out):
    # Keep the first admission on CPU in both arms. Only the second wave
    # crosses the cutoff. Match its total row count to the solo request.
    q, r = divmod(size, 3)
    lengths = [size] if width == 1 else [48] + [q + (j < r) for j in range(3)]
    rng = random.Random(f'e60d-{held_out}-{size}-{width}-{i}')
    words = 'red blue green black white orange yellow brown pink gray'.split()
    # A fixed first word avoids a second token for an unprefixed color.
    prefix = 'Count each color in this list and return the counts as JSON:\nred '
    return lengths, [prefix + ' '.join(rng.choices(words, k=n-18)) for n in lengths]


def main(path, held_out):
    report = {'runs': [], 'held_out': held_out}
    stamp_or_exit(report, path, 'e60/crossover.py')
    cfg = json.loads(path.with_name('manifest.json').read_text())['config']
    threshold = int(cfg['KT_GPU_PREFILL_MIN_TOKENS'])
    assert cfg['KT_GPU_PREFILL_LOG'] == '1' and 256 <= threshold <= 1024
    for size, width, i in schedule(held_out):
        lengths, texts = inputs(size, width, i, held_out)
        rows, seconds, trace = run_batch(report['evidence']['container_id'], [(s, False) for s in texts], i)
        report['runs'].append(dict(size=size, width=width, index=i, requests=rows, seconds=seconds, trace=trace))
        path.write_text(json.dumps(report)+'\n')
        actual = [r['prompt_tokens'] for r in rows]
        assert actual == lengths, (actual, lengths)
        streamed = check_shape(actual, '\n'.join(trace), threshold=threshold)
        print(size, width, i, 'GPU' if streamed else 'CPU',
              round(median(r['ttft_ms'] for r in rows[-3:]), 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--held-out', action='store_true', help='Use new prompts to confirm a selected cutoff')
    args = parser.parse_args()
    main(args.output, args.held_out)
