"""E72e. From the pinned readout root. Offline unless --send-to is explicit."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import runpy
import sys
import time

sys.path.insert(0, str(Path.cwd() / 'scripts'))
from openai_client import chat_stream

ANSWERS = {'code': '/engram-packed', 'prose': '1317'}


def check_split(texts):
    # Catch duplicated excerpts, even in different files. Short n-grams are the signal.
    def spans(text):
        s = ' '.join(text.split())
        return (s[i:i+48] for i in range(len(s) - 47))

    seen = set()
    for name in ('synthetic', 'mixed', 'code', 'prose'):
        if not seen.isdisjoint(spans(texts[name])):
            raise ValueError(f'overlapping fixture: {name}')
        seen.update(spans(texts[name]))


def prompts():
    # No wait-ready main, helper requests, or tokenization in the timed path.
    ready = runpy.run_path('scripts/wait-ready.py')
    rng = random.Random(0)
    synthetic = ' '.join(f"{rng.choice(ready['_PRIME_WORDS'])}{rng.randrange(100)}"
                         for _ in range((8192 + ready['PRIME_TAIL_TOKENS']) // 2))
    corpus = Path('scripts/fixtures/nll-corpus')
    mixed = '\n\n'.join([(corpus / '08-bench-decode-py.txt').read_text(),
                         ''.join((corpus / '07-serve-hybrid-sh.txt').read_text().splitlines(True)[:84]),
                         (corpus / '01-readme-early.txt').read_text()])
    done = '\n\nReply with the single word DONE.'
    texts = {'synthetic': synthetic + done, 'mixed': mixed + done}

    code = Path('scripts/serve_config.py').read_text()
    code = code[code.index('def container_env('):code.index('def main(')]
    with Path('docs/BIOS-OPTIMIZATION-GUIDE.md').open() as f:
        prose = f.read(32768)
    if 'SGLANG_DSV41_ENGRAM_PACKED_DIR=/engram-packed' not in code or 'AMI, version **1317**' not in prose:
        raise ValueError('held-out answer changed; check the readout')
    texts['code'] = code + '\n\nIn container_env, what absolute path is assigned to SGLANG_DSV41_ENGRAM_PACKED_DIR when enabled? Reply with only the path.'
    texts['prose'] = prose + '\n\nWhich AMI BIOS version is listed under Inventory? Reply with just the four digits.'
    check_split(texts)
    return texts


def fingerprints(texts):
    return {k: hashlib.sha256(v.encode()).hexdigest() for k, v in texts.items()}


def length_ok(name, n):
    if not isinstance(n, int) or n <= 0:
        return False
    if name == 'synthetic':
        return n == 9205
    if name == 'mixed':
        return 9100 <= n <= 9205 and n % 16 != 0
    return True


def run(texts, arm, first, url, model, meter=None):
    follow = 'prose' if first == 'code' else 'code'
    result = dict(arm=arm, model=model, first=first, sha256=fingerprints(texts), requests=[],
                  diagnostic=meter is not None, valid=False, prime_s=0.0, start_ns=time.time_ns())
    spent = 0.0
    for name in ([] if arm == 'none' else [arm]) + [first, follow]:
        stage = 'prime' if name == arm else 'first' if name == first else 'followup'
        if meter:
            meter.capture(stage)
        messages = [dict(role='user', content=texts[name])]
        start_ns = time.time_ns()
        start = time.perf_counter()
        try:
            r = chat_stream(url, model, messages, max_tokens=4 if stage == 'prime' else 12, timeout=600)
        except Exception as exc:
            result['error'] = dict(stage=stage, error=type(exc).__name__, wall_s=time.perf_counter() - start)
            return result
        wall = time.perf_counter() - start
        details = r.raw_usage.get('prompt_tokens_details') or {}
        cached = details.get('cached_tokens', r.raw_usage.get('cached_tokens'))
        valid = (length_ok(name, r.prompt_tokens) and r.stream_token_events > 0 and not r.reasoning
                 and (cached is None or 0 <= cached <= 8)  # allow only a tiny shared chat prefix
                 and (meter is None or meter.tokens[name] == r.prompt_tokens)
                 and r.finish_reason == 'stop' and r.text.strip() == ANSWERS.get(name, 'DONE'))
        result['requests'].append(dict(stage=stage, name=name, start_ns=start_ns, end_ns=time.time_ns(),
                                       prompt_tokens=r.prompt_tokens, ttft_s=r.ttft_s, wall_s=wall,
                                       total_s=r.total_s, cached_tokens=cached, usage=r.raw_usage, reply=r.text,
                                       finish=r.finish_reason, valid=valid))
        if stage == 'prime':
            result['prime_s'] = wall
        elif valid:
            result[stage + '_charge_s'] = spent + r.ttft_s
        if not valid:
            return result
        spent += wall
    if meter:
        result['packed'] = meter.report(arm, first, follow)
    result['valid'] = True
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--send-to', metavar='BASE_URL', help='live: one fresh already-ready, unprimed server')
    ap.add_argument('--arm', choices=('none', 'synthetic', 'mixed'))
    ap.add_argument('--first', choices=ANSWERS)
    ap.add_argument('--model', default='dsv41-flash-hybrid')
    ap.add_argument('--page-map', type=Path, help='diagnostics only: precomputed pages.py output')
    ap.add_argument('--packed-dir', type=Path, help='diagnostics only: active ENGRAM_PACKED_DIR')
    args = ap.parse_args()
    texts = prompts()
    if not args.send_to:
        print(json.dumps(dict(offline=True, sha256=fingerprints(texts), chars={k: len(t) for k, t in texts.items()})))
        return 0
    if not args.arm or not args.first:
        ap.error('--send-to requires --arm and --first')
    if bool(args.page_map) != bool(args.packed_dir):
        ap.error('pass --page-map and --packed-dir together')
    meter = None
    if args.page_map:
        from pages import Meter
        meter = Meter(args.page_map, args.packed_dir, fingerprints(texts))
    result = run(texts, args.arm, args.first, args.send_to, args.model, meter)
    print(json.dumps(result))
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    sys.exit(main())
