# E67: release parity on Flash-1214

**TP2 → TP3 → TP2 reproduced the same six programs on a clean checkout.** The [TP2](../e72/README.md#tp2-freeze) and [TP3](../e71/README.md) inference defaults stayed fixed. The [release checks](../../plan/EXPERIMENTS.md#release-parity) cover both existing installations and a clean setup on this [workstation](hardware.json).

## Switching preserved both recipes

| Checkout | TP2 ready | TP3 ready | TP2 ready again | Coding | Tool calls |
|---|---:|---:|---:|---:|---:|
| [Installed, `abd2938`](installed.jsonl) | 174.7 s | 95.7 s | 151.3 s | 6/6 | 6/6 |
| [Hardened, `5c050fe`](installed.jsonl) | 127.6 s | 93.7 s | 127.1 s | 6/6 | 6/6 |
| [Clean, `1ba3220`](clean.jsonl) | 308.9 s | 95.6 s | 143.3 s | 6/6 | 6/6 |

Each round trip kept one private endpoint, key and model name. At each start the client streamed `323`, called two tools in parallel and generated two HumanEval programs. Each program matched its counterpart byte for byte. Requests without credentials returned HTTP 401. Five invalid launches per start left the running container healthy. The return to TP2 restored its settings, image and overlay and freed the third GPU.

The clean install used a fresh KT image and overlay, the cached Flash-1214 checkpoint and an empty TP2 kernel cache. The first start included compilation. TP3 linked 148 files from the existing signed export into a separate install. We did not rebuild the export. The [README request](../../examples/openai-request.json) also returned `323` on all three starts. Different cache histories rule out a startup speed comparison.

## TP2 reproduced every coding verdict across the rebuild

The clean 262K default passed **160/164 HumanEval**. All 164 texts, programs, grades and exit codes matched both reference panels, including the four misses. The mixed run produced 21,504 tokens across 48 requests. Its longest update gap was 83 ms. All eight reasoning checks passed. After one disconnect, the three peers each finished 2,048 tokens.

| [Clean TP2 launches](tp2.jsonl) | Wall tok/s, C1 / C2 / C4 | Fresh input tok/s, 16K / 32K | First text, s, 16K / 32K | Retrieval input | Stress free MiB, GPU 0 / 1 |
|---|---:|---:|---:|---:|---:|
| 262K × 4 default | 57.98 / 80.38 / 117.45 | 4,472 / 4,593 | 3.576 / 6.959 | 255,388 | 76 / 107 |
| 262K × 4 repeat | 56.86 / 77.41 / 113.50 | 4,455 / 4,564 | 3.607 / 7.013 | 255,388 | 98 / 109 |
| 262K × 4 packed | 58.10 / 81.38 / 115.06 | 4,588 / 4,640 | 3.502 / 6.898 | 255,388 | 78 / 109 |
| 64K × 4 | 56.19 / 81.92 / 99.89 | 4,454 / 4,569 | 3.607 / 7.004 | 63,563 | 1,826 / 1,837 |
| 64K × 4 repeat | 56.69 / 73.17 / 101.13 | 4,461 / 4,519 | 3.595 / 7.066 | 63,563 | 1,902 / 1,855 |
| 512K × 1 | 57.44 | 4,581 / 4,626 | 3.499 / 6.922 | 511,145 | 1,596 / 1,431 |
| 1M × 1 | 58.10 | 4,523 / 4,602 | 3.552 / 6.954 | 1,022,456 | 276 / 191 |

Each row ran [full smoke](../../scripts/release-smoke.sh) on `1ba3220` with the [freeze fixtures](../e72/README.md#tp2-freeze). All seven retrieved 6/6 facts, matched 65,653 scores exactly and finished 256 tokens per slot above 95% fill. The 64K rows use the extra high-fill check. All 52 concurrent replies matched the [reference batches](tp2-replay.jsonl) counting duplicates. C3 and C4 sometimes assigned the two different replies to different callers. The [prefix gate](../../scripts/verify-batch-consistency.py) passed; it does not promise identical text across batch sizes.

The default, `PROFILE=adaptive` and restored default each returned 16 correct tool pairs. Rolling back from adaptive and from packed Engram restored the original arguments, settings, image and overlay. The adaptive check covered switching and tools only.

### Shared TP2 throughput still varies during compaction

Both default launches stayed within 3.2% of frozen C1 and C4 rates. C2 fell 7.1% on the repeat. Its three batches took 13.23, 13.51 and 12.59 s. The first two overlapped background memory compaction; the fastest was quiet.

At 64K, the first C4 median fell from 118.27 to 99.89 tok/s without daemon coverage. On repeat, two busy batches delivered 100.84 and 101.13 tok/s, the quiet batch 113.64. All three admitted four clients together. With two clients, all three matched seeds ran slower on the busy launch, by 8.1–11.9%.

The [host samples](tp2-host.jsonl) use the [E60 classifier](../e60/compaction.py) inside each decode window, excluding startup and both edges. No sampled interior had direct compaction stalls or swap-outs. This agrees with [earlier same-reply tests](../e60/README.md#e60f3-identical-replies-slowed-during-compaction). It cannot identify the cause of the unobserved first run. Keep the [frozen settings](../e64/architecture.md) and both repeats.

## The grader no longer mounts host files

The independent review at `5ce1767` found that generated Python ran as root with a writable host output directory. A harmless fixture confirmed the exposure. [HumanEval](../../scripts/bench-humaneval.py) now runs each submission as an unprivileged user in its own read-only container with resource limits, no network and no host mounts. The parent writes the results. Only use trusted local images. This limits exposure without making Docker a security boundary for hostile tenants.

| [Regraded inputs](regrade.jsonl) | Passed | Changed verdicts | Changed exit codes |
|---|---:|---:|---:|
| Saved TP2 programs | 160/164 | 0 | 0 |
| Saved TP3 programs | 160/164 | 0 | 0 |

All 164 reference solutions passed and all 164 deliberately broken controls failed. These are grader checks, not new model scores.

Other intentional changes: the launcher requires local serving images, rejects exposed key files and checks TP3 install permissions. Both benchmark clients that previously omitted credentials now authenticate. The TP2 build checks the KT wheel against a pinned digest. An altered wheel failed; all 75 installed KT files matched the previous image. See [what the operator must trust](../../docs/CONFIG.md#authentication-and-trust).

## The launcher kept its settings

All 79 settings retained their defaults and destinations. The registry matched 2,430 reference cases, including 1,772 refusals. The 71 offline checks covered commands, help, manifests and bad inputs. The new restrictions above and Docker loopback normalization have separate tests. Replaying all 69 [overlay patches](../../patches/sglang/README.md#apply) on a fresh checkout reproduced the pinned tree.

| Scope | `abd2938` | After cleanup |
|---|---:|---:|
| First-party recipe code lines | 11,352 | 10,442 |
| Standalone comments | 698 | 181 |
| Nonblank docstring lines | 1,169 | 679 |
| README words | 4,231 | 782 |
| Other guide words, 15 files | 125,311 | 53,438 |

Code counts exclude blank lines, standalone comments, Python docstrings, tests, vendored sources, patches, generated output, evidence and sibling projects. Guide counts include commands and tables but exclude generated sections, plans, research, evidence and sibling projects. Historical results remain under their original checkpoint and driver. The [adaptive guide](../../docs/ADAPTIVE.md) separates both selectable modes from experimental placement. Score replays use the [frozen text at `f9b5a57`](../e69/README.md#fixed-input-scores-still-vary).
