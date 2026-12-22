# E67: release parity on Flash-1214

**Both clean defaults reproduced all 164 HumanEval programs against their own references.** Each passed 160. Keep the [TP2](../e72/README.md#tp2-freeze) and [TP3](../e71/README.md) settings. These [release checks](../../plan/EXPERIMENTS.md#release-parity) on the [same workstation](hardware.json) supplement the frozen benchmarks.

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

## TP3 restored greedy decoding after adaptive MTP-5

Across [three completed launches](tp3.jsonl), Hyperflare finished 3,020 requests, handled six intentional cancellations and reported zero failures. Each launch reproduced 390,546 scores over three passes, returned 16 correct tool pairs and released all four slots. Both standard launches selected the highest allowed score 4,096/4,096 times and matched all 40 reference batch replies.

| Clean TP3 | Completed | Wall tok/s, C1 / C2 / C4 | Fresh input tok/s, 16K / 32K | First text, s, 16K / 32K | Least free VRAM |
|---|---:|---:|---:|---:|---:|
| Standard | 2,107 | 151.42 / 251.25 / 381.60 | 24,112 / 25,901 | 0.666 / 1.236 | 2,971 MiB |
| Adaptive | 402 | 224.39 / 252.41 / 383.63 | 24,010 / 25,734 | 0.669 / 1.244 | 265 MiB |
| Standard again | 511 | 151.53 / 251.33 / 381.29 | 24,058 / 25,836 | 0.668 / 1.237 | 2,971 MiB |

Standard used temperature 0.2 for 512-token outputs and zero for prefill. Adaptive used 1 for both. Use [E64's matched runs](../e64/README.md#adaptive-finished-more-programs-but-started-them-later) to isolate drafting. After rollback all three wall rates returned within 0.1% of the first launch.

Standard retrieved 6/6 facts at 64K, 262K, 512K and 1M. The longest prompt held 1,022,456 tokens. It also passed the 21,504-token mixed run, four image checks and eight reasoning checks. With four requests of 261,120 input and 1,024 output tokens each, all four streamed together for 10.37 s on standard and 9.68 s on adaptive. Neither used host KV.

### Fixed inputs repeated. Live sessions depended on scheduling.

Standard matched all 1,319 GSM8K responses (1,277 correct). Its greedy programs matched both previous [151/164 HumanEval+ panels](../e71/qualified-plus.jsonl) by digest. We did not regrade those programs on Plus. Live coding passed 44/48 solo and 45/48 with four clients. Against E71, five shared replies changed, two gained a pass and none lost one.

The [16-client queue](tp3-queue.jsonl) finished in 103.94 and 98.29 s with four active slots. We replayed three changed long prompts and one control twice solo, reversing order, and twice with four clients staggered 150 ms apart. Within each schedule every reply repeated. Across schedules three diverged after 457, 1,154 and 1,926 characters. Each selected queued reply matched one of those two versions. Forced 512-token essays test repeatability, not correctness.

Adaptive passed [158/164 HumanEval and 149/164 Plus](tp3-coding.jsonl) at temperature 1. The two earlier seed-zero runs passed 151 and 150 on Plus and differed on 94 programs. The new run differed from them on 94 and 89. Keep adaptive optional. An earlier attempt stopped when the separate CPU grader hit its 2 GiB limit. We excluded that launch from the table and graded the repeat offline. Task 163 failed the base tests and exhausted the grader limit on a larger case. It counts as a miss.

### A free slot did not guarantee an immediate answer

On both standard launches, each cancellation freed a slot within 23 ms. Replacements finished 557 / 221 ms after disconnect following long-context tests, versus 143 / 109 ms on rollback. [Earlier starts](recovery-history.jsonl) with the same prompts also varied. Adaptive took 574 / 540 ms. Each surviving client received 46–50 updates while the replacement waited for first text. All replacements finished before their peers. The runs had different prior loads, so they cannot isolate the cause of the delay.

## OMP read and edited the same file on all three builds

[OMP 19.8.8](omp.jsonl) used the [medium effort maps](../../docs/TROUBLESHOOTING.md#thinking-mode-surprises) and fresh copies of [bench_checks.py](../../scripts/bench_checks.py). TP2, adaptive TP3 and standard TP3 each named the functions in source order. In a second session each read the file, renamed `common_prefix_len` to `shared_prefix_len` and read it back. Only the requested name changed. One run per task checks integration, not relative speed.

In the standard TP3 terminal, Escape interrupted a reply after 44 observed tokens. All four slots were free at the 64 ms check. The same session then answered `17 × 19` with `323`. The owner's hands-on comparison remains separate.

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
