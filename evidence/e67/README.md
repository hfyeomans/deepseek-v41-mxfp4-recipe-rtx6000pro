# E67: release parity on Flash-1214

Both installed recipes returned the same six programs before and after the cleanup. The [TP2](../e72/README.md#tp2-freeze) and [TP3](../e71/README.md) inference defaults stayed fixed. The [release checks](../../plan/EXPERIMENTS.md#release-parity) distinguish replay on existing installations from reproducing the setup on this [workstation](hardware.json).

## Switching preserved both recipes

| [Installed builds](installed.jsonl) | TP2 ready | TP3 ready | TP2 ready again | Coding | Tool calls |
|---|---:|---:|---:|---:|---:|
| Reference `abd2938` | 174.7 s | 95.7 s | 151.3 s | 6/6 | 6/6 |
| Reviewed launcher `5c050fe` | 127.6 s | 93.7 s | 127.1 s | 6/6 | 6/6 |

Each start used the same private endpoint and model name. The client streamed `323`, called two tools in parallel and generated two HumanEval programs. Each program matched its counterpart byte for byte. Requests without credentials returned HTTP 401. Five invalid launches per start left the running container healthy. The return to TP2 restored its settings, image and overlay. One round trip per revision with different cache histories cannot establish a startup speedup.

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

Code counts exclude blank lines, standalone comments, Python docstrings, tests, vendored sources, patches, generated output, evidence and sibling projects. The README count includes commands and tables. Historical results remain under their original checkpoint and driver.
