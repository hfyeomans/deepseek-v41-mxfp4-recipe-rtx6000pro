# TP3: shorter first pause, longer waits later

**Keep the standard 3,840 graphs.** Aligning prompt sizes for three GPUs shortened the first interruption by about 470 ms. On both repeat arrivals, the earliest agent to finish had to wait for work it had previously avoided.

## The same request hit different execution paths

Start [coding tasks 106, 107 and 110](../e61/agents.py) at 0, 150 and 700 ms. At two seconds, send task 115 or leave the fourth slot empty. Run the same [42 earlier requests](README.md#a-single-prompt-also-paused-three-streams-without-drafts) first. Each fresh server gets six waves: add, omit, omit, add, add, omit. Use fresh cache salts, no drafts and temperature zero.

| [Client clocks](alignment.jsonl), ms, forward / reverse | Standard | Aligned |
|---|---:|---:|
| First arrival: longest gap on an active stream | 655 / 660 | 184 / 186 |
| First arrival: new request to first text | 809 / 821 | 256 / 240 |
| Second arrival: time on task 106 | 2,172 / 2,170 | 2,302 / 2,299 |
| Third arrival: time on task 106 | 2,166 / 2,165 | 2,346 / 2,344 |
| Third arrival: new request to first text | 549 / 531 | 239 / 238 |

The three original answers stayed identical across all 36 waves. Without the arrival their longest gap after two seconds stayed under 10 ms. On the first arrival task 115 produced 359 tokens on standard and 354 on aligned. Both solutions passed. The later waves produced the same 354-token answer on both builds.

In a separate trace the standard scheduler tried `terminal_prefill3584` for 3,237 tokens, spending 639 ms per GPU, then processed two remaining tokens. The aligned scheduler ran `terminal_prefill3840` on all 3,239 tokens in 166 ms. It also changed the earlier requests' execution paths. This comparison changes graph selection, the transfer path and which costs the scheduler has measured. It cannot assign the full saving to the transfer alone.

## Four 16K clients saw a better first burst but a worse median

For each burst, take the longest gap that began before all four clients had text. The first burst improved in both orders. Across three bursts the median gap grew 14–15%. Once all four started, no gap exceeded 18 ms.

| [Untraced waves](alignment-peers.jsonl), forward / reverse | Standard | Aligned |
|---|---:|---:|
| 16K × 4 streaming, first burst gap, ms | 646 / 644 | 478 / 477 |
| 16K × 4 streaming, median gap above, ms | 411 / 412 | 472 / 470 |
| 16K × 4, one token each, last first text, ms | 2,501 / 2,506 | 2,492 / 2,490 |
| 64K joins, last of three peers finishes, ms | 4,892 / 4,893 | 4,898 / 5,038 |
| Solo 128K, input tok/s | 26,581 / 26,589 | 26,665 / 26,636 |
| [Four full windows](alignment-audit.jsonl), last first text, s | 40.40 / 40.58 | 40.34 / 40.39 |

When 64K arrived first, two short requests waited 1.73 and 1.95 s for text in the aligned trace. Neither delay repeated without tracing: the slowest short request took 665 ms on aligned and 515 ms on standard. Use the trace for attribution only.

## What changed in the export

Use the [packing control](packed.md#how-to-repeat-the-comparison) without packing. Apply the [test patch](align.patch) to an isolated recipe checkout and re-export. Keep 256 and 512 rows. Above that, use multiples of 768 (three ranks × two × 128). Keep the separate scoring sizes, including the unaligned 2,048-row fallback when sizing scratch memory. The two exports share 135 weight and Engram files and all 181 existing kernel selections. Graphs per GPU fell from 36 to 33, saving 576 MiB of reserved memory per GPU.

Use the [trace patch](server-trace.patch) once per build. For the two untraced orders, run standard → aligned, then aligned → standard on fresh servers. Follow the six waves with [short prompts](../../scripts/bench-tp3-prefill.py) in `packing` mode. The six starts completed 1,058 requests. All 126 coding replies passed their tests. All four sets of 170 short and 16K prompts matched in input, output and token count.

Repeat that order on six fresh servers with the [peer panel](prefill.md#reproduce-the-comparison). All 982 requests completed. The four untraced starts passed 262K × 4 with no host KV. Greedy batches and all 130,182 earlier and 91,110 new scores matched. The tightest GPU had 2,973 MiB free on standard and 3,545 MiB on aligned. That extra room did not translate into a consistent latency win.
