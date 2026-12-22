# TP3: larger chunks help the batch but delay active clients

**Keep 3,840 tokens per step for shared service.** At 7,680, all six fresh 128K requests started 337–398 ms sooner. When a fresh 64K request joined three active streams, all 18 earlier requests finished 299–574 ms later. The group still finished sooner because the long request finished last.

## Which clock matters?

Changes from 3,840 to 7,680, averaged over six [paired waves](prefill.jsonl) per case. Negative means faster. The three short requests each produced 384 tokens. The long one produced 128.

| Arrival pattern | Last finish | Sum of four request durations | Mean per request |
|---|---:|---:|---:|
| Three streams first, then 64K at 1 s | −168 ms | +839 ms | +210 ms |
| 64K first, then three clients at 450 ms | −812 ms | −464 ms | −116 ms |

If a batch waits for all four results, use the last finish. If agents can run tools independently, count each request from its own send. With the long prompt arriving second, the sum increased by 730–1,041 ms in every pair. Without the long request, the last of three finished within 10 ms of control. Reversing the arrival order reversed the net cost, even though the three short requests still lost time.

**Scale, not a workload forecast:** one late 64K arrival cost as much total client time as about 2.3 isolated 128K starts saved (839 / 366 ms). This comparison gives every client-second equal weight, stops the solo clock at first text and excludes tool execution. No coding productivity or human perception threshold follows from it. The [48-turn coding run](../e71/qualified-checks.jsonl) never exceeded 19,763 prompt tokens. [Long histories can also hide small uncached inputs](../../plan/RESEARCH.md#the-same-batch-can-finish-sooner-while-three-clients-wait-longer).

## The larger step occupied the GPUs longer

Each cell gives medians for the two launch orders separately, three fixed inputs per case per launch. `Both` adds the smaller regular and terminal graphs to the 7,680 build. Solo rates count actual input IDs through first text. Lengths are nominal except for the full windows.

| Metric | 3,840 | 7,680 | Both |
|---|---:|---:|---:|
| Solo 16K first text, ms | 646 / 650 | 603 / 604 | 648 / 648 |
| Solo 32K first text, ms | 1,206 / 1,210 | 1,127 / 1,127 | 1,133 / 1,132 |
| Solo 64K input tok/s | 26,870 / 26,723 | 29,079 / 29,079 | 28,701 / 28,616 |
| Solo 128K input tok/s | 26,665 / 26,532 | 28,889 / 28,923 | 28,910 / 28,910 |
| Solo 128K first text, ms | 4,785 / 4,809 | 4,417 / 4,412 | 4,414 / 4,414 |
| Four 16K prompts, last first text, ms | 2,498 / 2,506 | 2,549 / 2,549 | 2,442 / 2,444 |
| Four 16K prompts, 128 outputs each, longest early gap, ms | 409 / 411 | 205 / 202 | 543 / 544 |
| 64K joins: long request first text, ms | 5,042 / 5,054 | 4,881 / 4,880 | 4,896 / 4,902 |
| 64K joins: last of three peers finishes, ms | 4,889 / 4,894 | 5,204 / 5,204 | 5,199 / 5,202 |
| 64K joins: worst peer gap after arrival, ms | 139 / 140 | 257 / 257 | 256 / 257 |
| 64K first: median short request first text, ms | 439 / 440 | 510 / 507 | 513 / 514 |
| Four 261,120 + 1,024 windows, last first text, s | 40.49 / 40.49 | 37.63 / 37.64 | 37.57 / 37.61 |

The 128K control medians differed by 24 ms and the last peer by 5 ms between launches. The paired differences were much larger. These are two launch pairs with three repeated fixtures each. There are too few independent launches to infer a population effect. The [5% target](../../plan/EXPERIMENTS.md#dual-profile-experiments) is an engineering decision rule, not a statistical test.

In [separate traces](prefill-graphs.jsonl), the largest 64K step during active decoding took 130 ms on the control and 250 ms on the wide build. Offering both sizes still gave 18 wide steps in 21 launches while peers streamed. The scheduler had smaller options but did not use them to cap the interruption. A step already running cannot yield in the middle.

**Check the delay, not just a cutoff.** At 7,680 the 18 active clients saw 89 gaps over 250 ms versus none. Only 370 ms in total exceeded that line. Mean residual wait rose about 20 ms (22 → 42 ms), below the provisional 25 ms shared trigger. No new 500 ms gap occurred in this case. The clearer cost is the repeated 6.3–6.4% delay to the last peer. Other loads differ: 7,680 improved early pacing on four equal 16K prompts, and all six full-window launches stayed below 12 ms between updates after the fourth stream started.

## Reproduce the comparison

Use the [packing control](packed.md#how-to-repeat-the-comparison), no drafts or packing. Build once with `--prefill-chunk-size 3840`, once at `7680` and once at `7680` with the [dual catalog](dual-prefill.patch). Keep hybrid Engram at 112 GiB and 1,114,112 device KV tokens. Trace each build once for graph attribution. Time fresh untraced servers in control, wide, both order and then reverse. Run once per server with an unused output path and the usual `API_KEY_FILE` if needed.

```sh
scripts/bench-tp3-prefill.py peers --port 18690 --output peers-control-a.jsonl
```

`first` is the first sweep on each server. `solo` and `four` request one token. `stream` requests 128 per client. `absent`, `join` and `late` use the same three clients without a long prompt, with the long prompt second and with it first. For a join, count the whole gap spanning arrival. The [records](prefill.jsonl) give per-client clocks, gap counts and excess at 100/250/500/1,000 ms. `peer_dry_ms` models delivery shortfalls after first text at fixed consumption rates, carrying forward early tokens. It does not measure reading speed.

The [audit](prefill-audit.jsonl) covers nine starts, 1,473 completions, zero failures, no host KV or container swap and 2,325 MiB minimum free per card. A traced control had host compaction during startup. None of the six timed launches did. All three exports share 135 weight and Engram files and 181 kernel choices. All timed starts matched the greedy batches. Three passes per build reproduced the same scores, including 91,110 positions in eight new documents from [Hyperflare](https://github.com/NVIDIA/hyperflare-inference/tree/f8be69c0a6ad9082b40cc343681c7c7e7b682e80), truncated at 12,288 IDs. Both wider builds changed 100 of 130,182 earlier scores against control. Mean loss on the affected set changed by −0.00000031 nats/token. All new positions matched across builds.
