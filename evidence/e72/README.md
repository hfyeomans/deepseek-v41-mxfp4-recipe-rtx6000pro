# E72: startup through first use

For Hyperflare on three GPUs, see [TP3 verification and warmup](tp3.md). The serial loader and long prime below apply to SGLang on two GPUs.

**Serial loading saved 59.4 and 75.3 seconds through the first correct answer in opposite launch orders.** Both loaders used 32 load workers per rank. Serial describes how SGLang opens the shards. It did not eliminate the four-stream slowdown during Linux memory compaction. Both TP2 profiles now use serial loading. Set `SERIAL_SHARD_LOAD=0` to restore the buffered reader.

## TP2 freeze

On December 20 UTC, [the launcher with no overrides](qual/default/manifest.json) passed [all 12 checks](qual/default/gates.txt). The server arguments matched the earlier [explicit serial run](qual/checkpoint/manifest.json). The default remains `qualified`, Flash-1214 on SGLang + KT, original Engram files, 262,144 tokens × 4, fixed EL8 219/165 and no drafts. [All four context settings](../../docs/BENCHMARKS.md#qualified-contexts) retrieved six of six facts and matched all 65,653 token scores exactly.

| Distinct short code prompts | Decode tok/s, summed | Wall tok/s, total | Median first token | Median p95 update gap | Busy GPU watts, 0 / 1 |
|---|---:|---:|---:|---:|---:|
| [C1](qual/default/c1.json) | 60.63 | 58.59 | 304 ms | 18.24 ms | 218.8 / 223.5 |
| [C2](qual/default/c2.json) | 86.33 | 83.34 | 442 ms | 26.96 ms | 198.5 / 199.9 |
| [C4](qual/default/c4.json) | 122.02 | 117.17 | 727 ms | 39.75 ms | 198.7 / 197.3 |

Each client generated 512 tokens. Wall throughput includes the wait for the first token. Rates are medians over six C1 batches and three each at C2 and C4. Power is the median for each busy card, from the [main samples](qual/default/power-summary.json) and [C2 samples](qual/default/c2-power.txt).

| One fresh request after stress | Input tok/s | Client time to first token | Busy GPU watts, 0 / 1 |
|---|---:|---:|---:|
| [16K](qual/default/prefill-16k.json) | 4,489 | 3.567 s | 248.1 / 244.1 |
| [32K](qual/default/prefill-32k.json) | 4,602 | 6.956 s | 251.4 / 247.6 |

Each row uses three unique prompts. The [single retrieval request](qual/default/verify.json) at 255,388 tokens took 59.60 s to first token. When [four near-full prompts](qual/default/stress-kv.json) arrived together, first tokens arrived at 63.68, 121.82, 179.70 and 235.67 s. All four completed 256 tokens each in 242.47 s total. Only **78 / 143 MiB** remained free at the per-card minima. Keep both GPUs exclusive.

[Host counters](qual/host.jsonl) cover launch through shutdown. Each pair of deltas splits at the last sample before `--wait` returned or stress began, as indicated by `split`. The host wrote 3.08 GiB to swap before default stress and 6.00 GiB before 64K stress, none after either boundary. These are system-wide counters. Direct compaction stalls before stress do not measure the slowdown during background compaction. No OOM kills or scoped kernel errors appeared. [Default full-run samples](qual/default/full-power.json) peaked at 89.67 / 86.52 °C and 290.9 / 290.4 W with no thermal slowdown samples.

The first confirmation wrapper looked for the copied manifest before the smoke test created it. It stopped before measurement. The successful fresh launch checked the live manifest and container ID first. The headline uses that launch, with both extended reader runs below reported separately.

## E72a: time outstanding work, not just the progress bar

Flash-1214, TP2, packed Engram, 219 GPU / 165 CPU experts per layer, drafts off, 262,144 tokens × 4. Recipe `a79fd893`, SGLang overlay `396feb89`, image `314749b5`, [timing probes](timers.patch) mounted read-only. The developer profile reproduced the qualified settings. Only the reader changed. Keep memory mapping on. For serial use `--model-loader-extra-config '{"enable_multithread_load":false}'`. For buffered use `'{"num_threads":1}'` with 1, 2, 4 or 8. One buffered worker still builds a dictionary of tensor views per shard. Serial yields each view directly from the open file.

| Launch | Iterator + pending jobs | NVMe during that span | Major faults, both ranks during load | Weight load | Launch to answer |
|---|---:|---:|---:|---:|---:|
| Stock, 8 buffered | 106.85 s | 1.55 GiB/s | 6,390,725 | 175.54 s | 226.18 s |
| Serial | 33.83 s | 5.13 GiB/s | 537,035 | 96.75 s | 150.55 s |
| 1 buffered | 134.63 s | 1.24 GiB/s | 12,022,499 | 200.39 s | 251.59 s |
| 2 buffered | 67.60 s | 2.50 GiB/s | 3,400,531 | 131.03 s | 186.22 s |
| 4 buffered | 80.42 s | 2.07 GiB/s | 4,365,792 | 146.05 s | 197.41 s |

The stock iterator finished in 12.34 s on rank 0 but the rank then waited **94.50 s** for the remaining work. Serial took 33.60 s to iterate, with only **0.22 s** left to wait. Both submitted 93,561 jobs per rank. The device read 165.57 vs 173.67 GiB during iteration and drain. Mapped views can still fault in data during copies. The end of iteration is a poor proxy for when the weights land.

**Treat the first five launches as a screen.** The first stock load followed Hyperflare. It started with 2.71 GiB in ordinary shards and 1.28 GiB of packed Engram cached, versus 0 and 9.33 GiB in the other four. The host wrote 317,322 pages to swap during that startup. Its longest monitoring gap was 1.545 s, 30 s before the first request. Two short CPU-only container checks overlapped the first serial conversion. Neither launch is a matched control.

### Startup and early serving are separate decisions

We then ran two pairs in opposite orders. All four started with 0 GiB of the 46 ordinary shards and 9.33 GiB of packed Engram resident. The two original Engram shards held at most 0.012 GiB. All four used existing kernel caches.

| Launch order | Iterator + drain | Major faults | First answer | All nine batches finished since launch | Replay wall tok/s | Quiet → busy ms/update | Matched penalty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Serial 2 | 33.58 s | 541,627 | 155.99 s | 337.16 s | 105.38 | 30.66 → 34.43 | +12.29% |
| Stock 2 | 85.59 s | 5,007,372 | 215.43 s | 395.32 s | 105.56 | 30.63 → 34.41 | +12.40% |
| Stock 3 | 108.11 s | 6,915,782 | 226.70 s | 399.75 s | 109.85 | 30.67 → 34.56 | +12.47% |
| Serial 3 | 33.62 s | 544,968 | 151.42 s | 330.76 s | 106.49 | 30.56 → 34.63 | +13.59% |

After 18,432 output tokens, serial still finished **58.2 and 69.0 s sooner**. Replay alone ran 0.16% and 3.06% slower. In the second pair serial encountered 94 busy blocks vs 60 on stock. Comparing quiet with quiet and busy with busy, median gaps differed by less than 0.4% in both pairs. This supports a startup win only. The host swapped during all four startups. No replay in either pair had swap-outs or direct compaction stalls. These short, fixed-length replays include prefill and do not replace the release throughput benchmark.

### Close the Phase 7 compaction investigation

**The penalty is real, but it does not apply to every token.** In the nine native launches above, comparable busy blocks accumulated 3.9–13.3 extra seconds over 163–175 s of batch wall time (2.4–7.6%). Serial 2 and stock 2 both accumulated about 13 s. This compares observed gaps with quiet gaps at the same positions. It is neither a measured speedup nor proof that we could recover all that time.

All nine fragmentation scores exceeded 90. The first busy interval fell 17–59 s after the first request, including three launches with a quiet lead-in. All 606 comparable busy blocks and none of 582 quiet blocks crossed 5% extra latency. The other 27 mixed states. All 324 replies matched and all 65,653 scored positions per launch matched exactly. There were no false alarms or incomplete windows. We had no negative predictions to assess misses.

**Stop dedicated runs.** [GPU 0 waited longer for CPU experts](../e60/README.md#e60f4-gpu-0-waited-longer-for-cpu-experts). The one [cleanup intervention](../e60/README.md#e60f3-delayed-cleanup-stopped-during-prime) hit the pressure guard. Keep normal cleanup and passive measurements. [E64](../../plan/EXPERIMENTS.md#when-to-revisit-tp2-architecture) can test one targeted mitigation after the resident TP3 comparison if enough CPU wait is recoverable across the workload. Do not restart to get a quiet launch.

**Leave PyTorch's pinned allocator alone.** Across both ranks it owned 371.3 MiB at the prime tail and 373.3 MiB at the first answer, including 370.7 MiB idle. Even reclaiming all of that would free less than 0.3% of the 135.96 GiB occupied by shared experts. A 512 MiB per-block cap cannot affect any of those observed cached blocks. In contrast, 41 full Python collections in rank 0's `close_all_handles` took 14.7–15.7 s per launch. E72c can test reducing full collections while still closing mappings on every layer.

The clock starts before launching the container. It includes the ready request, release of ordinary shard cache, 9,205-token prime, and the first complete correct answer. No system cache flush. [Records in launch order](native.jsonl): `resident_before_gib` splits the 46 ordinary shards, two original Engram shards and two packed files. `iter_drain` and `conversion` span both ranks. NVMe rates use host device counters, not per-rank bytes added together. `pinned` rows give event, token count, seconds from launch, owned/active/idle bytes, host allocations, current blocks and active requests. These exclude the [shared KT arenas](../../plan/RESEARCH.md#which-memory-controls-reach-tp2).

After the answer, replay the [same four streams](../e60/README.md#e60f3-identical-replies-slowed-during-compaction) nine times. Require the same 1+3 admissions, all 512 updates per client and the same reply hashes. Check alias, context ceiling, arithmetic, thinking, tool call and exact log probabilities on 65,653 positions. This is not full-window stress or a qualification run.

For the [predeclared forecast](../../plan/EXPERIMENTS.md#startup-through-first-use), use only the ten seconds before the first user request. Report incomplete coverage separately. Independently [match 32-update blocks](../e60/compaction.py) by position within each launch. `slowdown_pct` is the median of the busy/quiet differences at matched positions, not a ratio of pooled medians. No launch waits on the score.

`work.wall_tps` divides 9 × 4 × 512 outputs by the sum of the nine batch durations, including the last client's finish. `launch_to_last_s` also includes the gaps between batches. `exposure.matched` rows give offset, quiet count, quiet median ms/update, busy count and sum of busy block means in ms/update. Subtract busy count × quiet median from that sum, multiply by 32 gaps and sum over matched offsets. The four streams already share one block mean. Exclude mixed blocks and positions without both states. Divide `excess_s` by the sum of `work.batch_s` for the share of batch time. This post-hoc estimate does not model prefill, unobserved positions or long-run frequency.

## Where to put the clocks

The [six logs](startup.jsonl) cover packed Engram on TP2, 219 GPU / 165 CPU experts per layer, drafts off. Times use both ranks. Paired values in the records are TP0 then TP1. The outer interval starts at the launch manifest and ends at the server’s ready message, **before** host cleanup and the 9,205-token prime. Cold file residency was uncontrolled.

| Interval on December 19 | Observed seconds |
|---|---:|
| Manifest to server ready | 173–199 |
| Weight load, slower rank per launch | 133.58–158.79 |
| Load start to final streaming `wo_a` message | 14–17 |
| That message to the first Engram table message | 54–78 |
| First Engram table message to load complete | 61–72 |
| FlashInfer tuning | 3–4 |
| Decode graph capture | 5.32–5.94 |
| Prime TTFT after readiness | 6.4–7.7 |

The three middle intervals partition weight load by whole-second log timestamps. The other timers overlap or omit work. Do not add them. `deepseek_v4.py` logs `Finished streaming dequant fp8 wo_a` near the end of the iterator. `load_weights` still waits on submitted futures and runs post-load processing. The 54–78 s interval does **not** measure Engram I/O. Time pending work and post-load processing separately on both ranks before changing read concurrency.

The 40 KT `NativeMoEWrapper` timers per launch total 52.13–57.10 s **inside** load, including 14.56–14.99 s labeled `cleanup`. The [loader](https://github.com/kvcache-ai/ktransformers/blob/5632f7197e7a9898f0723755c2fc187a946a85a6/kt-kernel/python/utils/loader.py#L202-L213) clears mmap handles and runs a full Python collection per layer. Time collection separately from releasing tensors and mappings. Do not defer releasing mappings under host memory pressure. The entire cleanup timer is an upper bound on possible savings there.

## E72b: keep the two Engram shards out of the streaming reader

**A loader flag alone would send 188.83 GiB of embedding tables per rank through Run:ai.** That is the amount selected, not measured NVMe traffic. The file-backed loader only compares the first and last local rows against each mapped table. Packed Engram changes the later gather, not this check. Shards 47 and 48 each also hold four tensors for the Engram projections. Skipping those files entirely would lose weights.

On December 19, the Flash-1214 index and both [shard headers](../../scripts/packed_engram.py) agreed on six tensors per shard. Each embedding row has 256 weight bytes and eight scale bytes. Layers 1 and 14 have 384,006,168 and 384,016,682 rows respectively.

For an offline control, run `RunaiModelStreamerLoader._get_weights_iterator` in the recipe image (`314749b5`, overlay `396feb89`, Run:ai 0.16.1). Give it three small indexed shards: an I8 expert with F8_E8M0 scales and two six-tensor Engram shards with F8_E4M3 weights, F8_E8M0 scales and BF16 projections. Record files passed to `SafetensorsStreamer.stream_files`. Compare each tensor's name, shape, dtype and raw bytes to `safetensors` before advancing the iterator.

| CPU-only check | Files sent to Run:ai | Embedding tensors streamed | Byte-identical tensors returned |
|---|---|---:|---:|
| Stock `runai_streamer` | 5, 47, 48 | 4 | 14/14 |
| Split by `.engram.embed.` entries in the index, map those files with SGLang's native iterator | 5 | 0 | 14/14 |

### Run:ai reached the first answer slightly sooner at a higher I/O cost

**Keep native serial for TP2.** Run:ai saved 2.0 and 4.8 seconds (1.3% and 3.2%) while reading 24% and 21% more from the local NVMe. After 18,432 output tokens the lead was only 3.2 and 1.2 seconds. That does not justify maintaining a second reader and a special case for mixed shards here. This says nothing about remote object storage.

| Launch order | Iterator + drain | Conversion | NVMe during load | First answer | Last replay answer since launch | Replay tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Serial 3 | 33.62 s | 64.36 s | 284.93 GiB | 151.42 s | 330.76 s | 106.49 |
| Split 1 | 34.42 s | 58.04 s | 354.21 GiB | 149.42 s | 327.51 s | 107.27 |
| Split 2 | 34.92 s | 57.56 s | 343.77 GiB | 145.62 s | 322.80 s | 107.82 |
| Serial 4 | 33.87 s | 63.04 s | 283.57 GiB | 150.43 s | 323.96 s | 110.19 |

The split iterator read about 284 GiB in the time native read 173 GiB. It left less I/O for conversion, which includes loading CPU experts. All 46 ordinary shards started cold. Packed residency was 9.33 GiB except Split 2 (8.84 GiB), so do not interpret seconds of difference as a reliable speedup. Serial 3 is the same run as in E72a. [Raw timing and pressure](split.jsonl).

**The loaded bytes matched.** [Both ranks](digests.jsonl) agreed across all four launches on their respective 1,557 named parameters (89,460,352,768 bytes per rank), including all 40 layers of MXFP4 weights and scales. Each rank registered the same 40 shared CPU arenas (145,981,440,000 bytes total, counted once). Only the four mapped embedding tensors were excluded. All 144 replay replies and all 65,653 scored positions per launch matched exactly.

To reproduce, apply [timers.patch](timers.patch) then [split.patch](split.patch) to an isolated overlay. Mount [audit.py](audit.py) at `/opt/e72_audit.py`. For split use `--load-format runai_streamer --model-loader-extra-config '{"distributed":false,"concurrency":8,"memory_limit":4294967296}'`. Confirm both ranks log 46 streamed shards and 47–48 mapped. After scoring, touch `/tmp/e72-postscore` inside the container and send an uncached prefill. Copy `/tmp/e72-rank{0,1}.json` to each launch directory as `rank{0,1}.json`. Run `python3 compare.py DIR...` with native first. The audit ran outside all reported timings.

## E72c: release each layer without scanning the Python heap

**Keep immediate handle release. Skip the 40 forced collections in the compact loader.** Each layer's tensor views go out of scope after KT copies its weights. Clearing the handle map releases the file mappings then. A full Python heap scan also looks for cycles throughout the process. That extra work cost about 15 s per launch. The separate final collection still ran.

| Native serial, in launch order | Iterator + drain | Conversion | Forced collections inside conversion | Launch to correct answer | Launch through nine batches | First TTFT after prime |
|---|---:|---:|---:|---:|---:|---:|
| Trace 1, stock cleanup | 33.64 s | 60.77 s | 41 in 15.34 s | 147.35 s | 325.69 s | 202 ms |
| Clear 1 | 33.59 s | 47.11 s | 1 in 0.37 s | 137.39 s | 311.01 s | 199 ms |
| Clear 2 | 33.63 s | 46.46 s | 1 in 0.36 s | 137.03 s | 310.93 s | 197 ms |
| Trace 2, stock cleanup | 73.23 s | 67.58 s | 41 in 15.21 s | 194.86 s | 375.85 s | 199 ms |

**Credit the first pair's 10.0 s end-to-end saving, not the second pair's 57.8 s.** Trace 2 spent 51.9 s draining submitted jobs before cleanup could have any effect. Even the serial iterator can get ahead of its workers. All four started with 0 GiB of ordinary shards and 9.33 GiB of packed Engram cached. Rank 0's CPU load and cleanup fell from 56.38 to 42.99 s and from 57.84 to 41.95 s. The peer was inside attachment for 38–52 s of that work. Do not add its wait to rank 0's time.

Only the two expected Engram shards remained mapped on rank 0 after **all 160 layer loads**. Both ranks' [weight and arena digests](cleanup-bytes.jsonl) matched Serial 3. All 144 replies matched, with zero score changes on 65,653 positions per launch. Quiet gaps were 30.45–30.65 ms, busy gaps 34.41–34.55 ms. No decode gain claimed.

**Pressure varied in both directions.** Host-wide full memory stalls during startup were 1.24 → 2.64 s and 7.60 → 1.37 s (stock → clear). Direct compaction stalls were 84 → 8,037 and 526 → 216. Swap-outs were 9,911 → 1,484 and 1,873 → 3,319 pages. No increase repeated across both orders. All kept at least 85 GiB available during startup. During replay there were no swap-outs and only Trace 2 recorded direct stalls (two).

Use the E72b audit and **native serial** in both arms. Apply [layers.patch](layers.patch) to both and [clear.patch](clear.patch) only to the candidate. [Timing and pressure](cleanup.jsonl) use the same clocks as E72a. [layers.py](layers.py) checks both ranks' layer order, resolves the mapped files and emits [per-stage totals](layers.jsonl). Pressure triples use the nearest one-second samples before, during and after the rank-0 layer loop, through the end of priming.

## E72c: overlapping CPU and GPU loading increased memory pressure

**Keep the two stages sequential.** Overlap reached a correct answer 23.7 and 9.7 seconds earlier. Both times the host spent more time stalled on memory and swapped out more pages. In the reverse pair just 2.0 seconds of the lead remained after nine batches. This failed the [pressure criterion](../../plan/EXPERIMENTS.md#startup-through-first-use) even though the weights and answers matched.

| In launch order | Pending jobs after iteration, GPU 0 / 1 | Weight load | First answer | Last replay answer | Host full stalls | Swap written |
|---|---:|---:|---:|---:|---:|---:|
| Overlap 1 | 41.53 / 48.72 s | 85.00 s | 136.35 s | 309.97 s | 1.94 s | 32.9 MiB |
| Sequential 1 | 39.23 / 37.91 s | 109.52 s | 160.02 s | 333.07 s | 0.63 s | 4.7 MiB |
| Sequential 2 | 0.22 / 0.21 s | 83.41 s | 138.57 s | 311.19 s | 2.18 s | 7.0 MiB |
| Overlap 2 | 19.68 / 37.47 s | 77.51 s | 128.85 s | 309.18 s | 3.76 s | 59.6 MiB |

Both ranks read weights while one rank-0 worker built all 40 CPU layers directly in the final shared arenas. The worker ran for 57.30 and 55.66 s. During the common intervals, [PCIe receive samples](overlap-rx.jsonl) exceeded 1 GiB/s on each GPU. Rank 1 still had work after rank 0 joined the worker. Adding per-rank waits or conversion time to the transfer time would double-count overlap.

[All four launches](overlap.jsonl) started with cold ordinary files and 9.33 GiB of packed Engram cached. Weight load read 281–284 GiB. Pressure covers launch through priming, with 4 KiB per swapped page. These are host-wide counters. No replay swapped out pages. Replay throughput was 110.14 vs 110.51 and 105.89 vs 110.11 tok/s (overlap vs sequential). The runs do not establish that the extra startup pressure caused a decode loss. Only shards 47–48 remained mapped at both joins. [Every parameter and shared arena digest](overlap-bytes.jsonl) matched Serial 3. All 144 replies matched across the four launches, with identical scores at 65,653 positions per launch.

**Reproduce on the E72b audit setup.** Use the serial reader and [clear.patch](clear.patch) in both arms. Use [layers.patch](layers.patch) only for sequential. For overlap apply [overlap.patch](overlap.patch) to the overlay and [overlap-kt.patch](overlap-kt.patch) under the image's Python site-packages, then mount [join.py](join.py) at `/opt/e72_join.py`. The worker registers each finished arena on its own stream and joins before rank 0 starts conversion. Keep the KT fence before dropping source views. These probes are specific to 219/165 on TP2. Do not install them as recipe patches.

If a later startup needs more headroom, first measure the peak number and bytes of outstanding tensor copies per rank. A bounded submission queue could limit page faults before adding a second producer. The variable drain is measured; its cause and any saving from a queue limit are unproven.

## Why two matching sets of tactics can trigger retuning

All six servers reported `per-rank caches disagree`. SGLang’s `flashinfer_autotune.py` compares the **entire** file plus environment. A single-rank hit during synchronized profiling can leave the other rank waiting for a collective. Keep this check.

In [one cache pair](autotune.json) saved by `ordered4` after tuning, both files held 18 entries with matching environment metadata. Twelve were identical. The remaining six per GPU were the two MoE projections at widths 1, 2 and 4. FlashInfer 0.6.18’s `MoERunner.get_cache_key_extras` includes `tp_rank`. Only that field differed between corresponding keys. The selected tactics matched in all six cases. The content-derived `_generation` values also differed as expected. This explains why those files would miss on restart, without establishing the cause of every earlier miss.

**Offline control.** Using copies, verify each generation over the sorted compact JSON without `_generation`. Require equal metadata and identical values for every shared key. Preserve both ranks’ original keys in a 24-entry union and recompute its generation. SGLang’s unmodified `_autotune_cache_digest` agreed on two such copies. Changing one environment, omitting a key or altering one tactic restored disagreement. Never copy one rank’s file over the other.

## E72d: every tactic hit but tuning saved less than half a second

**Keep the stock agreement check and cache handling.** Both restarts with the combined file skipped all new profiling. The tuning scope still ran for 3.32–3.35 s. Against misses it saved 0.45 and 0.20 s, less than 0.4% of startup. Managing a second cache format or a merge hook would add a new failure mode for little return.

| In launch order | File hits / profiles per rank | Time loading weights | Longest pending wait | Tuning scope, slower rank | First answer |
|---|---:|---:|---:|---:|---:|
| Saved rank-local files | 0 / 18 | 118.45 s | 46.68 s | 3.77 s | 172.32 s |
| Union 1 | 18 / 0 | 83.66 s | 0.22 s | 3.32 s | 136.64 s |
| Union 2 | 18 / 0 | 87.59 s | 0.22 s | 3.35 s | 140.13 s |
| Union with stale rank 1 metadata | 0 / 18 | 136.32 s | 47.27 s | 3.55 s | 187.86 s |

The apparent 35.7 and 47.7 s wins came mostly **before tuning began**. The launch pairs differed by 34.8 and 48.7 s in weight loading alone. The pending wait is part of that interval. [All four launches](cache.jsonl) used the native serial reader, immediate handle release and the same prime. They returned the same first answer and reproduced all 65,653 scores exactly.

Use the E72b timing setup with [clear.patch](clear.patch). Apply [the hit counters](cache.patch) to FlashInfer 0.6.18 under site-packages. Bind a separate writable directory over the tuning subdirectory for each launch. Start with Serial 3's matching environment, 12 shared keys and six pairs differing only in `tp_rank`. Require the same tactic within each pair before taking the union. On hits both files stayed byte-identical and both ranks used exactly their original 18 keys. In the last launch change only the second file's `cuda_version` field. The disagreement guard discarded **both** files and both ranks rebuilt all 18 entries. No production file was merged or invalidated for this test.

## E72e: priming halves the first user wait but costs time at startup

**Keep the synthetic prime for a service.** The first unseen request got its first token about 3.2–3.4 s sooner once the server advertised readiness. If the caller is already waiting at startup, count the prime too: skipping it saved 4.51 s for code and 4.80 s for prose after cleanup. The second request saw little difference. These measurements used existing compiler caches.

| First request | Prime | Prime wall | First TTFT | Second TTFT | Prime + first TTFT | Launch to first complete answer |
|---|---|---:|---:|---:|---:|---:|
| Code | None | 0 | 6.82 s | 3.25 s | 6.82 s | 153.64 s |
| Code | Synthetic | 7.90 s | 3.43 s | 3.25 s | 11.33 s | 138.97 s |
| Code | Mixed | 7.07 s | 3.46 s | 3.33 s | 10.53 s | 145.92 s |
| Prose | Mixed | 6.94 s | 3.28 s | 3.57 s | 10.22 s | 149.86 s |
| Prose | Synthetic | 8.03 s | 3.21 s | 3.60 s | 11.24 s | 136.03 s |
| Prose | None | 0 | 6.44 s | 3.42 s | 6.44 s | 187.31 s |

[One fresh launch per row](prime.jsonl). Loading weights took 81.69–138.67 s **before** the prime decision. The last launch spent 65.48 s draining pending loads. Do not attribute the spread in the last column to priming. The mixed prime cost 0.84–1.10 s less than synthetic, but neither first user request improved. That small startup difference does not justify coupling readiness to benchmark fixtures.

[Separate packed-page checks](prime-pages.jsonl) found 27,174 mixed-prime pages in common with the prompts, but 21,420 were already hot. Counting only newly resident pages still relevant at use gave 3,166 for code and 2,587 more for prose, versus 1,798 and 2,296 with synthetic. These are residency snapshots, not measured cache hits or avoided reads. The initial caches differed. Never count a shared page twice for two ranks.

Use the same serial and cleanup setup as E72d, without the tuning probe. From the pinned `a79fd893` checkout, run `wait-ready.py --no-prime` once and then [probe.py](prime/probe.py) with `--send-to http://127.0.0.1:8000 --arm none|synthetic|mixed --first code|prose`. The two primes had 9,205 and 9,197 tokens. The held-out lookups used 9,026 code and 9,623 prose tokens, reversed in the second half. All prompts had zero prefix hits in the scheduler log. For page checks, generate a map with [pages.py](prime/pages.py) using the local snapshot and a new output path. Add `--page-map PATH --packed-dir DIR` to the probe on separate launches. All eight launches answered both questions correctly and reproduced all 65,653 scores each.

## E72f: one command through readiness

**Use `bash scripts/serve-hybrid.sh --wait` once.** The command returned after a real completion, cache cleanup on 46 ordinary shards and one 9,205-token prime. All three launches missed the 120 s target. The timings include existing compiler caches and packed Engram. They exclude shutting down the previous container.

| Profile at 262K × 4 | GPU / CPU experts per layer | Ready | First correct answer |
|---|---:|---:|---:|
| [Qualified](qual/start/ready.json) | 219 / 165 | 137.82 s | 138.26 s |
| [Adaptive, compact DSpark](qual/adaptive/ready.json) | 204 / 180 | 176.19 s | 176.79 s |
| [Back to qualified](qual/restore/ready.json) | 219 / 165 | 135.36 s | 135.81 s |

On recipe `71d7dc53`, set `SERIAL_SHARD_LOAD=1` and hold `ENGRAM_PACKED_DIR` fixed. Stop between launches. Only change `PROFILE`. After each successful return, ask for `len(set([2, 5, 2, 1, 1]))` at temperature zero. Each replied `3` and stopped. Check the mounted map against the profile file, the running server arguments and the log for compact verification. The two qualified launches had different container IDs, identical server arguments and the same resolved settings. Both reproduced all 65,653 scores. The adaptive launch tested switching and basic functionality, not score identity or the full ladder.

We ran the [service template's command](../../systemd/dsv41-flash.service.in) directly, without installing or restarting a system service. A busy GPU and a live same-name container each prevented a second launch. [Stubbed failures](../../scripts/tests/test_wait_ready.py) cover a wrong model, timeout, failed cleanup and a failed or incomplete prime. The [launcher test](../../scripts/tests/test_serve_config.py) checks that failure removes only the new container by ID.

## T7.7: qualify both Engram readers

Both launches used Flash-1214 `8108c1f4`, overlay `f4a1410a` through patch 0067, image `314749b5`, GPUs 0 and 1 at 300 W each, serial shard loading, EL8 219/165 and drafts off. Only the packed launch set `ENGRAM_PACKED_DIR`. These are individual qualification runs, not a paired speed comparison. [Cold code prompts](../e55/repeat/README.md) justify the optional 195.32 GiB cache.

| 262K × 4 | C1 / C2 / C4 wall tok/s | C4 median p95 gap | 16K / 32K TTFT | 16K / 32K prompt tok/s | Stress minimum free MiB, GPU 0 / 1 |
|---|---:|---:|---:|---:|---:|
| [Checkpoint](qual/checkpoint/) | 57.83 / 83.51 / 113.51 | 40.22 ms | 3.558 / 6.983 s | 4,516 / 4,576 | 98 / 143 |
| [Packed](qual/packed/) | 59.00 / 81.23 / 116.16 | 40.81 ms | 3.547 / 6.930 s | 4,505 / 4,618 | 118 / 163 |

Each served four prompts of 253,242–253,924 tokens plus 256 outputs each. Both retrieved 6/6 facts at 255,388 tokens and matched all 65,653 scored positions exactly. The C1–4 same-prompt checks passed the prefix criterion. At C3 and C4 the rows shared at least 257 and 178 characters respectively, not identical text throughout.

Each mixed soak ran 48 requests of 448 output tokens, repeating widths 1, 2, 3, 4, 4, 2 three times. The longest observed gaps were 90.7 and 90.1 ms. Both launches produced 16/16 valid streamed pairs of tool calls, stopped naturally on all eight reasoning prompts and answered all six scored questions correctly. After one client disconnected, the server reported at most three running requests after 0.8 s in both tests. All three peers finished 2,048 tokens each. Basic verification passed again. This tests a real disconnect, not the behavior of a stop button in a specific client.

### Did faster startup hurt streaming?

The first checkpoint run delivered 4.4% less C4 wall throughput than [E54](../e54/qual/). Its median p95 gap rose from 38.10 to 40.22 ms (+5.5%), triggering the [pacing check](../../plan/EXPERIMENTS.md#dual-profile-experiments). Those launches used different overlays. To isolate loading, we compared [eight matched replays](pacing.jsonl) from E72a and E72c, 36 identical prompt and reply pairs per launch. Each client received 512 updates. Here p95 pools the 511 gaps per client within a replay, unlike the median of run p95s above.

| Change, in both orders | Change in pooled p95 | Change in mean residual wait |
|---|---:|---:|
| Buffered → serial | +0.077 / +0.891 ms | +0.033 / +0.532 ms |
| Per-layer collection → immediate release | −0.832 / −1.003 ms | −0.485 / −0.690 ms |

Mean residual wait estimates how long a user arriving at a random instant between updates would wait for the next one. All 72 gaps over 100 ms occurred on the first stream to start in each batch, one per batch across both controls and candidates. None reached 250 ms. No repeatable material pacing penalty emerged from either startup change. These short replays do not rule out longer stalls when a peer submits a long prompt.

### Context overrides

On the checkpoint reader, each override passed `release-smoke.sh serve --full`, returned all six facts and exactly reproduced all 65,653 token scores. Each stress request completed 256 output tokens. These are near-capacity requests, not predictions for a short coding session.

| Context | Stress input tokens per slot | Stress wall | Retrieval tokens | Retrieval TTFT | Stress minimum free MiB, GPU 0 / 1 |
|---|---:|---:|---:|---:|---:|
| [64K × 4, extra fill](qual/64k/high-fill.json) | 63,203–63,559 | 61.45 s | 63,563 | 13.86 s | 1,982 / 1,971 |
| [512K × 1](qual/512k/) | 508,445 | 147.98 s | 511,145 | 141.07 s | 1,596 / 1,485 |
| [1M × 1](qual/1m/) | 1,019,251 | 446.99 s | 1,022,456 | 443.48 s | 276 / 245 |

At 64K the [standard stress run](qual/64k/stress-kv.json) passed but its shortest input filled only 94.2% of the window. It targets 63,488 tokens to reserve 2,048 and checks 95% of the **target**. The actual token count depends on the text. We repeated the complete run, flushed the server prefix cache and added `python3 scripts/stress-kv-full.py --concurrency 4 --prompt-tokens 65024 --max-tokens 256 --seed 31 --output high-fill.json`. All four inputs reached ≥95% of **65,536**. The benchmark table retains the standard workload for comparability.

For each size, use the [context overrides](../../docs/CONFIG.md#settings-you-can-change) in a fresh shell. Run `bash scripts/serve-hybrid.sh` **without** `--wait` for this test because `bash scripts/release-smoke.sh serve --full --context LENGTH --slots SLOTS --output-dir DIR` performs its own cleanup and prime. Verify both messages in `wait.txt`. The separate [GPU unit suites](qual/units.txt) cover the indexer, MoE workspace and prefill transients. The [live refusals](qual/refusals.txt) are expected stops.
