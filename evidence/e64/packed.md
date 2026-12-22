# TP3 packing helped one burst size

**Leave `--packed-prefill` off.** Four simultaneous 128-token requests started 43–44% sooner after warmup. Adding one token per prompt reversed the result in all 14 paired waves. Packing also delayed the first burst after startup on both launches.

| Time until every client saw text, ms | Control A | Packed A | Packed B | Control B |
|---|---:|---:|---:|---:|
| First 128 × 4 | 307 | 390 | 393 | 311 |
| 128 × 1 | 64 | 63 | 64 | 64 |
| 128 × 2 | 127 | 128 | 127 | 127 |
| 128 × 4 | 250 | 143 | 143 | 255 |
| 128 × 4, 50 ms apart | 249 | 398 | 253 | 255 |
| 129 × 4 | 249 | 282 | 262 | 252 |
| 16K × 4 | 2,715 | 2,721 | 2,682 | 2,716 |

[Untraced pairs](packed-pairs.jsonl) in launch order. Start the clock at the first send, including the 150 ms spread in staggered waves. Each column reports one first use, then medians over seven fresh waves per short case and three at 16K. Packing also shortened **completion** at 128 × 4 (775 → 672 and 779 → 667 ms). Staggered completion worsened by 154 ms in A and changed by less than 1 ms in B. The 59% staggered start penalty did not repeat.

## Each prompt can leave a separate tail

The [four-lane graph](https://github.com/NVIDIA/hyperflare-inference/blob/f8be69c0a6ad9082b40cc343681c7c7e7b682e80/docs/packed-prefill-design.md#L167-L177) takes at most 128 tokens per request and 512 overall. On separate [traced starts](packed-paths.jsonl), all seven simultaneous 128-token waves after warmup shared a graph. Five finished prefill in one launch. On first use the shared graph processed 126 tokens per request, then four individual launches handled two tokens each. At 129, five of seven waves needed at least five launches. A shared graph didn't guarantee an earlier start.

None of the seven staggered 128-token waves shared a graph. Even the control sometimes processed one prompt as 1 + 125 + 2 tokens. The traces explain the extra work. They don't tell us which exact split an untraced request took. Revisit only if scheduling can price the **remaining** work as well as the shared launch.

## How to repeat the comparison

Use the [E71 target](../e71/README.md#build-the-target-only-export) with the [six-file #449 change](README.md#the-exporter-hit-two-different-memory-problems) on both sides, no predictor, 3,840-token chunks and four slots. Add `--packed-prefill` to one export only. Both builds shared 135 weight and Engram files and reserved 97,140,080,640 bytes per GPU. Packing added one graph per GPU (36 → 37). Run with hybrid Engram at 112 GiB and 1,114,112 KV tokens. Use the [trace patch](server-trace.patch) only to attribute launches by slot and generation.

Run the [packing benchmark](../../scripts/bench-tp3-prefill.py) once per fresh server. Use a new output file each time. Set `API_KEY_FILE` for an authenticated server.

```sh
scripts/bench-tp3-prefill.py packing --port 18690 --output packing-control-a.jsonl
```

The client counts **templated** IDs with the serving tokenizer. It alternates 128 and 129 first across repetitions, tests simultaneous C4, C1, C2 and staggered C4, then runs 16K × 4. Each greedy request has a fresh cache salt, thinking off and a 96-token cap. The client checks 20 consecutive integers and the stop reason. These are latency fixtures, not a coding benchmark.

The [six launches](packed-audit.jsonl) completed 1,420 requests with zero failures. All 1,020 fixture replies were correct. The four untraced starts also matched E71's greedy batches and 130,182 document scores across three passes. Four 261,120 + 1,024 requests streamed together for 10.15–10.36 seconds with zero host KV. Two earlier fixture setup attempts stopped before inference: the tokenizer rejected generation options, then an empty label merged with the next separator.
