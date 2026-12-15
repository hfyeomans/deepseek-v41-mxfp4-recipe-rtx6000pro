# E51: 1214 checkpoint compatibility

**Passed, 2026-12-15 UTC.** The [local 1214 pin](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) passes the storage and layout checks. It supersedes the metadata-only `1589ebaad349c28fa53ee02584ff0b48c1728522`: only the README changed among the metadata compared. Config, both tokenizer files, license and inference model/kernel Python files match 1017 `1bae0e1088993b9b82de08f59de5be5a34e42170` byte for byte.

## Patch 0062 preserves literal text and tool image order

The [live trial](../e52/encoder-live/api.json) restored all 19 reference token IDs for literal markers and all 77 for a tool result. Chat usage matched `/v1/tokenize`. Parallel tools streamed successfully. In [four image trials](../e52/encoder-live/tool-images.json), swapping the two colors changed the answer while reversing the order of tool results did not. This tests binding by call ID, not general vision quality. The recipe still maps `high` to 50, so compare it with the numeric 50 reference.

The isolated trial `a30eabfe` and [shipped patch 0062](../../patches/sglang/0062-Preserve-DeepSeek-V4.1-prompt-boundaries-and-tool-im.patch) (`ffd2f9de`) have identical Git trees. The [262K × 4 smoke](../e52/encoder-live/gates.txt) passed, including exact numerical identity on 65,653 tokens. We retained the change for correctness. C1/C4 wall rates were 58.45/114.04 tok/s and 16K/32K TTFT was 3.50/6.94 s.

To reproduce the [offline regression](../../scripts/tests/test_dsv41_encoding.py), point `snapshot` at the pinned 1214 snapshot directory. Copy only tokenizer metadata and the official encoder, following Hub links. The old overlay fails at 14 vs 19 IDs.

```bash
ref=$(mktemp -d)
cp -rL "$snapshot"/{config.json,tokenizer.json,tokenizer_config.json,encoding} "$ref/"
docker run --rm --network none -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/ref \
  -v "$ref:/ref:ro" \
  -v "${OVERLAY_DIR:-$HOME/dev/src/sglang-dsv41-overlay}/python/sglang:/sgl-workspace/sglang/python/sglang:ro" \
  -v "$PWD/scripts/tests/test_dsv41_encoding.py:/test.py:ro" --entrypoint python3 dsv41-kt:recipe /test.py
```

## The host could read weights that Docker could not

The local staging run `20261215-ckpt-placement-r01` verified all 85 files and independently rehashed all 51 LFS objects. Compared with 1017, the 48 safetensors headers agree on 96,085 tensor names, shapes, dtypes and lengths. The spans cover 510,286,023,000 payload bytes without holes. Only 256 `vision.blocks` tensors move between shards. The Engram data starts at byte offsets 664 and 672. Layout agreement does not imply identical values.

Mounting only the model repository at `/hfm` left **0 of 48 shards readable**: the snapshot links through the repository's `blobs/` to shared files outside the mount. With [the launcher mounts](../../docs/CONFIG.md#using-a-cached-checkpoint), a network-disabled, GPU-free `dsv41-kt:recipe` container could read all 85 files through 52 read-only model mounts. `safe_open` matched every shard's keys to the index. This checks file visibility, not GPU loading, generation or vision support. The 1214 cache is on the home NVMe, not the 1017 Engram drive.

## Identical tokenizer files produce different inputs

In `dsv41-kt:recipe` (`314749b5a268`), all 47 shipped 1214 `encoding/test_encoding.py` cases passed with a dereferenced copy of the metadata tree. The tests resolve paths relative to the source, so running them directly on Hub symlinks pointed them into `blobs/` and broke fixture discovery. No GPU or model weights were used.

Compared `encoding.tokenize_prompt(encoding.encode_messages(...), tokenizer)` against the mounted overlay `deec7a6fb` path in `serving_chat.py`: `encoding_dsv41.encode_messages(..., return_multi_modal_data=True)` then `tokenizer.encode(real_input)`. Both used the same fast `AutoTokenizer` from 1214, a single user message and no system prompt.

| Input | Reference / overlay tokens | IDs equal? |
|---|---:|---|
| `hello`, chat | 5 / 5 | yes |
| `Explain <think>, ｜DSML｜ and <｜ref｜>.`, chat | 19 / 14 | no: only the overlay emits control IDs 128821, 128825, 129278 for this literal text |
| `hello`, thinking, numeric 50 | 31 / 31 | yes |
| `hello`, thinking, `high` | 31 / 31 | no: reference 75, recipe 50 |

The literal case renders the same text. The reference preserves which markers came from the template. Plain encoding loses that distinction. Check both serving and token-count paths before promotion. Pin numeric effort for timing comparisons, keep the existing effort policy separate from the tokenizer repair, and verify streamed tools, literal tool output and image handling against the server. Compare the unchanged checkpoint path first, then isolate any encoder patch as a separate arm. Do not use 1017 NLL identity as a 1214 gate.

## Live control: the marker mismatch predates 1214

On 1017, E50 launch A (`db212dbb82c2`), `/v1/tokenize` reproduced the table above, and `/v1/chat/completions` reported the same counts as `/v1/tokenize`. Send `reasoning_effort: 0.5` for encoder budget 50. Sending the integer `50` directly to `/v1/tokenize` returned HTTP 400. The live `high` IDs match the reference at 50, not 75.

Using the literal text above as a tool result after `get_weather` for Lisbon gave 77 reference tokens vs 71 live. The live IDs include the same three control IDs. There are also differences outside the markers, so check the full sequence after the repair. A separate streamed request assembled two distinct calls with valid `city` arguments (Lisbon and Oslo), `finish_reason=tool_calls` and `[DONE]`. A 128 × 128 solid red PNG returned “red” twice. This is a transport smoke, not a vision benchmark. Repeat against unchanged 1214 before isolating the encoder change.

## Live 1214 reproduced the same differences

[E52 A](../e52/a/api.json) reproduced all five comparisons on the unchanged overlay, including the 19/14 literal and 77/71 tool-result counts. The two streamed calls completed with distinct IDs and correct arguments. The image response identified red. Changing weights alone neither caused nor repaired the encoder discrepancy. Keep the existing effort tiers fixed when testing the separate encoder trial.
