# E51: 1214 checkpoint compatibility

**Partial, 2026-12-14.** Compared [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) metadata against 1017 `1bae0e1088993b9b82de08f59de5be5a34e42170`. Config, both tokenizer files, license and inference model/kernel Python files match byte for byte. The indexes name the same 96,085 tensors and 510,286,023,000 payload bytes over 48 shards. Only 256 `vision.blocks` tensors change shard assignments. This does not establish tensor layout, weight identity, vision support or successful loading.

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
