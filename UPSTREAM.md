# Upstream

| What | Upstream | Revision | Files used | How |
|---|---|---|---|---|
| gufo | gufo-org/gufo | 06aea4c2a05a199eb053e10a14ec6ee4b858673f (v0.41.0) | `src/models/qwen3_reranker/` (all of it: sources, `hip/`, tests, goldens, reference scripts) | imported in the first commit, then changed as listed below |
| gufo extension API | gufo-org/gufo | 06aea4c2 | `<gufo/ext/...>` public headers; experimental `gufo::qwen_family` tokenizer | linked |
| qwen3-embedding extension | twstagg/qwen3-embedding-gufo-extension | 6311256 | layout, include rewriting, manifest and lock shape | pattern |
| Qwen3-Reranker-8B | Qwen/Qwen3-Reranker-8B | 77d193c791ed757ca307ee72715aa132723da912 | weights, tokenizer, chat template | named by the manifest, not redistributed |

Donor licence: MIT, Copyright (c) 2026 gufo contributors (kept in `LICENSE`).

## Commit 1: the import (no behaviour change)

Files moved from `src/models/qwen3_reranker/` to this layout:

| Donor | Here |
|---|---|
| `*.cpp`, `*.hpp` | `src/` |
| `hip/*` | `src/hip/` |
| `tests/{probe,prompt,engine}_test.cpp`, `tests/bench/bench.cpp`, `tests/oracle/` | same names under `tests/` |
| `tests/goldens/{g120,g40,long}` | `tests/goldens/intree/` (`render.json` stays in `tests/goldens/`) |
| `reference/run_official.py` | `reference/run_official.py` |
| `extension.json`, `extension.cmake` | rewritten for the new names; `library.json` and `functional/` not taken |
| `models.lock.json` | not taken (0.6B); regenerated for the 8B files |

Mechanical edits: C++ namespace `gufo::models::qwen3_reranker` to
`gufo::models::qwen3_reranker_8b` (kept under `gufo::` so the unqualified `json::` and
`tokenization::` lookups of the donor still resolve); includes rooted at the repository (`"src/engine.hpp"`);
entries `qwen3_reranker_8b_register` and `qwen3_reranker_8b_provider_register`;
provider id `qwen3-reranker-8b`; generated constants header and symbol
`qwen3_reranker_8b_constants.hpp` / `kProvider_qwen3_reranker_8b`; targets
`gufo_qwen3_reranker_8b`, `gufo_qwen3_reranker_8b_hip`,
`qwen3_reranker_8b_<x>_test`; ctest names `qwen3_reranker_8b.<x>`; model
directory variable `QWEN3_RERANKER_8B_MODEL`; the goldens directory macro
`QWEN3_RERANKER_8B_GOLDENS_DIR`; tests resolve the goldens through the
`intree/` subdirectory. `tests/support/source_path.hpp` (test-bundle path
mapping, in-tree only) is replaced by the compiled path. The host target no
longer links `gufo_core` (not available to out-of-tree extensions); it links
`gufo_ext_runtime` and `gufo::qwen_family`, the HIP target adds `gufo_ext_hip`
and `hip::host`, tests link `gufo_ext_core`.

## Later commits: changes for the 8B model

- `src/config.{hpp,cpp}`: `SupportedShape` is 36 layers, hidden 4096, 32 heads,
  8 kv heads, head_dim 128, intermediate 12288, vocab 151669, untied
  embeddings; message "this build runs Qwen3-Reranker-8B only". The
  `ModelConfig` defaults are the 8B values.
- `src/probe.{hpp,cpp}`: the probe needs `config.json` with Qwen3ForCausalLM,
  the supported shape, `model.safetensors.index.json`, and a reranker marker
  (`chat_template.jinja` containing the reranker instruction, or
  `1_LogitScore/config.json`). The README and directory-name fallbacks are
  removed, so a 0.6B directory is never claimed. `Resolve` checks
  `config.json`, `tokenizer.json`, the index, every shard the index names (plain
  file names only) and `1_LogitScore/config.json` with token ids 9693 and 2152.
- `src/runner.cpp`: `ModelId()` returns `qwen3-reranker-8b`.
- `extension.json`, `models.lock.json`: model `qwen3-reranker-8b`, pinned
  revision, five shards plus the small files; sizes and SHA-256 from the
  Hugging Face LFS object ids and, for the small files, hashed locally.
- Tests: new `tests/probe_test.cpp` (synthetic directories) and
  `tests/config_test.cpp`; `tests/prompt_test.cpp` is the donor's.

## Engine package: the 8B shape on the donor's kernels

Every change is against the donor file it came from (`src/models/qwen3_reranker/`
at 06aea4c2); the numerics of the 0.6B shape are unchanged (the test-only
`qwen3_reranker_8b_engine06b_test` builds the same files at that shape and runs
the donor's engine test and goldens).

| File | Donor | Change |
|---|---|---|
| `src/hip/shape.hpp` | new | Every shape number at compile time, in an inline namespace per shape (`shape_8b`, `shape_06b` with `QRR8B_SHAPE_06B`): layers, hidden, heads, kv heads, head_dim, intermediate, vocab, tied head, yes/no ids, default budgets; derived widths, the 16-head pass width, the stacked qkv rows, row pitches (k + 64, resid hidden + 32), fragment tile sizes, per-thread norm elements; device weight bytes and the per-token scratch formulas the engine allocates with. |
| `src/head_split.hpp` | new | 32 query heads as two 16-over-8 passes: stored head n holds model head `G*(j/2) + 2*s + (j%2)` (s = n/16, j = n%16, G = heads/kv), so local head j of a pass reads kv head j/2 as the kernel does; the identity at 16/8. Row and column block permutation, `StackQkv` for the layout `[Q pass 0 | K | V | Q pass 1]`. |
| `src/weights_index.{hpp,cpp}` | new | `model.safetensors.index.json` plus one header parse per shard into a tensor table (absolute byte ranges); refuses a tensor in two shards, a shard tensor the index does not name, an index entry in the wrong or a missing shard, a non-plain shard name. Falls back to a single `model.safetensors`. `ExpectedTensors`/`CheckTensors` (11 per layer, embedding, norm, lm_head when untied), `TensorReader` (one stream per file, BF16 and byte-range reads). |
| `src/hip/kernels.hpp` | `hip/kernels.hpp` | Shape aliases from `shape.hpp`; `GemmQkvPrep` takes its row count (`kPass0Rows` = 4096 for pass 0, `kPassWidth` = 2048 for a Q-only pass). |
| `src/hip/kernels.hip` | `hip/kernels.hip` | Norm, head and gather kernels walk `hidden / 256` (`kNormPerThread`) elements per thread in the donor's order (thread T sums T + 256 i); the `GemmQkvPrep` wrapper checks its row count. |
| `src/hip/rr_gemm.hpp` | `hip/rr_gemm.hpp` | The fused residual-norm epilogue streams `kNormPerThread` float4 sums per row and re-reads the row for the output (same adds, same order as the donor at 1024); the qkv epilogue's Q/K/V tile bounds come from the pass width and kv heads; `GemmQkvPrep` row count is a parameter. |
| `src/hip/rr_attn.hpp` | `hip/rr_attn.hpp` | Query heads per pass and kv heads from the shape (16 and 8 at both shapes); default output pitch the pass width. The kernel itself is unchanged. |
| `src/hip/rr_kvprep.hpp` | `hip/rr_kvprep.hpp` | V offset is the kv width from the shape. |
| `src/engine.hpp` | `engine.hpp` | Default budgets from the shape (8B: 16,384 batch tokens, 32,768 key slots; 0.6B: the donor's 49,152 / 98,304); `EngineOptions::layers` (bisecting: run the first N layers); `SetOptions`, `options`, `WeightBytes`. |
| `src/engine.cpp` | `engine.cpp` | Shape check against the build (`ShapeMatchesBuild` names the mismatching fields) and the head grouping; yes/no ids checked against `1_LogitScore/config.json`. Weights through `WeightsIndex` and `CheckTensors` before any upload; q/k/v stacked and head-permuted, o_proj columns permuted, all at the pitches of `shape.hpp`. Untied head: rows 9693 and 2152 of `lm_head.weight` only (one 2 x hidden buffer); tied: rows of the embedding as before. Per layer one Q prep GEMM and one attention per pass (context at column `pass * 2048`); the trimmed last layer's K/V GEMM starts at row 2048 at every shape. Scratch sizes from `shape::scratch`; the per-pair O buffer is sized per pair (the donor sized it per token). |
| `src/config.{hpp,cpp}` | `config.{hpp,cpp}` | `SupportedShape` compares with `shape.hpp`; `ReadLogitScoreIds`. |
| `tests/engine06b_test.cpp` | `tests/engine_test.cpp` | Renamed; model from `QWEN3_RERANKER_06B_MODEL`; otherwise the donor's checks and thresholds. |
| `tests/engine_test.cpp` | new | The 8B GPU test on the r8b set: G1, G1r, G2 (packing, order, split, budgets, prefix reuse, trim, cancel) on one engine; `--safe`, `--report`, `--dump`, `--layers`; exit 77 without model or goldens. |
| `tests/plan_test.cpp` | new | CPU: head-split bijection and kv mapping, fp32 32-over-8 attention against the two-pass engine form, weights index on synthetic shards, the device-memory table, the real checkpoint's shard headers when `QWEN3_RERANKER_8B_MODEL` is set. |
| `tests/cpuref_test.cpp`, `tests/support/cpu_forward.{hpp,cpp}` | new | Test oracle only: fp32 CPU forward of the real checkpoint in the engine layout against the FP32 reference margins. |
| `tests/bench/bench.cpp` | `tests/bench/bench.cpp` | Load seconds, weight and device bytes, `--json`, `--safe`, `--kv-slots`, `--layers`, `--pairs`/`--query-set`. |

## Integration package: reference, tools and kit payloads

| Path | Origin | Change |
|---|---|---|
| `tests/goldens/r8b/` | new | The frozen 81-pair set: `pairs.json` (cut from the donor's g120, long and g40 goldens, which are verbatim sections of Gufo's MIT documentation), `hf_ids.json`, `ref_fp32.json`, `PROVENANCE.json`. |
| `reference/run_official.py`, `tests/oracle/compare_ref.py` | donor `reference/run_official.py`, `tests/oracle/` | `--model-dir`, `--pairs`, `--out`, `--ids-only`, `--budget-seconds`, resumable capture, tokens per second; the comparison reads `{id: {margin}}` dumps. |
| `tools/serve_parity.py`, `tools/serve_bench.py` | adapted from the qwen3-embedding-8b extension's `tools/reference/serve_{parity,bench}.py` | `/v1/rerank` and `/v2/rerank`; `--sets` and `--max-docs` select one query. |
| `tools/kit/rr8b-*.sh` | modelled on that extension's GPU payloads | Payloads for the FP32 reference and the four device steps; they take every path from the environment. |
| `tests/prompt_test.cpp` | donor test | Gate G3: with the model directory, the C++ prompt ids of all 81 r8b pairs equal `hf_ids.json`. |

## Release 0.2.0: Q8_0 form

| Path | Origin | Change |
|---|---|---|
| `src/q8/ops.{hip,hpp}`, `q8_prefill.hpp`, `q8_quantize.{hpp,cpp}` | qwen3-embedding-8b extension v0.2.0 (`0b2f6e0`); reax extension (`ca57f02`) | shared Q8_0 kernels and at-load quantizer; namespace, include paths and guards only (`src/q8/README.md`) |
| `src/q8/engine_q8.{hpp,cpp}`, `engine_q8_weights.{hpp,cpp}` | qwen3-embedding-8b extension `src/hip/encoder_runtime.*` (`0b2f6e0`) | the reranker's Q8 engine: weights from the safetensors through `WeightsIndex`, packed causal forward with exact activations, host yes/no head; the GGUF reader, q8_1 rounding, L2 step and batch scheduler are not carried over |
| `src/config.{hpp,cpp}`, `src/runner.cpp` | this repository | `--qwen3-reranker-8b-weights`, release constants `kQ8Offered`/`kQ8Default`, runner chooses the engine and the model id |
| `extension.json`, `models.lock.json` | this repository | version 0.2.0, the option, model id `qwen3-reranker-8b-q8` (same source, revision, files and hashes) |
| `tools/reference/q8_round.py`, `make_q8_fixture.py` | reax extension quantizer, numpy twin | Q8_0 rounding for the reference and for the quantizer fixture |
| `reference/run_official.py --q8-linears` | this repository | rounds the seven linears through `q8_round.py` before the FP32 run (diagnostic) |
| `tools/kit/rr8b-q8-*.sh` | modelled on `rr8b-fp32-ref.sh`, `rr8b-gpu-all.sh` and the 0.1.0 smoke | CPU reference payload, device payload, by-URL smoke |

The provider is unchanged: Gufo picks a provider by probing the model
directory, not by model id, so there is no second provider; the option selects
the precision. Registry PR 86 (`qwen3_reranker_q8`, Qwen3-Reranker 0.6B) was
read for collisions: none of its provider id, key or model id equals one of
ours.

## Disclosure

Gufo maintainers moved the 0.6B model into core. This repository keeps the
8B model out of tree; the exact diff against the donor is the lists above.
