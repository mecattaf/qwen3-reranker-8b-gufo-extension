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

## Not yet done (the next package)

The engine and kernels are still the 0.6B-shaped ones: `src/engine.cpp` opens a
single `model.safetensors`, so creating an engine on an 8B directory fails
with a clear "cannot open" error until the engine package lands (shape
header, 32 query heads through the 16/8 attention kernel, five shards, the
untied head, smaller default budgets). The HIP targets compile; nothing here
runs on a GPU.

## Disclosure

Gufo maintainers moved the 0.6B model into core. This repository keeps the
8B model out of tree; the exact diff against the donor is the list above plus
the engine package's section to come.
