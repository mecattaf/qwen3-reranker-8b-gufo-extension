# Third-party notices

This extension is derived from code under the MIT licence. The extension's own
changes are MIT licensed too (see `LICENSE`).

## Gufo (Qwen3-Reranker model code)

Source: `github.com/gufo-org/gufo` at v0.41.0
(`06aea4c2a05a199eb053e10a14ec6ee4b858673f`), `src/models/qwen3_reranker/`.
Copyright (c) 2026 gufo contributors, MIT. Imported: the engine, HIP kernels,
runner, prompt builder, probe, configuration, tests, goldens and the reference
scripts; `UPSTREAM.md` lists every change made here.

## headbouyJB/qwen3-reranker-gufo

The in-tree Qwen3-Reranker-0.6B model in Gufo originates from
`headbouyJB/qwen3-reranker-gufo`; its engine and kernel design are the basis of
this extension's.

## twstagg/qwen3-embedding-gufo-extension

The out-of-tree layout of this engine (source layout, include rewriting,
manifest and lock-file shape, `extension.cmake`) follows
`twstagg/qwen3-embedding-gufo-extension` at `6311256`, which already moved the
same engine out of tree.

## Shared Q8_0 code (`src/q8/`)

`src/q8/ops.hip`, `ops.hpp` and `q8_prefill.hpp` come from the
qwen3-embedding-8b extension at v0.2.0 (`0b2f6e0`, MIT), which adapts
`gufo-org/lfm3-gufo-extension` at `23efc07` (MIT, Copyright (c) 2026 gufo
contributors); only namespace, include paths and header guards changed.
`src/q8/q8_quantize.{hpp,cpp}` come from `mecattaf/reax-gufo-extension` at
`ca57f02` (MIT); it follows ggml's `quantize_row_q8_0_ref` (MIT, Copyright (c)
2023-2026 The ggml authors). `src/q8/README.md` has the details.

`src/q8/engine_q8.{hpp,cpp}` (the Q8_0 engine) adapt that extension's
`src/hip/encoder_runtime.{hpp,cpp}` at `0b2f6e0` (MIT), whose structure comes
from Gufo's EmbeddingGemma 2 encoder runtime (v0.33.0, MIT, Copyright (c) 2026
gufo contributors) and which carries local copies of three Gufo v0.41.0 HIP
helpers (`HIP_CHECK`, `LogCleanupError`, `AllocateManaged`, MIT, Copyright (c)
2026 gufo contributors).

`tools/reference/q8_round.py` and `make_q8_fixture.py` (numpy rounding twin of the
quantizer, used by the Q8-rounded reference and the quantizer fixture) are this
repository's own, MIT, written after the same ggml formula.

## Test passages

`tests/goldens/**/pairs.json` hold verbatim sections of Gufo's MIT-licensed
documentation (Copyright (c) 2026 gufo contributors). They are kept byte for
byte, because the reference token ids depend on them; they mention the
hardware and paths of that documentation.

## qwen3-embedding-8b extension

`tools/serve_parity.py`, `tools/serve_bench.py` and the shape of the kit
payloads follow the same author's qwen3-embedding-8b extension (MIT).

## Qwen3-Reranker-8B weights

The weights, tokenizer and chat template of `Qwen/Qwen3-Reranker-8B` are
licensed Apache-2.0 by the Qwen team. They are not redistributed here: the
manifest names the Hugging Face repository and the pinned revision, and
`models.lock.json` records the size and SHA-256 of each file.

```
MIT License

Copyright (c) 2026 gufo contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
