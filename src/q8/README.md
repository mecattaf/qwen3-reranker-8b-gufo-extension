# src/q8: shared Q8_0 at-load quantizer and device kernels

Q8_0 here is the GGUF layout: blocks of 32 values along the input dimension,
34 bytes each, `d = amax / 127` stored as binary16 first, then 32 int8 codes
`q = roundf(x * (1 / d))` with the unrounded `d` (ggml `quantize_row_q8_0_ref`).
The weights are made at load from official BF16 safetensors; no third-party
file is involved.

| File | Origin |
|---|---|
| `q8_quantize.{hpp,cpp}` | `src/common/q8_quantize.{hpp,cpp}` of mecattaf/reax-gufo-extension at ca57f02 (MIT): namespace and include only; added `Q8RowBytes`, `QuantizeQ8MatrixFromBf16` (threaded, bytes independent of the thread count) and `DequantizeQ8Rows` (tests) |
| `ops.hip`, `ops.hpp`, `q8_prefill.hpp` | `src/hip/` of mecattaf/qwen3-embedding-8b-gufo-extension v0.2.0 (0b2f6e0, MIT), which adapts gufo-org/lfm3-gufo-extension 23efc07 (MIT): namespace, include paths and header guards only; not trimmed |
| `q8_tensor.hpp` | the `Tensor` struct of that extension's `src/weights.hpp` |
| `q8_namespace.hpp` | new: `GUFOEXT_Q8_NS`, the only namespace name any file here uses |
| `engine_q8.{hpp,cpp}`, `engine_q8_weights.{hpp,cpp}` | **this extension's own, not part of the shared set**: the Qwen3-Reranker-8B Q8_0 engine (a port of the same extension's `src/hip/encoder_runtime.{hpp,cpp}`) and its host-side loader, in the reranker's namespace; a copy of `src/q8/` for another extension leaves them out |

Tests and references that belong with this directory: `tests/q8_quantize_test.cpp`
(label `cpu`), `tests/q8_ops_hip_test.cpp` (label `hip`),
`tests/fixtures/q8/` (written by `tools/reference/make_q8_fixture.py`) and
`tools/reference/q8_round.py` (numpy twin of the quantizer).

Arithmetic of the kernels: FP32 activations (split into two FP16 planes), exact
Q8 codes, FP32 accumulation; only the weight rounding enters.

The CPU test finds the fixture through the compile definition GUFOEXT_Q8_FIXTURE_DIR (the tests/fixtures directory); the cmake wiring sets it.

To reuse, copy `src/q8/` (without `engine_q8*`), the two tests, the fixture
and `tools/reference/q8_round.py`; change only `q8_namespace.hpp`.
