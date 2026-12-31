# Qwen3-Reranker-8B for Gufo

A Gufo extension that serves `Qwen/Qwen3-Reranker-8B` as a `rerank` provider on
the GPU (HIP, gfx1151). It reads the official BF16 safetensors (five shards,
untied `lm_head`) and scores a query against text documents with the model
card's recipe: `relevance_score = sigmoid(l_yes - l_no)` at the last position
of the official prompt.

The engine is Gufo's own Qwen3-Reranker-0.6B engine and HIP kernels (MIT),
generalised to the 8B shape: 32 query heads run as two 16-over-8 attention
passes, shards are read through the safetensors index, and only the two
`lm_head` rows for the yes/no tokens are uploaded. `UPSTREAM.md` lists every
change against the donor file by file.

Release 0.2.0 adds a Q8_0 form of the same model: the official weights,
quantized at load (see "Weight precision" below). Release 0.1.0 is the BF16
engine and is unchanged.

Status: see `docs/STATUS.md`. Measured on a gfx1151 GPU with Gufo v0.41.0:

- BF16 (0.1.0, the default): all 81 pairs of the reference set are within
  0.041 of the FP32 reference margin (mean 0.011, ranking unchanged), packed
  and shared-prefix scoring give the same bits as one pair at a time, and
  `gufo serve rerank` answers `/v1/rerank` and `/v2/rerank` within 0.0021 of
  the reference scores.
- Q8_0 (0.2.0, opt-in): mean 0.050 and max 0.170 from the FP32 reference
  margin, top-1 unchanged on 6 of 6 queries; that passes the pre-declared
  relaxed gate G1r but not the filed gate G1, so Q8_0 is offered and not the
  default. The difference is the rounding of the weights themselves (the
  official FP32 code on the same Q8_0-rounded weights gives the same margins
  within 0.005). Served scores are within 0.019 of the reference. It holds
  8.0 GiB of weights against 14.3 GiB (peak 11.9 against 16.9 GB) and is 2.7
  to 3.6 times slower than BF16.

Every figure is labelled in `docs/STATUS.md`, with its evidence in
`docs/evidence/`.

## Install

```sh
gufo extension install https://github.com/mecattaf/qwen3-reranker-8b-gufo-extension
```

Version 0.2.3 declares Gufo API 0.3.111 or later, with no upper bound; later Gufo revisions
accept it. It was built against 0.3.111 (`1669d55c`) and again, with its benchmarks ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)), against Gufo v0.46.0. Use v0.2.0 for Gufo
v0.41.0 on the same hardware. Both versions run
on Linux with a gfx1151 GPU. The extension is built on your machine by the
SDK; it contains no prebuilt binaries.

## Serve

Download the model directory (`Qwen/Qwen3-Reranker-8B`, revision pinned in
`models.lock.json`), then:

```sh
gufo serve rerank --model qwen3-reranker-8b            # model fetched by id
gufo serve rerank --model /path/to/Qwen3-Reranker-8B   # or a local directory
```

```sh
curl -s http://127.0.0.1:8080/v1/rerank -H 'Content-Type: application/json' -d '{
  "model": "qwen3-reranker-8b",
  "query": "How do I reuse a cached prefix?",
  "documents": ["Prefix caching keeps the KV of a shared prompt head.",
                "A recipe for sourdough bread."],
  "instruction": "Given a web search query, retrieve relevant passages that answer the query"
}'
```

The response lists `results` with `index` and `relevance_score` in descending
order. `/v1/reranking`, `/rerank`, `/reranking` and the Cohere-shaped
`/v2/rerank` are served by the same host path.

## Weight precision

`--qwen3-reranker-8b-weights q8_0|bf16` (command `serve rerank`) picks the
precision. Both read the same official `Qwen/Qwen3-Reranker-8B` safetensors; no
third-party or converted file is involved.

- `bf16`: the weights as stored, served as model id `qwen3-reranker-8b`.
- `q8_0`: the weights of the seven linears of every layer (`q_proj`, `k_proj`,
  `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; 6.95e9 values) are
  quantized to GGUF Q8_0 blocks (32 values, an FP16 scale and 32 int8 codes
  along the input dimension) while the model loads, one tensor at a time, and
  uploaded; served as model id `qwen3-reranker-8b-q8`, so a client sees which
  precision answered.
- Kept at their precision: the token embedding table (BF16, a lookup), every
  norm weight (widened to FP32), the two `lm_head` rows of the yes/no head
  (FP32, read on the host), and the activations and the residual stream (the
  Q8 kernels use exact activations).
- Default: **`bf16`**. On the device Q8_0 passed the relaxed gate G1r and not
  the filed gate G1 (`docs/QUALITY.md`), so by the rule written before the run
  it is opt-in (`kQ8Default = false` in `src/config.hpp`). Any other value is
  an error naming `q8_0` and `bf16`.
- The precision is chosen with the option only. `qwen3-reranker-8b-q8` is the
  id the server reports while it runs Q8_0; models are installed and
  addressed as `qwen3-reranker-8b`.
- Measured against BF16 in the same job: weights 8.0 against 14.3 GiB, peak
  device memory 11.9 against 16.9 GB; load from the page cache 3.5 against
  2.3 s (the quantization); **2.7 to 3.6 times slower** (836 against 2,240
  tokens per second on 8 pairs of about 300 tokens, 762 against 2,340 on a
  40-document query). The gain is memory.
- The Q8 engine has no shared-prefix path and its batching is not
  bit-identical across batch shapes (gate G2q instead of G2; measured within
  0.0018).

```sh
gufo serve rerank --model qwen3-reranker-8b --qwen3-reranker-8b-weights q8_0
```

## Limits

- Text only (no images).
- 8,192 tokens per pair (instruction, query, document and template); a longer
  document is cut and the pair is marked truncated.
- GPU only: there is no CPU provider. CPU code in this repository is test and
  reference code and is never registered.
- BF16: about 17 GB of device memory at peak (measured: 15.3 GB of weights;
  the engine holds 15.5 to 16.6 GB depending on the request, and GTT peaked at
  16.9 GB in the device tests; see `docs/QUALITY.md`). Q8_0: 8.0 GiB of
  weights, 11.4 GB for the engine, peak GTT 11.9 GB (measured).

## Tests

CPU tests (no GPU, the model directory is optional):

```sh
ctest -L cpu -LE 'gpu|hip|npu' -R '^qwen3_reranker_8b\.'
QWEN3_RERANKER_8B_MODEL=/path/to/Qwen3-Reranker-8B ctest -L cpu -LE 'gpu|hip|npu' -R '^qwen3_reranker_8b\.'
```

With the model directory the prompt test also checks, for the 81 pairs of the
r8b reference set, that the C++ prompt builder produces exactly the token ids
of the Hugging Face tokenizer. `docs/RECIPES.md` has the build and device
steps, `docs/QUALITY.md` the gates.

## Licence

MIT (code, derived from Gufo) and Apache-2.0 (the Qwen weights, which are not
redistributed). See `LICENSE`, `THIRD_PARTY_NOTICES.md` and `UPSTREAM.md`.
