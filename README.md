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

Status: see `docs/STATUS.md`. Measured on a gfx1151 GPU with Gufo v0.41.0:
all 81 pairs of the reference set are within 0.041 of the FP32 reference margin
(mean 0.011, ranking unchanged), packed and shared-prefix scoring give the same
bits as one pair at a time, and `gufo serve rerank` answers `/v1/rerank` and
`/v2/rerank` within 0.0021 of the reference scores. Every figure is labelled
in `docs/STATUS.md`, with its evidence in `docs/evidence/`.

## Install

```sh
gufo extension install https://github.com/mecattaf/qwen3-reranker-8b-gufo-extension
```

Needs Gufo with extension API `>= 0.3.76` (built and tested against v0.41.0)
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

## Limits

- Text only (no images).
- 8,192 tokens per pair (instruction, query, document and template); a longer
  document is cut and the pair is marked truncated.
- GPU only: there is no CPU provider. CPU code in this repository is test and
  reference code and is never registered.
- About 17 GB of device memory at peak (measured: 15.3 GB of weights; the
  engine holds 15.5 to 16.6 GB depending on the request, and GTT peaked at
  16.9 GB in the device tests; see `docs/QUALITY.md`).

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
