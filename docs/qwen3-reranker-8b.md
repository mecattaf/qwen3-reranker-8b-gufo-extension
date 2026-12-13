# Qwen3-Reranker-8B

Text reranking with `Qwen/Qwen3-Reranker-8B` on the GPU. A query and a list of
text documents go in; one relevance score per document comes out.

## Serve

```sh
gufo serve rerank --model qwen3-reranker-8b
```

`--model` also takes a directory that holds `config.json`,
`model.safetensors.index.json`, the five `model-0000N-of-00005.safetensors`
shards, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`,
`chat_template.jinja`, `generation_config.json` and `1_LogitScore/config.json`
(yes/no token ids 9693 and 2152). The extension claims a directory only when
it has the 8B shape, the index file and the reranker marker; a 0.6B directory
is never claimed.

## Weight precision

`--qwen3-reranker-8b-weights q8_0|bf16`. `bf16` serves the official weights as
stored under the id `qwen3-reranker-8b`. `q8_0` quantizes the seven linears of
every layer to Q8_0 at load (embedding table, norms and the yes/no head keep
their precision) and serves the id `qwen3-reranker-8b-q8`. Without the option
the server runs `bf16` (Q8_0 passed the relaxed gate G1r, not G1; see
`docs/QUALITY.md`). Measured: Q8_0 is 2.7 to 3.6 times slower than BF16, loads
about 1.3 s slower from the page cache, and needs 11.9 GB of device memory at
peak against 16.9 GB.

## Request

`POST /v1/rerank` (also `/v1/reranking`, `/rerank`, `/reranking`, and the
Cohere-shaped `/v2/rerank`):

```json
{
  "model": "qwen3-reranker-8b",
  "query": "...",
  "documents": ["...", "..."],
  "instruction": "Given a web search query, retrieve relevant passages that answer the query",
  "truncate": true
}
```

- `instruction` is optional; the default is the one shown.
- `relevance_score` is `sigmoid(l_yes - l_no)`: the probability of "yes" in a
  softmax over the two answer tokens, as in the model card.
- A pair is capped at 8,192 tokens. With `truncate` the document is cut to fit;
  the template suffix is always kept.
- The query and instruction are text: control-token strings in them are
  tokenized as ordinary text and cannot close the user turn.

## How it runs

BF16 weights as stored (no quantisation; the Q8_0 option is described above), bf16 GEMM inputs with an fp32
residual stream, 36 layers of hidden size 4096. The 32 query heads over 8 key
value heads run as two independent 16-over-8 attention passes per layer; the
weights are permuted once at load. Pairs of one request are packed into one
forward; a shared query prefix is computed once; the last layer computes only
the last position. `docs/QUALITY.md` lists the gates that hold these
optimisations to the same bits as one-pair-at-a-time scoring.

## Memory and speed

By the engine's own allocation formulas: weights 14.262 GiB and scratch
1.207 GiB at the default budgets (16,384 batch tokens, 32,768 key slots), 15.469
GiB in all. Measured on gfx1151 (`docs/QUALITY.md`): the engine holds 15.50
to 16.55 GB depending on the request, and the served process peaks at 16.04 GB
of GTT. Eight pairs of about 300 tokens take about 1.5 s (about 1,600 tokens
per second); 40 documents of a query (19,532 tokens) take about 9 s (about
2,200 tokens per second). These were taken while other CPU jobs shared the
machine.

## Limits

Text only; 8,192 tokens per pair; GPU only; no CPU provider.
