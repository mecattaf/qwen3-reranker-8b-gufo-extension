# Qwen3-Reranker-8B

Out-of-tree Gufo extension serving `Qwen/Qwen3-Reranker-8B` (official BF16
safetensors, five shards) as a `rerank` provider on the GPU.

```
gufo serve rerank --model <model directory or qwen3-reranker-8b>
POST /v1/rerank
```

The model directory holds `config.json`, `model.safetensors.index.json`, the
five shards, `tokenizer.json`, `chat_template.jinja` and
`1_LogitScore/config.json` (yes/no token ids 9693 and 2152). The score is
`sigmoid(l_yes - l_no)` at the last position of the official prompt.

Status: host tier and CPU tests only; the engine still has the 0.6B shape (see
`UPSTREAM.md`).
