# By-URL install and smoke of 0.2.0, 2026-12-13

Tag `v0.2.0` (commit 2a1bd07) installed by URL from the public repository into an empty store
(`install.log`: `gufo extension install https://github.com/mecattaf/qwen3-reranker-8b-gufo-extension@2a1bd07507819a1a76dc84467fc971243502891f --yes`,
rc 0 in 14 s with the build cache warm; Gufo recorded digest `3914c366...aaa9443e6`, equal to
`registry.py digest` of a clean clone). Then one GPU kit job, `rr8b-url-smoke-q8-20261213T083611Z`
(payload `tools/kit/rr8b-q8-url-smoke.sh`, `EXPECT_ID=qwen3-reranker-8b`), through that module:

- `diagnose.json`: provider `qwen3-reranker-8b` available from the installed module (0.2.0).
- `default/`: `gufo serve rerank` without the weights option: ready after 3.0 s, `/v1/models` lists
  `qwen3-reranker-8b` (BF16 is the default), one `POST /v1/rerank` (query and 3 documents, 261 tokens)
  answered HTTP 200 in 131 ms with the relevant document first (0.9599 against 0.0001 and 0.00001).
- `q8/`: `gufo serve rerank --qwen3-reranker-8b-weights q8_0`: ready after 4.1 s, `/v1/models` lists
  `qwen3-reranker-8b-q8`, the same request answered HTTP 200 in 266 ms (0.9597 against 0.0001 and
  0.00001).
- Device time 08:39:38Z to 08:39:49Z; peak GTT 15.8 GB (the BF16 server); no `overlap` marker; a direct
  `journalctl -k` over the window returned no entries.

Placeholders: `$KIT` (the GPU kit), `$WORK` (the work directory), `$ROOT` and `$STORE` (the store of
the by-URL install), `$MODEL_DIR` (the model directory), `<module>` (the module file's hash name).
