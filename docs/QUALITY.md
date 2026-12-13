# Quality

How the engine is held to the official model, and what has been measured.
Every device figure below is "not run" until the hardware round fills it in.

## Reference

The official transformers path (`reference/run_official.py`), FP32 on the CPU,
one pair per forward and no padding. The prompt, suffix and yes/no ids are the
model card's. The FP32 reference was captured once for the frozen **r8b set**
(`tests/goldens/r8b/`):

- `pairs.json`: 81 pairs cut from Gufo's MIT goldens: the g120 queries q00 to
  q03 (10 documents each), one long pair (q10, 1,072 tokens) and the first g40
  query (t00, 40 documents).
- `hf_ids.json`: the Hugging Face token ids of every pair, 39,892 tokens.
- `ref_fp32.json`: margin (`l_yes - l_no`), both logits and token count for
  all 81 pairs; margins from -13.16 to 8.63. `PROVENANCE.json` records the
  model revision, file hashes, library versions and timing.
- The reference holds the model's own scores, not relevance labels. As a
  sanity line only: 6 of 7 pairs labelled relevant have a margin above their
  query set's median.

The engine is also checked against Gufo's original 0.6B goldens
(`tests/goldens/intree/`) by building the same sources at the 0.6B shape
(`qwen3_reranker_8b_engine06b_test`), which separates a mistake in the import
or the shape header from an 8B-only mistake.

## Gates

Applied by `qwen3_reranker_8b_engine_test --set r8b` (`--report` writes JSON).

| Gate | Where | Rule |
|---|---|---|
| G1 | GPU | Gufo's own 0.6B thresholds: every pair `abs(dmargin) <= 0.15`; mean `<= 0.030`; p99 `<= 0.10`; pairs of 1,000 tokens or more `<= 0.10`; documents more than 0.15 apart in FP32 keep their order; top-1 per query (ties within 0.15 exempt); top-5 and top-10 sets (0.15 exempt); Kendall tau `>= 0.98` on the 40-document query. |
| G1r | GPU | Pre-decided relaxation, reported separately and used only if G1 fails: every pair `<= 0.30`, mean `<= 0.060`, `abs(dP(yes)) <= 0.03` on every pair, the rank rules with a 0.30 exemption, tau `>= 0.97`. Worse than G1r: not released. |
| G2 | GPU | Exactness: packed against alone, shared prefix against none, trimmed last layer against full give identical bits. A difference means that optimisation ships off by default. |
| G3 | CPU | Tokens: the C++ prompt builder gives exactly the ids of `hf_ids.json` for all 81 pairs (`qwen3_reranker_8b_prompt_test` with the model directory). |
| G4 | GPU | Serving: one real `POST /v1/rerank` (and `/v2/rerank`); scores within 0.03 of `sigmoid(reference margin)`, same order. |

## Results

| Item | Result | Label |
|---|---|---|
| G3, 81 pairs, 39,892 tokens | pass | cpu-tested |
| Token ids and render for 447 in-tree 0.6B pairs | pass | cpu-tested |
| CPU fp32 forward in the engine layout against the reference (q02-d7, q01-d2) | margin differences 9.9e-6 and 1.4e-6 | cpu-tested (test oracle, not shipped) |
| G1: max, mean, p99, long pair, rank rules, tau | not run | |
| G1r | not run | |
| G2: packed, shared prefix, trim | not run | |
| 0.6B regression (`engine06b_test`) | not run | |
| G4: `/v1/rerank` and `/v2/rerank` scores and order | not run | |
| Load seconds, device memory | not run | |
| Throughput: 8 pairs of about 300 tokens | not run | |
| Throughput: 40-document query (about 19.5k tokens) | not run | |

The CPU fp32 forward proves shards, untied head and the head split on the real
weights; it says nothing about the HIP kernels, which only the device round
can check.
