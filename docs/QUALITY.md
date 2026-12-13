# Quality

How the engine is held to the official model, and what has been measured.
Device figures of the BF16 engine (release 0.1.0) come from one GPU kit job on
2026-12-13 (gfx1151, Gufo v0.41.0); its outputs are in
`docs/evidence/gpu-20261213/`. Release 0.2.0 adds a Q8_0 form of the same
model; its gates were written below before any Q8 result existed, and its
device results (one GPU kit job, `docs/evidence/gpu-q8-20261213/`) follow them.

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

## Q8_0 gates (release 0.2.0; written before any Q8 result, no limit moves after one)

The Q8 form (`--qwen3-reranker-8b-weights q8_0`, model id
`qwen3-reranker-8b-q8`) is held to the same FP32 reference and the same r8b
set as the BF16 engine. Nothing is recaptured for these gates.

| Gate | Rule for the Q8 id |
|---|---|
| G1 | Unchanged: every pair `abs(dmargin) <= 0.15`; mean `<= 0.030`; p99 `<= 0.10`; pairs of 1,000 tokens or more `<= 0.10`; documents more than 0.15 apart in FP32 keep their order; top-1 per query; top-5 and top-10 sets (0.15 exempt); Kendall tau `>= 0.98` on the 40-document query. |
| G1r | Unchanged relaxation (every pair `<= 0.30`, mean `<= 0.060`, `abs(dP(yes)) <= 0.03`, rank rules with a 0.30 exemption, tau `>= 0.97`); used only if G1 fails, reported separately. |
| G2q | Replaces G2 for the Q8 engine: scoring packed against one pair at a time, and one request split at 1, 5, 8 and 15 pairs, agree within max `abs(dmargin) <= 0.002`. The BF16 engine's bit-identity (G2) does not apply: the Q8 kernels choose a kernel and a split by the row count of a batch, so the bits depend on how pairs are packed. No relaxation: a miss is disclosed and the Q8 form is served one pair per batch. |
| G4 | Unchanged: one real `POST /v1/rerank` and `/v2/rerank` on the Q8 id; scores within 0.03 of `sigmoid(reference margin)`, same order. |

Default rule (decides `kQ8Offered` and `kQ8Default` in `src/config.hpp`):

- The Q8 form is the default of 0.2.0 only if it passes **G1**.
- If it passes G1r but not G1, Q8 is opt-in only: `kQ8Default = false`, the
  default stays BF16, the release says so.
- If it fails G1r, or was not run, the Q8 id is not released:
  `kQ8Offered = false`, `qwen3-reranker-8b-q8` is removed from the manifest and
  the value `q8_0` is refused with a plain error.
- G2q and G4 failures are disclosed and handled as written above; they do not
  change the default by themselves.

Diagnostic, not a gate: the same FP32 official-code reference run with the Q8_0
rounding applied to the seven trunk linears of every layer
(`reference/run_official.py --q8-linears`, `tests/goldens/r8b-q8round/`). The
engine's margins are compared with it as well, to separate the cost of the
rounding (reference against Q8-rounded reference) from an error of the engine
(engine against Q8-rounded reference).

### Q8 results (measured on the device)

One GPU kit job, `rr8b-q8-gpu-all-20261213T082214Z` (payload
`tools/kit/rr8b-q8-gpu-all.sh`), copied scrubbed to
`docs/evidence/gpu-q8-20261213/`. Device gfx1151, Linux 7.4.0-rc6, Gufo v0.41.0
(06aea4c), sources at e90c619. 7 min 21 s on the device for all steps
(`phases.txt`); no other job shared the machine (no `overlap` marker), so the
speed figures of this job are clean. The BF16 figures in the right column
come from the `bench-bf16` step of the same job (same binary, same prompts)
unless marked "0.1.0".

| Item | Q8_0 (`--qwen3-reranker-8b-weights q8_0`) | BF16 |
|---|---|---|
| Q8_0 kernels (`q8_ops_hip_test`: the donor's Dense and Project cases and the four trunk shapes at n = 1, 8, 31, 32, 257, 1024) | **pass**, 51 checks, worst relative error 5.4e-8 against a limit of 1e-5 (`ops/q8_ops.log`) | |
| G1 on 81 pairs (39,892 tokens) | **fail**: abs(dmargin) mean 0.0495 (limit 0.030), median 0.0427, p99 and max 0.1701 (limit 0.15 per pair, 0.10 at p99; t00-d28, 520 tokens); 2 pairs above 0.15 (t00-d28 0.1701, t00-d17 0.1631), 9 above 0.10. Passing checks: long pair (1,072 tokens) 0.0107; gap-rule violations 0; top-1 6 of 6; top-5 and top-10 sets match; Kendall tau 0.9897 on the 40-document query (`parity-q8/engine-q8.log`, `report-q8.json`) | pass (0.1.0): mean 0.0109, p99 0.0402, max 0.0402, tau 1.0000 |
| G1r | **pass**: every pair <= 0.30 (max 0.1701), mean <= 0.060 (0.0495), abs(dP(yes)) max 0.0236 (limit 0.03), rank rules with the 0.30 exemption hold, tau 0.9897 (limit 0.97) | pass (not needed) |
| G2q (limit 0.002) | **pass**: packed (16 pairs, 2 device batches) against alone 0.001733; request split at 1, 5, 8 and 15 pairs 0.001412 | G2 bit-identical, 12 checks (0.1.0) |
| Cancellation | pass: a cancelled request reports cancelled; the next request gives identical bits | pass (0.1.0) |
| Same margins through `compare_ref.py` | top-1 6 of 6, top-5 overlap 1.000, Kendall tau mean 0.9891, min 0.9556 (`parity-q8/compare-q8.txt`) | tau mean 0.9911, min 0.9556 (0.1.0) |
| One pair per forward (`--safe`; the payload reruns it whenever the test's exit code is not 0 and G1r holds, here because of G1) | same verdicts: G1 fail, G1r pass, mean 0.0497, max 0.1701 (`parity-q8/engine-q8-safe.log`) | |
| G4 `/v1/rerank` and `/v2/rerank`, q00 with 8 documents (3,941 tokens) | **pass** on both routes: max abs(score - sigmoid(ref margin)) 0.0186 (limit 0.03), mean 0.0035, same order, HTTP 200; `/v1/models` lists `qwen3-reranker-8b-q8` with capability `rerank`; each request took 5.37 s in the server log (`serve-q8/`) | pass (0.1.0): max 0.0021, mean 0.0005 |
| Load from page cache (Q8 includes the quantization) | 3.50 to 3.58 s: read 1.39 to 1.46 s, quantize 1.34 to 1.36 s (8 threads), upload 0.46 s, scratch 0.03 s, warm-up 0.14 s; `gufo serve rerank` ready after 4.0 s | 2.31 s (bench) |
| Device memory | weights 8,623,583,232 B (8.03 GiB, equal to the load plan); scratch 2,806,154,244 B for 8,192 tokens; engine total 11.43 GB; peak GTT 11.93 GB (parity and bench); served: GTT 12.02 GB after load and after the requests, server RSS 0.31 GB (1.43 GB peak while loading) | weights 15,313,946,880 B (14.26 GiB); engine total 15.50 GB (8 pairs) to 16.53 GB (t00); peak GTT 15.88 GB (8 pairs) to 16.92 GB (t00) |
| Throughput, 8 pairs of about 300 tokens (2,406 tokens), 3 runs | 2.87 to 2.88 s, 836 to 838 tokens per second: **2.7 times slower** than BF16 | 1.06 to 1.10 s, 2,197 to 2,280 tokens per second |
| Throughput, 40-document query t00 (19,532 tokens), 3 runs | 25.61 to 25.67 s, 761 to 763 tokens per second: **3.0 times slower** than BF16 without the shared prefix, 3.6 times slower than BF16 with it (the Q8 engine has no shared-prefix path) | 8.20 to 8.46 s, 2,309 to 2,381 tokens per second; with the shared prefix 6.90 to 7.10 s, 2,752 to 2,832 tokens per second |
| Throughput, the whole r8b set (81 pairs) | 52.2 s, 764 tokens per second with the default batching (batches up to 8,192 tokens); 36.9 s, 1,081 tokens per second one pair per forward | 22.9 s, 1,742 tokens per second (0.1.0, under CPU load) |
| Diagnostic: Q8-rounded FP32 reference (CPU, all 81 pairs) against the FP32 reference | abs(dmargin) mean 0.0491, median 0.0407, p99 0.1629, max 0.1724 (t00-d28), 2 pairs above 0.15, top-1 6 of 6, tau mean 0.9891 (min 0.9556). Measured on the CPU, `tests/goldens/r8b-q8round/`; not a gate | |
| Diagnostic: Q8 engine on the device against the Q8-rounded reference | abs(dmargin) mean 0.0014, median 0.0012, max 0.0047 (t00-d05), top-1 6 of 6, Kendall tau 1.0000 on every query (`parity-q8/compare-q8-vs-q8round.txt`) | |

What the figures say:

- The G1 miss is the cost of rounding the official weights to Q8_0, not an
  error of the engine: the FP32 official code with the same rounding misses G1
  by the same amount (mean 0.0491, max 0.1724), and the device engine is within
  0.0047 of that rounded reference on every pair. Any Q8_0 copy of these
  weights pays it. No limit was moved.
- **Default (the rule above): Q8_0 passes G1r and not G1, so it is offered and
  opt-in.** `kQ8Offered = true`, `kQ8Default = false`: without the option the
  server runs BF16 as `qwen3-reranker-8b`; `--qwen3-reranker-8b-weights q8_0`
  runs Q8_0 as `qwen3-reranker-8b-q8`.
- Q8_0 saves 6.69 GB of weights (44 %) and 5.0 GB of peak device memory
  (11.93 against 16.92 GB) and is 2.7 to 3.6 times slower. Its load is about
  1.3 s longer from the page cache (the quantization).
- The Q8 engine is faster in smaller batches: one pair per forward scored the
  81 pairs 1.41 times faster than packing them into 8,192-token batches. This
  release keeps the packed default that G2q and G4 measured; a smaller batch
  budget is left to a later release.

## Results (BF16 engine, release 0.1.0)

| Item | Result | Label |
|---|---|---|
| G3, 81 pairs, 39,892 tokens | pass | cpu-tested |
| Token ids and render for 447 in-tree 0.6B pairs | pass | cpu-tested |
| CPU fp32 forward in the engine layout against the reference (q02-d7, q01-d2) | margin differences 9.9e-6 and 1.4e-6 | cpu-tested (test oracle, not shipped) |
| G1 on the GPU, 81 pairs, 39,892 tokens, default options | **pass**: abs(dmargin) mean 0.0109, median 0.0092, p99 0.0402, max 0.0402 (q03-d3, 717 tokens); long pair (1,072 tokens) 0.0083; abs(dP(yes)) max 0.0078; gap-rule violations 0; top-1 6 of 6 queries; top-5 and top-10 sets match; Kendall tau 1.0000 on the 40-document query | measured (`evidence/gpu-20261213/parity/`) |
| G1r | pass (same figures); not needed, G1 passed | measured |
| G2: 12 checks (packed against alone, reversed and shuffled order, request split at 1/5/8/15, microbatch budgets 1,300 and 4,000, key-slot budget 2,048, last-layer trim, shared prefix on 5 query sets, cancellation) | **pass**: identical bits; the optimisations stay on by default | measured (`evidence/gpu-20261213/parity/engine-default.log`) |
| Same margins through `compare_ref.py`, all 6 queries | top-1 6 of 6, top-5 overlap 1.000, Kendall tau mean 0.9911, min 0.9556: one swapped pair, q02-d3 and q02-d9, 0.035 apart in FP32 (inside the 0.15 tie exemption) | measured (`evidence/gpu-20261213/parity/compare-default.txt`) |
| 0.6B regression (`engine06b_test`) | not run (optional; G1 passed directly at 8B) | |
| G4: `/v1/rerank` and `/v2/rerank`, query q00 with 8 documents (3,941 prompt tokens) | **pass** on both routes: max abs(score - sigmoid(ref margin)) 0.0021, mean 0.0005, same order; both routes HTTP 200 (request latency not recorded) | measured (`evidence/gpu-20261213/serve/`) |
| Load seconds | 6.3 s and 8.8 s with the weights in the page cache (bench); 57.6 s for `gufo serve rerank` to ready; 185.2 s in the parity step, which read part of the weights from a network share | measured |
| Device memory | weights 15,313,946,880 B (14.26 GiB, equal to the shape table); engine total 15.50 GB (8 short pairs) to 16.55 GB (81-pair set, default budgets); peak GTT over the whole job 16.93 GB from 0.02 GB idle; served: GTT 15.77 GB after load, 16.04 GB after the requests, server RSS 0.30 GB (peak 1.56 GB while loading) | measured |
| Throughput: 8 pairs of about 300 tokens (2,406 tokens) | 1.44 to 1.57 s, 1,527 to 1,674 tokens per second (3 runs) | measured, under CPU load from other jobs |
| Throughput: 40-document query t00 (19,532 tokens, shared prefix 80 tokens) | 8.72 to 9.49 s, 2,057 to 2,239 tokens per second (3 runs) | measured, under CPU load from other jobs |
| Throughput: whole r8b set in the parity step (81 pairs, 39,892 tokens) | 22.9 s, 1,742 tokens per second | measured, under CPU load from other jobs |

The CPU fp32 forward proves shards, untied head and the head split on the real
weights. The GPU rows above check the HIP kernels against the FP32 reference.
Speed figures were taken while the machine also ran CPU-only jobs of other
work (marked `overlap` in the evidence); a quiet machine may be faster.
