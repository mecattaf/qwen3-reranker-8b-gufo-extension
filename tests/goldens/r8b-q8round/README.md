# r8b-q8round: a diagnostic, not a gate

`ref_q8round.json` holds the margins (`l_yes - l_no`) of the official
transformers path in FP32 on the CPU, run over the same 81 pairs and the same
token ids as `../r8b/ref_fp32.json`, after the seven linears of every layer
(`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
were rounded through GGUF Q8_0 (`tools/reference/q8_round.py`: blocks of 32
along the input axis, binary16 scale, `roundf`) and widened back to FP32.
Everything else (embedding table, norms, `lm_head`) is as in the checkpoint.
`PROVENANCE_q8round.json` has the revision, file hashes, library versions and
timing (`"q8_linears": true`).

It answers one question: how much of a Q8 engine's margin error is the cost of
Q8_0 rounding itself, and how much is the engine. `tests/oracle/compare_ref.py`
compares an engine dump with it exactly as with `ref_fp32.json`. No gate of
`docs/QUALITY.md` uses it, and no limit was derived from it.

Captured once with `tools/kit/rr8b-q8-ref.sh` (`reference/run_official.py
--q8-linears`): 81 of 81 pairs, 39,892 tokens, 54.6 tokens per second, 731 s
for the forwards (the FP32 capture took 617 s), rounding of the 252 linears in
40 s, wall 1,160 s, process max RSS 46.28 GiB.

## Q8-rounded reference against the FP32 reference

`python3 tests/oracle/compare_ref.py ref_q8round.json ../r8b/ref_fp32.json ../r8b/pairs.json`

| Statistic | Value |
|---|---|
| pairs | 81 |
| abs(dmargin) mean | 0.0491 |
| abs(dmargin) median | 0.0407 |
| abs(dmargin) p99 | 0.1629 |
| abs(dmargin) max | 0.1724 (t00-d28, 520 tokens) |
| pairs above 0.15 | 2 |
| queries with the same top-1 | 6 of 6 |
| top-5 overlap | 1.000 |
| Kendall tau, mean / min over the 6 queries | 0.9891 / 0.9556 |

Reading: the rounding alone exceeds G1 (mean `<= 0.030`, every pair `<= 0.15`,
p99 `<= 0.10`) and sits inside G1r (mean `<= 0.060`, every pair `<= 0.30`).
An engine that reproduces Q8_0 arithmetic exactly therefore cannot be expected
to pass G1 against the FP32 reference; the gates were written before this
capture and are not changed by it (`docs/QUALITY.md`).
