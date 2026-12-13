# Status

Labels: **written** (source exists, nothing built), **compiled** (built for
the target, nothing run), **cpu-tested** (run on the CPU), **measured** (run on
the device, figures recorded), **assumed** (not checked). Evidence logs are in
`docs/evidence/`.

## Claims

| Claim | Label |
|---|---|
| Engine at the 8B shape: shape header, head split (two 16-over-8 passes), sharded weight reader, untied head rows, budgets | compiled |
| All ten manifest targets build against Gufo v0.41.0 (HIP for gfx1151 included): host library, HIP library, five CPU tests, `engine_test`, `engine06b_test`, `bench` | compiled (`evidence/build-cold.log`, cold build) |
| `gufo extension install` with the deployed 0.41.0 SDK builds the module into a fresh store | compiled (`evidence/sdk-install.log`) |
| CPU suite (probe, config, prompt, plan) passes without the model; `cpuref` skips without it | cpu-tested (`evidence/ctest-no-model.log`) |
| The same suite passes with the 8B model directory: shard headers (399 tensors, all BF16, 5 shards, index total 16,377,096,192 bytes), `1_LogitScore` ids 9693 and 2152, lm_head rows in range | cpu-tested (`evidence/ctest-with-model.log`) |
| Gate G3: C++ prompt ids equal the HF ids for all 81 r8b pairs (39,892 tokens), and for 447 in-tree pairs | cpu-tested |
| Head split equals 32-over-8 attention (fp32, 1e-5) and the real checkpoint's fp32 forward in the engine layout matches the FP32 reference on two pairs (9.9e-6, 1.4e-6) | cpu-tested (test oracle, by an earlier run of `cpuref_test`; not rerun in this round) |
| FP32 reference of all 81 pairs, margins finite, both signs | measured on the CPU (64.6 tokens per second, 16 threads) |
| Device memory by allocation formulas: weights 15,313,946,880 B (14.262 GiB), scratch 1.207 GiB, 15.469 GiB in all | cpu-tested (plan test sums the tensor list independently); not measured on the device |
| About 17.5 GB of device memory | assumed (plan estimate) |
| The HIP kernels give the reference margins (G1, G1r) | not run |
| Packing, shared prefix and trimmed layer are bit-exact (G2) | not run |
| 0.6B regression through the generalised kernels | not run |
| `gufo serve rerank` with this module answers `/v1/rerank` and `/v2/rerank` (G4) | not run |
| `--model qwen3-reranker-8b` resolves the model by id through the manifest | assumed (the directory form is the one the kit steps use) |
| Speed (8 pairs of about 300 tokens; 40 documents; load seconds) | not run |
| Works with Gufo versions other than 0.41.0 | assumed (not tried) |

## What the hardware round must fill in

In order (commands in `docs/RECIPES.md`, payloads in `tools/kit/`):

1. `rr8b-gpu-06b.sh` (optional): 0.6B regression of the generalised kernels.
2. `rr8b-gpu-parity.sh`: G1, G1r, G2, load seconds, memory. If G1 fails the
   payload reruns with `--safe`; a failure that `--safe` fixes means shipping
   with that optimisation off and saying so.
3. `rr8b-gpu-serve.sh`: G4 on both routes, memory before and after load.
4. `rr8b-gpu-bench.sh`: tokens per second for 8 pairs of about 300 tokens and
   for the 40-document query.
5. Copy the outputs into `docs/evidence/`, replace every "not run" in
   `docs/QUALITY.md` and this table, fill the registry draft's notes, then
   record the release revision and digest.

## Decisions

- Licence field of the registry entry: `MIT AND Apache-2.0`, the convention of
  the reax entry (MIT code derived from Gufo, Apache-2.0 weights).
- Tests that need the model exit 77 (skipped) without it, so the PR check
  needs no weights.
- Built and tested against Gufo v0.41.0 only; the manifest says
  `api_version >= 0.3.76`.
- The in-tree 0.6B reranker lives in Gufo core; `UPSTREAM.md` gives the exact
  diff in case maintainers prefer the 8B there.
