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
| Device memory by allocation formulas: weights 15,313,946,880 B (14.262 GiB), scratch 1.207 GiB, 15.469 GiB in all | cpu-tested (plan test sums the tensor list independently); the weight figure is measured on the device (`WeightBytes` equals the shape table) |
| Device memory on the GPU: engine 15.50 to 16.55 GB depending on the request; peak GTT 16.93 GB over parity, serve and bench; served 15.77 GB after load, 16.04 GB after requests; server RSS 0.30 GB (1.56 GB peak while loading) | measured (`evidence/gpu-20261213/`) |
| The HIP kernels give the reference margins: G1 passes on all 81 pairs (max abs(dmargin) 0.0402, mean 0.0109, Kendall tau 1.0000 on the 40-document query); G1r passes too | measured (`evidence/gpu-20261213/parity/`) |
| Packing, shared prefix and trimmed layer are bit-exact (G2, 12 checks) | measured (`evidence/gpu-20261213/parity/engine-default.log`); shipped on by default |
| 0.6B regression through the generalised kernels | not run (optional; the 8B gates passed directly) |
| `gufo serve rerank` with the module installed by the SDK route answers `/v1/rerank` and `/v2/rerank` (G4: max abs score difference 0.0021 against sigmoid of the FP32 margin, same order, 8 documents, 3,941 tokens) | measured (`evidence/gpu-20261213/serve/`) |
| `--model qwen3-reranker-8b` resolves the model by id through the manifest | assumed (the device run served a local model directory) |
| Speed: 8 pairs of about 300 tokens in 1.44 to 1.57 s (1,527 to 1,674 tokens per second); 40 documents (19,532 tokens) in 8.72 to 9.49 s (2,057 to 2,239 tokens per second); load 6.3 to 8.8 s from page cache, 57.6 s for the server to be ready | measured under CPU load from other jobs (`evidence/gpu-20261213/bench/`) |
| Works with Gufo versions other than 0.41.0 | assumed (not tried) |

## Hardware round (2026-12-13)

One GPU kit job ran parity, serving and the benchmark in one lane
acquisition (`tools/kit/rr8b-gpu-all.sh`; kit output
`rr8b-gpu-all-20261213T025332Z`, copied to `docs/evidence/gpu-20261213/`).
Device gfx1151, Linux 7.4.0-rc6, Gufo v0.41.0 (06aea4c), sources at 1ea33ef.
Eight minutes on the device in all; no amdgpu reset, timeout or fault in the
kernel log.

| Step | Result |
|---|---|
| Parity (`rr8b-gpu-parity.sh`) | G1, G1r and G2 pass in the default configuration; `--safe` was not needed |
| Serve (`rr8b-gpu-serve.sh`) | `gufo diagnose` lists provider `qwen3-reranker-8b` as available from the SDK module store; `/v1/models` lists `qwen3-reranker-8b` with capability `rerank`; G4 passes on `/v1/rerank` and `/v2/rerank` |
| Bench (`rr8b-gpu-bench.sh`) | figures in the claims table; taken while CPU-only jobs of other work shared the machine |

Not run: the optional 0.6B regression (`rr8b-gpu-06b.sh`); serving by model
id (only a local directory was served); a speed run on an otherwise idle
machine; Gufo versions other than 0.41.0.

## Decisions

- Licence field of the registry entry: `MIT AND Apache-2.0`, the convention of
  the reax entry (MIT code derived from Gufo, Apache-2.0 weights).
- Tests that need the model exit 77 (skipped) without it, so the PR check
  needs no weights.
- Built and tested against Gufo v0.41.0 only; the manifest says
  `api_version >= 0.3.76`.
- The in-tree 0.6B reranker lives in Gufo core; `UPSTREAM.md` gives the exact
  diff in case maintainers prefer the 8B there.
