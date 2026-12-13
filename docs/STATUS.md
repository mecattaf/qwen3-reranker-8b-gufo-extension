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

## Release 0.2.0: the Q8_0 form

Labels as above. The device rows come from one GPU kit job,
`rr8b-q8-gpu-all-20261213T082214Z`, copied scrubbed to
`docs/evidence/gpu-q8-20261213/` (sources at e90c619; the commits after it
change the release constants, the manifest's model list, docs and kit
payloads). Figures in full: `docs/QUALITY.md`. The claims above this heading
are the BF16 engine's (release 0.1.0) and are unchanged.

| Claim | Label |
|---|---|
| Option `--qwen3-reranker-8b-weights q8_0\|bf16`: parsing, the default from `kQ8Default`, the error naming both values for any other value, the plain refusal of `q8_0` when `kQ8Offered` is false; model id `qwen3-reranker-8b-q8` under Q8 and `qwen3-reranker-8b` otherwise | cpu-tested (`config_test`); the runner's choice of engine and its model id measured through `gufo serve rerank` with `q8_0` (`evidence/gpu-q8-20261213/serve-q8/models.json`) |
| Q8_0 quantizer equals the numpy twin and the ggml formula on fixtures | cpu-tested (`q8_quantize_test`) |
| Q8_0 kernels on the device: 51 checks (donor Dense and Project cases, the four trunk shapes at n = 1 to 1,024), worst relative error 5.4e-8 | measured (`evidence/gpu-q8-20261213/ops/`) |
| Q8_0 engine loads the official safetensors, quantizes the seven linears of each layer at load and scores on the GPU; weights 8,623,583,232 B, equal to the load plan | measured (`evidence/gpu-q8-20261213/parity-q8/`) |
| G1 on the 81-pair set with Q8_0: **fails** (mean 0.0495 against 0.030, max 0.1701 against 0.15, p99 0.1701 against 0.10); the rank checks of G1 pass (top-1 6 of 6, tau 0.9897) | measured |
| G1r with Q8_0: **passes** (max 0.1701, mean 0.0495, abs(dP(yes)) max 0.0236, tau 0.9897) | measured |
| G2q (limit 0.002): packed against alone 0.001733, split 0.001412; cancellation passes | measured |
| The G1 miss is the Q8_0 rounding of the weights: the device engine is within 0.0047 (mean 0.0014) of the FP32 official code run on the same Q8_0-rounded weights | measured on the device against a CPU-measured reference (`parity-q8/compare-q8-vs-q8round.txt`) |
| G4 with `--qwen3-reranker-8b-weights q8_0` on `/v1/rerank` and `/v2/rerank`: max 0.0186, mean 0.0035, same order; `/v1/models` lists `qwen3-reranker-8b-q8` | measured (`evidence/gpu-q8-20261213/serve-q8/`) |
| Q8 against BF16 in the same job: weights 8.03 against 14.26 GiB; peak GTT 11.93 against 16.92 GB; load 3.5 against 2.3 s from page cache; 836 to 838 against 2,197 to 2,280 tokens per second (8 pairs of about 300 tokens) and 761 to 763 against 2,309 to 2,381 (40 documents, no shared prefix): Q8 is 2.7 to 3.0 times slower | measured on an otherwise idle machine (no `overlap` marker) |
| Default of 0.2.0: **BF16**. `kQ8Offered = true`, `kQ8Default = false` (Q8 passed G1r, not G1: opt-in by the rule in `docs/QUALITY.md`) | decided from the measured gates; the constant change is cpu-tested (CPU rebuild and CPU tests) |
| `extension.json` 0.2.0: the option, `qwen3-reranker-8b-q8` in the provider's `model_ids`; `models[]` and `models.lock.json` list only `qwen3-reranker-8b` | written; the manifest builds and registers (compiled) |
| `--model qwen3-reranker-8b-q8` as an installable id | not offered: the host does not pass the requested model id to the runner, so an alias of the same files would serve the default precision under a Q8 name. The precision is chosen with the option only |
| All thirteen manifest targets build against Gufo v0.41.0; CPU suite (probe, config, prompt, plan, q8_quantize, q8_weights) passes, cpuref skips without the model | compiled, cpu-tested |
| Registry PR 86 (`qwen3_reranker_q8`, 0.6B) shares no provider id, key or model id with this extension | checked read-only against its manifest at the PR's head |
| Batch size of the Q8 engine: one pair per forward is 1.41 times faster than 8,192-token batches on the 81 pairs | measured; not acted on in this release (the packed default is what G2q and G4 measured) |
| By-URL install of the tagged 0.2.0 commit (2a1bd07) into an empty store; through it, one `/v1/rerank` request on the default (`qwen3-reranker-8b`, BF16) and one with `q8_0` (`qwen3-reranker-8b-q8`), relevant document first in both | measured after the tag (`evidence/url-smoke-q8-20261213/`; this row and that directory are not in the tagged tree) |
| Serving by model id; Gufo versions other than 0.41.0 | not run |

### Q8-rounded CPU reference

Run once through the kit's CPU lane (`rr8b-q8-ref`, all 81 pairs, 1,160 s wall;
the FP32 capture had taken 977 s, under the 40-minute rule): measured on the
CPU, stored in `tests/goldens/r8b-q8round/`. Against the FP32 reference the
rounding alone gives abs(dmargin) mean 0.0491, p99 0.1629, max 0.1724 (2 pairs
above 0.15), top-1 6 of 6, Kendall tau mean 0.9891, min 0.9556. That exceeds
G1 (mean `<= 0.030`, every pair `<= 0.15`) and sits inside G1r, so by the
default rule of `docs/QUALITY.md` the likely outcome was a Q8 form that is
opt-in (`kQ8Default = false`); the device job confirmed it. The gates were
not changed by this capture (they were written first).

### Decisions of the integration round

- Same provider, one new option: Gufo selects a provider by probing the model
  directory, not by model id, so a second provider could never be chosen.
- The model id follows the precision (`qwen3-reranker-8b-q8`), so a client
  sees which precision answered.
- The Q8 engine has no shared-prefix path and the batching is not bit-exact:
  G2q (0.002) replaces G2, written before any result.
- `models.lock.json` gained an entry for the new id only because the lock
  must list every `models[]` id; the files and hashes are those of the BF16
  id. Reverted in the hardware round (see below).

### Decisions of the hardware round

- Default: Q8_0 passed G1r and not G1 on the device, so by the rule written
  before the run it is opt-in: `kQ8Default = false`, BF16 is the default.
- The `qwen3-reranker-8b-q8` entry left `models[]` and `models.lock.json`; the
  id stays in the provider's `model_ids` (the id the runner reports under
  Q8). `gufo serve rerank --model <id>` resolves an id to the installed files
  but does not tell the runner which id was asked for, so with a BF16 default
  that alias would have served BF16 while the user asked for the Q8 name.
  The precision is chosen with the option alone.
- The Q8 batch budget stays at 8,192 tokens, as measured by G2q and G4, even
  though one pair per forward was faster on the 81-pair set.
- Registry PR 86's provider id (`qwen3-reranker-q8`), key (`gguf:qwen3_reranker_q8`)
  and model id (`qwen3-reranker-0.6b-q8_0`) differ from ours; nothing was
  renamed.

## Decisions

- Licence field of the registry entry: `MIT AND Apache-2.0`, the convention of
  the reax entry (MIT code derived from Gufo, Apache-2.0 weights).
- Tests that need the model exit 77 (skipped) without it, so the PR check
  needs no weights.
- Built and tested against Gufo v0.41.0 only; the manifest says
  `api_version >= 0.3.76`.
- The in-tree 0.6B reranker lives in Gufo core; `UPSTREAM.md` gives the exact
  diff in case maintainers prefer the 8B there.
