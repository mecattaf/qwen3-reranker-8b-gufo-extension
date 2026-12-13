# Recipes

Placeholders: `$GUFO_SRC` (Gufo v0.41.0 checkout), `$EXT` (this repository,
staged on the build host), `$BUILD` (build directory), `$MODEL_DIR` (the
Qwen3-Reranker-8B directory), `$MODEL06_DIR` (the 0.6B directory, optional),
`$KIT` (the GPU kit directory that runs device jobs), `$STORE` (module store
root). Each step names the evidence it should leave in `docs/evidence/`.

## 1. Stage

Copy the working tree (without `.git`) to `$EXT` on the build host. Keep
`$BUILD` outside `$EXT` so a re-copy with delete does not remove it.

## 2. Build every manifest target

Inside the Gufo v0.41.0 `checked` development shell (it carries the flags of
the Gufo test configuration):

```sh
helper configure $EXT $BUILD
JOBS=24 helper build $EXT $BUILD      # all ten targets of extension.json
```

`helper` is a thin script around `cmake -S $GUFO_SRC -B $BUILD` with
`GUFO_EXTENSION_DIRS=$EXT` and the shell's `$cmakeFlags`, then
`cmake --build`. A cold build compiles the Gufo libraries the targets link;
HIP objects for gfx1151 compile without a GPU.

## 3. CPU tests

```sh
ctest --test-dir $BUILD -L cpu -LE 'gpu|hip|npu' -R '^qwen3_reranker_8b\.'
env QWEN3_RERANKER_8B_MODEL=$MODEL_DIR \
  ctest --test-dir $BUILD -L cpu -LE 'gpu|hip|npu' -R '^qwen3_reranker_8b\.(probe|config|prompt|plan)$'
```

Without the model the model-dependent checks skip. With it, the prompt test
runs gate G3 and the plan test reads the shard headers. Run them with no GPU
visible (`HIP_VISIBLE_DEVICES=` and `ROCR_VISIBLE_DEVICES=` empty). Optional
and slow (minutes of CPU, large memory): `ctest -R '^qwen3_reranker_8b\.cpuref$'`
with the model set.

## 4. SDK route (compile only)

```sh
mkdir -p $STORE/home
env HOME=$STORE/home GUFO_SDK_DIR=<sdk dir of the deployed gufo> \
  GUFO_EXTENSIONS_DIR=$STORE/store gufo extension install $EXT --yes
```

## 5. Device steps (kit jobs; one GPU job at a time)

Warm the weights first (`cat $MODEL_DIR/*.safetensors > /dev/null`), so the
job does not hold the GPU while it reads from the network. Each payload takes
the kit output directory as `$1`. Common environment: `EXT=$EXT`,
`B=$BUILD`, `MODEL=$MODEL_DIR`. Run each as `$KIT/gpu_job.sh <step-id>
<payload> <max_seconds> <need_GiB>` with the kit's launch wrapper. Declare
24 GiB for every GPU step.

| Step | Payload | Extra environment | Evidence |
|---|---|---|---|
| 0.6B regression (optional) | `tools/kit/rr8b-gpu-06b.sh` | `MODEL06=$MODEL06_DIR` | `engine06b.log` |
| G1, G1r, G2, load, memory | `tools/kit/rr8b-gpu-parity.sh` | none | `report-default.json`, `engine-default.log`, `compare-default.txt`; with `--safe`: `report-safe.json` |
| G4 serve | `tools/kit/rr8b-gpu-serve.sh` | `M=$STORE`, `GUFO=<gufo binary>`, `PY=<python3>` | `serve-parity.json`, `ready.txt`, `gpu.txt` |
| Speed | `tools/kit/rr8b-gpu-bench.sh` | none | `bench-8x300.json`, `bench-t00.json` |
| Parity, serve and speed in one job | `tools/kit/rr8b-gpu-all.sh` | the union of the three above, `PY=<python3>` | the three steps' files under `parity/`, `serve/`, `bench/`, plus `phases.txt`; serve and speed run only if parity passes G1 or G1r |

Notes: the serve step needs the module installed by step 4 into `$STORE`; the
parity step needs `tests/goldens/r8b/ref_fp32.json` in the staged tree (it is
committed). A failure of the parity step is bisected with `engine_test
--layers N --dump` against `cpuref_test --layers N --dump` (add
`--model-order` to rule out the head permutation): the first layer whose
margins differ is the first bad layer.

## 6. Reference (only if `ref_fp32.json` is missing or short)

`tools/kit/rr8b-fp32-ref.sh` is a CPU-only kit job (about 44 GiB, up to 50
minutes): it runs `reference/run_official.py` over `pairs.json` in FP32 and
writes `ref_fp32.json`. Environment: `WORK`, `EXT`, `PY` (python with torch
and transformers), `MODEL`. The capture is resumable; 40 pairs are enough.

## 7. After the run

Copy the kit outputs into `docs/evidence/`, update `docs/QUALITY.md` and
`docs/STATUS.md`, fill `registry/qwen3_reranker_8b.json` (revision, digest,
notes), then tag and file as described in the registry's contribution guide.

## 8. Release 0.2.0: the Q8_0 form (operator material)

Everything below is for the build host and the GPU kit used for this release
(the host names and paths are the operator's; the repository's other files
carry none). `W=/var/tmp/extension-tests`, `K=$W/gpu-kit`,
`EXT=$W/rr8b-q8`, `B=$EXT.build`,
`MODEL=/opt/models/weights/gufoext-qwen3-reranker-8b`.

### 8.1 Stage and build

```sh
test ! -e $K/STOP && df -h /nix            # STOP absent; 40 GB free on /nix
rsync -a --delete --exclude .git/ <worktree>/ <host>:$EXT/
git -C <worktree> rev-parse HEAD | ssh <host> "cat > $EXT/staged-head.txt"
# one build at a time, 24 jobs, 32 GiB memory cap, inside the checked dev shell
flock -w 3600 $W/locks/build.lock systemd-run --user --scope -q \
  -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $W/sdk/checked-profile --command env JOBS=24 \
  bash $W/sdk/bin/intree.sh configure $EXT $B
# the same with `build $EXT $B` in place of `configure $EXT $B`
```

The build covers all thirteen manifest targets, the device test
`qwen3_reranker_8b_q8_ops_hip_test` included. HIP objects compile without a
GPU.

### 8.2 CPU tests

```sh
flock -w 3600 $W/locks/ref.lock systemd-run --user --scope -q \
  -p MemoryMax=16G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $W/sdk/checked-profile --command ~/.local/bin/runtime-test -- \
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  ctest --test-dir $B -L cpu -LE 'gpu|hip|npu' -R '^qwen3_reranker_8b\.' --output-on-failure
```

Seven tests pass or skip: probe, config (the weights option), prompt, plan,
q8_quantize, q8_weights (synthetic checkpoints), cpuref (skips without the
model). Run them through `runtime-test` so the live runtime directory is never
touched.

### 8.3 Warm the weights, then the kit jobs

Warm first, outside the lane, so a job does not hold the device while it reads
from the network:

```sh
cat $MODEL/*.safetensors > /dev/null        # on the build host, in the background
```

Every kit job is launched in the background, from the machine that drives the
host (`remote-exec <host> --cwd $W -- ...`), as

```sh
~/.local/bin/runtime-test --allow-gpu /dev/dri/renderD128 -- env WAIT=3600 [VARS] \
  bash --noprofile --norc $K/gpu_job.sh <step-id> $K/payloads/<payload>.sh <max_s> <need_GiB>
```

Copy the payload into `$K/payloads/` first. Exit 75 or 76 means the lane was
busy or production loaded a model: wait and relaunch.

| Step | Payload | Kit arguments | Environment |
|---|---|---|---|
| `rr8b-q8-gpu-all`: ops, parity-q8, serve-q8, bench-q8, bench-bf16 | `tools/kit/rr8b-q8-gpu-all.sh` | `1500 18` (13 for a Q8-only job: `SKIP_BF16=1`) | `EXT=$EXT B=$B MODEL=$MODEL M=<store with home/ and store/ of the SDK-route install> GUFO=<gufo binary> PY=<python3>` |
| `rr8b-q8-ref` (CPU lane, diagnostic) | `tools/kit/rr8b-q8-ref.sh` | `3000 33` | `LANE=cpu WORK=$W EXT=$EXT PY=$W/venv/python/bin/python3 MODEL=$MODEL REF_OUT=$W/rr8b-q8.ref-out` |
| `rr8b-url-smoke-q8` (after the tag) | `tools/kit/rr8b-q8-url-smoke.sh` | `900 13` | `R=<store of the by-URL install, with out/install.log> EXPECT_ID=qwen3-reranker-8b-q8` (the BF16 id when the release turned the Q8 default off; then declare 18) |

- `rr8b-q8-gpu-all` runs `ops` first and stops if it fails; the later steps run
  only when the Q8 engine passes G1r. Every step passes its weights option
  explicitly, so flipping a release constant does not change a measurement.
  Output: `ops/`, `parity-q8/` (`report-q8.json`, `dump-q8.json`,
  `compare-q8.txt`, `compare-q8-vs-q8round.txt` when the reference is
  present), `serve-q8/`, `bench-q8/`, `bench-bf16/` (each with `load.txt`,
  `*.peak.txt` for peak GTT and server RSS, `*.mem.tsv`), plus `phases.txt`.
  If G1r passes but a check fails, the parity step reruns once with `--safe`
  (one pair per batch).
- The CPU reference runs one hour at most and is the first thing to drop. Its
  earlier FP32 form took 977 s; the Q8-rounded form adds the rounding of
  6.95e9 weights. Results go to `tests/goldens/r8b-q8round/`.
- `need_GiB` 18 covers the last step, which loads BF16 (15.3 GB of weights);
  13 covers the Q8-only job (about 10.6 GiB). The smoke declares 13 and serves
  the default.

### 8.4 After the run

Copy the kit outputs into `docs/evidence/` (scrubbed of host names and paths),
fill the Q8 rows of `docs/QUALITY.md` and `docs/STATUS.md`, apply the default
rule of `docs/QUALITY.md` to `kQ8Offered` and `kQ8Default` in `src/config.hpp`
(a CPU rebuild, the CPU tests and the by-URL smoke are enough after that),
update `registry/qwen3_reranker_8b.json` (the 0.2.0 release), then tag `v0.2.0`
and file it on the existing registry pull request.
