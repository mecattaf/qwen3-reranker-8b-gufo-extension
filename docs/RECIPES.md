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
