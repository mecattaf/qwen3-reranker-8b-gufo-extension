#!/usr/bin/env bash
# lane: cpu
# rr8b P3: FP32 transformers reference of Qwen3-Reranker-8B on the CPU over the
# 81-pair r8b set. A heavy-memory CPU job (about 33 GB of FP32 weights), so it
# runs through the kit; no GPU use. $1 = kit output dir.
# Env: WORK (staging root), EXT (checkout holding reference/ and tests/),
#      MODEL (weight dir), REF_OUT (where results are kept between runs).
set -u
OUT=$1
W=${WORK:?set WORK to the staging root}
EXT=${EXT:?set EXT to the checkout}
PY=${PY:?set PY to a python with torch and transformers}
MODEL=${MODEL:?set MODEL to the weight directory}
REF_OUT=${REF_OUT:-$EXT/ref-out}
mkdir -p "$REF_OUT" "$W/qwen3-reranker-8b-gufo-extension.hf-home"
env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  HF_HOME=$W/qwen3-reranker-8b-gufo-extension.hf-home \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16 \
  nice -n 10 "$PY" -I -c '
import resource, runpy, sys, time
script, rest = sys.argv[1], sys.argv[2:]
sys.argv = [script] + rest
start = time.time()
rc = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as exit_:
    rc = exit_.code or 0
finally:
    print(f"wall {time.time() - start:.1f} s, max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.2f} GiB", flush=True)
sys.exit(rc)
' "$EXT/reference/run_official.py" --model-dir "$MODEL" \
  --pairs "$EXT/tests/goldens/r8b/pairs.json" --out-dir "$REF_OUT" \
  --threads 16 --budget-seconds 2400 > "$OUT/rr8b_reference.log" 2>&1
rc=$?
echo "run_official rc=$rc" >> "$OUT/rr8b_reference.log"
cp "$REF_OUT"/ref_fp32.json "$REF_OUT"/PROVENANCE.json "$REF_OUT"/hf_ids.json "$OUT/" 2>/dev/null
exit $rc
