#!/usr/bin/env bash
# lane: cpu
# rr8b Q8 diagnostic: the FP32 transformers reference of Qwen3-Reranker-8B on
# the CPU over the 81-pair r8b set with the seven trunk linears of every layer
# rounded through Q8_0 first (run_official.py --q8-linears). It separates the
# cost of the Q8_0 rounding from any error of the Q8 engine. Not a gate. A
# heavy-memory CPU job (about 33 GB of FP32 weights), so it runs through the
# kit; no GPU use. $1 = kit output dir. Kit arguments: max_s 3000, need_GiB 33
# (the FP32 capture took 977 s, 81 pairs; MemAvailable fell by 31.7 GiB; the
# quantizer adds under 1 GiB of temporaries).
# Env: WORK (staging root), EXT (checkout holding reference/ and tests/),
#      PY (python with torch, transformers, numpy), MODEL (weight dir),
#      REF_OUT (where results are kept between runs), QUERIES (optional: run
#      only the first N pairs of pairs.json; default all).
set -u
OUT=$1
W=${WORK:?set WORK to the staging root}
EXT=${EXT:?set EXT to the checkout}
PY=${PY:?set PY to a python with torch and transformers}
MODEL=${MODEL:?set MODEL to the weight directory}
REF_OUT=${REF_OUT:-$EXT/ref-out-q8round}
PAIRS=$EXT/tests/goldens/r8b/pairs.json
mkdir -p "$REF_OUT" "$W/qwen3-reranker-8b-gufo-extension.hf-home"
if [ -n "${QUERIES:-}" ]; then
  # Only the pairs of the first N queries (q00, q01, ...), same pair ids.
  PAIRS=$REF_OUT/pairs.subset.json
  "$PY" -I -c '
import json, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
pairs = json.load(open(src))
keep = {"q%02d" % i for i in range(n)}
json.dump([p for p in pairs if p["id"].split("-")[0] in keep], open(dst, "w"))
' "$EXT/tests/goldens/r8b/pairs.json" "$PAIRS" "$QUERIES" || exit 1
fi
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
  --pairs "$PAIRS" --out-dir "$REF_OUT" --q8-linears \
  --threads 16 --budget-seconds 2400 > "$OUT/rr8b_q8round.log" 2>&1
rc=$?
echo "run_official rc=$rc" >> "$OUT/rr8b_q8round.log"
cp "$REF_OUT"/ref_q8round.json "$REF_OUT"/PROVENANCE_q8round.json "$REF_OUT"/hf_ids.json "$OUT/" 2>/dev/null
exit $rc
