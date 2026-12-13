#!/usr/bin/env bash
# rr8b step 4: the 8B engine on the r8b set: gates G1, G1r and G2 against the
# FP32 reference, load seconds and memory. Runs the default configuration
# first; only if that fails, once more with --safe (one pair per forward, no
# shared prefix, no last-layer trim) so the report says whether an
# optimisation is at fault. $1 = kit output dir.
# Env: EXT (staged checkout), B (build dir, default $EXT.build),
#      MODEL (Qwen3-Reranker-8B directory), DEV (optional command prefix).
set -u
OUT=${1:?kit output dir}
EXT=${EXT:?set EXT to the staged checkout}
B=${B:-$EXT.build}
MODEL=${MODEL:?set MODEL to the 8B model directory}
T=$B/extensions/build/qwen3_reranker_8b/build
CARD=/sys/class/drm/card1/device
cp "$EXT/staged-head.txt" "$OUT/" 2>/dev/null
gpu(){ echo "$(date -u +%FT%T.%3NZ) $1 gtt_used=$(cat $CARD/mem_info_gtt_used) vram_used=$(cat $CARD/mem_info_vram_used) busy_pct=$(cat $CARD/gpu_busy_percent 2>/dev/null) memavail_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"; }
gpu before > "$OUT/gpu.txt"
${DEV:-} "$T/qwen3_reranker_8b_engine_test" --model "$MODEL" --set r8b \
  --report "$OUT/report-default.json" --dump "$OUT/dump-default.json" \
  > "$OUT/engine-default.log" 2>&1
rc=$?
echo "engine_test default rc=$rc" >> "$OUT/engine-default.log"
gpu after-default >> "$OUT/gpu.txt"
if [ "$rc" != 0 ]; then
  ${DEV:-} "$T/qwen3_reranker_8b_engine_test" --model "$MODEL" --set r8b --safe \
    --report "$OUT/report-safe.json" --dump "$OUT/dump-safe.json" \
    > "$OUT/engine-safe.log" 2>&1
  rc2=$?
  echo "engine_test safe rc=$rc2" >> "$OUT/engine-safe.log"
  gpu after-safe >> "$OUT/gpu.txt"
fi
# Cross-check each dump with the standalone comparison script.
G=$EXT/tests/goldens/r8b
for d in default safe; do
  [ -s "$OUT/dump-$d.json" ] || continue
  ${PY:-python3} -I "$EXT/tests/oracle/compare_ref.py" "$OUT/dump-$d.json" \
    "$G/ref_fp32.json" "$G/pairs.json" > "$OUT/compare-$d.txt" 2>&1
done
exit $rc
