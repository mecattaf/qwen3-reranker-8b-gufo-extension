#!/usr/bin/env bash
# rr8b step 6: speed and memory. Two shapes through the bench binary: 8 pairs
# of about 300 tokens, and the 40-document query t00 (about 19.5k tokens).
# Each is loaded and timed separately; --repeat 3 runs after the load. The
# first repeat includes warm-up. $1 = kit output dir.
# Env: EXT (staged checkout), B (build dir, default $EXT.build),
#      MODEL (8B model directory), DEV (optional command prefix).
set -u
OUT=${1:?kit output dir}
EXT=${EXT:?set EXT to the staged checkout}
B=${B:-$EXT.build}
MODEL=${MODEL:?set MODEL to the 8B model directory}
T=$B/extensions/build/qwen3_reranker_8b/build
G=$EXT/tests/goldens/r8b
CARD=/sys/class/drm/card1/device
cp "$EXT/staged-head.txt" "$OUT/" 2>/dev/null
gpu(){ echo "$(date -u +%FT%T.%3NZ) $1 gtt_used=$(cat $CARD/mem_info_gtt_used) vram_used=$(cat $CARD/mem_info_vram_used) busy_pct=$(cat $CARD/gpu_busy_percent 2>/dev/null) memavail_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"; }
# The eight pairs of the r8b set whose length is closest to 300 tokens
# (299 to 306 tokens, 2,406 in all).
P300=q01-d0,q02-d3,q02-d5,q03-d7,t00-d03,t00-d08,t00-d17,t00-d32
gpu before > "$OUT/gpu.txt"
${DEV:-} "$T/qwen3_reranker_8b_bench" --model "$MODEL" --ids "$G/hf_ids.json" \
  --only "$P300" --repeat 3 --json "$OUT/bench-8x300.json" \
  > "$OUT/bench-8x300.log" 2>&1
rc1=$?
echo "bench 8x300 rc=$rc1" >> "$OUT/bench-8x300.log"
gpu after-8x300 >> "$OUT/gpu.txt"
${DEV:-} "$T/qwen3_reranker_8b_bench" --model "$MODEL" --ids "$G/hf_ids.json" \
  --pairs "$G/pairs.json" --query-set t00 --shared-prefix auto --repeat 3 \
  --json "$OUT/bench-t00.json" > "$OUT/bench-t00.log" 2>&1
rc2=$?
echo "bench t00 rc=$rc2" >> "$OUT/bench-t00.log"
gpu after-t00 >> "$OUT/gpu.txt"
[ "$rc1" = 0 ] && [ "$rc2" = 0 ] && exit 0
exit 1
