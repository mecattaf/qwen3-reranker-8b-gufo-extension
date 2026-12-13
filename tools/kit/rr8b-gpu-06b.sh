#!/usr/bin/env bash
# rr8b step 3 (optional regression): the generalised engine built at the 0.6B
# shape against Gufo's own in-tree goldens. A failure here is an import or
# shape-header mistake, not an 8B one. $1 = kit output dir.
# Env: EXT (staged checkout), B (build dir, default $EXT.build),
#      MODEL06 (Qwen3-Reranker-0.6B directory), DEV (command prefix that
#      enters the build environment, default: none).
set -u
OUT=${1:?kit output dir}
EXT=${EXT:?set EXT to the staged checkout}
B=${B:-$EXT.build}
MODEL06=${MODEL06:?set MODEL06 to the 0.6B model directory}
T=$B/extensions/build/qwen3_reranker_8b/build
cp "$EXT/staged-head.txt" "$OUT/" 2>/dev/null
{ echo "gpu_busy_percent=$(cat /sys/class/drm/card1/device/gpu_busy_percent 2>&1)"
  echo "gtt_used=$(cat /sys/class/drm/card1/device/mem_info_gtt_used)"
  echo "vram_used=$(cat /sys/class/drm/card1/device/mem_info_vram_used)"; } > "$OUT/gpu-before.txt"
${DEV:-} env QWEN3_RERANKER_06B_MODEL="$MODEL06" \
  "$T/qwen3_reranker_8b_engine06b_test" --model "$MODEL06" \
  > "$OUT/engine06b.log" 2>&1
rc=$?
echo "engine06b rc=$rc" >> "$OUT/engine06b.log"
exit $rc
