#!/usr/bin/env bash
# rr8b step 5 (gate G4): the module installed by the SDK route into a store,
# `gufo serve rerank` on the 8B model directory, one /v1/rerank and one
# /v2/rerank request over the first query of the r8b set with 8 documents,
# scores compared with sigmoid of the FP32 reference margins, GPU memory
# before and after load. $1 = kit output dir.
# Env: EXT (staged checkout), M (directory holding home/ and store/ of the
#      SDK-route install), MODEL (8B model directory), GUFO (gufo binary),
#      PY (python3), PORT (default 18094).
set -u
OUT=${1:?kit output dir}
EXT=${EXT:?set EXT to the staged checkout}
M=${M:?set M to the module store root (home/ and store/ inside)}
MODEL=${MODEL:?set MODEL to the 8B model directory}
GUFO=${GUFO:?set GUFO to the gufo binary}
PY=${PY:-python3}
CURL=${CURL:-curl}
PORT=${PORT:-18094}
URL=http://127.0.0.1:$PORT
CARD=/sys/class/drm/card1/device
cp "$EXT/staged-head.txt" "$OUT/" 2>/dev/null
gpu(){ echo "$(date -u +%FT%T.%3NZ) $1 gtt_used=$(cat $CARD/mem_info_gtt_used) vram_used=$(cat $CARD/mem_info_vram_used) busy_pct=$(cat $CARD/gpu_busy_percent 2>/dev/null) memavail_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"; }
for i in $(seq 5); do gpu idle >> "$OUT/gpu.txt"; sleep 1; done
export HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store
"$GUFO" --version > "$OUT/gufo-version.txt" 2>&1
"$GUFO" diagnose --section extensions --json > "$OUT/diagnose-extensions.json" 2> "$OUT/diagnose-extensions.err"
echo "diagnose rc=$?" >> "$OUT/diagnose-extensions.err"
t0=$(date +%s.%N)
"$GUFO" serve rerank --model "$MODEL" --served-model-name qwen3-reranker-8b \
  --host 127.0.0.1 --port "$PORT" > "$OUT/serve.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
ready=0
for i in $(seq 900); do
  if "$CURL" -fsS --max-time 2 "$URL/ready" > /dev/null 2>&1; then ready=1; break; fi
  kill -0 $SP 2>/dev/null || break
  sleep 1
done
echo "ready=$ready after $(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') s" > "$OUT/ready.txt"
gpu after-load >> "$OUT/gpu.txt"
grep -E 'VmRSS|VmHWM' /proc/$SP/status >> "$OUT/ready.txt" 2>&1
[ "$ready" = 1 ] || { echo "server not ready"; exit 1; }
"$CURL" -sS "$URL/v1/models" > "$OUT/models.json" 2>&1
G=$EXT/tests/goldens/r8b
"$PY" -I "$EXT/tools/serve_parity.py" --url "$URL" --model qwen3-reranker-8b \
  --pairs "$G/pairs.json" --ref "$G/ref_fp32.json" --routes v1,v2 \
  --sets q00 --max-docs 8 --out "$OUT/serve-parity.json" > "$OUT/serve-parity.log" 2>&1
rc=$?
echo "serve_parity rc=$rc" >> "$OUT/serve-parity.log"
gpu after-parity >> "$OUT/gpu.txt"
grep -E 'VmRSS|VmHWM' /proc/$SP/status > "$OUT/server-rss-end.txt" 2>&1
kill $SP 2>/dev/null; wait $SP 2>/dev/null
trap - EXIT
sleep 3; gpu after-exit >> "$OUT/gpu.txt"
exit $rc
