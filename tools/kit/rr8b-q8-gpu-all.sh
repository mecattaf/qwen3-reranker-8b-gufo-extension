#!/usr/bin/env bash
# rr8b Q8_0, the device payload: one lane acquisition, five steps, each in its
# own subdirectory of $1 and each passing the weights option explicitly.
#   ops         q8_ops_hip_test (the Q8_0 kernels); a failure stops the job
#   parity-q8   engine_test --set r8b --weights q8_0 (G1, G1r, G2q, cancel),
#               compare_ref.py on the dump, and the comparison with the
#               Q8-rounded CPU reference (tests/goldens/r8b-q8round) when present
#   serve-q8    gufo serve rerank --qwen3-reranker-8b-weights q8_0, diagnose,
#               /v1/models, serve_parity.py (G4) on /v1/rerank and /v2/rerank
#   bench-q8    bench 8x300 and t00 with --weights q8_0
#   bench-bf16  the same prompts with --weights bf16 (t00 also with the shared
#               prefix, as 0.1.0 measured it)
# Device work only: no build, no install. phases.txt gives the time of each
# step; mem.tsv of the kit covers the whole job. Steps after parity-q8 run only
# when the Q8 engine passes G1r (the rule: worse than G1r is not released).
# $1 = kit output dir.
# Env: EXT (staged checkout), B (build dir, default $EXT.build), MODEL (weight
#      dir), M (module store root with home/ and store/), GUFO (gufo binary),
#      PY (python3), PORT (default 18096), DEV (optional command prefix),
#      SKIP_BF16=1 (leave out bench-bf16: cite the 0.1.0 figures).
set -u
OUT=${1:?kit output dir}
EXT=${EXT:?set EXT to the staged checkout}
B=${B:-$EXT.build}
MODEL=${MODEL:?set MODEL to the weight directory}
M=${M:?set M to the module store root (home/ and store/ inside)}
GUFO=${GUFO:?set GUFO to the gufo binary}
PY=${PY:-python3}
CURL=${CURL:-curl}
PORT=${PORT:-18096}
URL=http://127.0.0.1:$PORT
T=$B/extensions/build/qwen3_reranker_8b/build
G=$EXT/tests/goldens/r8b
CARD=/sys/class/drm/card1/device
ph(){ echo "$(date -u +%FT%T.%3NZ) $(date +%s.%3N) $*" >> "$OUT/phases.txt"; }
gpu(){ echo "$(date -u +%FT%T.%3NZ) $1 gtt_used=$(cat $CARD/mem_info_gtt_used) vram_used=$(cat $CARD/mem_info_vram_used) busy_pct=$(cat $CARD/gpu_busy_percent 2>/dev/null) memavail_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"; }
cp "$EXT/staged-head.txt" "$OUT/" 2>/dev/null
mkdir -p "$OUT/ops" "$OUT/parity-q8" "$OUT/serve-q8" "$OUT/bench-q8" "$OUT/bench-bf16"

# sampled DIR NAME CMD...: run CMD in the background with stdout and stderr in
# DIR/NAME.log; once a second write "epoch gtt_bytes vram_bytes rss_kib hwm_kib"
# to DIR/NAME.mem.tsv, and the peak GTT and the last VmHWM to DIR/NAME.peak.txt.
sampled(){
  local dir=$1 name=$2; shift 2
  ${DEV:-} "$@" > "$dir/$name.log" 2>&1 &
  local pid=$!
  : > "$dir/$name.mem.tsv"
  while kill -0 $pid 2>/dev/null; do
    echo "$(date +%s.%3N) $(cat $CARD/mem_info_gtt_used) $(cat $CARD/mem_info_vram_used) $(awk '/^VmRSS:/{r=$2}/^VmHWM:/{h=$2}END{print r+0, h+0}' /proc/$pid/status 2>/dev/null)" >> "$dir/$name.mem.tsv"
    sleep 1
  done
  wait $pid
  local rc=$?
  echo "$name rc=$rc" >> "$dir/$name.log"
  awk 'NR==1{g=$2} {if($2>g)g=$2; if($5>h)h=$5} END{printf "peak_gtt_bytes=%d last_hwm_kib=%d\n", g, h}' \
    "$dir/$name.mem.tsv" > "$dir/$name.peak.txt"
  grep -E '^(LOAD|LOAD_Q8) ' "$dir/$name.log" >> "$dir/load.txt" 2>/dev/null
  return $rc
}

# ---- ops
ph ops-start
gpu before > "$OUT/ops/gpu.txt"
${DEV:-} "$T/qwen3_reranker_8b_q8_ops_hip_test" > "$OUT/ops/q8_ops.log" 2>&1
orc=$?
echo "q8_ops_hip_test rc=$orc" >> "$OUT/ops/q8_ops.log"
ph "ops-end rc=$orc"
if [ "$orc" != 0 ]; then
  echo "ops=$orc parity-q8=skipped serve-q8=skipped bench-q8=skipped bench-bf16=skipped" > "$OUT/summary.txt"
  exit 1
fi

# ---- parity-q8
ph parity-q8-start
P=$OUT/parity-q8
gpu before > "$P/gpu.txt"
sampled "$P" engine-q8 "$T/qwen3_reranker_8b_engine_test" --model "$MODEL" --set r8b \
  --weights q8_0 --report "$P/report-q8.json" --dump "$P/dump-q8.json"
prc=$?
gpu after-q8 >> "$P/gpu.txt"
g1r_pass(){ [ -s "$1" ] && "$PY" -I -c '
import json,sys
r=json.load(open(sys.argv[1]))
sys.exit(0 if r.get("g1r",{}).get("pass") else 1)' "$1"; }
if [ "$prc" != 0 ] && g1r_pass "$P/report-q8.json"; then
  # G1r holds but a check failed (G2q, cancellation or G1): one pair per batch,
  # so the report says whether batching is at fault.
  sampled "$P" engine-q8-safe "$T/qwen3_reranker_8b_engine_test" --model "$MODEL" --set r8b \
    --weights q8_0 --safe --report "$P/report-q8-safe.json" --dump "$P/dump-q8-safe.json"
  gpu after-q8-safe >> "$P/gpu.txt"
fi
for d in q8 q8-safe; do
  [ -s "$P/dump-$d.json" ] || continue
  "$PY" -I "$EXT/tests/oracle/compare_ref.py" "$P/dump-$d.json" \
    "$G/ref_fp32.json" "$G/pairs.json" > "$P/compare-$d.txt" 2>&1
  # Diagnostic, not a gate: against the FP32 reference with the same Q8_0
  # rounding applied to the same linears (the engine's own error, without the
  # cost of the rounding). Only the pairs the reference holds are compared.
  if [ -s "$EXT/tests/goldens/r8b-q8round/ref_q8round.json" ]; then
    "$PY" -I "$EXT/tests/oracle/compare_ref.py" "$P/dump-$d.json" \
      "$EXT/tests/goldens/r8b-q8round/ref_q8round.json" "$G/pairs.json" \
      > "$P/compare-$d-vs-q8round.txt" 2>&1
  fi
done
ph "parity-q8-end rc=$prc"
if ! g1r_pass "$P/report-q8.json"; then
  ph "stop: Q8 below G1r"
  echo "ops=$orc parity-q8=$prc serve-q8=skipped bench-q8=skipped bench-bf16=skipped" > "$OUT/summary.txt"
  exit 1
fi

# ---- serve-q8
ph serve-q8-start
S=$OUT/serve-q8
for i in $(seq 5); do gpu idle >> "$S/gpu.txt"; sleep 1; done
export HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store
"$GUFO" --version > "$S/gufo-version.txt" 2>&1
"$GUFO" diagnose --section extensions --json > "$S/diagnose-extensions.json" 2> "$S/diagnose-extensions.err"
echo "diagnose rc=$?" >> "$S/diagnose-extensions.err"
t0=$(date +%s.%N)
# No --served-model-name: /v1/models then shows the runner's own id.
"$GUFO" serve rerank --model "$MODEL" --qwen3-reranker-8b-weights q8_0 \
  --host 127.0.0.1 --port "$PORT" > "$S/serve.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
ready=0
for i in $(seq 900); do
  if "$CURL" -fsS --max-time 2 "$URL/ready" > /dev/null 2>&1; then ready=1; break; fi
  kill -0 $SP 2>/dev/null || break
  sleep 1
done
echo "ready=$ready after $(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') s" > "$S/ready.txt"
gpu after-load >> "$S/gpu.txt"
grep -E 'VmRSS|VmHWM' /proc/$SP/status >> "$S/ready.txt" 2>&1
src=1
if [ "$ready" = 1 ]; then
  "$CURL" -sS "$URL/v1/models" > "$S/models.json" 2>&1
  grep -q '"qwen3-reranker-8b-q8"' "$S/models.json" && echo "models: qwen3-reranker-8b-q8 listed" > "$S/models.txt" \
    || echo "models: qwen3-reranker-8b-q8 NOT listed" > "$S/models.txt"
  "$PY" -I "$EXT/tools/serve_parity.py" --url "$URL" --model qwen3-reranker-8b-q8 \
    --pairs "$G/pairs.json" --ref "$G/ref_fp32.json" --routes v1,v2 \
    --sets q00 --max-docs 8 --out "$S/serve-parity.json" > "$S/serve-parity.log" 2>&1
  src=$?
  echo "serve_parity rc=$src" >> "$S/serve-parity.log"
  grep -q 'NOT listed' "$S/models.txt" && src=1
  gpu after-parity >> "$S/gpu.txt"
  grep -E 'VmRSS|VmHWM' /proc/$SP/status > "$S/server-rss-end.txt" 2>&1
fi
kill $SP 2>/dev/null; wait $SP 2>/dev/null
trap - EXIT
sleep 3; gpu after-exit >> "$S/gpu.txt"
ph "serve-q8-end rc=$src"

# ---- bench: 8 pairs of about 300 tokens (2,406 tokens) and the 40-document
# query t00; --repeat 3, the first repeat includes warm-up.
P300=q01-d0,q02-d3,q02-d5,q03-d7,t00-d03,t00-d08,t00-d17,t00-d32
bench_pair(){  # dir weights
  local dir=$1 w=$2
  gpu before > "$dir/gpu.txt"
  sampled "$dir" bench-8x300 "$T/qwen3_reranker_8b_bench" --model "$MODEL" --ids "$G/hf_ids.json" \
    --weights "$w" --only "$P300" --repeat 3 --json "$dir/bench-8x300.json"
  local r1=$?
  gpu after-8x300 >> "$dir/gpu.txt"
  sampled "$dir" bench-t00 "$T/qwen3_reranker_8b_bench" --model "$MODEL" --ids "$G/hf_ids.json" \
    --weights "$w" --pairs "$G/pairs.json" --query-set t00 --repeat 3 --json "$dir/bench-t00.json"
  local r2=$?
  gpu after-t00 >> "$dir/gpu.txt"
  [ "$r1" = 0 ] && [ "$r2" = 0 ]
}
ph bench-q8-start
bench_pair "$OUT/bench-q8" q8_0
b8=$?
ph "bench-q8-end rc=$b8"
bbf=skipped
if [ "${SKIP_BF16:-0}" != 1 ]; then
  ph bench-bf16-start
  bench_pair "$OUT/bench-bf16" bf16
  bbf=$?
  # As 0.1.0 measured t00: the shared prefix of the query.
  sampled "$OUT/bench-bf16" bench-t00-shared "$T/qwen3_reranker_8b_bench" --model "$MODEL" \
    --ids "$G/hf_ids.json" --weights bf16 --pairs "$G/pairs.json" --query-set t00 \
    --shared-prefix auto --repeat 3 --json "$OUT/bench-bf16/bench-t00-shared.json"
  [ $? = 0 ] || bbf=1
  ph "bench-bf16-end rc=$bbf"
fi
echo "ops=$orc parity-q8=$prc serve-q8=$src bench-q8=$b8 bench-bf16=$bbf" > "$OUT/summary.txt"
[ "$prc" = 0 ] && [ "$src" = 0 ] && [ "$b8" = 0 ] && { [ "$bbf" = 0 ] || [ "$bbf" = skipped ]; } && exit 0
exit 1
