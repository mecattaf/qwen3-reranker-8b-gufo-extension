#!/usr/bin/env bash
# rr8b steps 4 to 6 in one lane acquisition: parity (G1, G1r, G2), then serve
# (G4) and bench only if the default configuration passes G1 or G1r. Each step
# is the payload of the same name in this directory, run with its own output
# subdirectory ($1/parity, $1/serve, $1/bench); the kit's mem.tsv covers all
# three and phases.txt gives the time of each phase. $1 = kit output dir.
# Env: the union of the three payloads (EXT, B, MODEL, DEV, PY, M, GUFO).
set -u
OUT=${1:?kit output dir}
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
ph(){ echo "$(date -u +%FT%T.%3NZ) $(date +%s.%3N) $*" >> "$OUT/phases.txt"; }
mkdir -p "$OUT/parity" "$OUT/serve" "$OUT/bench"
cp "${EXT:?set EXT}/staged-head.txt" "$OUT/" 2>/dev/null
ph parity-start
bash --noprofile --norc "$D/rr8b-gpu-parity.sh" "$OUT/parity"
prc=$?
ph "parity-end rc=$prc"
# Go on when the default run passed G1 (rc 0) or at least G1r.
go=0
if [ "$prc" = 0 ]; then go=1
elif [ -s "$OUT/parity/report-default.json" ] && "$PY" -I -c '
import json,sys
r=json.load(open(sys.argv[1]))
sys.exit(0 if r.get("g1r",{}).get("pass") else 1)' "$OUT/parity/report-default.json"; then go=1
fi
if [ "$go" != 1 ]; then ph "stop: default run below G1r"; exit "$prc"; fi
ph serve-start
bash --noprofile --norc "$D/rr8b-gpu-serve.sh" "$OUT/serve"
src=$?
ph "serve-end rc=$src"
ph bench-start
bash --noprofile --norc "$D/rr8b-gpu-bench.sh" "$OUT/bench"
brc=$?
ph "bench-end rc=$brc"
echo "parity=$prc serve=$src bench=$brc" > "$OUT/summary.txt"
[ "$prc" = 0 ] && [ "$src" = 0 ] && [ "$brc" = 0 ] && exit 0
exit 1
