#!/usr/bin/env bash
# rr8b 0.2.0 install-by-URL smoke: the tagged public commit was installed into
# an empty store by URL (log in $R/out/install.log). Through that module, on the
# GPU, one after the other:
#   default/  serve with the DEFAULT precision (no weights option, no
#             --served-model-name); /v1/models must list EXPECT_ID; one
#             /v1/rerank request.
#   q8/       unless Q8_ALSO=0: serve with --qwen3-reranker-8b-weights q8_0;
#             /v1/models must list qwen3-reranker-8b-q8; one /v1/rerank request.
# EXPECT_ID: qwen3-reranker-8b-q8 while kQ8Default is true, qwen3-reranker-8b
# when the release turned the Q8 default off. $1 = kit output dir.
# Kit arguments: max_s 900, need_GiB 13 (18 when the BF16 form is served).
# Env (defaults in brackets): W (work directory, required), R ($W/rr8b-q8-url-smoke),
#   MODEL (model directory, required), GUFO ($W/sdk/gufo-0.41.0/bin/gufo),
#   SDK ($W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk), PORT (18097),
#   EXPECT_ID (qwen3-reranker-8b-q8), Q8_ALSO (1).
set -u
OUT=$1
W=${W:?set W to the work directory}
MODEL=${MODEL:?set MODEL to the model directory}
GUFO=${GUFO:-$W/sdk/gufo-0.41.0/bin/gufo}
SDK=${SDK:-$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk}
PORT=${PORT:-18097}
EXPECT_ID=${EXPECT_ID:-qwen3-reranker-8b-q8}
Q8_ALSO=${Q8_ALSO:-1}
URL=http://127.0.0.1:$PORT
R=${R:-$W/rr8b-q8-url-smoke}
cp "$R/out/install.log" "$OUT/" 2>&1
export HOME=$R/home GUFO_SDK_DIR=$SDK GUFO_EXTENSIONS_DIR=$R/store
cat $MODEL/*.safetensors > /dev/null 2>&1
"$GUFO" diagnose --section extensions --json > "$OUT/diagnose.json" 2>&1
ls "$R/store" > "$OUT/store.txt" 2>&1
SP=
trap '[ -n "$SP" ] && { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }' EXIT

# smoke DIR ID [extra serve args...]: serve, check /v1/models lists ID, send one
# request, stop the server. Returns 0 when every check passed.
smoke(){
  local name=$1 dir=$OUT/$1 id=$2; shift 2
  mkdir -p "$dir"
  local t0; t0=$(date +%s.%N)
  "$GUFO" serve rerank --model "$MODEL" "$@" --host 127.0.0.1 --port $PORT > "$dir/serve.log" 2>&1 &
  SP=$!
  local ready=0 i
  for i in $(seq 900); do curl -fsS --max-time 2 $URL/ready >/dev/null 2>&1 && { ready=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  echo "ready=$ready after $(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') s" > "$dir/ready.txt"
  grep -E 'VmRSS|VmHWM' /proc/$SP/status >> "$dir/ready.txt" 2>&1
  local rc=1
  if [ $ready = 1 ]; then
    curl -sS $URL/v1/models > "$dir/models.json"
    if grep -q "\"$id\"" "$dir/models.json"; then
      curl -sS $URL/v1/rerank -H 'content-type: application/json' -d "{\"model\":\"$id\",\"query\":\"What is the capital of France?\",\"documents\":[\"Paris is the capital and largest city of France.\",\"The mitochondria is the powerhouse of the cell.\",\"Berlin is the capital of Germany.\"]}" > "$dir/resp.json"
      python3 -I -c "
import json,sys;r=json.load(open(sys.argv[1]))['results'];print(sys.argv[2],[(x['index'],round(x['relevance_score'],4)) for x in r]);assert max(r,key=lambda x:x['relevance_score'])['index']==0" \
        "$dir/resp.json" "$id" > "$dir/summary.txt" 2>&1 && rc=0
    else
      echo "/v1/models does not list $id" > "$dir/summary.txt"
    fi
  else
    echo "not ready" > "$dir/summary.txt"
  fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=
  echo "$name rc=$rc" >> "$OUT/summary.txt"
  cat "$dir/summary.txt" >> "$OUT/summary.txt"
  return $rc
}

smoke default "$EXPECT_ID"
d=$?
q=skipped
if [ "$Q8_ALSO" = 1 ]; then
  sleep 3
  smoke q8 qwen3-reranker-8b-q8 --qwen3-reranker-8b-weights q8_0
  q=$?
fi
cat "$OUT/summary.txt"
[ "$d" = 0 ] && { [ "$q" = 0 ] || [ "$q" = skipped ]; }
