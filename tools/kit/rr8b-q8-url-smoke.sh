#!/usr/bin/env bash
# rr8b 0.2.0 install-by-URL smoke: the tagged public commit was installed into
# an empty store by URL (log in $R/out/install.log); serve the model with the
# DEFAULT precision (no weights option, no --served-model-name) and send one
# /v1/rerank request on the GPU. EXPECT_ID is the id the default must show in
# /v1/models: qwen3-reranker-8b-q8 while kQ8Default is true, qwen3-reranker-8b
# when the release turned the Q8 default off. $1 = kit output dir.
# Kit arguments: max_s 900, need_GiB 13 (18 when EXPECT_ID is the BF16 id).
# Env (defaults in brackets): W (/var/tmp/extension-tests), R ($W/rr8b-q8-url-smoke),
#   MODEL ($WEIGHTS_ROOT/gufoext-qwen3-reranker-8b), GUFO, SDK, PORT (18097),
#   EXPECT_ID (qwen3-reranker-8b-q8).
set -u
OUT=$1
W=${W:-/var/tmp/extension-tests}
MODEL=${MODEL:-/opt/models/weights/gufoext-qwen3-reranker-8b}
GUFO=${GUFO:-$W/sdk/gufo-0.41.0/bin/gufo}
SDK=${SDK:-$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk}
PORT=${PORT:-18097}
EXPECT_ID=${EXPECT_ID:-qwen3-reranker-8b-q8}
URL=http://127.0.0.1:$PORT
R=${R:-$W/rr8b-q8-url-smoke}
cp "$R/out/install.log" "$OUT/" 2>&1
export HOME=$R/home GUFO_SDK_DIR=$SDK GUFO_EXTENSIONS_DIR=$R/store
cat $MODEL/*.safetensors > /dev/null 2>&1
"$GUFO" diagnose --section extensions --json > "$OUT/diagnose.json" 2>&1
ls "$R/store" > "$OUT/store.txt" 2>&1
t0=$(date +%s.%N)
"$GUFO" serve rerank --model "$MODEL" --host 127.0.0.1 --port $PORT > "$OUT/serve.log" 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
ready=0
for i in $(seq 900); do curl -fsS --max-time 2 $URL/ready >/dev/null 2>&1 && { ready=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
echo "ready=$ready after $(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') s" > "$OUT/ready.txt"
grep -E 'VmRSS|VmHWM' /proc/$SP/status >> "$OUT/ready.txt" 2>&1
[ $ready = 1 ] || exit 1
curl -sS $URL/v1/models > "$OUT/models.json"
grep -q "\"$EXPECT_ID\"" "$OUT/models.json" || { echo "default did not serve $EXPECT_ID" > "$OUT/summary.txt"; cat "$OUT/models.json"; exit 1; }
curl -sS $URL/v1/rerank -H 'content-type: application/json' -d "{\"model\":\"$EXPECT_ID\",\"query\":\"What is the capital of France?\",\"documents\":[\"Paris is the capital and largest city of France.\",\"The mitochondria is the powerhouse of the cell.\",\"Berlin is the capital of Germany.\"]}" > "$OUT/resp.json"
cat "$OUT/resp.json"
python3 -c "
import json;r=json.load(open('$OUT/resp.json'))['results'];print('$EXPECT_ID',[(x['index'],round(x['relevance_score'],4)) for x in r]);assert max(r,key=lambda x:x['relevance_score'])['index']==0" > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
grep -q relevance_score "$OUT/resp.json" && ! grep -q Traceback "$OUT/summary.txt"
