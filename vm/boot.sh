#!/bin/bash
# Cold start on a Colab A100: download the weights, build llama.cpp with the FastMTP patch, start the server, then open port 18080.
set -uo pipefail
: "${CTX:?} ${UBATCH:?} ${SLOTS:?} ${MMPROJ:?}"
export PORT=18081 DRAFT=${DRAFT:-1} DEPTH=${DEPTH:-3} WORKERS=${WORKERS:-32} EFFORT=${EFFORT:-xhigh}
M=/content/model; R=/content/res; V=/content/vm
mkdir -p $M $R /content/llama
rm -f $R/READY
T0=$(date +%s)
st() { echo "$(( $(date +%s) - T0 ))s $(date +%T) $*" >> $R/timeline.txt; }
seen() { grep -qE "$1" $R/timeline.txt; }
hdr() { echo "Authorization: Bearer $(cat /content/secrets/key)"; }
st "boot start ctx=$CTX ubatch=$UBATCH slots=$SLOTS images=$MMPROJ draft=$DRAFT depth=$DEPTH effort=$EFFORT"
[ -s /content/secrets/hf_hdr ] && export HF_HDR=/content/secrets/hf_hdr

fetch() {  # $1 = backbone|draft|mmproj, $2 = label in the timeline
  python3 $V/jobs.py $1 $M $R/j_$1.json >> $R/fetch.log 2>&1 \
    && python3 $V/pfetch.py $R/j_$1.json --workers $WORKERS --chunk-mb 64 --tag $1 --log $R/fetch.log
}

{ bash $V/build.sh > $R/llama.log 2>&1 && st "llama.cpp built" || st "llama.cpp build FAILED"; } &
{ fetch backbone && st "backbone fetched" || st "backbone FAILED"; } &
[ "$DRAFT" = 1 ] && { fetch draft && st "draft fetched" || st "draft FAILED"; } &
[ "$MMPROJ" = 1 ] && { fetch mmproj && st "image encoder fetched" || st "image encoder FAILED"; } &
wait
seen FAILED && { st "fetch FAILED, stopping"; exit 1; }

# sizes and sha256 both, so a truncated range download fails here rather than inside the loader;
# files the user turned off (LLM_DRAFT=0, LLM_IMAGES=0) were never downloaded and are skipped
SKIP=""
[ "$DRAFT" != 1 ] && SKIP="$SKIP --skip=Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-FastMTP-32K.gguf"
[ "$MMPROJ" != 1 ] && SKIP="$SKIP --skip=mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf"
python3 -I $V/checksizes.py $M $SKIP > $R/sizes.txt 2>&1 && st "checksums ok" || { st "checksums FAILED: $(tail -1 $R/sizes.txt)"; exit 1; }

bash $V/serve.sh
st "server started"
for k in $(seq 1 900); do
  curl -sf -o /dev/null -H "$(hdr)" http://127.0.0.1:$PORT/health && { st "healthy"; break; }
  [ -d /proc/$(cat $R/server.pid) ] || { st "server died"; tail -20 $R/server.log >> $R/timeline.txt; exit 1; }
  sleep 1
done
seen healthy || { st "server never became healthy FAILED"; exit 1; }
VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
grep -E "model buffer size|KV buffer size|compute buffer size" $R/server.log > $R/buffers.txt
grep -q "CUDA0 model buffer size" $R/buffers.txt || { st "GUARD: weights did not reach the GPU (VRAM ${VRAM} MiB) FAILED"; exit 1; }
# a KV buffer proves the context was really allocated, not silently shrunk
grep -q "KV buffer size" $R/buffers.txt || { st "GUARD: no KV buffer in the server log FAILED"; exit 1; }
[ "${VRAM:-0}" -le 39000 ] || { st "GUARD: VRAM ${VRAM} MiB leaves no room for activations FAILED"; exit 1; }
# ask the server itself what context it ended up with
PROPS=$(curl -sf -H "$(hdr)" http://127.0.0.1:$PORT/props 2>/dev/null)
ACTX=$(printf '%s' "$PROPS" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('default_generation_settings',{}).get('n_ctx',''))" 2>/dev/null)
[ -n "$ACTX" ] && st "context reported by server: $ACTX" || st "WARN: /props did not report n_ctx"
st "loaded, VRAM ${VRAM} MiB"
touch $R/READY
curl -sf -H "$(hdr)" http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"reasoning_effort":"low"}' > $R/warmup.json \
  && st "first token (warmup done)" || { st "warmup FAILED"; exit 1; }
setsid nohup python3 $V/gate.py 18080 $PORT > $R/gate.log 2>&1 < /dev/null &
for k in $(seq 1 50); do grep -q "gate open" $R/gate.log 2>/dev/null && break; sleep 0.1; done
grep -q "gate open" $R/gate.log && st "gate open 18080" || st "gate FAILED"
