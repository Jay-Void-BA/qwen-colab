#!/bin/bash
# Starts llama-server detached with the FastMTP flags from the model card. MMPROJ_FETCH_ONLY=1 only downloads the projector.
M=/content/model
TARGET=$M/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
DRAFT_FILE=$M/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-FastMTP-32K.gguf
MMP=$M/mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf

if [ "${MMPROJ_FETCH_ONLY:-0}" = 1 ]; then  # only the projector is wanted here; boot.sh downloads the rest
  python3 /content/vm/jobs.py mmproj $M /content/res/j_mmproj.json && \
    python3 /content/vm/pfetch.py /content/res/j_mmproj.json --workers 16 --chunk-mb 64 --tag mmproj --log /content/res/fetch.log
  exit $?
fi

BIN=/content/llama/bin/llama-server
# sampler defaults from the HauhauCS release; EFFORT is the saved reasoning effort, the template reads it per request
# -fit defaults to on at this commit and would silently shrink -c to fit VRAM; we size the model
# ourselves and fail the boot instead, so the context the user asked for is the context they get
ARGS=(-m "$TARGET" --alias qwen38,qwen38-max --host 127.0.0.1 --port "$PORT"
  -ngl all -sm none -fa on -c "$CTX" -np "$SLOTS" -t "$(nproc)" -b 2048 -ub "$UBATCH" -fit off
  --load-mode none --jinja --reasoning on --reasoning-effort "${EFFORT:-xhigh}"
  --reasoning-format deepseek --reasoning-preserve
  --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0
  --metrics --api-key-file /content/secrets/key)
# DRAFT is the 1/0 switch from boot.sh; DRAFT_FILE is the sidecar. Never compare the path to 1.
if [ "${DRAFT:-1}" = 1 ] && [ -f "$DRAFT_FILE" ]; then
  ARGS+=(-md "$DRAFT_FILE" --spec-type draft-mtp --spec-draft-ngl all --spec-draft-n-max "${DEPTH:-3}" --spec-draft-p-min 0)
fi
[ "$MMPROJ" = 1 ] && ARGS+=(--mmproj "$MMP")
echo "$BIN ${ARGS[*]}" > /content/res/serve_cmd.txt
cd "$(dirname "$BIN")"
LD_LIBRARY_PATH="$(dirname "$BIN"):/usr/lib64-nvidia" setsid nohup "$BIN" "${ARGS[@]}" > /content/res/server.log 2>&1 < /dev/null &
echo $! > /content/res/server.pid
