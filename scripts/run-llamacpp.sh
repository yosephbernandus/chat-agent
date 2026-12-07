#!/usr/bin/env bash
# Launch llama.cpp chat + embedding servers on the GTX 750 Ti.
#
# Every generation knob is tunable via env vars with profiling-derived
# defaults (see CONFIG.md). Example:
#   LLAMA_PARALLEL=2 LLAMA_CTX_SIZE=4096 CHAT_MODEL=qwen2.5-3b-instruct-q4_0.gguf bash run-llamacpp.sh
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-/mnt/hdd/llama-models}"
IMAGE="${LLAMA_IMAGE:-llama-cpp:sm50}"

# --- chat server (profiling-derived defaults) ---
CHAT_MODEL="${CHAT_MODEL:-qwen2.5-3b-instruct-q4_0.gguf}"
CHAT_ALIAS="${CHAT_ALIAS:-qwen2.5-3b}"
N_PARALLEL="${LLAMA_PARALLEL:-2}"
CTX_SIZE="${LLAMA_CTX_SIZE:-4096}"
BATCH_SIZE="${LLAMA_BATCH_SIZE:-256}"
UBATCH_SIZE="${LLAMA_UBATCH_SIZE:-128}"
THREADS="${LLAMA_THREADS:-4}"
FORCE_CUBLAS="${GGML_CUDA_FORCE_CUBLAS:-1}"

# --- embedding server ---
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text-v1.5.Q8_0.gguf}"
EMBED_ALIAS="${EMBED_ALIAS:-nomic-embed-text}"
EMBED_CTX="${LLAMA_EMBED_CTX:-2048}"
EMBED_BATCH="${LLAMA_EMBED_BATCH:-1024}"

echo "== Stopping old llama containers (if any) =="
docker rm -f llama-chat llama-embed 2>/dev/null || true

echo "== Chat: $CHAT_MODEL (parallel=$N_PARALLEL ctx=$CTX_SIZE) on :8080 =="
docker run -d --name llama-chat --gpus all --restart unless-stopped \
  -e GGML_CUDA_FORCE_CUBLAS="$FORCE_CUBLAS" \
  -v "$MODELS_DIR:/models:ro" \
  -p 8080:8080 \
  "$IMAGE" \
  --model "/models/$CHAT_MODEL" \
  --alias "$CHAT_ALIAS" \
  --host 0.0.0.0 --port 8080 \
  --n-gpu-layers 99 --ctx-size "$CTX_SIZE" --batch-size "$BATCH_SIZE" --ubatch-size "$UBATCH_SIZE" \
  --parallel "$N_PARALLEL" \
  --cache-reuse 64 \
  --metrics \
  --threads "$THREADS"

echo "== Embed: $EMBED_MODEL on :8081 =="
docker run -d --name llama-embed --gpus all --restart unless-stopped \
  -v "$MODELS_DIR:/models:ro" \
  -p 8081:8081 \
  "$IMAGE" \
  --model "/models/$EMBED_MODEL" \
  --alias "$EMBED_ALIAS" \
  --embeddings --pooling mean \
  --host 0.0.0.0 --port 8081 \
  --n-gpu-layers 99 --ctx-size "$EMBED_CTX" --batch-size "$EMBED_BATCH" --ubatch-size "$EMBED_BATCH" \
  --threads "$THREADS"

echo
sleep 3
docker ps --filter name=llama-chat --filter name=llama-embed \
  --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
