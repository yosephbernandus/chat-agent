# vLLM vs Ollama: Technical Comparison & Migration Guide

## Current Setup

- **Inference server**: Ollama
- **Hardware**: GTX 750 Ti (2GB VRAM), host `192.168.1.253`
- **Chat model**: `llama3.2:1b`
- **Embedding model**: `nomic-embed-text`
- **Problem**: Multiple concurrent requests cause slow generation (15-20s per response with 3b model)

## Why Ollama is the Right Choice Now

| Factor | Ollama | vLLM |
|--------|--------|------|
| Min VRAM needed | Offloads to CPU if needed | Model must fit in VRAM |
| GPU support | Wide (incl. old NVIDIA) | Compute capability 7.0+ (Volta and newer) |
| Setup complexity | Single binary, `ollama pull` | Python env, manual model download, config tuning |
| Embeddings | Built-in (`ollama embed`) | Not supported, need separate service |
| Concurrent batching | No (sequential) | Yes (continuous batching via PagedAttention) |
| Quantization | GGUF (Q4, Q5, Q8) | AWQ, GPTQ, FP16, BF16 |

The GTX 750 Ti (Maxwell, compute capability 5.0) cannot run vLLM. vLLM requires at minimum a V100 or RTX 2060 class GPU.

## When to Switch to vLLM

Switch when **all** of these are true:

1. You have a GPU with compute capability 7.0+ (RTX 2060 or newer)
2. The model fits fully in VRAM (e.g. 3B model needs ~6-8GB in FP16, ~3-4GB in AWQ/GPTQ)
3. You need to handle multiple concurrent users efficiently
4. You're okay running a separate embedding service

### Recommended minimum hardware for vLLM

| Model | Min GPU | VRAM needed |
|-------|---------|-------------|
| `llama3.2:1b` (FP16) | RTX 3060 | ~4GB |
| `llama3.2:3b` (FP16) | RTX 3060 12GB | ~8GB |
| `llama3.2:3b` (AWQ) | RTX 3060 | ~4GB |
| `llama3.2:8b` (FP16) | RTX 3090/4090 | ~18GB |
| `llama3.2:8b` (AWQ) | RTX 3070 | ~8GB |

## Performance Expectations

### Ollama (current, GTX 750 Ti)
- `llama3.2:1b`: ~10-20 tokens/sec (fits in VRAM)
- `llama3.2:3b`: ~3-5 tokens/sec (CPU offloading)
- Concurrent requests: serialized, each waits for the previous

### vLLM (hypothetical, RTX 3060 12GB)
- `llama3.2:3b` (FP16): ~80-120 tokens/sec
- `llama3.2:3b` (AWQ): ~100-150 tokens/sec
- Concurrent requests: batched together, 3-5 requests at near-single-request speed

## Migration Guide: Ollama to vLLM

### Step 1: Install vLLM on the inference host

```bash
pip install vllm
```

### Step 2: Download the model

vLLM uses HuggingFace models directly, not Ollama's GGUF format:

```bash
# Example: llama3.2:3b equivalent
huggingface-cli download meta-llama/Llama-3.2-3B-Instruct
```

### Step 3: Start vLLM server

```bash
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --host 0.0.0.0 \
  --port 8080 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9
```

This exposes an OpenAI-compatible API at `http://<host>:8080/v1/chat/completions`.

### Step 4: Update backend code

Replace `ollama.chat()` with OpenAI client calls. Install the dependency:

```bash
pip install openai
```

Update `backend/app.py`:

```python
from openai import OpenAI

# vLLM exposes OpenAI-compatible API
vllm_client = OpenAI(
    base_url=os.environ.get("VLLM_HOST", "http://192.168.1.253:8080/v1"),
    api_key="not-needed"  # vLLM doesn't require auth by default
)

CHAT_MODEL = os.environ.get("CHAT_MODEL", "meta-llama/Llama-3.2-3B-Instruct")

# Non-streaming
response = vllm_client.chat.completions.create(
    model=CHAT_MODEL,
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
)
answer = response.choices[0].message.content

# Streaming
stream = vllm_client.chat.completions.create(
    model=CHAT_MODEL,
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ],
    stream=True
)
for chunk in stream:
    token = chunk.choices[0].delta.content
    if token:
        # send token
```

### Step 5: Handle embeddings separately

vLLM does not serve embedding models. Options:

**Option A**: Keep Ollama running just for embeddings
```python
# Embeddings still via Ollama
import ollama
embedding = ollama.embed(model="nomic-embed-text", input=text)
```

**Option B**: Use a dedicated embedding server (e.g. TEI - Text Embeddings Inference)
```bash
docker run -p 8081:80 \
  ghcr.io/huggingface/text-embeddings-inference:latest \
  --model-id nomic-ai/nomic-embed-text-v1.5
```

**Option C**: Use sentence-transformers in-process
```python
from sentence_transformers import SentenceTransformer
embed_model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5")
embedding = embed_model.encode(text).tolist()
```

### Step 6: Update k8s ConfigMap

```yaml
data:
  VLLM_HOST: "http://192.168.1.253:8080/v1"
  CHAT_MODEL: "meta-llama/Llama-3.2-3B-Instruct"
  EMBED_MODEL: "nomic-embed-text"
  OLLAMA_HOST: "http://192.168.1.253:11434"  # keep for embeddings
```

### Step 7: Update `requirements.txt`

```
openai==1.40.0    # add
ollama==0.3.3     # keep for embeddings, or remove if using alternative
```

## Architecture After Migration

```
Frontend (nginx)
  ├── Static files
  └── Proxy API/WS → Backend (FastAPI:8000)
                        ├── Chat → vLLM server (:8080)
                        └── Embeddings → Ollama (:11434) or TEI (:8081)
```

## Summary

| Upgrade path | Cost | Speed improvement |
|-------------|------|-------------------|
| Stay on Ollama + 1b model (current) | $0 | Baseline |
| RTX 3060 12GB + Ollama + 3b | ~$150-200 | ~5-10x |
| RTX 3060 12GB + vLLM + 3b | ~$150-200 | ~10-20x (concurrent) |
| RTX 4090 24GB + vLLM + 8b | ~$1500-1800 | ~30-50x (concurrent) |

The biggest gain comes from the GPU upgrade, not the software switch. vLLM adds value on top of better hardware when you need concurrent request handling.
