# Kubernetes Deployment Changes

## New Files

### `backend/Dockerfile`
- Multi-stage Docker image for the FastAPI backend
- Builder stage installs Python dependencies, runtime stage copies only what's needed
- Runs uvicorn on port 8000

### `frontend/Dockerfile`
- Stage 1: `oven/bun:1-alpine` installs deps and runs `bun run build`
- Stage 2: `nginx:alpine` serves the built React app with custom nginx config
- Exposes port 80

### `frontend/nginx.conf`
- Serves static files from `/usr/share/nginx/html`
- Proxies `/chat`, `/documents`, `/health` to `http://chat-agent-backend-service:8000`
- WebSocket upgrade support for `/ws/` paths
- SPA fallback: `try_files` to `index.html`

### `k8s/chat-agent-k8s.yaml`
- **ConfigMap: `chat-agent-config`** — `OLLAMA_HOST`, `CHAT_MODEL`, `EMBED_MODEL`
- **Deployment: `chat-agent-backend`** — 1 replica, image `localhost:32000/chat-agent-backend:latest`, port 8000, health probes at `/health`
- **Service: `chat-agent-backend-service`** — ClusterIP, port 8000
- **Deployment: `chat-agent-frontend`** — 1 replica, image `localhost:32000/chat-agent-frontend:latest`, port 80
- **Service: `chat-agent-frontend-service`** — ClusterIP, port 80
- **Ingress: `chat-agent-ingress`** — Traefik, host `cv.yosephbernandus.com`, routes to frontend service

### `reload.sh`
- Builds both Docker images
- Pushes to `localhost:32000` local registry
- Applies k8s manifests
- Rollout restarts both deployments

## Modified Files

### `frontend/src/App.tsx`
- Changed `API_BASE` from `'http://localhost:8000'` to `''` (empty string, relative URLs)
- Changed `WS_BASE` from `'ws://localhost:8000'` to dynamically derive from `window.location` (protocol-aware for ws/wss)

### `backend/app.py`
- Changed `CHAT_MODEL` from hardcoded `"llama3.2:3b"` to `os.environ.get("CHAT_MODEL", "llama3.2:1b")`
- Changed `EMBED_MODEL` from hardcoded `"nomic-embed-text"` to `os.environ.get("EMBED_MODEL", "nomic-embed-text")`

---

## Model Optimization Notes

### Hardware: GTX 750 Ti (2GB VRAM)

The host machine (`192.168.1.253`) runs a GTX 750 Ti with 2GB VRAM. `llama3.2:3b` was spilling layers to CPU, causing 15-20 second response times.

### Decision: Switch to `llama3.2:1b`

- `llama3.2:3b` at Q4 needs ~2-3GB VRAM — exceeds the 750 Ti's 2GB, offloads to CPU
- `llama3.2:1b` fits fully in 2GB VRAM — 3-5x faster token generation
- Quality is sufficient for a RAG chatbot since answers are grounded in retrieved context

### Why not vLLM?

- vLLM requires models to fit entirely in VRAM
- GTX 750 Ti (compute capability 5.0) is not well supported by vLLM
- vLLM's advantage (continuous batching) only matters under concurrent load with sufficient VRAM
- Ollama remains the right tool for this hardware

### Ollama tuning recommendations

Set these on the Ollama host for best performance:
```bash
OLLAMA_NUM_PARALLEL=2         # limit concurrent inference
OLLAMA_MAX_LOADED_MODELS=1    # keep only one model loaded
OLLAMA_FLASH_ATTENTION=1      # faster attention if supported
OLLAMA_KEEP_ALIVE=-1          # never unload model from memory
```

### Environment variables

Models are configurable via env vars so different machines can use different models:
```bash
OLLAMA_HOST=http://192.168.1.253:11434
CHAT_MODEL=llama3.2:1b        # or llama3.2:3b on better hardware
EMBED_MODEL=nomic-embed-text
```

### Cloudflare Zero Trust

For published routes, the service to expose is:
```
http://chat-agent-frontend-service:80
```
The frontend nginx handles all routing internally (static files + API/WS proxy to backend).
