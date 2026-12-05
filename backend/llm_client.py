"""
LLM backend abstraction.

Supports two backends selected by the LLM_BACKEND env var:
  - "ollama"   (default)  -> native Ollama python client
  - "llamacpp"            -> llama.cpp llama-server (OpenAI-compatible HTTP)

Chat returns a plain string (non-stream) or an iterator of token strings
(stream=True). Embeddings return a list[float] with nomic task prefixes
applied so retrieval quality matches nomic-embed-text-v1.5's training.
"""
import os

BACKEND = os.environ.get("LLM_BACKEND", "ollama").strip().lower()

# --- Ollama config (backward compatible) ---
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://192.168.1.253:11434")
OLLAMA_CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.2:1b")
OLLAMA_EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# --- llama.cpp config ---
LLAMACPP_CHAT_URL = os.environ.get(
    "LLAMACPP_CHAT_URL", "http://192.168.1.253:8080/v1")
LLAMACPP_EMBED_URL = os.environ.get(
    "LLAMACPP_EMBED_URL", "http://192.168.1.253:8081/v1")
LLAMACPP_CHAT_MODEL = os.environ.get("LLAMACPP_CHAT_MODEL", "llama3.2-1b")
LLAMACPP_EMBED_MODEL = os.environ.get("LLAMACPP_EMBED_MODEL", "nomic-embed-text")

# nomic-embed-text-v1.5 was trained with task prefixes.
NOMIC_DOC_PREFIX = "search_document: "
NOMIC_QUERY_PREFIX = "search_query: "


def chat_model_name():
    return LLAMACPP_CHAT_MODEL if BACKEND == "llamacpp" else OLLAMA_CHAT_MODEL


def embed_model_name():
    return LLAMACPP_EMBED_MODEL if BACKEND == "llamacpp" else OLLAMA_EMBED_MODEL


def _prefixed(text: str, task: str) -> str:
    prefix = NOMIC_DOC_PREFIX if task == "document" else NOMIC_QUERY_PREFIX
    return prefix + text


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------
_ollama_client = None


def _get_ollama():
    global _ollama_client
    if _ollama_client is None:
        import ollama

        _ollama_client = ollama.Client(host=OLLAMA_HOST)
    return _ollama_client


def _ollama_chat(messages, stream=False):
    response = _get_ollama().chat(
        model=OLLAMA_CHAT_MODEL, messages=messages, stream=stream)
    if not stream:
        return response["message"]["content"]

    def gen():
        for chunk in response:
            token = chunk["message"]["content"]
            if token:
                yield token

    return gen()


def _ollama_embed(text):
    return _get_ollama().embed(
        model=OLLAMA_EMBED_MODEL, input=text)["embeddings"][0]


def _ollama_healthy():
    try:
        _get_ollama().list()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# llama.cpp backend (OpenAI-compatible)
# ---------------------------------------------------------------------------
_chat_client = None
_embed_client = None


def _get_chat_client():
    global _chat_client
    if _chat_client is None:
        from openai import OpenAI

        _chat_client = OpenAI(base_url=LLAMACPP_CHAT_URL, api_key="not-needed")
    return _chat_client


def _get_embed_client():
    global _embed_client
    if _embed_client is None:
        from openai import OpenAI

        _embed_client = OpenAI(base_url=LLAMACPP_EMBED_URL, api_key="not-needed")
    return _embed_client


def _llamacpp_chat(messages, stream=False):
    client = _get_chat_client()
    response = client.chat.completions.create(
        model=LLAMACPP_CHAT_MODEL, messages=messages, stream=stream)
    if not stream:
        return response.choices[0].message.content

    def gen():
        for chunk in response:
            if not chunk.choices:
                continue
            token = chunk.choices[0].delta.content
            if token:
                yield token

    return gen()


def _llamacpp_embed(text):
    client = _get_embed_client()
    response = client.embeddings.create(model=LLAMACPP_EMBED_MODEL, input=text)
    return response.data[0].embedding


def _llamacpp_healthy():
    import urllib.request

    root = LLAMACPP_CHAT_URL.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        with urllib.request.urlopen(root + "/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def chat(messages, stream=False):
    """messages: list of {"role","content"}. Returns str or token iterator."""
    if BACKEND == "llamacpp":
        return _llamacpp_chat(messages, stream=stream)
    return _ollama_chat(messages, stream=stream)


def embed(text, task="query"):
    """task: 'query' or 'document'. Returns list[float]."""
    prefixed = _prefixed(text, task)
    if BACKEND == "llamacpp":
        return _llamacpp_embed(prefixed)
    return _ollama_embed(prefixed)


def is_healthy():
    if BACKEND == "llamacpp":
        return _llamacpp_healthy()
    return _ollama_healthy()
