"""
LLM backend: llama.cpp llama-server (OpenAI-compatible HTTP, async).

Chat returns a plain string (non-stream) or an async iterator of token
strings (stream=True). Embeddings return a list[float] with nomic task
prefixes applied so retrieval quality matches nomic-embed-text-v1.5.
"""
import os

import httpx

LLAMACPP_CHAT_URL = os.environ.get(
    "LLAMACPP_CHAT_URL", "http://192.168.1.253:8080/v1")
LLAMACPP_EMBED_URL = os.environ.get(
    "LLAMACPP_EMBED_URL", "http://192.168.1.253:8081/v1")
LLAMACPP_CHAT_MODEL = os.environ.get("LLAMACPP_CHAT_MODEL", "llama3.2-1b")
LLAMACPP_EMBED_MODEL = os.environ.get("LLAMACPP_EMBED_MODEL", "nomic-embed-text")

NOMIC_DOC_PREFIX = "search_document: "
NOMIC_QUERY_PREFIX = "search_query: "


def chat_model_name():
    return LLAMACPP_CHAT_MODEL


def embed_model_name():
    return LLAMACPP_EMBED_MODEL


def _prefixed(text: str, task: str) -> str:
    prefix = NOMIC_DOC_PREFIX if task == "document" else NOMIC_QUERY_PREFIX
    return prefix + text


_chat_client = None
_embed_client = None


def _get_chat_client():
    global _chat_client
    if _chat_client is None:
        from openai import AsyncOpenAI

        _chat_client = AsyncOpenAI(base_url=LLAMACPP_CHAT_URL, api_key="not-needed")
    return _chat_client


def _get_embed_client():
    global _embed_client
    if _embed_client is None:
        from openai import AsyncOpenAI

        _embed_client = AsyncOpenAI(base_url=LLAMACPP_EMBED_URL, api_key="not-needed")
    return _embed_client


def chat(messages, stream=False):
    """messages: list of {"role","content"}. Returns str or async token iterator."""
    client = _get_chat_client()
    if stream:
        async def gen():
            resp = await client.chat.completions.create(
                model=LLAMACPP_CHAT_MODEL, messages=messages, stream=True)
            async for chunk in resp:
                if not chunk.choices:
                    continue
                token = chunk.choices[0].delta.content
                if token:
                    yield token
        return gen()

    async def run():
        resp = await client.chat.completions.create(
            model=LLAMACPP_CHAT_MODEL, messages=messages, stream=False)
        return resp.choices[0].message.content
    return run()


async def embed(text, task="query"):
    """task: 'query' or 'document'. Returns list[float]."""
    client = _get_embed_client()
    resp = await client.embeddings.create(
        model=LLAMACPP_EMBED_MODEL, input=_prefixed(text, task))
    return resp.data[0].embedding


async def is_healthy():
    root = LLAMACPP_CHAT_URL.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.get(root + "/health")
            return r.status_code == 200
    except Exception:
        return False
