"""
Web ingestion: fetch yosephbernandus.com and extract documents for RAG.

Uses httpx (available via the openai dependency) and the stdlib HTMLParser
to pull visible text, then chunks it into RAG-sized documents.
"""
import os
import re
from html.parser import HTMLParser

import httpx

SITE_URL = os.environ.get("SITE_URL", "https://yosephbernandus.com")
CHUNK_CHARS = 400
CHUNK_OVERLAP = 100

_SKIP_TAGS = {"script", "style", "noscript", "svg", "head", "template"}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self.skip += 1
        elif tag in {"p", "div", "h1", "h2", "h3", "h4", "li", "br", "section", "article"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self.skip > 0:
            self.skip -= 1

    def handle_data(self, data):
        if self.skip == 0:
            self.parts.append(data)


def _extract_text(html: str) -> str:
    p = _TextExtractor()
    p.feed(html)
    raw = " ".join(p.parts)
    return re.sub(r"[ \t\r\f\v]+", " ", raw)


def fetch_documents():
    """Fetch the site and return a list of {"content", "source"} documents."""
    html = httpx.get(SITE_URL, timeout=20, follow_redirects=True).text
    text = _extract_text(html)
    text = re.sub(r"\s+", " ", text).strip()

    docs = []
    step = CHUNK_CHARS - CHUNK_OVERLAP
    for i in range(0, max(1, len(text) - CHUNK_CHARS + 1), step):
        chunk = text[i:i + CHUNK_CHARS].strip()
        if len(chunk) > 40:
            docs.append({"content": chunk, "source": SITE_URL})
    return docs


if __name__ == "__main__":
    ds = fetch_documents()
    print(f"extracted {len(ds)} documents")
    for d in ds[:3]:
        print("---")
        print(d["content"][:300])
