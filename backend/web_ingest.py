"""
Web + CV ingestion: fetch yosephbernandus.com and the local CV,
extract documents for RAG.

Uses httpx (available via the openai dependency) and the stdlib HTMLParser
to pull visible text, then chunks it into RAG-sized documents.
"""
import os
import re
from html.parser import HTMLParser

import httpx

SITE_URL = os.environ.get("SITE_URL", "https://yosephbernandus.com")
CV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cv.txt")
CHUNK_CHARS = 400
CHUNK_OVERLAP = 100

_SKIP_TAGS = {"script", "style", "noscript", "svg", "head", "template"}

# UI / interactive strings from the portfolio that pollute retrieval
_NOISE = [
    "skip to content", "dark mode", "light mode", "toggle", "sound",
    "play a level", "the call breaks", "the last reference",
    "replay the fine", "the harvest promise", "circles are projects",
    "tap one", "tap or stroke", "tap yoseph", "try his glasses",
    "hear it meow", "turn on sound", "private for now", "release coming",
    "play", "stroke", "meow", "glasses",
]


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
    return re.sub(r"[ \t\r\f\v]+", " ", " ".join(p.parts))


def _strip_noise(text: str) -> str:
    t = text
    for n in _NOISE:
        t = t.replace(n, " ")
        t = t.replace(n.capitalize(), " ")
    return re.sub(r"[ \t\r\f\v]+", " ", t)


def _chunk(text: str, source: str):
    text = re.sub(r"\s+", " ", text).strip()
    docs = []
    step = CHUNK_CHARS - CHUNK_OVERLAP
    for i in range(0, max(1, len(text) - CHUNK_CHARS + 1), step):
        chunk = text[i:i + CHUNK_CHARS].strip()
        if len(chunk) > 40:
            docs.append({"content": chunk, "source": source})
    return docs


def fetch_web_documents():
    html = httpx.get(SITE_URL, timeout=20, follow_redirects=True).text
    text = _extract_text(html)
    text = _strip_noise(text)
    return _chunk(text, SITE_URL)


def fetch_cv_documents():
    try:
        with open(CV_PATH, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        return []
    if not text.strip():
        return []
    # Chunk by lines; short lines (section headers, job titles) start a new
    # chunk so sections like "Education" and "Skills" stay self-contained.
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    docs = []
    buf = []
    buf_len = 0
    for ln in lines:
        if buf and len(ln) < 30:
            docs.append({"content": "Yoseph Bernandus - " + " ".join(buf), "source": "yoseph-cv"})
            buf = []
            buf_len = 0
        buf.append(ln)
        buf_len += len(ln) + 1
        if buf_len >= 400:
            docs.append({"content": "Yoseph Bernandus - " + " ".join(buf), "source": "yoseph-cv"})
            buf = []
            buf_len = 0
    if buf:
        docs.append({"content": "Yoseph Bernandus - " + " ".join(buf), "source": "yoseph-cv"})
    return docs


def fetch_documents():
    """Return web + CV documents combined."""
    return fetch_web_documents() + fetch_cv_documents()


if __name__ == "__main__":
    ds = fetch_documents()
    print(f"extracted {len(ds)} documents")
    for d in ds[:3]:
        print("---")
        print(d["content"][:200])
