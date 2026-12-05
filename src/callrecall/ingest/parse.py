"""Extract sections from PDF and markdown files and chunk them."""

import hashlib
import json
import math
import re
from pathlib import Path

from pypdf import PdfReader

MAX_WORDS = 350
OVERLAP = 40
PDF_HEADING = re.compile(r"^Section (\d+(?:\.\d+)*: .+)$")


class IngestError(ValueError):
    """A source file cannot be parsed; the message names the file."""


def parse_markdown(text: str) -> tuple[str, dict, list[tuple[str, str, int | None]]]:
    """Return (title, metadata, [(heading, body, page)]). Front matter is key: value lines."""
    meta: dict = {}
    if text.startswith("---\n"):
        front, _, text = text[4:].partition("\n---\n")
        meta = dict(line.split(": ", 1) for line in front.splitlines())
    title, sections, cur = "", [], None
    for line in text.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            cur = [title, []]
            sections.append(cur)
        elif line.startswith(("## ", "### ")):
            cur = [line.lstrip("#").strip(), []]
            sections.append(cur)
        elif cur is not None:
            cur[1].append(line)
    return title, meta, [(h, " ".join(" ".join(b).split()), None) for h, b in sections]


def parse_pdf(path: Path) -> tuple[str, dict, list[tuple[str, str, int | None]]]:
    reader = PdfReader(path)
    meta = json.loads(reader.metadata.subject or "{}")
    title, sections, cur = "", [], None
    for page_no, page in enumerate(reader.pages, 1):
        for line in (page.extract_text() or "").splitlines():
            m = PDF_HEADING.match(line)
            if m:
                cur = [m.group(1), [], page_no]
                sections.append(cur)
            elif not title:
                title = line.strip()
                cur = [title, [], page_no]
                sections.append(cur)
            elif cur is not None:
                cur[1].append(line)
    return title, meta, [(h, " ".join(" ".join(b).split()), pg) for h, b, pg in sections]


def split_words(words: list[str]) -> list[list[str]]:
    """Windows of at most MAX_WORDS words, balanced in size, overlapping by OVERLAP words."""
    if len(words) <= MAX_WORDS:
        return [words]
    n = math.ceil((len(words) - OVERLAP) / (MAX_WORDS - OVERLAP))
    size = math.ceil((len(words) + OVERLAP * (n - 1)) / n)
    return [words[i * (size - OVERLAP): i * (size - OVERLAP) + size] for i in range(n)]


# Bump whenever chunking logic changes, so existing documents are re-chunked on next ingest.
CHUNKER_VERSION = 1


def chunk_document(path: Path, rel_path: str) -> tuple[dict, list[dict]]:
    """Return (document row, chunk rows) for one file; chunks have ord, text and metadata."""
    try:
        title, meta, sections = (
            parse_pdf(path) if path.suffix == ".pdf"
            else parse_markdown(path.read_text(encoding="utf-8"))
        )
    except ValueError as exc:  # malformed front matter or PDF metadata JSON
        raise IngestError(f"{rel_path}: malformed front matter or metadata ({exc})") from exc
    if "doc_type" not in meta:
        raise IngestError(f"{rel_path}: missing doc_type in front matter or metadata")
    # the hash covers everything that decides the chunks, so a change to any of it re-ingests
    digest = hashlib.sha256(
        json.dumps([title, meta, sections, MAX_WORDS, OVERLAP, CHUNKER_VERSION], sort_keys=True).encode()
    ).hexdigest()
    doc = {"source_path": rel_path, "doc_type": meta["doc_type"], "title": title,
           "metadata": {**meta, "content_sha256": digest}}
    chunks = []
    for heading, body, page in sections:
        if not body:
            continue
        for part in split_words(body.split()):
            cmeta = {**meta, "section": heading}
            if page is not None:
                cmeta["page"] = page
            chunks.append({"ord": len(chunks), "metadata": cmeta,
                           "text": f"{title}\n{heading}\n\n{' '.join(part)}"})
    return doc, chunks
