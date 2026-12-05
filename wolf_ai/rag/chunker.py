"""Section-aware markdown chunker for fintech documentation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    """A single retrievable knowledge chunk with citation metadata."""

    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    source_url: str
    text: str

    @property
    def citation(self) -> str:
        """Canonical inline citation string."""
        slug = _slugify(self.section)
        return f"[{self.doc_id}#{slug}]"

    @property
    def indexed_text(self) -> str:
        """Contextualized text used for dense embedding and BM25 indexing."""
        return f"{self.doc_title} | {self.section}: {self.text}"


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "overview"


def _split_paragraphs_with_overlap(
    text: str,
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    parts: list[str] = []
    start = 0
    step = max(1, max_chars - overlap_chars)
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        if end < len(cleaned):
            # Prefer breaking on a sentence or whitespace boundary
            boundary = max(cleaned.rfind(". ", start, end), cleaned.rfind(" ", start, end))
            if boundary > start + step // 2:
                end = boundary + 1
        snippet = cleaned[start:end].strip()
        if snippet:
            parts.append(snippet)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap_chars)
    return parts


def parse_markdown_file(
    path: Path,
    *,
    max_chars: int = 700,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Parse a markdown file into section-aware DocumentChunks."""
    content = path.read_text(encoding="utf-8")
    doc_id = path.stem
    doc_title = doc_id.replace("_", " ").title()
    source_url = ""

    lines = content.splitlines()
    current_section = "Overview"
    section_lines: list[str] = []
    sections: list[tuple[str, str]] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            doc_title = stripped[2:].strip()
            continue
        if stripped.lower().startswith("source:"):
            match = re.search(r"https?://\S+", stripped)
            if match:
                source_url = match.group(0).rstrip(")")
            continue
        if stripped.startswith("## "):
            body = "\n".join(section_lines).strip()
            if body:
                sections.append((current_section, body))
            current_section = stripped[3:].strip()
            section_lines = []
            continue
        section_lines.append(line)

    tail = "\n".join(section_lines).strip()
    if tail:
        sections.append((current_section, tail))

    chunks: list[DocumentChunk] = []
    for section_title, body in sections:
        slug = _slugify(section_title)
        sub_parts = _split_paragraphs_with_overlap(body, max_chars, overlap_chars)
        for idx, part in enumerate(sub_parts):
            suffix = f"-p{idx + 1}" if len(sub_parts) > 1 else ""
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}#{slug}{suffix}",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    section=section_title,
                    source_url=source_url,
                    text=part,
                )
            )
    return chunks


def load_corpus(
    docs_dir: Path,
    *,
    max_chars: int = 700,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Load and chunk all markdown documents from docs_dir in deterministic order."""
    if not docs_dir.exists():
        return []
    chunks: list[DocumentChunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks.extend(
            parse_markdown_file(path, max_chars=max_chars, overlap_chars=overlap_chars)
        )
    return chunks

