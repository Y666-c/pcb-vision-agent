"""Parse and validate rule-level Markdown knowledge base entries."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB_PATH = PROJECT_ROOT / "knowledge_base" / "bare_pcb_review_guide.md"

VALID_DEFECT_CLASSES = (
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
    "general",
)

ProductClass = Literal["Class 1", "Class 2", "Class 3"]


class KnowledgeChunk(BaseModel):
    """Single rule-level evidence unit with provenance and applicability metadata."""

    chunk_id: str = Field(..., min_length=3)
    defect_class: str
    title: str = Field(..., min_length=2)
    source: str = Field(..., min_length=2)
    version: str = Field(..., min_length=1)
    applicable_classes: list[ProductClass] = Field(..., min_length=1)
    applicable_process: str = Field(..., min_length=2)
    missing_input_policy: str = Field(..., min_length=2)
    keywords: list[str] = Field(default_factory=list)
    content: str = Field(..., min_length=10)

    @field_validator("defect_class")
    @classmethod
    def _validate_defect_class(cls, value: str) -> str:
        if value not in VALID_DEFECT_CLASSES:
            raise ValueError(f"Unsupported defect_class '{value}'. Allowed: {VALID_DEFECT_CLASSES}")
        return value

    def to_search_text(self) -> str:
        """Build rich searchable text combining metadata title, keywords, and rule body."""
        kw = " ".join(self.keywords)
        return f"{self.title}\n类别: {self.defect_class}\n关键词: {kw}\n{self.content}\n缺失输入策略: {self.missing_input_policy}"


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


def _split_markdown_entries(raw_text: str) -> list[str]:
    """Split a multi-entry frontmatter Markdown document into individual rule blocks."""
    normalized = raw_text.replace("\r\n", "\n").strip()
    if not normalized:
        return []
    # Each entry starts with "---\nchunk_id:"
    parts = re.split(r"(?m)(?=^---\s*\nchunk_id:)", normalized)
    return [p.strip() for p in parts if p.strip()]


def load_knowledge_base(
    kb_path: Path = DEFAULT_KB_PATH,
    extra_dir: Path | None = None,
) -> list[KnowledgeChunk]:
    """Load and validate all KnowledgeChunks from the primary Markdown guide (and optional local dir)."""
    paths = [kb_path]
    if extra_dir and extra_dir.is_dir():
        paths.extend(sorted(extra_dir.glob("*.md")))

    chunks: list[KnowledgeChunk] = []
    seen_ids: set[str] = set()

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Knowledge base file not found: {path}")
        entries = _split_markdown_entries(path.read_text(encoding="utf-8"))
        for idx, block in enumerate(entries, start=1):
            match = _FRONTMATTER_RE.match(block)
            if not match:
                raise ValueError(f"{path} entry #{idx}: missing YAML frontmatter block.")
            meta = yaml.safe_load(match.group(1))
            body = match.group(2).strip()
            if not isinstance(meta, dict):
                raise ValueError(f"{path} entry #{idx}: invalid YAML metadata.")
            chunk = KnowledgeChunk(**meta, content=body)
            if chunk.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id detected: {chunk.chunk_id}")
            seen_ids.add(chunk.chunk_id)
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"No valid knowledge chunks loaded from {kb_path}")
    return chunks
