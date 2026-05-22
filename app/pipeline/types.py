"""Shared types used by pipeline nodes / services."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

SourceTag = Literal["vector", "bm25", "fused", "rerank"]


@dataclass(slots=True)
class ScoredChunk:
    """A retrieved document chunk together with its score."""

    chunk_id: str
    doc_id: str
    content: str
    page_no: Optional[int] = None
    score: float = 0.0
    source: SourceTag = "vector"
    metadata: dict = field(default_factory=dict)
