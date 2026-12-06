"""Bare-PCB review knowledge base loader and retrievers for PCB-Vision-Agent."""

from .kb_loader import KnowledgeChunk, load_knowledge_base
from .retriever import (
    DenseVectorRetriever,
    HybridFilteredRetriever,
    KeywordFilteredRetriever,
    RetrievalResult,
    RetrievedChunk,
)

__all__ = [
    "KnowledgeChunk",
    "load_knowledge_base",
    "RetrievedChunk",
    "RetrievalResult",
    "KeywordFilteredRetriever",
    "DenseVectorRetriever",
    "HybridFilteredRetriever",
]
