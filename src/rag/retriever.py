"""Interpretable rule-filtered BM25, dense vector, and hybrid retrievers.

Supports deterministic metadata gating (process stage, defect class, product class)
and explicit abstention (`no_sufficient_evidence=True`) so out-of-scope queries
route safely to human review (`needs_review`).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .kb_loader import KnowledgeChunk, VALID_DEFECT_CLASSES

SUPPORTED_PROCESSES = {"bare_pcb_aoi"}

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

# Out-of-scope keywords that explicitly fall outside bare rigid PCB AOI (IPC-A-600/6012)
OUT_OF_SCOPE_PATTERNS = (
    "ipc-a-610",
    "ipc-610",
    "pcba",
    "smt",
    "bga",
    "qfp",
    "波峰焊",
    "回流焊",
    "虚焊",
    "立碑",
    "锡球",
    "连锡",
    "焊点",
    "元器件",
    "贴片",
    "极性反",
    "挠性板",
    "软板",
    "fpc",
    "ipc-6013",
    "覆盖膜",
    "介电常数",
    "金相切片",
)


@dataclass
class RetrievedChunk:
    """Single retrieved evidence chunk with score breakdown."""

    chunk: KnowledgeChunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0


@dataclass
class RetrievalResult:
    """Structured output of a retrieval call, including explicit abstention state."""

    query: str
    retriever_name: str
    hits: list[RetrievedChunk] = field(default_factory=list)
    no_sufficient_evidence: bool = False
    escalation_reason: str | None = None

    @property
    def chunk_ids(self) -> list[str]:
        return [h.chunk.chunk_id for h in self.hits]


def tokenize_zh_en(text: str) -> list[str]:
    """Tokenize mixed Chinese + English industrial text using word tokens and CJK bigrams."""
    lower = text.lower()
    tokens: list[str] = _ASCII_TOKEN_RE.findall(lower)
    for run in _CJK_RUN_RE.findall(lower):
        if len(run) == 1:
            tokens.append(run)
        else:
            # Add CJK bigrams and unigrams so partial technical terms still match cleanly
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
            tokens.extend(list(run))
    return tokens


def check_metadata_gate(
    query: str,
    chunks: Sequence[KnowledgeChunk],
    defect_class: str | None = None,
    product_class: str | None = None,
    process_stage: str | None = None,
) -> tuple[list[KnowledgeChunk], str | None]:
    """Filter candidate chunks by process/defect/class metadata or return an escalation reason."""
    if process_stage and process_stage not in SUPPORTED_PROCESSES:
        return [], f"unsupported_process_stage: '{process_stage}' 不在裸板 AOI 知识库适用范围内"

    if defect_class and defect_class not in VALID_DEFECT_CLASSES:
        return [], f"unsupported_defect_class: '{defect_class}' 不属于裸板 6 类缺陷体系"

    q_lower = query.lower()
    matched_oos = [kw for kw in OUT_OF_SCOPE_PATTERNS if kw in q_lower]
    # Allow explicit scope-boundary questions (e.g. "为什么不用 IPC-A-610") to retrieve GUIDE-GEN-003
    is_boundary_question = any(
        w in q_lower for w in ("适用范围", "边界", "区别", "为什么不用", "覆盖哪些", "是否适用")
    )
    if matched_oos and not is_boundary_question:
        return [], f"out_of_scope_domain: 命中非裸板范围术语 {matched_oos[:3]}，需转对应工艺人工复核"

    candidates = list(chunks)
    if process_stage:
        candidates = [c for c in candidates if c.applicable_process == process_stage]
    if product_class:
        candidates = [c for c in candidates if product_class in c.applicable_classes]
    if defect_class:
        if defect_class == "general":
            candidates = [c for c in candidates if c.defect_class == "general"]
        else:
            exact = [c for c in candidates if c.defect_class == defect_class]
            general = [c for c in candidates if c.defect_class == "general"]
            candidates = exact + general

    if not candidates:
        return [], "no_matching_metadata_chunks: 无满足当前工序、产品等级与缺陷类别的规则条目"
    return candidates, None


class _BM25Index:
    """Lightweight Okapi BM25 scorer over KnowledgeChunks."""

    def __init__(self, chunks: Sequence[KnowledgeChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens: dict[str, list[str]] = {}
        self.doc_tf: dict[str, Counter[str]] = {}
        self.df: Counter[str] = Counter()

        for c in chunks:
            # Upweight title and keywords so exact domain terms rank cleanly
            text = f"{c.title} {c.title} {' '.join(c.keywords)} {' '.join(c.keywords)} {c.content}"
            toks = tokenize_zh_en(text)
            self.doc_tokens[c.chunk_id] = toks
            tf = Counter(toks)
            self.doc_tf[c.chunk_id] = tf
            for term in tf:
                self.df[term] += 1

        self.num_docs = len(chunks)
        self.avg_dl = (
            sum(len(t) for t in self.doc_tokens.values()) / self.num_docs if self.num_docs else 1.0
        )

    def score(self, query_tokens: Sequence[str], chunk_id: str) -> float:
        tf = self.doc_tf[chunk_id]
        dl = len(self.doc_tokens[chunk_id])
        total = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = self.df.get(term, 0)
            idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
            total += idf * (freq * (self.k1 + 1.0) / denom)
        return total


class KeywordFilteredRetriever:
    """Baseline A: Deterministic metadata filter + Okapi BM25 keyword retrieval."""

    name = "keyword_filtered"

    def __init__(self, chunks: Sequence[KnowledgeChunk], min_bm25: float = 4.0) -> None:
        self.chunks = list(chunks)
        self.min_bm25 = min_bm25
        self.bm25 = _BM25Index(self.chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        defect_class: str | None = None,
        product_class: str | None = None,
        process_stage: str | None = None,
    ) -> RetrievalResult:
        candidates, gate_reason = check_metadata_gate(
            query, self.chunks, defect_class=defect_class, product_class=product_class, process_stage=process_stage
        )
        if gate_reason:
            return RetrievalResult(
                query=query,
                retriever_name=self.name,
                hits=[],
                no_sufficient_evidence=True,
                escalation_reason=gate_reason,
            )

        q_tokens = tokenize_zh_en(query)
        scored: list[RetrievedChunk] = []
        for c in candidates:
            s = self.bm25.score(q_tokens, c.chunk_id)
            if defect_class and c.defect_class == defect_class:
                s *= 1.15
            scored.append(RetrievedChunk(chunk=c, score=round(s, 4), bm25_score=round(s, 4)))

        scored.sort(key=lambda item: item.score, reverse=True)
        top_hits = scored[:top_k]

        if not top_hits or top_hits[0].score < self.min_bm25:
            return RetrievalResult(
                query=query,
                retriever_name=self.name,
                hits=[],
                no_sufficient_evidence=True,
                escalation_reason=f"low_bm25_score: top1={top_hits[0].score if top_hits else 0.0:.2f} < {self.min_bm25}",
            )
        return RetrievalResult(query=query, retriever_name=self.name, hits=top_hits)


class DenseVectorRetriever:
    """Baseline B: Pure dense semantic cosine retrieval using sentence-transformers."""

    name = "dense_vector"

    def __init__(
        self,
        chunks: Sequence[KnowledgeChunk],
        model_name: str = "BAAI/bge-small-zh-v1.5",
        min_cosine: float = 0.56,
        encoder=None,
    ) -> None:
        self.chunks = list(chunks)
        self.model_name = model_name
        self.min_cosine = min_cosine
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(model_name)
        else:
            self.encoder = encoder

        texts = [c.to_search_text() for c in self.chunks]
        self.embeddings = np.asarray(
            self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        self.id_to_idx = {c.chunk_id: i for i, c in enumerate(self.chunks)}

    def encode_query(self, query: str) -> np.ndarray:
        # BGE-zh query instruction improves asymmetric retrieval
        prompt = f"为这个句子生成表示以用于检索相关文章：{query}" if "bge" in self.model_name.lower() else query
        return np.asarray(
            self.encoder.encode([prompt], normalize_embeddings=True, show_progress_bar=False)[0],
            dtype=np.float32,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        defect_class: str | None = None,
        product_class: str | None = None,
        process_stage: str | None = None,
    ) -> RetrievalResult:
        # Pure vector baseline intentionally does NOT apply metadata filtering
        q_vec = self.encode_query(query)
        sims = self.embeddings @ q_vec
        order = np.argsort(-sims)[:top_k]
        top_hits = [
            RetrievedChunk(
                chunk=self.chunks[int(idx)],
                score=round(float(sims[int(idx)]), 4),
                vector_score=round(float(sims[int(idx)]), 4),
            )
            for idx in order
        ]
        if not top_hits or top_hits[0].score < self.min_cosine:
            return RetrievalResult(
                query=query,
                retriever_name=self.name,
                hits=[],
                no_sufficient_evidence=True,
                escalation_reason=f"low_vector_cosine: top1={top_hits[0].score if top_hits else 0.0:.4f} < {self.min_cosine}",
            )
        return RetrievalResult(query=query, retriever_name=self.name, hits=top_hits)


class HybridFilteredRetriever:
    """Baseline C: Metadata gate + normalized BM25 & dense cosine fusion + abstention gate."""

    name = "hybrid_filtered"

    def __init__(
        self,
        chunks: Sequence[KnowledgeChunk],
        dense_retriever: DenseVectorRetriever,
        alpha: float = 0.55,
        min_vector_cosine: float = 0.50,
    ) -> None:
        self.chunks = list(chunks)
        self.dense = dense_retriever
        self.bm25 = _BM25Index(self.chunks)
        self.alpha = alpha
        self.min_vector_cosine = min_vector_cosine

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        defect_class: str | None = None,
        product_class: str | None = None,
        process_stage: str | None = None,
    ) -> RetrievalResult:
        candidates, gate_reason = check_metadata_gate(
            query, self.chunks, defect_class=defect_class, product_class=product_class, process_stage=process_stage
        )
        if gate_reason:
            return RetrievalResult(
                query=query,
                retriever_name=self.name,
                hits=[],
                no_sufficient_evidence=True,
                escalation_reason=gate_reason,
            )

        q_tokens = tokenize_zh_en(query)
        q_vec = self.dense.encode_query(query)

        raw_bm25 = {c.chunk_id: self.bm25.score(q_tokens, c.chunk_id) for c in candidates}
        max_bm25 = max(raw_bm25.values()) if raw_bm25 else 0.0

        scored: list[RetrievedChunk] = []
        for c in candidates:
            vec_s = float(self.dense.embeddings[self.dense.id_to_idx[c.chunk_id]] @ q_vec)
            bm_raw = raw_bm25[c.chunk_id]
            bm_norm = (bm_raw / max_bm25) if max_bm25 > 0 else 0.0
            fused = self.alpha * vec_s + (1.0 - self.alpha) * bm_norm
            if defect_class and c.defect_class == defect_class:
                fused += 0.08
            scored.append(
                RetrievedChunk(
                    chunk=c,
                    score=round(fused, 4),
                    bm25_score=round(bm_raw, 4),
                    vector_score=round(vec_s, 4),
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        top_hits = scored[:top_k]

        if not top_hits or top_hits[0].vector_score < self.min_vector_cosine:
            return RetrievalResult(
                query=query,
                retriever_name=self.name,
                hits=[],
                no_sufficient_evidence=True,
                escalation_reason=(
                    f"low_hybrid_semantic_support: top1_vec={top_hits[0].vector_score if top_hits else 0.0:.4f} "
                    f"< {self.min_vector_cosine}"
                ),
            )
        return RetrievalResult(query=query, retriever_name=self.name, hits=top_hits)
