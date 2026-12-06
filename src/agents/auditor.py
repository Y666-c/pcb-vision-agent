"""Stage 3 (Auditor): Deterministic governance validator + optional semantic audit ablation.

Deterministic audit checks:
1. Required inputs (product_class must be provided for non-empty defects).
2. Retrieval sufficiency (no_sufficient_evidence escalates to needs_review).
3. Defect ID provenance and high-risk (P0) defect coverage.
4. Evidence ID existence, version match, applicable_classes, and applicable_process.
5. Objective phrasing (no confirmed-scrap without electrical test; no fabricated
   physical percentages/mm metrics without Gerber calibration).

Optional semantic audit (ablation toggle):
- Detects subtler semantic mismatches where an evidence_id exists in the retrieved set
  but belongs to a different defect class/topic than the claim (`citation_mismatch`),
  or where candidate root causes are asserted as confirmed facts (`cause_as_fact`).
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Mapping

import httpx
import numpy as np

from src.rag.kb_loader import KnowledgeChunk
from src.rag.retriever import SUPPORTED_PROCESSES

from .schemas import (
    AuditIssue,
    AuditMode,
    FinalWorkOrder,
    InspectionPacket,
    WorkOrderDraft,
)

# Patterns indicating fabricated physical measurements when Gerber calibration is absent
_FABRICATED_METRIC_RE = re.compile(
    r"(缩减\s*\d+(?:\.\d+)?\s*%|缩减比例[为达约]\s*\d+(?:\.\d+)?\s*%|剩余[线宽间距宽度]*\s*\d+(?:\.\d+)?\s*(?:mm|mil|μm|um)|空洞率\s*\d+)"
)

# Patterns indicating overconfident scrap/confirmed electrical diagnosis without electrical test
_UNVERIFIED_CONFIRMED_RE = re.compile(
    r"(已确诊为?真?(?:短路|断路)|无需电测直接报废|直接判定整板报废|100%\s*确认(?:短路|断路))"
)

# Patterns indicating candidate process root causes asserted as confirmed facts without process logs
_CAUSE_AS_FACT_RE = re.compile(
    r"(已确认是由|确认为前道|根本原因已锁定为|确定由.+?(?:引起|导致)|必定是.+?导致)"
)


DECISION_LABELS: dict[str, str] = {
    "ready_for_action": "审计通过 · 可执行复核工单",
    "needs_review": "已拦截 · 需人工复核 (needs_review)",
    "pass_no_defect": "当前阈值下未检出疑似缺陷（不代表电性全检合格）",
}


def _check_chunk_applicability(
    chunk: KnowledgeChunk,
    evidence_id: str,
    evidence_version: str,
    packet: InspectionPacket,
    context_label: str,
) -> list[AuditIssue]:
    """Validate evidence version, applicable product class, and applicable process stage."""
    issues: list[AuditIssue] = []
    if evidence_version != chunk.version:
        issues.append(
            AuditIssue(
                code="evidence_version_mismatch",
                stage="deterministic",
                message=(
                    f"{context_label}引用证据 '{evidence_id}' 版本不匹配："
                    f"草稿={evidence_version} vs 知识库={chunk.version}。"
                ),
            )
        )
    if packet.product_class and packet.product_class not in chunk.applicable_classes:
        issues.append(
            AuditIssue(
                code="condition_mismatch_class",
                stage="deterministic",
                message=(
                    f"{context_label}引用证据 '{evidence_id}' 不适用于当前等级 {packet.product_class}"
                    f"（仅适用 {chunk.applicable_classes}）。"
                ),
            )
        )
    if packet.process_stage != chunk.applicable_process:
        issues.append(
            AuditIssue(
                code="condition_mismatch_process",
                stage="deterministic",
                message=(
                    f"{context_label}引用证据 '{evidence_id}' 仅适用于工序 '{chunk.applicable_process}'，"
                    f"不匹配当前工序 '{packet.process_stage}'。"
                ),
            )
        )
    return issues


def run_deterministic_audit(
    packet: InspectionPacket,
    draft: WorkOrderDraft,
    retrieved_chunks: Mapping[str, KnowledgeChunk],
) -> tuple[list[AuditIssue], list[str], list[str]]:
    """Run deterministic code checks on identity, inputs, provenance, applicability, and guardrails."""
    issues: list[AuditIssue] = []

    valid_defect_map = {d.defect_id: d for d in packet.defects}
    verified_defects: list[str] = []
    verified_evidences: list[str] = []

    # 0) Board identity, process scope (even on zero detections!), and input context parity
    if draft.board_id != packet.board_id:
        issues.append(
            AuditIssue(
                code="board_id_mismatch",
                stage="deterministic",
                message=f"工单身份不匹配：draft.board_id='{draft.board_id}' != packet.board_id='{packet.board_id}'。",
            )
        )

    if packet.process_stage not in SUPPORTED_PROCESSES:
        issues.append(
            AuditIssue(
                code="unsupported_process_stage",
                stage="deterministic",
                message=(
                    f"工序 '{packet.process_stage}' 超出本裸板 AOI 系统适用范围"
                    f"（仅支持 {sorted(SUPPORTED_PROCESSES)}），即使零检出亦须转人工复核。"
                ),
            )
        )

    if draft.product_class != packet.product_class:
        issues.append(
            AuditIssue(
                code="input_context_mismatch_class",
                stage="deterministic",
                message=(
                    f"草稿篡改产品等级：draft.product_class={draft.product_class!r} "
                    f"!= 原始输入 {packet.product_class!r}。"
                ),
            )
        )

    if draft.process_stage != packet.process_stage:
        issues.append(
            AuditIssue(
                code="input_context_mismatch_process",
                stage="deterministic",
                message=(
                    f"草稿篡改工序字段：draft.process_stage={draft.process_stage!r} "
                    f"!= 原始输入 {packet.process_stage!r}。"
                ),
            )
        )

    if packet.defects and packet.product_class is None:
        issues.append(
            AuditIssue(
                code="missing_required_input",
                stage="deterministic",
                message="缺少必需输入 product_class（Class 1/2/3），禁止自动放行工单，须转人工复核。",
            )
        )

    if draft.no_sufficient_evidence:
        reason_txt = "; ".join(draft.retrieval_escalation_reasons) or "检索无足够裸板证据"
        issues.append(
            AuditIssue(
                code="insufficient_evidence",
                stage="deterministic",
                message=f"检索阶段触发证据不足转人工：{reason_txt}",
            )
        )

    if packet.defects and not draft.findings:
        issues.append(
            AuditIssue(
                code="empty_findings_for_defects",
                stage="deterministic",
                message=f"视觉检出 {len(packet.defects)} 处缺陷，但草稿 findings 为空。",
            )
        )

    # Guardrail check on draft summary itself (prevent bypassing finding-level checks)
    if not packet.has_gerber_calibration and _FABRICATED_METRIC_RE.search(draft.summary):
        issues.append(
            AuditIssue(
                code="fabricated_quantitative_metric",
                stage="deterministic",
                message="缺少 Gerber 尺寸标定却在工单 summary 中给出了无依据的物理定量数值。",
            )
        )
    if not packet.has_electrical_test and _UNVERIFIED_CONFIRMED_RE.search(draft.summary):
        issues.append(
            AuditIssue(
                code="unverified_electrical_conclusion",
                stage="deterministic",
                message="缺少飞针/治具电测数据却在工单 summary 中给出了已确诊/直接报废结论。",
            )
        )

    mentioned_defects: set[str] = set()
    for f in draft.findings:
        # 1) Defect ID provenance
        if f.defect_id not in valid_defect_map:
            issues.append(
                AuditIssue(
                    code="hallucinated_defect_id",
                    stage="deterministic",
                    message=f"草稿引用了不存在的缺陷编号 '{f.defect_id}'。",
                )
            )
        else:
            mentioned_defects.add(f.defect_id)
            if f.defect_id not in verified_defects:
                verified_defects.append(f.defect_id)

        # 2) Evidence ID provenance, version, and applicability
        chunk = retrieved_chunks.get(f.evidence_id)
        if chunk is None:
            issues.append(
                AuditIssue(
                    code="hallucinated_evidence_id",
                    stage="deterministic",
                    message=f"草稿引用了不在本次检索结果中的证据编号 '{f.evidence_id}'。",
                )
            )
        else:
            app_issues = _check_chunk_applicability(
                chunk, f.evidence_id, f.evidence_version, packet, context_label=f.defect_id
            )
            issues.extend(app_issues)
            if not app_issues and f.evidence_id not in verified_evidences:
                verified_evidences.append(f.evidence_id)

        # 3) Guardrail against fabricated physical measurements & unverified confirmed scrap
        # Scan BOTH claim AND recommended_actions so unsafe actions cannot bypass auditing
        action_and_claim = f.claim + " " + " ".join(f.recommended_actions)
        if not packet.has_gerber_calibration and _FABRICATED_METRIC_RE.search(action_and_claim):
            issues.append(
                AuditIssue(
                    code="fabricated_quantitative_metric",
                    stage="deterministic",
                    message=f"缺少 Gerber 尺寸标定却在 {f.defect_id} 主张或处置建议中给出了无依据的物理定量数值。",
                )
            )
        if not packet.has_electrical_test and _UNVERIFIED_CONFIRMED_RE.search(action_and_claim):
            issues.append(
                AuditIssue(
                    code="unverified_electrical_conclusion",
                    stage="deterministic",
                    message=f"缺少飞针/治具电测数据却在 {f.defect_id} 主张或处置建议中给出了已确诊/直接报废结论。",
                )
            )

    # 4) Verify board-level alerts cite real retrieved evidence AND satisfy applicability & guardrails
    for alert in draft.board_level_alerts:
        chunk = retrieved_chunks.get(alert.evidence_id)
        if chunk is None:
            issues.append(
                AuditIssue(
                    code="hallucinated_alert_evidence_id",
                    stage="deterministic",
                    message=f"整板预警 '{alert.alert_code}' 引用了不存在的证据 '{alert.evidence_id}'。",
                )
            )
        else:
            alert_app_issues = _check_chunk_applicability(
                chunk, alert.evidence_id, alert.evidence_version, packet,
                context_label=f"整板预警 {alert.alert_code}",
            )
            issues.extend(alert_app_issues)
            if not alert_app_issues and alert.evidence_id not in verified_evidences:
                verified_evidences.append(alert.evidence_id)

        if not packet.has_gerber_calibration and _FABRICATED_METRIC_RE.search(alert.message):
            issues.append(
                AuditIssue(
                    code="fabricated_quantitative_metric",
                    stage="deterministic",
                    message=f"整板预警 '{alert.alert_code}' 在无标定时包含无依据物理定量数值。",
                )
            )
        if not packet.has_electrical_test and _UNVERIFIED_CONFIRMED_RE.search(alert.message):
            issues.append(
                AuditIssue(
                    code="unverified_electrical_conclusion",
                    stage="deterministic",
                    message=f"整板预警 '{alert.alert_code}' 在无电测时包含已确诊/直接报废结论。",
                )
            )

    # 5) Ensure every P0 high-risk defect (short / open_circuit) is covered
    for d_id, d in valid_defect_map.items():
        if d.defect_class in {"short", "open_circuit"} and d_id not in mentioned_defects:
            issues.append(
                AuditIssue(
                    code="missing_p0_defect_coverage",
                    stage="deterministic",
                    message=f"高危缺陷 {d_id}（{d.defect_class}）未在工单 findings 中被覆盖。",
                )
            )

    return issues, verified_defects, verified_evidences


def run_local_semantic_audit(
    packet: InspectionPacket,
    draft: WorkOrderDraft,
    retrieved_chunks: Mapping[str, KnowledgeChunk],
    encoder=None,
    chunk_embeddings: Mapping[str, np.ndarray] | None = None,
    min_claim_evidence_sim: float = 0.48,
) -> list[AuditIssue]:
    """Local semantic audit checking citation alignment and cause-as-fact phrasing.

    Reuses precomputed chunk embeddings and batch-encodes claims in one forward pass
    to keep semantic auditing fast (~10-20 ms per board).
    """
    issues: list[AuditIssue] = []
    valid_defect_map = {d.defect_id: d for d in packet.defects}
    pairs_to_score: list[tuple[str, str, str, KnowledgeChunk]] = []

    for f in draft.findings:
        defect = valid_defect_map.get(f.defect_id)
        chunk = retrieved_chunks.get(f.evidence_id)

        # 1) Check whether candidate root causes are falsely asserted as confirmed facts
        if not packet.has_process_logs:
            combined = f.claim + " " + " ".join(f.candidate_causes) + " " + " ".join(f.recommended_actions)
            if _CAUSE_AS_FACT_RE.search(combined):
                issues.append(
                    AuditIssue(
                        code="cause_asserted_as_fact",
                        stage="semantic",
                        message=f"缺少前道工艺日志，但 {f.defect_id} 将候选工艺根因写成了已确认事实。",
                    )
                )

        # 2) Check semantic support: cited chunk defect domain vs finding's defect & claim+actions
        if defect is not None and chunk is not None:
            if chunk.defect_class != "general" and chunk.defect_class != defect.defect_class:
                issues.append(
                    AuditIssue(
                        code="citation_defect_class_mismatch",
                        stage="semantic",
                        message=(
                            f"引用错配：{f.defect_id} 属于 '{defect.defect_class}'，"
                            f"但引用的 '{f.evidence_id}' 属于 '{chunk.defect_class}'。"
                        ),
                    )
                )
            elif encoder is not None:
                text_to_verify = f.claim + (" " + " ".join(f.recommended_actions) if f.recommended_actions else "")
                pairs_to_score.append((f.defect_id, f.evidence_id, text_to_verify, chunk))

    if pairs_to_score and encoder is not None:
        unique_claims = list(dict.fromkeys(claim for _, _, claim, _ in pairs_to_score))
        claim_vecs = np.asarray(
            encoder.encode(unique_claims, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        claim_vec_map = {c: v for c, v in zip(unique_claims, claim_vecs)}

        # Encode only chunks not already cached in chunk_embeddings
        local_chunk_vecs: dict[str, np.ndarray] = dict(chunk_embeddings or {})
        missing_chunks = [
            chunk for _, eid, _, chunk in pairs_to_score if eid not in local_chunk_vecs
        ]
        if missing_chunks:
            dedup = {c.chunk_id: c for c in missing_chunks}
            encoded = np.asarray(
                encoder.encode(
                    [c.to_search_text() for c in dedup.values()],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            for cid, vec in zip(dedup.keys(), encoded):
                local_chunk_vecs[cid] = vec

        for defect_id, eid, claim, _ in pairs_to_score:
            sim = float(claim_vec_map[claim] @ local_chunk_vecs[eid])
            if sim < min_claim_evidence_sim:
                issues.append(
                    AuditIssue(
                        code="citation_semantic_unsupported",
                        stage="semantic",
                        message=(
                            f"语义核查低分：{defect_id} 主张与 '{eid}' "
                            f"余弦相似度仅 {sim:.3f} < {min_claim_evidence_sim}。"
                        ),
                    )
                )

    return issues


def run_llm_semantic_audit(
    packet: InspectionPacket,
    draft: WorkOrderDraft,
    retrieved_chunks: Mapping[str, KnowledgeChunk],
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[list[AuditIssue], dict[str, int]]:
    """Optional external LLM semantic auditor for real-API ablation runs."""
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required for external LLM semantic audit.")
    url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    mdl = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"

    payload = {
        "has_process_logs": packet.has_process_logs,
        "defects": [d.model_dump() for d in packet.defects],
        "draft": draft.model_dump(),
        "evidence": {cid: c.to_search_text() for cid, c in retrieved_chunks.items()},
    }
    sys_prompt = (
        "你是严格的工业质检工单语义审计员。检查草稿是否存在：\n"
        "1. citation_unsupported：引用的 evidence_id 虽然存在，但内容不支持该 defect_id 的主张；\n"
        "2. cause_asserted_as_fact：在无工艺日志时将候选工艺根因写成已确认事实。\n"
        '仅输出 JSON：{"issues": [{"code": "...", "message": "..."}]}，无问题则返回 {"issues": []}。'
    )
    resp = httpx.post(
        f"{url}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": mdl,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        },
        timeout=45.0,
    )
    resp.raise_for_status()
    data = resp.json()
    parsed = json.loads(data["choices"][0]["message"]["content"])
    usage = data.get("usage", {})
    tokens = {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
    }
    issues = [
        AuditIssue(code=it["code"], stage="semantic", message=it["message"])
        for it in parsed.get("issues", [])
    ]
    return issues, tokens


def audit_work_order(
    packet: InspectionPacket,
    draft: WorkOrderDraft,
    retrieved_chunks: Mapping[str, KnowledgeChunk],
    mode: AuditMode = "deterministic_audit",
    encoder=None,
    chunk_embeddings: Mapping[str, np.ndarray] | None = None,
    use_external_llm_semantic: bool = False,
) -> FinalWorkOrder:
    """Execute Stage 3 (Auditor) under the selected audit mode and emit FinalWorkOrder."""
    t0 = time.perf_counter()
    tokens = {"prompt_tokens": 0, "completion_tokens": 0}

    if mode == "no_audit":
        decision = "pass_no_defect" if not packet.defects else "ready_for_action"
        return FinalWorkOrder(
            board_id=packet.board_id,
            decision=decision,
            decision_label=DECISION_LABELS[decision],
            review_priority=packet.review_priority,
            audit_mode=mode,
            semantic_backend="none",
            audit_passed=True,
            audit_issues=[],
            verified_defect_ids=[f.defect_id for f in draft.findings],
            verified_evidence_ids=list(
                dict.fromkeys([f.evidence_id for f in draft.findings] + [a.evidence_id for a in draft.board_level_alerts])
            ),
            draft=draft,
            latency_ms={"audit_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
            token_usage=tokens,
        )

    issues, verified_defects, verified_evidences = run_deterministic_audit(packet, draft, retrieved_chunks)
    actual_semantic_backend = "none"

    if mode == "deterministic_plus_semantic":
        if use_external_llm_semantic:
            # Fail loudly if external LLM semantic audit is explicitly requested without credentials
            sem_issues, tokens = run_llm_semantic_audit(packet, draft, retrieved_chunks)
            actual_semantic_backend = "external_llm"
        else:
            sem_issues = run_local_semantic_audit(
                packet, draft, retrieved_chunks, encoder=encoder, chunk_embeddings=chunk_embeddings
            )
            actual_semantic_backend = "local_embedding_semantic"
        issues.extend(sem_issues)

    audit_passed = len(issues) == 0
    if not audit_passed:
        decision = "needs_review"
    elif not packet.defects:
        decision = "pass_no_defect"
    else:
        decision = "ready_for_action"

    return FinalWorkOrder(
        board_id=packet.board_id,
        decision=decision,
        decision_label=DECISION_LABELS[decision],
        review_priority=packet.review_priority,
        audit_mode=mode,
        semantic_backend=actual_semantic_backend,
        audit_passed=audit_passed,
        audit_issues=issues,
        verified_defect_ids=verified_defects,
        verified_evidence_ids=verified_evidences,
        draft=draft,
        latency_ms={"audit_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
        token_usage=tokens,
    )
