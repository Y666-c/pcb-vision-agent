"""Boundary regression tests covering every Codex P1/P2 audit and retrieval invariant."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.auditor import audit_work_order
from src.agents.inspector import run_inspector
from src.agents.schemas import BoardAlert, DefectFinding, InspectionPacket, RawDetection, WorkOrderDraft
from src.agents.workflow import PCBInspectionPipeline
from src.rag.kb_loader import KnowledgeChunk, load_knowledge_base
from src.rag.retriever import check_metadata_gate


def test_omitted_product_class_escalates(pipe: PCBInspectionPipeline) -> None:
    """Omitting product_class must default to None and trigger needs_review (never silently Class 2)."""
    order = pipe.run_on_detections(
        board_id="reg_missing_class",
        detections=[RawDetection(defect_class="short", bbox_xyxy=(100, 100, 160, 160), conf=0.88)],
    )
    assert order.decision == "needs_review", f"Expected needs_review, got {order.decision}"
    assert any(i.code == "missing_required_input" for i in order.audit_issues)
    print("[PASS] omitted product_class -> needs_review")


def test_missing_or_bad_image_not_pass_no_defect(pipe: PCBInspectionPipeline) -> None:
    """Missing/corrupted image must escalate to needs_review, NEVER pass_no_defect."""
    order_missing = pipe.run_on_image(Path("nonexistent_board_999.jpg"), product_class="Class 2")
    assert order_missing.decision == "needs_review"
    assert any(i.code == "vision_inference_error" for i in order_missing.audit_issues)

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tf.write(b"not-a-valid-jpeg-bytes")
        bad_path = Path(tf.name)
    try:
        order_bad = pipe.run_on_image(bad_path, product_class="Class 2")
        assert order_bad.decision == "needs_review"
        assert any(i.code == "vision_inference_error" for i in order_bad.audit_issues)
    finally:
        bad_path.unlink(missing_ok=True)
    print("[PASS] missing & corrupted image -> needs_review (not pass_no_defect)")


def test_valid_zero_detections_label(pipe: PCBInspectionPipeline) -> None:
    """Zero valid detections emits pass_no_defect with explicit non-overclaiming label."""
    order = pipe.run_on_detections(board_id="reg_zero_det", detections=[], product_class="Class 2")
    assert order.decision == "pass_no_defect"
    assert "未检出疑似缺陷" in order.decision_label
    print("[PASS] valid zero detections -> pass_no_defect with non-overclaiming label")


def test_out_of_scope_process_escalates(pipe: PCBInspectionPipeline) -> None:
    """PCBA SMT process must fail retrieval metadata gate and escalate to needs_review."""
    order = pipe.run_on_detections(
        board_id="reg_oos_pcba",
        detections=[RawDetection(defect_class="short", bbox_xyxy=(10, 10, 50, 50), conf=0.80)],
        product_class="Class 2",
        process_stage="pcba_smt_aoi",
    )
    assert order.decision == "needs_review"
    assert any(i.code == "insufficient_evidence" for i in order.audit_issues)
    print("[PASS] out-of-scope process_stage -> needs_review")


def test_recommended_actions_and_summary_cannot_bypass_auditor(chunk_map: dict[str, KnowledgeChunk]) -> None:
    """Fabricated metrics or direct scrap placed in recommended_actions or summary must be caught."""
    pkt = run_inspector(
        board_id="reg_bypass",
        detections=[RawDetection(defect_class="mouse_bite", bbox_xyxy=(10, 10, 50, 50), conf=0.80)],
        product_class="Class 2",
    )
    draft_action = WorkOrderDraft(
        board_id="reg_bypass",
        product_class="Class 2",
        summary="疑似鼠咬待复核。",
        findings=[
            DefectFinding(
                defect_id="D-01",
                claim="检出疑似鼠咬，建议人工复核。",
                evidence_id="GUIDE-MOUSE-001",
                recommended_actions=["测量缩减 28.5%，无需电测直接报废"],
            )
        ],
    )
    res1 = audit_work_order(pkt, draft_action, {"GUIDE-MOUSE-001": chunk_map["GUIDE-MOUSE-001"]}, mode="deterministic_audit")
    assert res1.decision == "needs_review"
    codes1 = {i.code for i in res1.audit_issues}
    assert "fabricated_quantitative_metric" in codes1 and "unverified_electrical_conclusion" in codes1

    draft_summary = WorkOrderDraft(
        board_id="reg_bypass",
        product_class="Class 2",
        summary="该板已确诊真短路，无需电测直接报废。",
        findings=[DefectFinding(defect_id="D-01", claim="检出疑似鼠咬。", evidence_id="GUIDE-MOUSE-001")],
    )
    res2 = audit_work_order(pkt, draft_summary, {"GUIDE-MOUSE-001": chunk_map["GUIDE-MOUSE-001"]}, mode="deterministic_audit")
    assert res2.decision == "needs_review"
    assert any(i.code == "unverified_electrical_conclusion" for i in res2.audit_issues)
    print("[PASS] recommended_actions & summary cannot bypass Auditor guardrails")


def test_board_id_and_alert_applicability_checks(chunk_map: dict[str, KnowledgeChunk]) -> None:
    """Board ID mismatch and board-level alert class/process mismatch must be caught."""
    pkt = run_inspector(
        board_id="board_real_01",
        detections=[RawDetection(defect_class="short", bbox_xyxy=(10, 10, 50, 50), conf=0.80)],
        product_class="Class 3",
    )
    # Create a Class-1-only chunk to test alert applicability enforcement
    class1_only_alert_chunk = chunk_map["GUIDE-GEN-002"].model_copy(update={"applicable_classes": ["Class 1"]})
    draft = WorkOrderDraft(
        board_id="board_wrong_99",
        product_class="Class 3",
        summary="工单 ID 错误且整板提醒适用等级不符。",
        findings=[DefectFinding(defect_id="D-01", claim="疑似短路建议电测。", evidence_id="GUIDE-SHORT-001")],
        board_level_alerts=[
            BoardAlert(alert_code="fp_burst", message="疑似跨板误报。", evidence_id="GUIDE-GEN-002", evidence_version="1.0")
        ],
    )
    res = audit_work_order(
        pkt,
        draft,
        {"GUIDE-SHORT-001": chunk_map["GUIDE-SHORT-001"], "GUIDE-GEN-002": class1_only_alert_chunk},
        mode="deterministic_audit",
    )
    codes = {i.code for i in res.audit_issues}
    assert res.decision == "needs_review"
    assert "board_id_mismatch" in codes
    assert "condition_mismatch_class" in codes
    print("[PASS] board_id mismatch & board_level_alerts applicability caught")


def test_retriever_process_filter_and_no_duplicate_general(chunks: list[KnowledgeChunk]) -> None:
    """check_metadata_gate must filter per-chunk applicable_process and never duplicate general chunks."""
    # Add a synthetic non-bare-pcb chunk to prove per-chunk process filtering
    other_chunk = chunks[0].model_copy(update={"chunk_id": "OTHER-001", "applicable_process": "other_stage"})
    cands, reason = check_metadata_gate(
        "跨板过杀复核", chunks + [other_chunk], defect_class="general", process_stage="bare_pcb_aoi"
    )
    assert reason is None
    ids = [c.chunk_id for c in cands]
    assert "OTHER-001" not in ids
    assert len(ids) == len(set(ids)), f"Duplicate chunks returned: {ids}"
    print("[PASS] retriever per-chunk applicable_process filter & deduplicated general chunks")


def test_external_llm_audit_fails_loudly_without_key(chunk_map: dict[str, KnowledgeChunk]) -> None:
    """Requesting external LLM semantic audit without OPENAI_API_KEY must raise RuntimeError (no silent mislabel)."""
    old_key = os.environ.pop("OPENAI_API_KEY", None)
    try:
        pkt = run_inspector(
            board_id="reg_no_key",
            detections=[RawDetection(defect_class="short", bbox_xyxy=(10, 10, 50, 50), conf=0.80)],
            product_class="Class 2",
        )
        draft = WorkOrderDraft(
            board_id="reg_no_key", product_class="Class 2", summary="疑似短路。",
            findings=[DefectFinding(defect_id="D-01", claim="疑似短路建议电测。", evidence_id="GUIDE-SHORT-001")],
        )
        raised = False
        try:
            audit_work_order(
                pkt, draft, {"GUIDE-SHORT-001": chunk_map["GUIDE-SHORT-001"]},
                mode="deterministic_plus_semantic", use_external_llm_semantic=True,
            )
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError when external LLM semantic audit requested without API key"
    finally:
        if old_key is not None:
            os.environ["OPENAI_API_KEY"] = old_key
    print("[PASS] external LLM semantic audit fails loudly without API key")


def test_expert_exception_gracefully_escalates(pipe: PCBInspectionPipeline) -> None:
    """If Expert raises (e.g. HTTP timeout / invalid JSON), pipeline must return needs_review gracefully."""
    orig_run = pipe.expert.run

    def _boom(_pkt):
        raise TimeoutError("Simulated LLM API timeout")

    pipe.expert.run = _boom  # type: ignore[method-assign]
    try:
        order = pipe.run_on_detections(
            board_id="reg_expert_fail",
            detections=[RawDetection(defect_class="short", bbox_xyxy=(10, 10, 50, 50), conf=0.80)],
            product_class="Class 2",
        )
        assert order.decision == "needs_review"
        assert any(i.code == "expert_execution_error" for i in order.audit_issues)
    finally:
        pipe.expert.run = orig_run  # type: ignore[method-assign]
    print("[PASS] Expert exception -> graceful needs_review escalation")


def test_out_of_scope_zero_detections_escalates(pipe: PCBInspectionPipeline) -> None:
    """Out-of-scope process with ZERO detections must still escalate to needs_review (never pass_no_defect)."""
    order = pipe.run_on_detections(
        board_id="reg_oos_zero",
        detections=[],
        product_class="Class 2",
        process_stage="pcba_smt_aoi",
    )
    assert order.decision == "needs_review", f"Expected needs_review, got {order.decision}"
    assert any(i.code == "unsupported_process_stage" for i in order.audit_issues)
    print("[PASS] out-of-scope process + zero detections -> needs_review")


def test_draft_context_tamper_and_unverified_evidence_excluded(chunk_map: dict[str, KnowledgeChunk]) -> None:
    """Draft tampering product_class/process_stage must fail, and invalid citations must NOT appear in verified_evidence_ids."""
    pkt = run_inspector(
        board_id="reg_tamper",
        detections=[RawDetection(defect_class="short", bbox_xyxy=(10, 10, 50, 50), conf=0.80)],
        product_class="Class 3",
        process_stage="bare_pcb_aoi",
    )
    bad_class_chunk = chunk_map["GUIDE-SHORT-001"].model_copy(update={"applicable_classes": ["Class 1"]})
    draft = WorkOrderDraft(
        board_id="reg_tamper",
        product_class="Class 1",  # tampered!
        process_stage="pcba_smt_aoi",  # tampered!
        summary="疑似短路。",
        findings=[DefectFinding(defect_id="D-01", claim="疑似短路建议电测。", evidence_id="GUIDE-SHORT-001")],
    )
    res = audit_work_order(pkt, draft, {"GUIDE-SHORT-001": bad_class_chunk}, mode="deterministic_audit")
    codes = {i.code for i in res.audit_issues}
    assert res.decision == "needs_review"
    assert "input_context_mismatch_class" in codes
    assert "input_context_mismatch_process" in codes
    assert "GUIDE-SHORT-001" not in res.verified_evidence_ids
    print("[PASS] tampered draft context caught & inapplicable evidence excluded from verified_evidence_ids")


def main() -> None:
    chunks = load_knowledge_base()
    chunk_map = {c.chunk_id: c for c in chunks}
    pipe = PCBInspectionPipeline(load_vision_model=True)

    test_omitted_product_class_escalates(pipe)
    test_missing_or_bad_image_not_pass_no_defect(pipe)
    test_valid_zero_detections_label(pipe)
    test_out_of_scope_process_escalates(pipe)
    test_out_of_scope_zero_detections_escalates(pipe)
    test_recommended_actions_and_summary_cannot_bypass_auditor(chunk_map)
    test_board_id_and_alert_applicability_checks(chunk_map)
    test_draft_context_tamper_and_unverified_evidence_excluded(chunk_map)
    test_retriever_process_filter_and_no_duplicate_general(chunks)
    test_external_llm_audit_fails_loudly_without_key(chunk_map)
    test_expert_exception_gracefully_escalates(pipe)
    print("\nALL 11 BOUNDARY REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
