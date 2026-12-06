"""Pydantic schemas for the bare-PCB inspection and review work-order pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ProductClass = Literal["Class 1", "Class 2", "Class 3"]
ReviewPriority = Literal["P0_URGENT", "P1_HIGH", "P2_MEDIUM", "PASS_NO_DEFECT"]
WorkOrderDecision = Literal["ready_for_action", "needs_review", "pass_no_defect"]
AuditMode = Literal["no_audit", "deterministic_audit", "deterministic_plus_semantic"]


class RawDetection(BaseModel):
    """Single bounding-box prediction from Vision Engine in original image pixel coordinates."""

    defect_class: str = Field(..., min_length=2)
    bbox_xyxy: tuple[float, float, float, float]
    conf: float = Field(..., ge=0.0, le=1.0)


class InspectedDefect(BaseModel):
    """Normalized, traceable defect record emitted by the deterministic Inspector."""

    defect_id: str = Field(..., pattern=r"^D-\d{2,}$")
    defect_class: str
    status: str = Field(..., description="Objective suspected_* status prior to physical/electrical test")
    bbox_xyxy: tuple[int, int, int, int]
    bbox_area_px2: int = Field(..., ge=0, description="Bounding box pixel area (not true copper contour area)")
    conf: float = Field(..., ge=0.0, le=1.0)
    crop_path: str | None = None
    low_conf_fp_warning: bool = False


class InspectionPacket(BaseModel):
    """Structured output of Stage 1 (Inspector), passed directly into Stage 2 (Expert)."""

    board_id: str
    image_path: str | None = None
    image_resolution: tuple[int, int] | None = None
    product_class: ProductClass | None = None
    process_stage: str = "bare_pcb_aoi"
    has_gerber_calibration: bool = False
    has_electrical_test: bool = False
    has_process_logs: bool = False
    review_priority: ReviewPriority
    low_conf_fp_count: int = 0
    cross_board_fp_burst_warning: bool = False
    defect_counts: dict[str, int] = Field(default_factory=dict)
    defects: list[InspectedDefect] = Field(default_factory=list)


class BoardAlert(BaseModel):
    """Board-level governance alert grounded in a retrieved evidence chunk."""

    alert_code: str
    message: str = Field(..., min_length=4)
    evidence_id: str = Field(..., min_length=3)
    evidence_version: str = "1.0"


class DefectFinding(BaseModel):
    """Single grounded finding linking a visual defect_id to a retrieved evidence_id."""

    defect_id: str
    claim: str = Field(..., min_length=4)
    evidence_id: str = Field(..., min_length=3)
    evidence_version: str = "1.0"
    candidate_causes: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)


class WorkOrderDraft(BaseModel):
    """Structured draft emitted by Stage 2 (Expert) before Stage 3 (Auditor) validation."""

    board_id: str
    product_class: str | None = None
    process_stage: str = "bare_pcb_aoi"
    summary: str = Field(..., min_length=4)
    findings: list[DefectFinding] = Field(default_factory=list)
    board_level_alerts: list[BoardAlert] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    no_sufficient_evidence: bool = False
    retrieval_escalation_reasons: list[str] = Field(default_factory=list)


class AuditIssue(BaseModel):
    """Single deterministic or semantic audit violation."""

    code: str
    stage: Literal["deterministic", "semantic"]
    severity: Literal["blocking", "warning"] = "blocking"
    message: str


class FinalWorkOrder(BaseModel):
    """Audited final work order with explicit decision, provenance, and observability metadata."""

    board_id: str
    decision: WorkOrderDecision
    decision_label: str = Field(
        default="",
        description="Human-readable non-overclaiming display label (e.g. 未检出疑似缺陷 rather than 合格)",
    )
    review_priority: ReviewPriority
    audit_mode: AuditMode
    semantic_backend: Literal["none", "local_embedding_semantic", "external_llm"] = "none"
    audit_passed: bool
    audit_issues: list[AuditIssue] = Field(default_factory=list)
    verified_defect_ids: list[str] = Field(default_factory=list)
    verified_evidence_ids: list[str] = Field(default_factory=list)
    draft: WorkOrderDraft
    latency_ms: dict[str, float] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
