"""End-to-end bare-PCB inspection workflow: Vision (ONNX/PT) -> Inspector -> Expert -> Auditor."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.kb_loader import load_knowledge_base
from src.rag.retriever import DenseVectorRetriever, HybridFilteredRetriever

from src.agents.auditor import DECISION_LABELS, audit_work_order
from src.agents.expert import ExpertAgent
from src.agents.inspector import run_inspector
from src.agents.schemas import (
    AuditIssue,
    AuditMode,
    FinalWorkOrder,
    InspectionPacket,
    ProductClass,
    RawDetection,
    WorkOrderDraft,
)

DEFAULT_ONNX_MODEL = PROJECT_ROOT / "weights" / "pcb_yolo11s_best.onnx"
DEFAULT_CROPS_DIR = PROJECT_ROOT / "eval" / "sample_crops"


class PCBInspectionPipeline:
    """Thin Python state machine orchestrating Vision -> Inspector -> Expert -> Auditor."""

    def __init__(
        self,
        model_path: Path = DEFAULT_ONNX_MODEL,
        imgsz: int = 1024,
        conf: float = 0.35,
        iou: float = 0.50,
        use_llm: bool = False,
        audit_mode: AuditMode = "deterministic_plus_semantic",
        load_vision_model: bool = True,
    ) -> None:
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.audit_mode = audit_mode

        chunks = load_knowledge_base()
        self.dense_retriever = DenseVectorRetriever(chunks, model_name="BAAI/bge-small-zh-v1.5")
        self.chunk_embeddings = {
            cid: self.dense_retriever.embeddings[idx]
            for cid, idx in self.dense_retriever.id_to_idx.items()
        }
        self.retriever = HybridFilteredRetriever(chunks, dense_retriever=self.dense_retriever)
        self.expert = ExpertAgent(self.retriever, use_llm=use_llm)

        self.vision_model = None
        if load_vision_model:
            from ultralytics import YOLO

            if not model_path.exists():
                raise FileNotFoundError(f"Vision weights not found: {model_path}")
            self.vision_model = YOLO(str(model_path), task="detect")

    def detect_image(self, image_path: Path) -> tuple[list[RawDetection], float]:
        """Run Vision Engine on a single PCB image and return (RawDetections, vision_ms)."""
        if self.vision_model is None:
            raise RuntimeError("Vision model not loaded; pass load_vision_model=True.")
        t0 = time.perf_counter()
        res = self.vision_model.predict(
            str(image_path),
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )[0]
        vision_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        detections: list[RawDetection] = []
        if len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            names = res.names
            for b, c, s in zip(boxes, clss, confs):
                detections.append(
                    RawDetection(
                        defect_class=str(names[int(c)]),
                        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        conf=float(s),
                    )
                )
        return detections, vision_ms

    def run_on_detections(
        self,
        board_id: str,
        detections: Sequence[RawDetection],
        image_path: Path | None = None,
        crops_dir: Path | None = None,
        product_class: ProductClass | None = None,
        process_stage: str = "bare_pcb_aoi",
        audit_mode: AuditMode | None = None,
        vision_ms: float = 0.0,
    ) -> FinalWorkOrder:
        """Run Inspector -> Expert -> Auditor on pre-computed or ground-truth detections.

        Note: product_class intentionally defaults to None (never silently guessed as Class 2)
        so missing customer class inputs are explicitly caught by Auditor -> needs_review.
        """
        t_insp = time.perf_counter()
        packet = run_inspector(
            board_id=board_id,
            detections=detections,
            image_path=image_path,
            crops_dir=crops_dir,
            product_class=product_class,
            process_stage=process_stage,
        )
        inspector_ms = round((time.perf_counter() - t_insp) * 1000.0, 2)

        try:
            expert_out = self.expert.run(packet)
        except Exception as exc:
            err_draft = WorkOrderDraft(
                board_id=packet.board_id,
                product_class=packet.product_class,
                process_stage=packet.process_stage,
                summary=f"Expert 阶段执行失败，已自动阻断并转人工复核：{type(exc).__name__}",
                findings=[],
                missing_inputs=[f"Expert 调用失败: {exc}"],
                no_sufficient_evidence=True,
                retrieval_escalation_reasons=[f"expert_execution_error: {exc}"],
            )
            return FinalWorkOrder(
                board_id=packet.board_id,
                decision="needs_review",
                decision_label=DECISION_LABELS["needs_review"],
                review_priority=packet.review_priority,
                audit_mode=audit_mode or self.audit_mode,
                semantic_backend="none",
                audit_passed=False,
                audit_issues=[
                    AuditIssue(
                        code="expert_execution_error",
                        stage="deterministic",
                        message=f"Expert 阶段异常（{type(exc).__name__}: {exc}），安全转人工复核。",
                    )
                ],
                verified_defect_ids=[],
                verified_evidence_ids=[],
                draft=err_draft,
                latency_ms={
                    "vision_ms": vision_ms,
                    "inspector_ms": inspector_ms,
                    "expert_ms": 0.0,
                    "audit_ms": 0.0,
                    "total_ms": round(vision_ms + inspector_ms, 2),
                },
            )

        final_order = audit_work_order(
            packet=packet,
            draft=expert_out.draft,
            retrieved_chunks=expert_out.retrieved_chunks,
            mode=audit_mode or self.audit_mode,
            encoder=self.dense_retriever.encoder,
            chunk_embeddings=self.chunk_embeddings,
        )

        final_order.latency_ms = {
            "vision_ms": vision_ms,
            "inspector_ms": inspector_ms,
            "expert_ms": expert_out.latency_ms,
            **final_order.latency_ms,
            "total_ms": round(
                vision_ms + inspector_ms + expert_out.latency_ms + final_order.latency_ms.get("audit_ms", 0.0),
                2,
            ),
        }
        final_order.token_usage = {
            "prompt_tokens": expert_out.token_usage["prompt_tokens"] + final_order.token_usage["prompt_tokens"],
            "completion_tokens": (
                expert_out.token_usage["completion_tokens"] + final_order.token_usage["completion_tokens"]
            ),
        }
        return final_order

    def run_on_image(
        self,
        image_path: Path,
        product_class: ProductClass | None = None,
        process_stage: str = "bare_pcb_aoi",
        crops_dir: Path | None = DEFAULT_CROPS_DIR,
        audit_mode: AuditMode | None = None,
    ) -> FinalWorkOrder:
        """Run full end-to-end Vision -> Inspector -> Expert -> Auditor on a PCB image."""
        img_p = Path(image_path)
        if not img_p.exists():
            return self._build_vision_failure_order(
                board_id=img_p.stem,
                product_class=product_class,
                process_stage=process_stage,
                audit_mode=audit_mode or self.audit_mode,
                reason=f"图像文件不存在: {img_p}",
            )
        try:
            detections, vision_ms = self.detect_image(img_p)
        except Exception as exc:
            return self._build_vision_failure_order(
                board_id=img_p.stem,
                product_class=product_class,
                process_stage=process_stage,
                audit_mode=audit_mode or self.audit_mode,
                reason=f"图像读取或视觉推理失败 ({type(exc).__name__}: {exc})",
            )
        return self.run_on_detections(
            board_id=img_p.stem,
            detections=detections,
            image_path=img_p,
            crops_dir=crops_dir,
            product_class=product_class,
            process_stage=process_stage,
            audit_mode=audit_mode,
            vision_ms=vision_ms,
        )

    @staticmethod
    def _build_vision_failure_order(
        board_id: str,
        product_class: ProductClass | None,
        process_stage: str,
        audit_mode: AuditMode,
        reason: str,
    ) -> FinalWorkOrder:
        """Distinguish corrupted image / inference failure from valid zero-defect detection."""
        draft = WorkOrderDraft(
            board_id=board_id,
            product_class=product_class,
            process_stage=process_stage,
            summary=f"视觉检测阶段失败，禁止视为无缺陷，已转人工复核：{reason}",
            findings=[],
            missing_inputs=[reason],
            no_sufficient_evidence=True,
            retrieval_escalation_reasons=[reason],
        )
        return FinalWorkOrder(
            board_id=board_id,
            decision="needs_review",
            decision_label=DECISION_LABELS["needs_review"],
            review_priority="P0_URGENT",
            audit_mode=audit_mode,
            semantic_backend="none",
            audit_passed=False,
            audit_issues=[AuditIssue(code="vision_inference_error", stage="deterministic", message=reason)],
            verified_defect_ids=[],
            verified_evidence_ids=[],
            draft=draft,
            latency_ms={"vision_ms": 0.0, "total_ms": 0.0},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end PCB-Vision-Agent pipeline on an image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to bare-PCB image (.jpg/.png)")
    parser.add_argument(
        "--product-class",
        choices=("Class 1", "Class 2", "Class 3"),
        default=None,
        help="Required customer product class; omitting triggers needs_review escalation.",
    )
    parser.add_argument("--process-stage", default="bare_pcb_aoi")
    parser.add_argument(
        "--audit-mode",
        choices=("deterministic_audit", "deterministic_plus_semantic"),
        default="deterministic_plus_semantic",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    pipe = PCBInspectionPipeline(audit_mode=args.audit_mode)
    order = pipe.run_on_image(
        image_path=args.image,
        product_class=args.product_class,
        process_stage=args.process_stage,
    )
    txt = json.dumps(order.model_dump(), indent=2, ensure_ascii=False)
    print(txt)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
