"""FastAPI backend for the PCB-Vision-Agent Industrial AOI Workbench.

Serves:
- Standalone dark-tech single-page web UI (`src/app/static/index.html`)
- Thread-safe, per-request isolated inspection API (`/api/inspect`)
- Curated unseen-board test examples (`/api/examples`)
- Live offline evaluation benchmark loader (`/api/benchmarks`)
- Safe single-request artifact downloads (`/api/artifacts/{req_id}/{subpath}`)
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.inspector import P0_CLASSES, P1_CLASSES
from src.agents.schemas import AuditMode, FinalWorkOrder, ProductClass, RawDetection
from src.agents.workflow import PCBInspectionPipeline
from src.rag.kb_loader import KnowledgeChunk, load_knowledge_base

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEMO_WORK_ROOT = Path(tempfile.gettempdir()) / "pcb_vision_agent_demo"
DEMO_WORK_ROOT.mkdir(parents=True, exist_ok=True)
MAX_RETAINED_REQUESTS = 40
REQ_ID_RE = re.compile(r"^[0-9a-f]{12}$")

_PIPELINE: PCBInspectionPipeline | None = None
_CHUNK_MAP: dict[str, KnowledgeChunk] | None = None
_INIT_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()

CURATED_EXAMPLES: list[dict[str, Any]] = [
    {
        "id": "b12_open_c3",
        "title": "Board 12 · 断路复核（正常放行）",
        "subtitle": "未见母板 12 | Class 3 | 含真断路与局部误报对照",
        "badge": "正常放行",
        "badge_tone": "emerald",
        "rel_image": "data/yolo/images/test/12_open_circuit_01.jpg",
        "product_class": "Class 3",
        "process_stage": "bare_pcb_aoi",
        "audit_mode": "deterministic_plus_semantic",
    },
    {
        "id": "b10_missing_cls",
        "title": "Board 10 · 缺失等级（转人工）",
        "subtitle": "未见母板 10 | 未填 Class | 绝不默填 Class 2",
        "badge": "缺输入拦截",
        "badge_tone": "rose",
        "rel_image": "data/yolo/images/test/10_short_01.jpg",
        "product_class": "",
        "process_stage": "bare_pcb_aoi",
        "audit_mode": "deterministic_plus_semantic",
    },
    {
        "id": "b10_burst_fp",
        "title": "Board 10 · 跨板过杀预警",
        "subtitle": "未见母板 10 | Class 2 | 联动 GUIDE-GEN-002",
        "badge": "过杀预警",
        "badge_tone": "amber",
        "rel_image": "data/yolo/images/test/10_short_01.jpg",
        "product_class": "Class 2",
        "process_stage": "bare_pcb_aoi",
        "audit_mode": "deterministic_plus_semantic",
    },
    {
        "id": "b12_oos_pcba",
        "title": "超范围工序 · PCBA SMT 拦截",
        "subtitle": "非裸板工序 | 强制拒答转人工 | 不越界给结论",
        "badge": "超范围拒答",
        "badge_tone": "violet",
        "rel_image": "data/yolo/images/test/12_open_circuit_01.jpg",
        "product_class": "Class 2",
        "process_stage": "pcba_smt_aoi",
        "audit_mode": "deterministic_plus_semantic",
    },
]
EXAMPLE_BY_ID = {item["id"]: item for item in CURATED_EXAMPLES}


def get_pipeline() -> tuple[PCBInspectionPipeline, dict[str, KnowledgeChunk]]:
    """Thread-safe lazy-load singleton ONNX + Hybrid RAG + Auditor pipeline."""
    global _PIPELINE, _CHUNK_MAP
    if _PIPELINE is None:
        with _INIT_LOCK:
            if _PIPELINE is None:
                _PIPELINE = PCBInspectionPipeline(
                    audit_mode="deterministic_plus_semantic",
                    load_vision_model=True,
                )
                _CHUNK_MAP = {c.chunk_id: c for c in load_knowledge_base()}
    assert _CHUNK_MAP is not None
    return _PIPELINE, _CHUNK_MAP


def prune_old_requests() -> None:
    """Keep disk usage bounded by retaining only the latest request directories."""
    try:
        dirs = [p for p in DEMO_WORK_ROOT.iterdir() if p.is_dir() and REQ_ID_RE.match(p.name)]
        if len(dirs) <= MAX_RETAINED_REQUESTS:
            return
        dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old_dir in dirs[MAX_RETAINED_REQUESTS:]:
            shutil.rmtree(old_dir, ignore_errors=True)
    except OSError:
        pass


def format_work_order_markdown(
    order: FinalWorkOrder,
    chunk_map: dict[str, KnowledgeChunk],
    input_product_class: ProductClass | None = None,
    input_process_stage: str | None = None,
) -> str:
    """Format FinalWorkOrder into a concise, auditable Markdown review report."""
    shown_class = input_product_class if input_product_class is not None else order.draft.product_class
    shown_process = input_process_stage or order.draft.process_stage
    lines = [
        f"# PCB 裸板质检复核工单 — `{order.board_id}`",
        "",
        f"- **最终决策**：**{order.decision_label}** (`{order.decision}`)",
        f"- **复核优先级**：`{order.review_priority}`",
        f"- **审计模式 / 语义后端**：`{order.audit_mode}` / `{order.semantic_backend}`",
        f"- **输入等级 / 工序**：`{shown_class or '未填写 (None)'}` / `{shown_process}`",
        f"- **耗时统计 (ms)**：`{order.latency_ms}`",
        "",
        f"> {order.draft.summary}",
        "",
    ]

    if order.audit_issues:
        lines.append("## 审计拦截 / 转人工原因 (`needs_review`)")
        for issue in order.audit_issues:
            lines.append(f"- **[{issue.stage} / `{issue.code}`]** {issue.message}")
        lines.append("")

    if order.draft.board_level_alerts:
        lines.append("## 整板级风险预警")
        for alert in order.draft.board_level_alerts:
            lines.append(
                f"- **`{alert.alert_code}`**（依据 `{alert.evidence_id}` v{alert.evidence_version}）：{alert.message}"
            )
        lines.append("")

    if order.draft.findings:
        lines.append("## 疑似缺陷复核明细")
        for f in order.draft.findings:
            lines.append(f"### `{f.defect_id}`（依据：`{f.evidence_id}` v{f.evidence_version}）")
            lines.append(f"- **客观陈述**：{f.claim}")
            if f.recommended_actions:
                lines.append(f"- **建议复核动作**：{'；'.join(f.recommended_actions)}")
            if f.candidate_causes:
                lines.append(f"- **候选工艺根因（待日志核实）**：{'；'.join(f.candidate_causes)}")
        lines.append("")

    if order.draft.missing_inputs:
        lines.append("## 缺失输入与待补充取证")
        for item in order.draft.missing_inputs:
            lines.append(f"- {item}")
        lines.append("")

    if order.verified_evidence_ids:
        lines.append("## 已核验引用证据原文")
        for eid in order.verified_evidence_ids:
            ch = chunk_map.get(eid)
            if ch:
                lines.append(f"### `{ch.chunk_id}` · {ch.title}")
                lines.append(
                    f"- 来源：{ch.source} | 版本：`v{ch.version}` | 适用：`{', '.join(ch.applicable_classes)}` / `{ch.applicable_process}`"
                )
                lines.append(f"- 缺失输入策略：{ch.missing_input_policy}")
                lines.append("")
                lines.append(ch.content)
                lines.append("")

    return "\n".join(lines)


def _priority_rank(defect_class: str) -> tuple[int, str]:
    if defect_class in P0_CLASSES:
        return 0, "P0_URGENT"
    if defect_class in P1_CLASSES:
        return 1, "P1_HIGH"
    return 2, "P2_MEDIUM"


def _draw_annotated_image(
    img_bgr: Any,
    ordered_dets: list[RawDetection],
    out_path: Path,
) -> None:
    """Render high-contrast industrial bounding boxes + pill labels onto full board image."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    thickness = max(3, int(round(min(h, w) / 480)))
    font_scale = max(0.75, min(1.15, min(h, w) / 1700.0))

    for idx, det in enumerate(ordered_dets, start=1):
        rank, _ = _priority_rank(det.defect_class)
        # BGR colors matching dark industrial palette: Crimson (P0), Amber (P1), Cyan (P2)
        color = (68, 68, 239) if rank == 0 else ((11, 158, 245) if rank == 1 else (212, 182, 6))
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

        label = f"D-{idx:02d} {det.defect_class} {det.conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        pad = 6
        ly1 = max(0, y1 - th - pad * 2 - baseline)
        ly2 = ly1 + th + pad * 2
        lx1 = max(0, min(x1, w - tw - pad * 2))
        lx2 = min(w, lx1 + tw + pad * 2)
        cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            vis,
            label,
            (lx1 + pad, ly2 - pad - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 23, 42) if rank != 0 else (248, 250, 252),
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(out_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def create_app() -> FastAPI:
    """Build and return the FastAPI ASGI application."""
    app = FastAPI(
        title="PCB-Vision-Agent Industrial AOI Workbench",
        version="1.0.0",
        docs_url="/api/docs",
    )

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="Frontend index.html missing")
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        onnx_path = PROJECT_ROOT / "weights" / "pcb_yolo11s_best.onnx"
        kb_chunks = load_knowledge_base()
        return {
            "status": "ok",
            "onnx_weights_ready": onnx_path.exists(),
            "pipeline_loaded": _PIPELINE is not None,
            "kb_chunks": len(kb_chunks),
            "available_examples": sum(1 for e in CURATED_EXAMPLES if (PROJECT_ROOT / e["rel_image"]).exists()),
        }

    @app.get("/api/examples")
    def list_examples() -> list[dict[str, Any]]:
        available = []
        for ex in CURATED_EXAMPLES:
            full_path = PROJECT_ROOT / ex["rel_image"]
            if full_path.exists():
                available.append(
                    {
                        "id": ex["id"],
                        "title": ex["title"],
                        "subtitle": ex["subtitle"],
                        "badge": ex["badge"],
                        "badge_tone": ex["badge_tone"],
                        "filename": full_path.name,
                        "product_class": ex["product_class"],
                        "process_stage": ex["process_stage"],
                        "audit_mode": ex["audit_mode"],
                        "preview_url": f"/api/examples/{ex['id']}/image",
                    }
                )
        return available

    @app.get("/api/examples/{example_id}/image")
    def get_example_image(example_id: str) -> FileResponse:
        ex = EXAMPLE_BY_ID.get(example_id)
        if not ex:
            raise HTTPException(status_code=404, detail="Unknown example_id")
        full_path = PROJECT_ROOT / ex["rel_image"]
        if not full_path.exists():
            raise HTTPException(status_code=404, detail="Example image not found on disk")
        return FileResponse(full_path, media_type="image/jpeg")

    @app.get("/api/benchmarks")
    def get_benchmarks() -> dict[str, Any]:
        eval_dir = PROJECT_ROOT / "eval"
        files = {
            "week1_per_board": eval_dir / "week1_per_board_fixed_threshold.json",
            "week1_local_speed": eval_dir / "week1_local_benchmark.json",
            "week1_colab": eval_dir / "week1_colab_report.json",
            "week2_rag": eval_dir / "week2_rag_benchmark.json",
            "week3_auditor": eval_dir / "week3_auditor_ablation.json",
            "week4_e2e": eval_dir / "week4_e2e_regression.json",
        }
        payload: dict[str, Any] = {}
        for key, path in files.items():
            if path.exists():
                try:
                    payload[key] = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    payload[key] = None
            else:
                payload[key] = None
        return payload

    @app.post("/api/inspect")
    async def inspect_pcb(
        file: UploadFile | None = File(default=None),
        example_id: str = Form(default=""),
        product_class: str = Form(default=""),
        process_stage: str = Form(default="bare_pcb_aoi"),
        audit_mode: str = Form(default="deterministic_plus_semantic"),
    ) -> JSONResponse:
        # Enforce public audit policy: no_audit is never exposed on interactive API
        if audit_mode not in {"deterministic_plus_semantic", "deterministic_audit"}:
            raise HTTPException(
                status_code=400,
                detail="Invalid audit_mode. Interactive workbench only permits deterministic_plus_semantic or deterministic_audit.",
            )
        typed_audit_mode: AuditMode = audit_mode  # type: ignore[assignment]

        p_cls_clean = product_class.strip()
        if p_cls_clean == "" or p_cls_clean.startswith("未填写"):
            p_cls: ProductClass | None = None
        elif p_cls_clean in {"Class 1", "Class 2", "Class 3"}:
            p_cls = p_cls_clean  # type: ignore[assignment]
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported product_class: {product_class}")

        try:
            pipe, chunk_map = get_pipeline()
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "error": "pipeline_init_failed",
                    "message": f"视觉或知识库初始化失败 ({type(exc).__name__}: {exc})。请确认 weights/pcb_yolo11s_best.onnx 已就位。",
                },
            )

        prune_old_requests()
        req_id = uuid.uuid4().hex[:12]
        req_dir = DEMO_WORK_ROOT / req_id
        crops_dir = req_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        # Resolve source image either from uploaded file or whitelisted example_id
        if file is not None and file.filename:
            safe_name = Path(file.filename).name
            suffix = Path(safe_name).suffix.lower() or ".jpg"
            board_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(safe_name).stem).strip("_") or f"upload_{req_id[:6]}"
            img_path = req_dir / f"input{suffix}"
            raw_bytes = await file.read()
            if not raw_bytes:
                raise HTTPException(status_code=400, detail="Uploaded file is empty")
            img_path.write_bytes(raw_bytes)
        elif example_id:
            ex = EXAMPLE_BY_ID.get(example_id)
            if not ex:
                raise HTTPException(status_code=404, detail=f"Unknown example_id: {example_id}")
            src_path = PROJECT_ROOT / ex["rel_image"]
            if not src_path.exists():
                raise HTTPException(status_code=404, detail="Example image not found on disk")
            board_stem = src_path.stem
            img_path = req_dir / f"input{src_path.suffix.lower()}"
            shutil.copy2(src_path, img_path)
        else:
            raise HTTPException(status_code=400, detail="请先上传裸板 PCB 图像或选择一个内置演示样例。")

        # Serialize inference on shared ONNX / embedding runtime
        with _INFERENCE_LOCK:
            vision_error: Exception | None = None
            detections: list[RawDetection] = []
            vis_ms = 0.0
            try:
                detections, vis_ms = pipe.detect_image(img_path)
            except Exception as exc:
                vision_error = exc

            if vision_error is not None:
                order = pipe._build_vision_failure_order(
                    board_id=board_stem,
                    product_class=p_cls,
                    process_stage=process_stage,
                    audit_mode=typed_audit_mode,
                    reason=f"图像读取或视觉推理失败 ({type(vision_error).__name__}: {vision_error})",
                )
            else:
                order = pipe.run_on_detections(
                    board_id=board_stem,
                    detections=detections,
                    image_path=img_path,
                    crops_dir=crops_dir,
                    product_class=p_cls,
                    process_stage=process_stage,
                    audit_mode=typed_audit_mode,
                    vision_ms=vis_ms,
                )

        # Build visual artifacts & structured detection items aligned with Inspector defect_id ordering
        img_bgr = cv2.imread(str(img_path))
        img_w, img_h = (int(img_bgr.shape[1]), int(img_bgr.shape[0])) if img_bgr is not None else (0, 0)
        ordered_dets = sorted(
            detections,
            key=lambda d: (_priority_rank(d.defect_class)[0], -d.conf),
        )

        annotated_url: str | None = None
        original_url: str | None = None
        if img_bgr is not None:
            original_url = f"/api/artifacts/{req_id}/{img_path.name}"
            ann_name = f"{board_stem}_annotated.jpg"
            _draw_annotated_image(img_bgr, ordered_dets, req_dir / ann_name)
            annotated_url = f"/api/artifacts/{req_id}/{ann_name}"

        crop_files = {p.name: p for p in crops_dir.glob("*.jpg")}
        det_items: list[dict[str, Any]] = []
        for idx, det in enumerate(ordered_dets, start=1):
            did = f"D-{idx:02d}"
            _, prio = _priority_rank(det.defect_class)
            x1, y1, x2, y2 = det.bbox_xyxy
            area = round(max(0.0, x2 - x1) * max(0.0, y2 - y1), 1)
            expected_crop_name = f"{board_stem}_{did}_{det.defect_class}.jpg"
            crop_url = (
                f"/api/artifacts/{req_id}/crops/{expected_crop_name}"
                if expected_crop_name in crop_files
                else None
            )
            det_items.append(
                {
                    "defect_id": did,
                    "defect_class": det.defect_class,
                    "suspected_label": f"suspected_{det.defect_class}",
                    "conf": round(det.conf, 4),
                    "bbox_xyxy": [round(v, 1) for v in det.bbox_xyxy],
                    "bbox_area_px2": area,
                    "priority": prio,
                    "crop_url": crop_url,
                }
            )

        md_report = format_work_order_markdown(
            order,
            chunk_map,
            input_product_class=p_cls,
            input_process_stage=process_stage,
        )
        json_name = f"{board_stem}_work_order.json"
        md_name = f"{board_stem}_work_order.md"
        (req_dir / json_name).write_text(
            json.dumps(order.model_dump(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (req_dir / md_name).write_text(md_report, encoding="utf-8")

        verified_evidence: list[dict[str, Any]] = []
        for eid in order.verified_evidence_ids:
            ch = chunk_map.get(eid)
            if ch:
                verified_evidence.append(
                    {
                        "chunk_id": ch.chunk_id,
                        "title": ch.title,
                        "defect_class": ch.defect_class,
                        "source": ch.source,
                        "version": ch.version,
                        "applicable_classes": ch.applicable_classes,
                        "applicable_process": ch.applicable_process,
                        "missing_input_policy": ch.missing_input_policy,
                        "content": ch.content,
                    }
                )

        return JSONResponse(
            {
                "request_id": req_id,
                "board_id": board_stem,
                "input_product_class": p_cls,
                "input_process_stage": process_stage,
                "image_size": {"width": img_w, "height": img_h},
                "original_url": original_url,
                "annotated_url": annotated_url,
                "download_json_url": f"/api/artifacts/{req_id}/{json_name}",
                "download_md_url": f"/api/artifacts/{req_id}/{md_name}",
                "order": order.model_dump(),
                "detections": det_items,
                "verified_evidence": verified_evidence,
                "markdown_report": md_report,
            }
        )

    @app.get("/api/artifacts/{req_id}/{subpath:path}")
    def get_artifact(req_id: str, subpath: str) -> FileResponse:
        if not REQ_ID_RE.match(req_id):
            raise HTTPException(status_code=400, detail="Invalid request_id")
        base_dir = (DEMO_WORK_ROOT / req_id).resolve()
        target = (base_dir / subpath).resolve()
        if not str(target).startswith(str(base_dir)) or not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found")

        suffix = target.suffix.lower()
        media_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".json": "application/json; charset=utf-8",
            ".md": "text/markdown; charset=utf-8",
        }
        headers = {}
        if suffix in {".json", ".md"}:
            headers["Content-Disposition"] = f'attachment; filename="{target.name}"'
        return FileResponse(target, media_type=media_map.get(suffix, "application/octet-stream"), headers=headers)

    return app


app = create_app()
