"""36-case paired end-to-end regression: Ground-Truth boxes vs Real ONNX detections.

Uses 36 UNIQUE test images (18 from unseen Board 10 + 18 from unseen Board 12,
3 per defect class per board) so no image variant is double-counted.

For each image + identical external work-order conditions, runs BOTH:
- Track A (GT boxes): isolates pure Inspector -> Expert -> Auditor behavior.
- Track B (Real ONNX): measures full Vision(ONNX) -> Inspector -> Expert -> Auditor loop.

Tracks cold-start first-run latency vs warm mean/P95 latency, per-board vision
TP/FN/FP, decision accuracy, schema validity, and Board 10 burst-FP alert triggers.
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.schemas import FinalWorkOrder, ProductClass, RawDetection
from src.agents.workflow import PCBInspectionPipeline

TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "yolo" / "images" / "test"
TEST_LABELS_DIR = PROJECT_ROOT / "data" / "yolo" / "labels" / "test"
OUT_JSON = PROJECT_ROOT / "eval" / "week4_e2e_regression.json"

CLASSES = (
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def load_gt_detections(img_path: Path) -> list[RawDetection]:
    """Read YOLO ground-truth label into RawDetection list (conf=1.0)."""
    with Image.open(img_path) as im:
        w, h = im.size
    lbl_path = TEST_LABELS_DIR / f"{img_path.stem}.txt"
    dets: list[RawDetection] = []
    for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
        c, cx, cy, bw, bh = map(float, line.split())
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        dets.append(RawDetection(defect_class=CLASSES[int(c)], bbox_xyxy=(x1, y1, x2, y2), conf=1.0))
    return dets


def match_detections(gt_dets: list[RawDetection], pred_dets: list[RawDetection], iou_thr: float = 0.50) -> tuple[int, int, int]:
    """Count (tp, fn, fp) using fixed greedy matching (masking matched GTs before argmax)."""
    tp = fn = fp = 0
    for cname in CLASSES:
        g_b = np.asarray([d.bbox_xyxy for d in gt_dets if d.defect_class == cname], dtype=np.float32)
        p_list = sorted([d for d in pred_dets if d.defect_class == cname], key=lambda x: -x.conf)
        p_b = np.asarray([d.bbox_xyxy for d in p_list], dtype=np.float32)
        matched: set[int] = set()
        if len(p_b) and len(g_b):
            ious = compute_iou_matrix(p_b, g_b)
            for pi in range(len(p_b)):
                row = ious[pi].copy()
                for used in matched:
                    row[used] = -1.0
                gi = int(np.argmax(row))
                if row[gi] >= iou_thr:
                    matched.add(gi)
                    tp += 1
                else:
                    fp += 1
        else:
            fp += len(p_b)
        fn += len(g_b) - len(matched)
    return tp, fn, fp


def select_36_unique_cases() -> list[dict]:
    """Select 36 unique test images (18 Board 10 + 18 Board 12, 3 per class) with balanced scenarios."""
    selected: list[Path] = []
    for board in ("10", "12"):
        for cls_name in CLASSES:
            matches = sorted(TEST_IMAGES_DIR.glob(f"{board}_{cls_name}_*.jpg"))
            assert len(matches) >= 3, f"Expected >=3 images for {board}_{cls_name}"
            selected.extend(matches[:3])

    assert len(selected) == 36
    assert len({p.stem for p in selected}) == 36

    cases: list[dict] = []
    p_classes: tuple[ProductClass, ...] = ("Class 1", "Class 2", "Class 3")
    for idx, img_path in enumerate(selected):
        board_id = img_path.stem.split("_")[0]
        # 28 normal bare_pcb_aoi (Class 1/2/3), 4 missing product_class, 4 out-of-scope pcba_smt_aoi
        if idx in (4, 13, 22, 31):
            scenario = "missing_product_class"
            p_cls: ProductClass | None = None
            proc = "bare_pcb_aoi"
            expected_decision = "needs_review"
        elif idx in (8, 17, 26, 35):
            scenario = "out_of_scope_process"
            p_cls = "Class 2"
            proc = "pcba_smt_aoi"
            expected_decision = "needs_review"
        else:
            scenario = "normal_bare_pcb"
            p_cls = p_classes[idx % 3]
            proc = "bare_pcb_aoi"
            expected_decision = "ready_for_action"

        cases.append({
            "case_idx": idx + 1,
            "stem": img_path.stem,
            "board": f"board_{board_id}",
            "image_path": str(img_path),
            "scenario": scenario,
            "product_class": p_cls,
            "process_stage": proc,
            "expected_decision": expected_decision,
        })
    return cases


def main() -> None:
    cases = select_36_unique_cases()
    pipe = PCBInspectionPipeline(audit_mode="deterministic_plus_semantic", load_vision_model=True)

    gt_correct = 0
    onnx_correct = 0
    gt_schema_ok = 0
    onnx_schema_ok = 0
    gt_latencies: list[float] = []
    onnx_latencies: list[float] = []
    vision_by_board: dict[str, Counter[str]] = {"board_10": Counter(), "board_12": Counter()}
    burst_alerts_by_board: Counter[str] = Counter()
    mismatch_details: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="pcb_e2e_crops_") as tmp_dir:
        tmp_crops = Path(tmp_dir)
        for c in cases:
            img_path = Path(c["image_path"])
            gt_dets = load_gt_detections(img_path)

            # Track A: GT boxes -> Inspector -> Expert -> Auditor
            try:
                gt_order = pipe.run_on_detections(
                    board_id=c["stem"],
                    detections=gt_dets,
                    image_path=img_path,
                    crops_dir=None,
                    product_class=c["product_class"],
                    process_stage=c["process_stage"],
                    vision_ms=0.0,
                )
                # Independent JSON export + schema round-trip validation
                gt_rt = FinalWorkOrder.model_validate_json(gt_order.model_dump_json())
                gt_schema_ok += 1
                gt_latencies.append(gt_rt.latency_ms.get("total_ms", 0.0))
                if gt_rt.decision == c["expected_decision"]:
                    gt_correct += 1
            except Exception as exc:
                mismatch_details.append({"track": "gt", "stem": c["stem"], "error": str(exc)})

            # Track B: Real ONNX Vision -> Inspector -> Expert -> Auditor
            try:
                pred_dets, vis_ms = pipe.detect_image(img_path)
                tp, fn, fp = match_detections(gt_dets, pred_dets)
                vision_by_board[c["board"]]["gt"] += len(gt_dets)
                vision_by_board[c["board"]]["tp"] += tp
                vision_by_board[c["board"]]["fn"] += fn
                vision_by_board[c["board"]]["fp"] += fp

                onnx_order = pipe.run_on_detections(
                    board_id=c["stem"],
                    detections=pred_dets,
                    image_path=img_path,
                    crops_dir=tmp_crops / c["stem"],
                    product_class=c["product_class"],
                    process_stage=c["process_stage"],
                    vision_ms=vis_ms,
                )
                onnx_rt = FinalWorkOrder.model_validate_json(onnx_order.model_dump_json())
                onnx_schema_ok += 1
                onnx_latencies.append(onnx_rt.latency_ms.get("total_ms", 0.0))
                if onnx_rt.decision == c["expected_decision"]:
                    onnx_correct += 1
                else:
                    mismatch_details.append({
                        "track": "onnx",
                        "stem": c["stem"],
                        "scenario": c["scenario"],
                        "expected": c["expected_decision"],
                        "got": onnx_rt.decision,
                        "num_preds": len(pred_dets),
                        "issues": [i.code for i in onnx_rt.audit_issues],
                    })
                if any(a.alert_code == "cross_board_fp_burst_warning" for a in onnx_rt.draft.board_level_alerts):
                    burst_alerts_by_board[c["board"]] += 1
            except Exception as exc:
                mismatch_details.append({"track": "onnx", "stem": c["stem"], "error": str(exc)})

    subsequent_onnx = onnx_latencies[1:]
    subsequent_gt = gt_latencies[1:]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_unique_images": len(cases),
        "scenario_counts": dict(Counter(c["scenario"] for c in cases)),
        "track_gt": {
            "preset_route_accuracy": round(gt_correct / len(cases), 4),
            "preset_route_fraction": f"{gt_correct}/{len(cases)}",
            "json_roundtrip_valid_fraction": f"{gt_schema_ok}/{len(cases)}",
            "first_case_after_init_ms": round(gt_latencies[0], 2) if gt_latencies else None,
            "subsequent_35_mean_ms": round(float(np.mean(subsequent_gt)), 2) if subsequent_gt else None,
            "subsequent_35_p95_ms": round(float(np.percentile(subsequent_gt, 95)), 2) if subsequent_gt else None,
        },
        "track_onnx_real": {
            "preset_route_accuracy": round(onnx_correct / len(cases), 4),
            "preset_route_fraction": f"{onnx_correct}/{len(cases)}",
            "json_roundtrip_valid_fraction": f"{onnx_schema_ok}/{len(cases)}",
            "first_case_after_init_ms": round(onnx_latencies[0], 2) if onnx_latencies else None,
            "subsequent_35_mean_ms": round(float(np.mean(subsequent_onnx)), 2) if subsequent_onnx else None,
            "subsequent_35_p95_ms": round(float(np.percentile(subsequent_onnx, 95)), 2) if subsequent_onnx else None,
            "vision_per_board": {bk: dict(cnt) for bk, cnt in vision_by_board.items()},
            "burst_fp_alerts_triggered": dict(burst_alerts_by_board),
            "route_mismatches": mismatch_details,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Week 4 36-Case Paired E2E Regression (Unique Test Images) ===")
    print("GT Track   :", report["track_gt"])
    print("ONNX Track :", {k: v for k, v in report["track_onnx_real"].items() if k != "route_mismatches"})
    if mismatch_details:
        print("ONNX decision mismatches:", mismatch_details)
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
