"""Stage 1 (Inspector): Pure deterministic aggregation, cropping, and priority triage.

Intentionally uses deterministic Python rules instead of an LLM so counts,
coordinates, bbox_area_px2, and priorities are 100% reproducible and zero-cost.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

import cv2

from .schemas import InspectedDefect, InspectionPacket, ProductClass, RawDetection, ReviewPriority

P0_CLASSES = {"short", "open_circuit"}
P1_CLASSES = {"missing_hole", "mouse_bite"}
CROSS_BOARD_FP_PRONE = {"short", "spur"}


def determine_priority(defect_classes: Sequence[str]) -> ReviewPriority:
    """Assign deterministic review priority from detected bare-PCB defect classes."""
    if not defect_classes:
        return "PASS_NO_DEFECT"
    cls_set = set(defect_classes)
    if cls_set & P0_CLASSES:
        return "P0_URGENT"
    if cls_set & P1_CLASSES:
        return "P1_HIGH"
    return "P2_MEDIUM"


def save_context_crop(
    img_bgr,
    bbox_xyxy: tuple[int, int, int, int],
    out_path: Path,
    pad_px: int = 80,
) -> str:
    """Crop a defect region with surrounding copper-trace context and save to disk."""
    img_h, img_w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    cx1 = max(0, x1 - pad_px)
    cy1 = max(0, y1 - pad_px)
    cx2 = min(img_w, x2 + pad_px)
    cy2 = min(img_h, y2 + pad_px)

    crop = img_bgr[cy1:cy2, cx1:cx2].copy()
    cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), (40, 40, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop)
    return str(out_path)


def run_inspector(
    board_id: str,
    detections: Sequence[RawDetection],
    image_path: Path | str | None = None,
    crops_dir: Path | None = None,
    product_class: ProductClass | None = None,
    process_stage: str = "bare_pcb_aoi",
    has_gerber_calibration: bool = False,
    has_electrical_test: bool = False,
    has_process_logs: bool = False,
    low_conf_fp_threshold: float = 0.55,
    crop_pad_px: int = 80,
) -> InspectionPacket:
    """Aggregate raw Vision detections into a structured, traceable InspectionPacket."""
    img_bgr = None
    resolution: tuple[int, int] | None = None
    if image_path is not None:
        img_p = Path(image_path)
        if img_p.exists():
            img_bgr = cv2.imread(str(img_p))
            if img_bgr is not None:
                resolution = (int(img_bgr.shape[1]), int(img_bgr.shape[0]))

    # Sort deterministically: P0 first, then P1, then descending confidence
    def _sort_key(d: RawDetection) -> tuple[int, float]:
        tier = 0 if d.defect_class in P0_CLASSES else (1 if d.defect_class in P1_CLASSES else 2)
        return (tier, -d.conf)

    ordered = sorted(detections, key=_sort_key)
    inspected: list[InspectedDefect] = []
    counts: Counter[str] = Counter()

    for idx, det in enumerate(ordered, start=1):
        defect_id = f"D-{idx:02d}"
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy)
        area = max(0, x2 - x1) * max(0, y2 - y1)
        counts[det.defect_class] += 1

        crop_str: str | None = None
        if img_bgr is not None and crops_dir is not None:
            crop_file = crops_dir / f"{board_id}_{defect_id}_{det.defect_class}.jpg"
            crop_str = save_context_crop(img_bgr, (x1, y1, x2, y2), crop_file, pad_px=crop_pad_px)

        inspected.append(
            InspectedDefect(
                defect_id=defect_id,
                defect_class=det.defect_class,
                status=f"suspected_{det.defect_class}",
                bbox_xyxy=(x1, y1, x2, y2),
                bbox_area_px2=area,
                conf=round(float(det.conf), 4),
                crop_path=crop_str,
                low_conf_fp_warning=(
                    det.defect_class in CROSS_BOARD_FP_PRONE and det.conf < low_conf_fp_threshold
                ),
            )
        )

    low_conf_fp_count = sum(1 for d in inspected if d.low_conf_fp_warning)
    fp_prone_total = sum(1 for d in inspected if d.defect_class in CROSS_BOARD_FP_PRONE)
    cross_board_fp_burst = (low_conf_fp_count >= 3) or (fp_prone_total >= 8)

    return InspectionPacket(
        board_id=board_id,
        image_path=str(image_path) if image_path is not None else None,
        image_resolution=resolution,
        product_class=product_class,
        process_stage=process_stage,
        has_gerber_calibration=has_gerber_calibration,
        has_electrical_test=has_electrical_test,
        has_process_logs=has_process_logs,
        review_priority=determine_priority([d.defect_class for d in inspected]),
        low_conf_fp_count=low_conf_fp_count,
        cross_board_fp_burst_warning=cross_board_fp_burst,
        defect_counts=dict(counts),
        defects=inspected,
    )
