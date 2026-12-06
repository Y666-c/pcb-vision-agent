"""Recompute fixed-threshold (conf=0.35) TP/FP/FN per board (Board 10 vs Board 12) and pooled.

Fixes greedy prediction-to-GT matching by masking already-matched GTs before taking
argmax IoU, so a valid match against a second unmatched GT is never miscounted as FP.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "yolo" / "images" / "test"
TEST_LABELS_DIR = PROJECT_ROOT / "data" / "yolo" / "labels" / "test"
PT_MODEL = PROJECT_ROOT / "weights" / "pcb_yolo11s_best.pt"
ONNX_MODEL = PROJECT_ROOT / "weights" / "pcb_yolo11s_best.onnx"
OUT_JSON = PROJECT_ROOT / "eval" / "week1_per_board_fixed_threshold.json"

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


def load_gt_xyxy(img_path: Path, lbl_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(img_path) as im:
        w, h = im.size
    boxes, clss = [], []
    for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
        c, cx, cy, bw, bh = map(float, line.split())
        clss.append(int(c))
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.asarray(boxes, dtype=np.float32), np.asarray(clss, dtype=np.int32)


def _empty_stats() -> dict[str, dict[str, int | float]]:
    return {c: {"gt": 0, "tp": 0, "fn": 0, "fp": 0} for c in CLASSES}


def _finalize(stats: dict[str, dict[str, int | float]]) -> dict[str, dict[str, int | float]]:
    for s in stats.values():
        s["recall"] = round(s["tp"] / s["gt"], 4) if s["gt"] else 0.0
        s["precision"] = round(s["tp"] / (s["tp"] + s["fp"]), 4) if (s["tp"] + s["fp"]) else 0.0
    return stats


def evaluate_model(model_path: Path, conf: float = 0.35, iou_match: float = 0.50, imgsz: int = 1024) -> dict:
    model = YOLO(str(model_path), task="detect")
    img_paths = sorted(TEST_IMAGES_DIR.glob("*.jpg"))
    pooled = _empty_stats()
    per_board: dict[str, dict[str, dict[str, int | float]]] = {}

    for img_path in img_paths:
        board_id = img_path.stem.split("_")[0]
        bkey = f"board_{board_id}"
        per_board.setdefault(bkey, _empty_stats())

        gt_boxes, gt_cls = load_gt_xyxy(img_path, TEST_LABELS_DIR / f"{img_path.stem}.txt")
        res = model.predict(str(img_path), imgsz=imgsz, conf=conf, iou=0.50, verbose=False)[0]
        pred_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4), dtype=np.float32)
        pred_cls = res.boxes.cls.cpu().numpy().astype(int) if len(res.boxes) else np.zeros((0,), dtype=int)
        pred_conf = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.zeros((0,), dtype=np.float32)

        for cls_id, cname in enumerate(CLASSES):
            g_b = gt_boxes[gt_cls == cls_id]
            p_mask = pred_cls == cls_id
            p_b = pred_boxes[p_mask]
            p_s = pred_conf[p_mask]
            p_b = p_b[np.argsort(-p_s)]

            tp = fp = 0
            matched_gt: set[int] = set()
            if len(p_b) and len(g_b):
                ious = compute_iou_matrix(p_b, g_b)
                for pi in range(len(p_b)):
                    # Mask already-matched GTs BEFORE taking argmax (fixed greedy matching)
                    row = ious[pi].copy()
                    for used in matched_gt:
                        row[used] = -1.0
                    best_gi = int(np.argmax(row))
                    if row[best_gi] >= iou_match:
                        matched_gt.add(best_gi)
                        tp += 1
                    else:
                        fp += 1
            else:
                fp += len(p_b)
            fn = len(g_b) - len(matched_gt)

            for bucket in (pooled[cname], per_board[bkey][cname]):
                bucket["gt"] += len(g_b)
                bucket["tp"] += tp
                bucket["fn"] += fn
                bucket["fp"] += fp

    return {
        "pooled": _finalize(pooled),
        "per_board": {bk: _finalize(st) for bk, st in sorted(per_board.items())},
    }


def main() -> None:
    pt_res = evaluate_model(PT_MODEL)
    onnx_res = evaluate_model(ONNX_MODEL)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "conf": 0.35,
        "iou_match": 0.50,
        "matcher": "greedy_unmatched_gt_masked",
        "pytorch": pt_res,
        "onnx": onnx_res,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for backend, data in (("PyTorch", pt_res), ("ONNX", onnx_res)):
        print(f"\n=== {backend} Per-Board Fixed-Threshold (conf=0.35, fixed matcher) ===")
        for bk, st in data["per_board"].items():
            tot_fp = sum(v["fp"] for v in st.values())
            tot_fn = sum(v["fn"] for v in st.values())
            print(
                f"  {bk}: total_FP={tot_fp}, total_FN={tot_fn} | "
                f"short(R={st['short']['recall']}, FN={st['short']['fn']}, FP={st['short']['fp']}) | "
                f"open(R={st['open_circuit']['recall']}, FN={st['open_circuit']['fn']}, FP={st['open_circuit']['fp']}) | "
                f"spur(R={st['spur']['recall']}, FN={st['spur']['fn']}, FP={st['spur']['fp']})"
            )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
