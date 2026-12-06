"""Download, verify, and build a board-disjoint YOLO dataset for PKU-Market-PCB.

Usage:
    python src/vision/prepare_dataset.py
    python src/vision/prepare_dataset.py --preset ratio811
    python src/vision/prepare_dataset.py --skip-download --verify-images
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "pku_pcb"
DEFAULT_YOLO_DIR = PROJECT_ROOT / "data" / "yolo"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
DEFAULT_YAML_PATH = PROJECT_ROOT / "data" / "dataset.yaml"

HF_REPO_ID = "KeenForgeAI/PKU-Market-PCB-corrected"
HF_REVISION = "db5480263c692b04c682548fa3af6ce46ba0b626"

CLASSES: tuple[str, ...] = (
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}

FILENAME_RE = re.compile(
    r"^(\d{2})_(missing_hole|mouse_bite|open_circuit|short|spur|spurious_copper)_(\d{2})$"
)

# Board-disjoint 3-way split presets across the 10 PKU-Market-PCB base boards:
# Boards: 01(120), 04(120), 05(60), 06(61), 07(60), 08(60), 09(60), 10(32), 11(60), 12(60)
SPLIT_PRESETS: dict[str, dict[str, tuple[str, ...]]] = {
    # Project 3-way board-disjoint split built on top of the 541-image 7-board train set:
    # 7 train boards (541), 1 balanced val board (60), 2 unseen test boards (92).
    "board_disjoint_7_1_2": {
        "train": ("01", "04", "05", "06", "07", "08", "09"),
        "val": ("11",),
        "test": ("10", "12"),
    },
    # Closer to strict 8:1:1 image ratio (573 / 60 / 60 = 82.7% / 8.7% / 8.7%).
    "ratio811": {
        "train": ("01", "04", "05", "06", "07", "08", "09", "10"),
        "val": ("11",),
        "test": ("12",),
    },
}


def download_from_huggingface(
    raw_dir: Path,
    repo_id: str = HF_REPO_ID,
    revision: str = HF_REVISION,
) -> Path:
    """Download a pinned revision of PKU-Market-PCB-corrected from Hugging Face Hub."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import snapshot_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching {repo_id}@{revision[:10]} -> {raw_dir}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(raw_dir),
        allow_patterns=[
            "images/*",
            "labels/*",
            "annotations/*",
            "ImageSets/*",
            "classes.txt",
            "data.yaml",
            "LICENSE",
            "README.md",
        ],
    )
    return raw_dir


def parse_yolo_label(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse and validate a YOLO-format label file."""
    boxes: list[tuple[int, float, float, float, float]] = []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty label file: {label_path}")

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        parts = raw_line.strip().split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no}: expected 5 fields, got {len(parts)}")
        cls_id = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:])
        if cls_id not in range(len(CLASSES)):
            raise ValueError(f"{label_path}:{line_no}: invalid class_id {cls_id}")
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(
                f"{label_path}:{line_no}: normalized box out of range: {(cx, cy, w, h)}"
            )
        boxes.append((cls_id, cx, cy, w, h))
    return boxes


def parse_voc_xml(xml_path: Path) -> tuple[int, int, list[tuple[int, float, float, float, float]]]:
    """Parse Pascal VOC XML into image dimensions and normalized YOLO boxes."""
    root = ET.parse(xml_path).getroot()
    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"Missing <size> in XML: {xml_path}")
    img_w = int(size_node.findtext("width", default="0"))
    img_h = int(size_node.findtext("height", default="0"))
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image size {(img_w, img_h)} in XML: {xml_path}")

    boxes: list[tuple[int, float, float, float, float]] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in CLASS_TO_ID:
            raise ValueError(f"Unknown class '{name}' in XML: {xml_path}")
        bnd = obj.find("bndbox")
        if bnd is None:
            raise ValueError(f"Missing <bndbox> in XML: {xml_path}")
        xmin = float(bnd.findtext("xmin", default="0"))
        ymin = float(bnd.findtext("ymin", default="0"))
        xmax = float(bnd.findtext("xmax", default="0"))
        ymax = float(bnd.findtext("ymax", default="0"))
        cx = ((xmin + xmax) / 2.0) / img_w
        cy = ((ymin + ymax) / 2.0) / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h
        boxes.append((CLASS_TO_ID[name], cx, cy, w, h))
    return img_w, img_h, boxes


def verify_yolo_vs_xml(
    yolo_boxes: list[tuple[int, float, float, float, float]],
    xml_boxes: list[tuple[int, float, float, float, float]],
    stem: str,
    tol: float = 5e-4,
) -> None:
    """Ensure YOLO TXT and Pascal VOC XML represent the exact same annotations."""
    if len(yolo_boxes) != len(xml_boxes):
        raise ValueError(
            f"{stem}: box count mismatch (YOLO={len(yolo_boxes)} vs XML={len(xml_boxes)})"
        )
    remaining = list(xml_boxes)
    for idx, yb in enumerate(yolo_boxes):
        candidates = [
            (i, xb) for i, xb in enumerate(remaining) if xb[0] == yb[0]
        ]
        if not candidates:
            raise ValueError(f"{stem} box {idx}: no XML match for class_id={yb[0]}")
        best_i, best_diff = min(
            ((i, max(abs(a - b) for a, b in zip(yb[1:], xb[1:]))) for i, xb in candidates),
            key=lambda item: item[1],
        )
        if best_diff > tol:
            raise ValueError(
                f"{stem} box {idx}: coordinate diff {best_diff:.6f} > {tol} (YOLO={yb})"
            )
        remaining.pop(best_i)


def validate_split_preset(preset_name: str) -> dict[str, tuple[str, ...]]:
    """Validate that a split preset partitions boards into strictly disjoint sets."""
    if preset_name not in SPLIT_PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Choose from: {list(SPLIT_PRESETS)}")
    preset = SPLIT_PRESETS[preset_name]
    seen: set[str] = set()
    for split_name in ("train", "val", "test"):
        boards = set(preset[split_name])
        overlap = seen & boards
        if overlap:
            raise AssertionError(f"Board leakage in preset '{preset_name}': {overlap}")
        seen |= boards
    return preset


def inspect_and_verify_raw(raw_dir: Path, verify_images: bool = False) -> list[dict]:
    """Verify file parity, image readability, and label/XML consistency.

    If Pascal VOC XMLs are present and some YOLO TXT files are missing, converts
    the missing YOLO TXT files from XML and cross-checks all existing TXT files.
    """
    images_dir = raw_dir / "images"
    labels_dir = raw_dir / "labels"
    xml_dir = raw_dir / "annotations"

    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'images/' under {raw_dir}. Run without --skip-download first."
        )

    image_files = sorted(images_dir.glob("*.jpg"))
    if not image_files:
        raise FileNotFoundError(f"No .jpg files found in {images_dir}")

    labels_dir.mkdir(parents=True, exist_ok=True)
    img_stems = {p.stem: p for p in image_files}
    lbl_stems = {p.stem: p for p in sorted(labels_dir.glob("*.txt"))}
    has_xml = xml_dir.is_dir()

    if set(img_stems) != set(lbl_stems):
        missing_lbl = sorted(set(img_stems) - set(lbl_stems))
        missing_img = sorted(set(lbl_stems) - set(img_stems))
        if missing_img:
            raise ValueError(f"Found labels without matching images: {missing_img[:5]}")
        if not has_xml:
            raise ValueError(f"Missing YOLO labels and no annotations/ XML dir: {missing_lbl[:5]}")
        converted = 0
        for stem in missing_lbl:
            xml_path = xml_dir / f"{stem}.xml"
            if not xml_path.exists():
                raise FileNotFoundError(f"Missing both YOLO label and VOC XML for {stem}")
            _, _, xml_boxes = parse_voc_xml(xml_path)
            out_lbl = labels_dir / f"{stem}.txt"
            out_lbl.write_text(
                "\n".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in xml_boxes) + "\n",
                encoding="utf-8",
            )
            lbl_stems[stem] = out_lbl
            converted += 1
        print(f"[convert] Generated {converted} missing YOLO label files from verified VOC XMLs.")
    records: list[dict] = []
    for stem in sorted(img_stems):
        match = FILENAME_RE.match(stem)
        if not match:
            raise ValueError(f"Unexpected filename format (cannot parse board_id): {stem}")
        board_id, cls_name, _ = match.groups()

        img_path = img_stems[stem]
        lbl_path = lbl_stems[stem]

        with Image.open(img_path) as im:
            img_w, img_h = im.size
            if verify_images:
                im.load()

        yolo_boxes = parse_yolo_label(lbl_path)
        if has_xml:
            xml_path = xml_dir / f"{stem}.xml"
            if not xml_path.exists():
                raise FileNotFoundError(f"Missing XML annotation: {xml_path}")
            xml_w, xml_h, xml_boxes = parse_voc_xml(xml_path)
            if (xml_w, xml_h) != (img_w, img_h):
                raise ValueError(
                    f"{stem}: image size {(img_w, img_h)} != XML size {(xml_w, xml_h)}"
                )
            verify_yolo_vs_xml(yolo_boxes, xml_boxes, stem)

        records.append(
            {
                "stem": stem,
                "board_id": board_id,
                "filename_class": cls_name,
                "image_path": img_path,
                "label_path": lbl_path,
                "width": img_w,
                "height": img_h,
                "boxes": yolo_boxes,
            }
        )
    return records


def clear_split_dirs(yolo_dir: Path) -> None:
    """Remove previously materialized split files so switching presets stays clean."""
    for kind in ("images", "labels"):
        for split in ("train", "val", "test"):
            target = yolo_dir / kind / split
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True, exist_ok=True)


def transfer_file(src: Path, dst: Path, hardlink: bool) -> None:
    """Copy or hardlink a file to the YOLO directory."""
    if hardlink:
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def build_yolo_splits(
    records: list[dict],
    preset_name: str,
    yolo_dir: Path,
    splits_dir: Path,
    yaml_path: Path,
    hardlink: bool = False,
    revision: str = HF_REVISION,
) -> dict:
    """Materialize board-disjoint train/val/test YOLO directories, manifests, and dataset.yaml."""
    preset = validate_split_preset(preset_name)
    board_to_split = {
        board: split_name
        for split_name, boards in preset.items()
        for board in boards
    }

    unmapped = {rec["board_id"] for rec in records} - set(board_to_split)
    if unmapped:
        raise ValueError(f"Found boards not covered by preset '{preset_name}': {sorted(unmapped)}")

    clear_split_dirs(yolo_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    split_stems: dict[str, list[str]] = defaultdict(list)
    split_boards: dict[str, set[str]] = defaultdict(set)
    split_class_boxes: dict[str, Counter[str]] = defaultdict(Counter)
    split_img_sizes: dict[str, set[tuple[int, int]]] = defaultdict(set)
    board_img_counts: Counter[str] = Counter()
    board_class_boxes: dict[str, Counter[str]] = defaultdict(Counter)
    board_resolutions: dict[str, str] = {}
    box_widths_px: list[float] = []
    box_heights_px: list[float] = []

    for rec in records:
        board_id = rec["board_id"]
        split = board_to_split[board_id]
        stem = rec["stem"]
        split_stems[split].append(stem)
        split_boards[split].add(board_id)
        split_img_sizes[split].add((rec["width"], rec["height"]))
        board_img_counts[board_id] += 1
        board_resolutions[board_id] = f"{rec['width']}x{rec['height']}"

        transfer_file(rec["image_path"], yolo_dir / "images" / split / f"{stem}.jpg", hardlink)
        transfer_file(rec["label_path"], yolo_dir / "labels" / split / f"{stem}.txt", hardlink)

        for cls_id, _, _, w_norm, h_norm in rec["boxes"]:
            cls_name = CLASSES[cls_id]
            split_class_boxes[split][cls_name] += 1
            board_class_boxes[board_id][cls_name] += 1
            box_widths_px.append(w_norm * rec["width"])
            box_heights_px.append(h_norm * rec["height"])

    # Hard assertion: zero board-level overlap across train/val/test
    assert not (split_boards["train"] & split_boards["val"])
    assert not (split_boards["train"] & split_boards["test"])
    assert not (split_boards["val"] & split_boards["test"])

    for split_name in ("train", "val", "test"):
        manifest = splits_dir / f"{split_name}.txt"
        manifest.write_text("\n".join(sorted(split_stems[split_name])) + "\n", encoding="utf-8")

    total_imgs = len(records)
    summary = {
        "dataset": HF_REPO_ID,
        "hf_revision": revision,
        "preset": preset_name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_images": total_imgs,
        "total_boxes": sum(sum(c.values()) for c in split_class_boxes.values()),
        "board_disjoint_verified": True,
        "defect_box_pixel_stats": {
            "width_px": {
                "min": round(min(box_widths_px), 1),
                "median": round(statistics.median(box_widths_px), 1),
                "max": round(max(box_widths_px), 1),
            },
            "height_px": {
                "min": round(min(box_heights_px), 1),
                "median": round(statistics.median(box_heights_px), 1),
                "max": round(max(box_heights_px), 1),
            },
        },
        "splits": {
            split_name: {
                "boards": sorted(split_boards[split_name]),
                "num_images": len(split_stems[split_name]),
                "ratio": round(len(split_stems[split_name]) / total_imgs, 4),
                "num_boxes": sum(split_class_boxes[split_name].values()),
                "boxes_per_class": {c: split_class_boxes[split_name][c] for c in CLASSES},
                "image_resolutions": [f"{w}x{h}" for w, h in sorted(split_img_sizes[split_name])],
            }
            for split_name in ("train", "val", "test")
        },
        "per_board_stats": {
            board_id: {
                "split": board_to_split[board_id],
                "resolution": board_resolutions[board_id],
                "num_images": board_img_counts[board_id],
                "num_boxes": sum(board_class_boxes[board_id].values()),
                "boxes_per_class": {c: board_class_boxes[board_id][c] for c in CLASSES},
            }
            for board_id in sorted(board_img_counts)
        },
    }

    (splits_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    rel_yolo = os.path.relpath(yolo_dir, PROJECT_ROOT).replace("\\", "/")
    yaml_lines = [
        f"# Auto-generated by src/vision/prepare_dataset.py (preset={preset_name})",
        "# Board-disjoint split: zero PCB motherboard overlap across train/val/test",
        f"path: ./{rel_yolo}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(CLASSES)}",
        "names:",
        *[f"  {idx}: {name}" for idx, name in enumerate(CLASSES)],
        "",
    ]
    yaml_path.write_text("\n".join(yaml_lines), encoding="utf-8")
    return summary


def print_summary(summary: dict) -> None:
    """Pretty-print dataset verification and split statistics."""
    print("\n=== PKU-Market-PCB Dataset Ready ===")
    print(
        f"Total: {summary['total_images']} images, {summary['total_boxes']} boxes "
        f"| preset={summary['preset']} | board_disjoint={summary['board_disjoint_verified']}"
    )
    w_stats = summary["defect_box_pixel_stats"]["width_px"]
    h_stats = summary["defect_box_pixel_stats"]["height_px"]
    print(
        f"Defect pixel size: width min/med/max={w_stats['min']}/{w_stats['median']}/{w_stats['max']}px, "
        f"height min/med/max={h_stats['min']}/{h_stats['median']}/{h_stats['max']}px"
    )
    for split_name in ("train", "val", "test"):
        info = summary["splits"][split_name]
        print(
            f"  {split_name:<5} | boards={','.join(info['boards']):<22} | "
            f"imgs={info['num_images']:>3} ({info['ratio']*100:>5.1f}%) | boxes={info['num_boxes']:>4}"
        )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, verify, and split PKU-Market-PCB without board-level leakage."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory to store raw downloaded dataset files.",
    )
    parser.add_argument(
        "--yolo-dir",
        type=Path,
        default=DEFAULT_YOLO_DIR,
        help="Output directory for YOLO images/{train,val,test} and labels/{train,val,test}.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Directory to write split manifests and split_summary.json.",
    )
    parser.add_argument(
        "--yaml-path",
        type=Path,
        default=DEFAULT_YAML_PATH,
        help="Output path for Ultralytics dataset.yaml.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(SPLIT_PRESETS),
        default="board_disjoint_7_1_2",
        help="Board-disjoint 3-way split preset ('board_disjoint_7_1_2'=541/60/92, 'ratio811'=573/60/60).",
    )
    parser.add_argument(
        "--revision",
        default=HF_REVISION,
        help="Pinned Hugging Face dataset commit SHA for reproducible downloads.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use existing files in --raw-dir instead of downloading from Hugging Face.",
    )
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Run full PIL image decoding check on all 693 JPG files (slower but thorough).",
    )
    parser.add_argument(
        "--hardlink",
        action="store_true",
        help="Use NTFS/POSIX hardlinks instead of copying images into --yolo-dir.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.skip_download:
        download_from_huggingface(args.raw_dir, revision=args.revision)
    records = inspect_and_verify_raw(args.raw_dir, verify_images=args.verify_images)
    summary = build_yolo_splits(
        records=records,
        preset_name=args.preset,
        yolo_dir=args.yolo_dir,
        splits_dir=args.splits_dir,
        yaml_path=args.yaml_path,
        hardlink=args.hardlink,
        revision=args.revision,
    )
    print_summary(summary)
    print(f"\nWritten config: {args.yaml_path}")
    print(f"Written manifests: {args.splits_dir}")


if __name__ == "__main__":
    main()
