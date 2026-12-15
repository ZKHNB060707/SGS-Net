#!/usr/bin/env python3
"""Merge Maize-Leaf-disease-dataset-1 + sb4wwjs8bz into one YOLO pool (no splits)."""

from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path("/root/autodl-tmp")
RF_ROOT = ROOT / "Maize-Leaf-disease-dataset-1"
MD_ROOT = ROOT / "sb4wwjs8bz"
OUT = ROOT / "maize-leaf-yolo-merged"

CLASS_NAMES = [
    "bacterial_leaf_streak",
    "common_rust",
    "corn_leaf_blight",
    "eyespot",
    "gray_leaf_spot",
    "healthy",
    "maize_streak_disease",
]
CLASS_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}

RF_ID_TO_UNIFIED = {
    0: CLASS_TO_ID["common_rust"],
    1: CLASS_TO_ID["gray_leaf_spot"],
    2: CLASS_TO_ID["healthy"],
    3: CLASS_TO_ID["corn_leaf_blight"],
    4: CLASS_TO_ID["maize_streak_disease"],
}

MD_FOLDER_MAP = {
    "Bacterial Leaf Streak": "bacterial_leaf_streak",
    "Common Rust": "common_rust",
    "Corn Leaf Blight": "corn_leaf_blight",
    "Eyespot": "eyespot",
    "Gray Leaf Spot": "gray_leaf_spot",
    "Healthy Leaves": "healthy",
    "Maize Streak Disease": "maize_streak_disease",
}
MD_LABEL_MAP = {
    "BacterialLeafStreak": "bacterial_leaf_streak",
    "CommonRust": "common_rust",
    "CornLeafBlight": "corn_leaf_blight",
    "Eyespot": "eyespot",
    "GrayLeafSpot": "gray_leaf_spot",
    "HealthyLeaf": "healthy",
    "MaizeStreakDisease": "maize_streak_disease",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STEM_RE = re.compile(r"(?:aug_\d+_|org_)?(IMG_\d+)", re.I)


def file_sha1(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def abs_to_yolo(bbox_x, bbox_y, bbox_w, bbox_h, img_w, img_h):
    xc = (float(bbox_x) + float(bbox_w) / 2.0) / float(img_w)
    yc = (float(bbox_y) + float(bbox_h) / 2.0) / float(img_h)
    w = float(bbox_w) / float(img_w)
    h = float(bbox_h) / float(img_h)
    return clamp01(xc), clamp01(yc), clamp01(w), clamp01(h)


def scale_boxes(boxes, src_w, src_h, dst_w, dst_h):
    sx = dst_w / src_w
    sy = dst_h / src_h
    out = []
    for cls_id, x, y, w, h in boxes:
        nx, ny, nw, nh = abs_to_yolo(x * sx, y * sy, w * sx, h * sy, dst_w, dst_h)
        if nw > 0 and nh > 0:
            out.append((cls_id, nx, ny, nw, nh))
    return out


def load_mendeley_csv_index():
    index = defaultdict(list)
    for csv_path in MD_ROOT.rglob("*.csv"):
        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            label = r["label_name"].strip()
            if label not in MD_LABEL_MAP:
                continue
            cls_name = MD_LABEL_MAP[label]
            cls_id = CLASS_TO_ID[cls_name]
            key = (cls_name, r["image_name"].strip())
            index[key].append(
                (
                    cls_id,
                    float(r["bbox_x"]),
                    float(r["bbox_y"]),
                    float(r["bbox_width"]),
                    float(r["bbox_height"]),
                    float(r["image_width"]),
                    float(r["image_height"]),
                )
            )
    return index


def mendeley_class_from_dir(dirname: str):
    base = dirname.split("__", 1)[0]
    return MD_FOLDER_MAP.get(base)


def logical_stem(name: str):
    m = STEM_RE.search(name)
    return m.group(1) + ".jpeg" if m else None


def write_pair(stem: str, src_img: Path, label_text: str, seen_hash: set) -> bool:
    digest = file_sha1(src_img)
    if digest in seen_hash:
        return False
    seen_hash.add(digest)
    ext = src_img.suffix.lower()
    if ext == ".jpeg":
        ext = ".jpg"
    dst_img = OUT / "images" / f"{stem}{ext}"
    dst_lbl = OUT / "labels" / f"{stem}.txt"
    try:
        os.link(src_img, dst_img)
    except OSError:
        shutil.copy2(src_img, dst_img)
    dst_lbl.write_text(label_text)
    return True


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "images").mkdir(parents=True)
    (OUT / "labels").mkdir(parents=True)

    seen_hash: set = set()
    stats = Counter()
    csv_index = load_mendeley_csv_index()

    for split in ("train", "valid", "test"):
        img_dir = RF_ROOT / split / "images"
        lbl_dir = RF_ROOT / split / "labels"
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                stats["rf_missing_label"] += 1
                continue
            lines_out = []
            for line in lbl.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                old_id = int(float(parts[0]))
                new_id = RF_ID_TO_UNIFIED[old_id]
                lines_out.append(f"{new_id} {parts[1]} {parts[2]} {parts[3]} {parts[4]}\n")
                stats[f"box_{CLASS_NAMES[new_id]}"] += 1
            stem = f"rf_{split}_{img.stem}"
            if write_pair(stem, img, "".join(lines_out), seen_hash):
                stats["rf_kept"] += 1
            else:
                stats["rf_dedup"] += 1

    for folder in sorted(MD_ROOT.iterdir()):
        if not folder.is_dir() or folder.name.startswith("Presentation"):
            continue
        cls_name = mendeley_class_from_dir(folder.name)
        if not cls_name:
            continue
        cls_id = CLASS_TO_ID[cls_name]
        for img in sorted(folder.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                if img.suffix.lower() == ".heic":
                    stats["md_skip_heic"] += 1
                continue

            key_exact = (cls_name, img.name)
            logical = logical_stem(img.name)
            key_logical = (cls_name, logical) if logical else None

            boxes_abs = None
            if key_exact in csv_index:
                boxes_abs = csv_index[key_exact]
                stats["md_csv_exact"] += 1
            elif key_logical and key_logical in csv_index:
                boxes_abs = csv_index[key_logical]
                stats["md_csv_logical"] += 1
            else:
                stats["md_full_image"] += 1

            try:
                with Image.open(img) as im:
                    dst_w, dst_h = im.size
            except Exception:
                stats["md_bad_image"] += 1
                continue

            yolo_boxes = []
            if boxes_abs:
                csv_w, csv_h = boxes_abs[0][5], boxes_abs[0][6]
                raw = [(b[0], b[1], b[2], b[3], b[4]) for b in boxes_abs]
                if abs(csv_w - dst_w) < 1 and abs(csv_h - dst_h) < 1:
                    for cid, x, y, w, h in raw:
                        xc, yc, nw, nh = abs_to_yolo(x, y, w, h, dst_w, dst_h)
                        if nw > 0 and nh > 0:
                            yolo_boxes.append((cid, xc, yc, nw, nh))
                else:
                    yolo_boxes = scale_boxes(raw, csv_w, csv_h, dst_w, dst_h)
                    stats["md_scaled_box"] += 1

            if not yolo_boxes:
                yolo_boxes = [(cls_id, 0.5, 0.5, 1.0, 1.0)]

            label_text = "".join(
                f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n"
                for cid, xc, yc, w, h in yolo_boxes
            )
            for cid, *_ in yolo_boxes:
                stats[f"box_{CLASS_NAMES[cid]}"] += 1

            safe_folder = folder.name.replace(" ", "_")
            stem = f"md_{safe_folder}_{img.stem}"
            if write_pair(stem, img, label_text, seen_hash):
                stats["md_kept"] += 1
            else:
                stats["md_dedup"] += 1

    n_img = len(list((OUT / "images").iterdir()))
    n_lbl = len(list((OUT / "labels").iterdir()))

    (OUT / "data.yaml").write_text(
        f"path: {OUT}\n"
        f"train: images\n"
        f"val: images\n"
        f"test: images\n\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    (OUT / "README.md").write_text(
        "# Merged Maize Leaf Disease YOLO Dataset\n\n"
        "All samples are in a single `images/` + `labels/` pool (no train/val/test split).\n\n"
        "Sources:\n"
        "- `Maize-Leaf-disease-dataset-1` (Roboflow YOLO)\n"
        "- `sb4wwjs8bz` (Mendeley CSV bboxes → YOLO)\n\n"
        "Notes:\n"
        "- 7 unified classes\n"
        "- Unlabeled Mendeley images use full-image box `class 0.5 0.5 1.0 1.0`\n"
        "- Exact duplicates (SHA1) kept once; HEIC skipped\n"
    )

    print(f"images={n_img} labels={n_lbl}")
    print("stats:", dict(stats))
    print("output:", OUT)


if __name__ == "__main__":
    main()
