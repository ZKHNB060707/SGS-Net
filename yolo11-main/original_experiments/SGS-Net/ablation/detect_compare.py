#!/usr/bin/env python3
"""Detection comparison figure (paper-style).

Layout (transposed):
  rows    = one representative image per class
  columns = Initial image + baseline detectors + SGS-Net

Outputs per-model folders under detect_compare/by_row/ for manual assembly,
plus an assembled grid PNG/JPG.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/root/autodl-tmp/ultralytics")
from ultralytics import YOLO

ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "SGS-Net/ablation/detect_compare"
BY_ROW = OUT / "by_row"

CLASS_NAMES = [
    "bacterial_leaf_streak",
    "common_rust",
    "corn_leaf_blight",
    "eyespot",
    "gray_leaf_spot",
    "healthy",
    "maize_streak_disease",
]
COL_LABELS = [
    "BLS",
    "Common Rust",
    "Leaf Blight",
    "Eyespot",
    "Gray Leaf Spot",
    "Healthy",
    "Maize Streak",
]
# Short names drawn on boxes (reference style)
BOX_NAMES = [
    "BLS",
    "C.Rust",
    "Blight",
    "Eyespot",
    "GLS",
    "Healthy",
    "Streak",
]

# Distinct BGR colors per class (readable on leaf photos)
CLASS_COLORS = [
    (255, 128, 0),    # BLS - blue-ish orange in BGR... use vivid set
    (0, 0, 255),      # Common Rust - red
    (0, 165, 255),    # Leaf Blight - orange
    (255, 0, 255),    # Eyespot - magenta
    (0, 255, 255),    # GLS - yellow
    (0, 200, 0),      # Healthy - green
    (255, 0, 0),      # Maize Streak - blue
]

# Rows: Initial + models (seed42), ending with SGS-Net — mirrors reference structure
MODELS = [
    ("00_Initial", None),
    ("01_YOLOv11n", ROOT / "runs/baseline/YOLOv11n_seed42/weights/best.pt"),
    ("02_YOLOv5n", ROOT / "runs/baseline/YOLOv5n_seed42/weights/best.pt"),
    ("03_YOLOv8n", ROOT / "runs/baseline/YOLOv8n_seed42/weights/best.pt"),
    ("04_YOLOv12n", ROOT / "runs/baseline/YOLOv12n_seed42/weights/best.pt"),
    ("05_RT-DETR-x", ROOT / "runs/baseline/RT-DETR-x_seed42/weights/best.pt"),
    ("06_RT-DETR-ResNet50", ROOT / "runs/baseline/RT-DETR-ResNet50_seed42/weights/best.pt"),
    ("07_RT-DETR-ResNet101", ROOT / "runs/baseline/RT-DETR-ResNet101_seed42/weights/best.pt"),
    ("08_SGS-Net", ROOT / "SGS-Net/weights/SGS-Net_seed42.pt"),
]

CONF = 0.15
IMGSZ = 640
CELL = 320
LEFT = 200          # class-name column (rows)
TOP = 72            # model-name header (columns)
GAP = 4
MARGIN = 12
IOU = 0.50
FONT_DIR = OUT / "fonts"
FONT_COL = 22       # column header (model names)
FONT_ROW = 22       # row label (class names)


def load_picks() -> dict[int, Path]:
    # Prefer detect_compare picks (multi-box / smaller objects); fallback to Grad-CAM list.
    for p in (
        OUT / "selected_images.json",
        ROOT / "SGS-Net/ablation/gradcam/selected_images.json",
    ):
        if p.exists():
            meta = json.loads(p.read_text())
            break
    else:
        raise FileNotFoundError("selected_images.json")
    picks = {}
    for i, name in enumerate(CLASS_NAMES):
        path = Path(meta[name]["path"])
        assert path.exists(), path
        picks[i] = path
    return picks


def letterbox_square_bgr(bgr: np.ndarray, size: int, pad_color=(114, 114, 114)):
    """Fit entire image into size×size (no crop). Returns canvas and affine (scale, x0, y0, nh, nw)."""
    h, w = bgr.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad_color, dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = im
    return canvas, (scale, x0, y0, nh, nw, h, w)


def yolo_label_path(img_path: Path) -> Path:
    """Map .../images/<split>/file.jpg → .../labels/<split>/file.txt"""
    parts = list(img_path.parts)
    try:
        i = parts.index("images")
        parts[i] = "labels"
    except ValueError:
        pass
    return Path(*parts).with_suffix(".txt")


def load_gt_xyxy_on_square(img_path: Path, size: int = CELL):
    """Load YOLO GT and map to letterboxed square xyxy."""
    bgr = cv2.imread(str(img_path))
    assert bgr is not None, img_path
    sq, (scale, x0, y0, nh, nw, h0, w0) = letterbox_square_bgr(bgr, size)
    lbl = yolo_label_path(img_path)
    boxes, clss, confs = [], [], []
    if lbl.exists():
        for line in lbl.read_text().strip().splitlines():
            if not line.strip():
                continue
            p = line.split()
            cls_i = int(p[0])
            cx, cy, bw, bh = map(float, p[1:5])
            # original pixel xyxy
            x1 = (cx - bw / 2) * w0
            y1 = (cy - bh / 2) * h0
            x2 = (cx + bw / 2) * w0
            y2 = (cy + bh / 2) * h0
            # map into letterboxed square
            boxes.append([x1 * scale + x0, y1 * scale + y0, x2 * scale + x0, y2 * scale + y0])
            clss.append(cls_i)
            confs.append(None)  # GT: class name only
    return sq, np.asarray(boxes, dtype=np.float32) if boxes else None, clss, confs


def annotate(square_bgr: np.ndarray, boxes_xyxy, clss, confs) -> np.ndarray:
    img = square_bgr.copy()
    h, w = img.shape[:2]
    thickness = 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    for xyxy, cls_i, conf in zip(boxes_xyxy, clss, confs):
        cls_i = int(cls_i)
        color = CLASS_COLORS[cls_i % len(CLASS_COLORS)]
        x1, y1, x2, y2 = map(int, xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        if conf is None:
            label = BOX_NAMES[cls_i]
        else:
            label = f"{BOX_NAMES[cls_i]} {float(conf):.2f}"
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
        ty = y1 - 4
        if ty - th < 0:
            ty = min(h - 2, y1 + th + 4)
        x1b = min(x1, w - tw - 6)
        cv2.rectangle(img, (x1b, ty - th - 3), (x1b + tw + 4, ty + 2), color, -1)
        cv2.putText(img, label, (x1b + 2, ty - 1), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def predict_square(model: YOLO, bgr: np.ndarray, cell: int = CELL):
    """Predict on letterboxed square so the full scene (many small boxes) is kept."""
    sq, _ = letterbox_square_bgr(bgr, cell)
    r = model.predict(sq, conf=CONF, iou=IOU, imgsz=IMGSZ, verbose=False, save=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return sq, None
    xyxy = r.boxes.xyxy.cpu().numpy()
    clss = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()
    return annotate(sq, xyxy, clss, confs), r


def load_font(size: int, bold: bool = True):
    """Times New Roman (paper-style); fallback to Liberation Serif / DejaVu."""
    names = (
        ["Times New Roman Bold.ttf", "Times New Roman.ttf"]
        if bold
        else ["Times New Roman.ttf", "Times New Roman Bold.ttf"]
    )
    candidates = [FONT_DIR / n for n in names] + [
        Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
    ]
    for p in candidates:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def model_display_name(row_name: str) -> str:
    label = row_name.split("_", 1)[1].replace("_", " ")
    if label == "Initial":
        return "Initial image"
    return label


def wrap_label(label: str, font, max_w: int) -> list[str]:
    bb = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), label, font=font)
    if bb[2] - bb[0] <= max_w or " " not in label:
        return [label]
    # Prefer wrapping at hyphen for RT-DETR-* names
    if "-" in label and " " not in label:
        # e.g. keep as one line; shrink handled by caller
        return [label]
    parts = label.replace("-", "- ").split()
    mid = max(1, len(parts) // 2)
    return [" ".join(parts[:mid]), " ".join(parts[mid:])]


def assemble_grid(by_row: Path) -> Path:
    """Transpose layout: rows = classes, columns = models."""
    n_rows, n_cols = len(CLASS_NAMES), len(MODELS)
    W = MARGIN + LEFT + n_cols * CELL + (n_cols - 1) * GAP + MARGIN
    H = MARGIN + TOP + n_rows * CELL + (n_rows - 1) * GAP + MARGIN
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_col, font_row = load_font(FONT_COL, bold=True), load_font(FONT_ROW, bold=True)
    line_h = FONT_COL + 4

    # Column headers = model names
    for j, (row_name, _) in enumerate(MODELS):
        lab = model_display_name(row_name)
        x0 = MARGIN + LEFT + j * (CELL + GAP)
        lines = wrap_label(lab, font_col, CELL - 8)
        # force 2-line for long RT-DETR names
        if lab.startswith("RT-DETR") and " " in lab:
            a, b = lab.split(" ", 1)
            lines = [a, b]
        elif lab == "Initial image":
            lines = ["Initial", "image"]
        total_h = line_h * len(lines)
        yy = MARGIN + max(4, (TOP - total_h) // 2)
        for t in lines:
            bb = draw.textbbox((0, 0), t, font=font_col)
            tw = bb[2] - bb[0]
            draw.text((x0 + (CELL - tw) // 2, yy), t, fill=(20, 20, 20), font=font_col)
            yy += line_h

    # Rows = classes; cells from by_row/<model>/<class>.jpg
    for i, col in enumerate(COL_LABELS):
        y0 = MARGIN + TOP + i * (CELL + GAP)
        lines = wrap_label(col, font_row, LEFT - 10)
        if col == "Gray Leaf Spot":
            lines = ["Gray Leaf", "Spot"]
        elif col == "Common Rust":
            lines = ["Common", "Rust"]
        elif col == "Leaf Blight":
            lines = ["Leaf", "Blight"]
        elif col == "Maize Streak":
            lines = ["Maize", "Streak"]
        total_h = line_h * len(lines)
        yy = y0 + (CELL - total_h) // 2
        for t in lines:
            bb = draw.textbbox((0, 0), t, font=font_row)
            tw = bb[2] - bb[0]
            draw.text((MARGIN + (LEFT - tw) // 2, yy), t, fill=(20, 20, 20), font=font_row)
            yy += line_h

        class_file = f"{i+1:02d}_{col.replace(' ', '_')}.jpg"
        for j, (model_name, _) in enumerate(MODELS):
            p = by_row / model_name / class_file
            im = Image.open(p).convert("RGB")
            canvas.paste(im, (MARGIN + LEFT + j * (CELL + GAP), y0))

    draw.rectangle([2, 2, W - 3, H - 3], outline=(70, 130, 180), width=2)

    out_png = OUT / "detect_compare_grid.png"
    out_jpg = OUT / "detect_compare_grid.jpg"
    canvas.save(out_png)
    canvas.save(out_jpg, quality=95)
    print(f"[grid] {out_png} ({W}x{H})", flush=True)
    return out_png


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if BY_ROW.exists():
        import shutil

        shutil.rmtree(BY_ROW)
    BY_ROW.mkdir(parents=True)

    picks = load_picks()
    for _, w in MODELS:
        if w is not None:
            assert w.exists(), w

    # Initial image: letterbox + GT boxes (class name only, no conf)
    initials = {}
    for i, p in picks.items():
        sq, boxes, clss, confs = load_gt_xyxy_on_square(p, CELL)
        initials[i] = annotate(sq, boxes, clss, confs) if boxes is not None else sq

    for row_name, wpath in MODELS:
        row_dir = BY_ROW / row_name
        row_dir.mkdir()
        print(f"\n=== {row_name} ===", flush=True)
        model = None
        if wpath is not None:
            model = YOLO(str(wpath))
            model.to("cuda")
            model.model.eval()

        for j, (cid, col) in enumerate(zip(range(len(CLASS_NAMES)), COL_LABELS)):
            out_name = f"{j+1:02d}_{col.replace(' ', '_')}.jpg"
            out_path = row_dir / out_name
            bgr = cv2.imread(str(picks[cid]))
            if model is None:
                vis = initials[cid]
            else:
                vis, _ = predict_square(model, bgr, CELL)
            cv2.imwrite(str(out_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            print(f"  {out_name}", flush=True)

        if model is not None:
            del model
            torch.cuda.empty_cache()

    assemble_grid(BY_ROW)
    # README for assembly order
    (OUT / "README.txt").write_text(
        "Grid layout: rows = classes, columns = models (Times New Roman).\n"
        "Folder layout (by_row = one folder per model):\n"
        + "\n".join(f"  {n}" for n, _ in MODELS)
        + "\n\nInside each folder, class images:\n"
        + "\n".join(f"  {i+1:02d}_{c.replace(' ', '_')}.jpg" for i, c in enumerate(COL_LABELS))
        + "\n"
    )
    print(f"[done] folders → {BY_ROW}", flush=True)


if __name__ == "__main__":
    main()
