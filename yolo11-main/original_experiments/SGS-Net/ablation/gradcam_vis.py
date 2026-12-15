#!/usr/bin/env python3
"""Full-ablation Grad-CAM following Selvaraju et al., arXiv:1610.02391v4.

Paper Sec. 3:
  α_k^c = (1/Z) Σ_i Σ_j  ∂y^c / ∂A^k_ij
  L^c_Grad-CAM = ReLU( Σ_k α_k^c A^k )
then bilinear upsample → normalize → JET colormap → 0.5 overlay
(pytorch-grad-cam ``show_cam_on_image`` / paper Fig. 1).

YOLO: y^c = max class-c score.
  TARGET=sppf   → A^k = SPPF features (backbone)
  TARGET=detect → A^k = Detect inputs P3/P4/P5 (multi-scale average)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/root/autodl-tmp/ultralytics")
from ultralytics import YOLO

ROOT = Path("/root/autodl-tmp")
DATA = ROOT / "maize-leaf-yolo-merged"
IMG_DIR = DATA / "images/test"
LBL_DIR = DATA / "labels/test"
OUT_DIR = ROOT / "SGS-Net/ablation/gradcam"

# "sppf" | "detect"  — final paper figure uses Detect inputs (P3/P4/P5)
TARGET = "detect"

CLASS_NAMES = [
    "bacterial_leaf_streak",
    "common_rust",
    "corn_leaf_blight",
    "eyespot",
    "gray_leaf_spot",
    "healthy",
    "maize_streak_disease",
]
ROW_LABELS = [
    "BLS",
    "Common Rust",
    "Leaf Blight",
    "Eyespot",
    "Gray Leaf Spot",
    "Healthy",
    "Maize Streak",
]

MODELS = [
    ("YOLOv11n", ROOT / "runs/baseline/YOLOv11n_seed42/weights/best.pt"),
    ("SPD", ROOT / "runs/ablation/a1_spd_seed42/weights/best.pt"),
    ("Ghost", ROOT / "runs/ablation/a2_ghost_seed42/weights/best.pt"),
    ("SimAM", ROOT / "runs/ablation/a3_simam_seed42/weights/best.pt"),
    ("SPD+Ghost", ROOT / "runs/ablation/a4_spd_ghost_seed42/weights/best.pt"),
    ("SPD+SimAM", ROOT / "runs/ablation/a5_spd_simam_seed42/weights/best.pt"),
    ("Ghost+SimAM", ROOT / "runs/ablation/a6_ghost_simam_seed42/weights/best.pt"),
    ("SGS-Net", ROOT / "runs/improve/improve_v1_seed42/weights/best.pt"),
]
# Column headers: progressive add → +A / +A\n+B
COL_HEADER_LINES = [
    ["YOLOv11n"],
    ["+SPD"],
    ["+Ghost"],
    ["+SimAM"],
    ["+SPD", "+Ghost"],
    ["+SPD", "+SimAM"],
    ["+Ghost", "+SimAM"],
    ["SGS-Net"],
]

IMGSZ = 640
CELL = 300
LEFT = 220
TOP = 96
GAP = 3
MARGIN = 12
FONT_COL = 28
FONT_ROW = 28


def pick_representatives() -> dict[int, Path]:
    # Prefer the same photos as detect_compare; fallback to local Grad-CAM list.
    for prev in (
        ROOT / "SGS-Net/ablation/detect_compare/selected_images.json",
        OUT_DIR / "selected_images.json",
    ):
        if prev.exists():
            meta = json.loads(prev.read_text())
            break
    else:
        raise FileNotFoundError("selected_images.json")
    picks = {}
    ser = {}
    for cid, cname in enumerate(CLASS_NAMES):
        path = Path(meta[cname]["path"])
        assert path.exists(), path
        picks[cid] = path
        ser[cname] = {"path": str(path), "source": str(prev)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "selected_images.json").write_text(json.dumps(ser, indent=2))
    print(f"[pick] reuse {prev}", flush=True)
    return picks


def find_sppf(model: torch.nn.Module):
    for m in model.model:
        if type(m).__name__ == "SPPF":
            return m
    raise RuntimeError("SPPF layer not found")


def find_detect(model: torch.nn.Module):
    for m in model.model:
        if type(m).__name__ == "Detect":
            return m
    raise RuntimeError("Detect layer not found")


def paper_gradcam(activations: torch.Tensor, grads: torch.Tensor) -> torch.Tensor:
    weights = grads.float().mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * activations.float()).sum(0))
    cam = cam - cam.min()
    return cam / cam.max().clamp(min=1e-8)


def show_cam_on_image(rgb_uint8: np.ndarray, cam01: np.ndarray, image_weight: float = 0.5) -> np.ndarray:
    img = np.float32(rgb_uint8) / 255.0
    heatmap = cv2.applyColorMap(np.uint8(255 * cam01), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = (1.0 - image_weight) * heatmap + image_weight * img
    overlay = overlay / max(float(overlay.max()), 1e-8)
    return np.uint8(255 * overlay)


def gradcam_overlay(model: YOLO, bgr: np.ndarray, cls_id: int, target: str = TARGET) -> np.ndarray:
    device = next(model.model.parameters()).device
    rgb = cv2.cvtColor(cv2.resize(bgr, (IMGSZ, IMGSZ), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float()[None] / 255.0
    x = x.to(device).requires_grad_(True)

    store: dict = {}
    handles = []

    if target == "sppf":
        layer = find_sppf(model.model)

        def fhook(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            store["A"] = t
            t.retain_grad()

        handles.append(layer.register_forward_hook(fhook))
    elif target == "detect":
        # Grad-CAM on the three neck feature maps entering Detect (P3/P4/P5)
        layer = find_detect(model.model)

        def fhook(_m, inp, _out):
            feats = inp[0]
            store["feats"] = list(feats)
            for t in store["feats"]:
                t.retain_grad()

        handles.append(layer.register_forward_hook(fhook))
    else:
        raise ValueError(target)

    model.model.eval()
    try:
        with torch.enable_grad(), torch.inference_mode(False):
            preds = model.model(x)
            raw = preds[1] if isinstance(preds, tuple) else preds
            y_c = raw["scores"][0, cls_id].max()
            model.model.zero_grad(set_to_none=True)
            y_c.backward()

        cams = []
        if target == "sppf":
            A = store["A"]
            if A.grad is None:
                raise RuntimeError("No gradients on SPPF activations")
            cams.append(paper_gradcam(A[0], A.grad[0]))
        else:
            for t in store["feats"]:
                if t.grad is None or float(t.grad.abs().sum()) < 1e-12:
                    continue
                cams.append(paper_gradcam(t[0], t.grad[0]))
            if not cams:
                raise RuntimeError("No gradients on Detect input features")

        up = []
        for cam in cams:
            u = F.interpolate(cam[None, None], size=(IMGSZ, IMGSZ), mode="bilinear", align_corners=False)
            up.append(u[0, 0])
        cam = torch.stack(up, 0).mean(0).detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() + 1e-8)
    finally:
        for h in handles:
            h.remove()

    return show_cam_on_image(rgb, cam, image_weight=0.5)


def cover_square(rgb: np.ndarray, size: int) -> Image.Image:
    h, w = rgb.shape[:2]
    scale = size / min(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    im = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    y0 = max(0, (nh - size) // 2)
    x0 = max(0, (nw - size) // 2)
    crop = im[y0 : y0 + size, x0 : x0 + size]
    if crop.shape[0] != size or crop.shape[1] != size:
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[: crop.shape[0], : crop.shape[1]] = crop
        crop = canvas
    return Image.fromarray(crop)


def load_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    font_dir = ROOT / "SGS-Net/ablation/detect_compare/fonts"
    names = (
        ["Times New Roman Bold.ttf", "Times New Roman.ttf"]
        if bold
        else ["Times New Roman.ttf", "Times New Roman Bold.ttf"]
    )
    for p in [font_dir / n for n in names] + [
        Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
    ]:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def make_grid(picks: dict[int, Path], reuse_cells: bool = False) -> Path:
    n_rows, n_cols = len(CLASS_NAMES), len(MODELS)
    W = MARGIN + LEFT + n_cols * CELL + (n_cols - 1) * GAP + MARGIN
    H = MARGIN + TOP + n_rows * CELL + (n_rows - 1) * GAP + MARGIN
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_col = load_font(FONT_COL)
    font_row = load_font(FONT_ROW)
    line_h = FONT_COL + 6

    for j, lines in enumerate(COL_HEADER_LINES):
        x0 = MARGIN + LEFT + j * (CELL + GAP)
        total_h = line_h * len(lines)
        y = MARGIN + max(2, (TOP - total_h) // 2)
        for t in lines:
            bbox = draw.textbbox((0, 0), t, font=font_col)
            tw = bbox[2] - bbox[0]
            draw.text((x0 + (CELL - tw) // 2, y), t, fill=(20, 20, 20), font=font_col)
            y += line_h

    cells_dir = OUT_DIR / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)

    for j, (mname, wpath) in enumerate(MODELS):
        print(f"\n=== {mname} ===", flush=True)
        yolo = None
        if not reuse_cells:
            yolo = YOLO(str(wpath))
            yolo.to("cuda")
            yolo.model.eval()
        for i, cname in enumerate(CLASS_NAMES):
            tag = mname.replace("+", "_").replace(" ", "")
            cell_path = cells_dir / f"{cname}__{tag}.jpg"
            if reuse_cells and cell_path.exists():
                cell_im = Image.open(cell_path).convert("RGB")
            else:
                img_path = picks[i]
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    raise FileNotFoundError(img_path)
                print(f"  [cam] {ROW_LABELS[i]}", flush=True)
                rgb = gradcam_overlay(yolo, bgr, cls_id=i, target=TARGET)
                cell_im = cover_square(rgb, CELL)
                cell_im.save(cell_path, quality=92)
            x0 = MARGIN + LEFT + j * (CELL + GAP)
            y0 = MARGIN + TOP + i * (CELL + GAP)
            canvas.paste(cell_im, (x0, y0))
        if yolo is not None:
            del yolo
            torch.cuda.empty_cache()

    for i, label in enumerate(ROW_LABELS):
        y0 = MARGIN + TOP + i * (CELL + GAP)
        if label == "Gray Leaf Spot":
            lines = ["Gray Leaf", "Spot"]
        elif label == "Common Rust":
            lines = ["Common", "Rust"]
        elif label == "Leaf Blight":
            lines = ["Leaf", "Blight"]
        elif label == "Maize Streak":
            lines = ["Maize", "Streak"]
        else:
            lines = [label]
        total_h = line_h * len(lines)
        yy = y0 + (CELL - total_h) // 2
        for t in lines:
            bbox = draw.textbbox((0, 0), t, font=font_row)
            tw = bbox[2] - bbox[0]
            draw.text((MARGIN + (LEFT - tw) // 2, yy), t, fill=(20, 20, 20), font=font_row)
            yy += line_h

    out_png = OUT_DIR / "ablation_gradcam_grid.png"
    out_jpg = OUT_DIR / "ablation_gradcam_grid.jpg"
    canvas.save(out_png)
    canvas.save(out_jpg, quality=95)
    print(f"[done] target={TARGET} → {out_png}  ({W}x{H})", flush=True)
    return out_png


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for _, w in MODELS:
        assert w.exists(), w
    picks = pick_representatives()
    reuse = "--reuse-cells" in sys.argv
    make_grid(picks, reuse_cells=reuse)


if __name__ == "__main__":
    main()
