#!/usr/bin/env python3
"""Export Grad-CAM + detect_compare grids to SVG/PDF/PNG/JPG at 600 DPI."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path("/root/autodl-tmp/SGS-Net/ablation")
DPI = 600

JOBS = [
    {
        "src": ROOT / "gradcam/ablation_gradcam_grid.png",
        "out_dir": ROOT / "gradcam/fig_600dpi",
        "stem": "ablation_gradcam_grid",
    },
    {
        "src": ROOT / "detect_compare/detect_compare_grid.png",
        "out_dir": ROOT / "detect_compare/fig_600dpi",
        "stem": "detect_compare_grid",
    },
]


def export_one(src: Path, out_dir: Path, stem: str) -> None:
    assert src.exists(), src
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    w, h = im.size
    print(f"[export] {src.name} → {out_dir}/ ({w}x{h}px @ {DPI}dpi ≈ {w/DPI:.2f}×{h/DPI:.2f} in)", flush=True)

    png_path = out_dir / f"{stem}.png"
    jpg_path = out_dir / f"{stem}.jpg"
    pdf_path = out_dir / f"{stem}.pdf"
    svg_path = out_dir / f"{stem}.svg"

    im.save(png_path, format="PNG", dpi=(DPI, DPI))
    print(f"  PNG {png_path}", flush=True)

    im.save(jpg_path, format="JPEG", quality=95, dpi=(DPI, DPI), subsampling=0, optimize=True)
    print(f"  JPG {jpg_path}", flush=True)

    # Vector containers with embedded raster at exact 600 DPI page size
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.asarray(im))
    ax.set_axis_off()
    fig.savefig(pdf_path, format="pdf", dpi=DPI, bbox_inches=None, pad_inches=0)
    print(f"  PDF {pdf_path}", flush=True)
    fig.savefig(svg_path, format="svg", dpi=DPI, bbox_inches=None, pad_inches=0)
    print(f"  SVG {svg_path}", flush=True)
    plt.close(fig)


def main():
    for job in JOBS:
        export_one(job["src"], job["out_dir"], job["stem"])
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
