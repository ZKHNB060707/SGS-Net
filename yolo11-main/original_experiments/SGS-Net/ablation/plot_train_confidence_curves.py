#!/usr/bin/env python3
"""Reproduce the reference figure layout EXACTLY (only data changes).

Reference layout (from user figure):
  [ (a) | 2×4 model legend          ]
  [ 2×5 metric subplots             ]
  [ (b) | 2-row class legend        ]
  [ Precision-Conf | Recall-Conf    ]

Exports SVG/PDF/PNG/JPG @ 600 DPI.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT = Path("/root/autodl-tmp")
OUT = ROOT / "SGS-Net/ablation/train_curves"
FIG_DIR = OUT / "fig_600dpi"
DPI = 600
SEED = 42

# Colors aligned to reference palette (distinct, paper-style)
MODELS = [
    # name, csv, color, linestyle, marker, fill_marker
    ("SGS-Net", ROOT / f"runs/improve/improve_v1_seed{SEED}/results.csv", "#d62728", "-", "o", False),
    ("YOLOv10n", ROOT / f"runs/baseline/YOLOv10n_seed{SEED}/results.csv", "#2ca02c", "-.", "^", False),
    ("YOLOv11n", ROOT / f"runs/baseline/YOLOv11n_seed{SEED}/results.csv", "#ff7f0e", "-", "v", False),
    ("RT-DETR-l", ROOT / f"runs/baseline/RT-DETR-l_seed{SEED}/results.csv", "#7f7f7f", "-", "s", False),
    ("YOLOv5n", ROOT / f"runs/baseline/YOLOv5n_seed{SEED}/results.csv", "#1f77b4", "--", "s", False),
    ("YOLOv8n", ROOT / f"runs/baseline/YOLOv8n_seed{SEED}/results.csv", "#9467bd", ":", "D", False),
    ("YOLOv12n", ROOT / f"runs/baseline/YOLOv12n_seed{SEED}/results.csv", "#17becf", "-.", "D", True),
    ("RT-DETR-ResNet50", ROOT / f"runs/baseline/RT-DETR-ResNet50_seed{SEED}/results.csv", "#000000", ":", "o", True),
]

PANELS = [
    ("Train Box / GIoU Loss", "Loss", "train/box_loss", "train/giou_loss"),
    ("Train Cls Loss", "Loss", "train/cls_loss", "train/cls_loss"),
    ("Train DFL / L1 Loss", "Loss", "train/dfl_loss", "train/l1_loss"),
    ("Val Box / GIoU Loss", "Loss", "val/box_loss", "val/giou_loss"),
    ("Val Cls Loss", "Loss", "val/cls_loss", "val/cls_loss"),
    ("Val DFL / L1 Loss", "Loss", "val/dfl_loss", "val/l1_loss"),
    ("Precision", "Precision", "metrics/precision(B)", "metrics/precision(B)"),
    ("Recall", "Recall", "metrics/recall(B)", "metrics/recall(B)"),
    ("mAP@0.5", "mAP@0.5", "metrics/mAP50(B)", "metrics/mAP50(B)"),
    ("mAP@0.5:0.95", "mAP@0.5:0.95", "metrics/mAP50-95(B)", "metrics/mAP50-95(B)"),
]

CLASS_DISPLAY = [
    "Bacterial Leaf Streak",
    "Common Rust",
    "Corn Leaf Blight",
    "Eyespot",
    "Gray Leaf Spot",
    "Healthy",
    "Maize Streak Disease",
]
CLASS_COLORS = ["#1f77b4", "#e41a1c", "#4daf4a", "#ff7f00", "#984ea3", "#f781bf", "#a65628"]


def load_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def series(df: pd.DataFrame, yolo_col: str, rtdetr_col: str):
    col = yolo_col if yolo_col in df.columns else rtdetr_col
    if col not in df.columns:
        return None, None
    ep = df["epoch"].to_numpy(dtype=float)
    y = df[col].to_numpy(dtype=float).copy()
    med = float(np.nanmedian(y))
    if med > 0:
        y = np.where(y > max(20.0, 15.0 * med), np.nan, y)
    return ep, y


def line_kwargs(color, ls, mk, filled, every):
    return dict(
        color=color,
        linestyle=ls,
        marker=mk,
        markevery=every,
        markersize=4.2 if mk != "*" else 5.5,
        markerfacecolor=color if filled else "none",
        markeredgecolor=color,
        markeredgewidth=0.95,
        linewidth=1.3,
    )


def style_a_ax(ax):
    ax.set_facecolor("#efefef")
    ax.grid(True, color="white", linewidth=0.85, alpha=1.0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_color("#333333")
        ax.spines[s].set_linewidth(0.75)
    ax.tick_params(labelsize=6.5, length=2.2, width=0.55, pad=1.5)


def style_b_ax(ax):
    ax.set_facecolor("white")
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    # axis arrows (reference)
    ax.plot(1.0, 0.0, ">k", transform=ax.get_yaxis_transform(), clip_on=False, markersize=6)
    ax.plot(0.0, 1.0, "^k", transform=ax.get_xaxis_transform(), clip_on=False, markersize=6)
    ax.tick_params(labelsize=8, length=3, width=0.7)


def legend_row_major(handles, ncol: int):
    """Matplotlib packs legends column-major; reorder so visual order is row-major."""
    n = len(handles)
    nrow = (n + ncol - 1) // ncol
    out = []
    for c in range(ncol):
        for r in range(nrow):
            idx = r * ncol + c
            if idx < n:
                out.append(handles[idx])
    return out


def build_figure() -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "figure.dpi": 120,
        }
    )

    fig = plt.figure(figsize=(11.2, 8.6))
    gs = GridSpec(
        4,
        1,
        figure=fig,
        height_ratios=[0.38, 3.70, 0.36, 1.70],
        hspace=0.16,
        left=0.055,
        right=0.985,
        top=0.985,
        bottom=0.04,
    )

    # ========== Row 0: (a) LEFT of 2×4 model legend ==========
    ax_leg_a = fig.add_subplot(gs[0])
    ax_leg_a.axis("off")
    ax_leg_a.text(
        0.0,
        0.5,
        "(a)",
        transform=ax_leg_a.transAxes,
        fontsize=11,
        fontweight="bold",
        va="center",
        ha="left",
    )
    handles = []
    for name, _, color, ls, mk, filled in MODELS:
        handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linestyle=ls,
                marker=mk,
                markersize=5.0,
                markerfacecolor=color if filled else "none",
                markeredgecolor=color,
                markeredgewidth=1.0,
                linewidth=1.35,
                label=name,
            )
        )
    ax_leg_a.legend(
        handles=legend_row_major(handles, 4),
        loc="center",
        bbox_to_anchor=(0.52, 0.5),
        ncol=4,
        frameon=False,
        fontsize=8.0,
        columnspacing=1.15,
        handletextpad=0.28,
        handlelength=2.1,
        labelspacing=0.35,
    )

    # ========== Row 1: 2×5 metrics ==========
    gs_a = gs[1].subgridspec(2, 5, wspace=0.22, hspace=0.28)
    dfs = []
    for name, path, color, ls, mk, filled in MODELS:
        assert path.exists(), path
        dfs.append((name, load_df(path), color, ls, mk, filled))

    for i, (title, ylabel, yc, rc) in enumerate(PANELS):
        ax = fig.add_subplot(gs_a[i // 5, i % 5])
        for name, df, color, ls, mk, filled in dfs:
            ep, y = series(df, yc, rc)
            if ep is None:
                continue
            every = max(1, len(ep) // 12)
            ax.plot(ep, y, **line_kwargs(color, ls, mk, filled, every))
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=2)
        ax.set_xlabel("Epoch", fontsize=7.5, labelpad=1)
        ax.set_ylabel(ylabel, fontsize=7.5, labelpad=1)
        style_a_ax(ax)

    # ========== Row 2: (b) LEFT of class legend ==========
    ax_leg_b = fig.add_subplot(gs[2])
    ax_leg_b.axis("off")
    ax_leg_b.text(
        0.0,
        0.5,
        "(b)",
        transform=ax_leg_b.transAxes,
        fontsize=11,
        fontweight="bold",
        va="center",
        ha="left",
    )

    curves = np.load(OUT / "sgs_seed42_conf_curves.npz", allow_pickle=True)
    px = curves["px"]
    p_curve = curves["p_curve"]
    r_curve = curves["r_curve"]

    class_handles = [
        Line2D([0], [0], color=c, linewidth=1.35, label=lab)
        for lab, c in zip(CLASS_DISPLAY, CLASS_COLORS)
    ]
    class_handles.append(Line2D([0], [0], color="black", linewidth=2.5, label="All classes"))
    ax_leg_b.legend(
        handles=legend_row_major(class_handles, 4),
        loc="center",
        bbox_to_anchor=(0.52, 0.5),
        ncol=4,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.95,
        handletextpad=0.25,
        handlelength=1.6,
        labelspacing=0.30,
    )

    # ========== Row 3: P-Conf | R-Conf ==========
    gs_b = gs[3].subgridspec(1, 2, wspace=0.16)

    def draw_mc(ax, curve, ylabel, title):
        for i, c in enumerate(CLASS_COLORS):
            ax.plot(px, curve[i], color=c, linewidth=1.05, zorder=2)
        mean = curve.mean(0)
        ax.fill_between(px, 0.0, mean, color="#9e9e9e", alpha=0.40, zorder=0)
        ax.plot(px, mean, color="black", linewidth=2.4, zorder=3)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Confidence", fontsize=8.5, fontweight="bold", labelpad=2)
        ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold", labelpad=2)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=3)
        style_b_ax(ax)

    ax_p = fig.add_subplot(gs_b[0, 0])
    ax_r = fig.add_subplot(gs_b[0, 1])
    draw_mc(ax_p, p_curve, "Precision", "Precision-Confidence Curve")
    draw_mc(ax_r, r_curve, "Recall", "Recall-Confidence Curve")

    return fig


def export(fig: plt.Figure) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = FIG_DIR / "train_confidence_curves"
    tmp = FIG_DIR / "_tmp.png"
    kw = dict(dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none", pad_inches=0.04)
    fig.savefig(tmp, **kw)
    fig.savefig(f"{stem}.pdf", **kw)
    fig.savefig(f"{stem}.svg", **kw)
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    im.save(f"{stem}.png", format="PNG", dpi=(DPI, DPI))
    im.save(f"{stem}.jpg", format="JPEG", quality=95, dpi=(DPI, DPI), subsampling=0, optimize=True)
    tmp.unlink(missing_ok=True)
    for ext in ("png", "jpg", "pdf", "svg"):
        p = Path(f"{stem}.{ext}")
        print(f"  {p.name}  {p.stat().st_size/1e6:.1f}MB", flush=True)


def main():
    print("[build] reference layout", flush=True)
    fig = build_figure()
    print(f"[export] {FIG_DIR}", flush=True)
    export(fig)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
