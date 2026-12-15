#!/usr/bin/env python3
"""SGS-Net full 8-row ablation (A0/A7 reused; A1–A6 trained)."""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/ultralytics")
os.environ.setdefault("PYTHONPATH", "/root/autodl-tmp/ultralytics")

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

DATA = "/root/autodl-tmp/maize-leaf-yolo-merged/data.yaml"
PROJECT = "/root/autodl-tmp/runs/ablation"
RESULTS = Path("/root/autodl-tmp/runs/ablation_results")
YAML_DIR = Path("/root/autodl-tmp/SGS-Net/ablation/yaml")
SEEDS = [0, 26, 42]

TRAIN_KW = dict(
    data=DATA,
    epochs=250,
    batch=16,
    imgsz=640,
    device=0,
    patience=60,
    workers=0,
    cache="ram",
    amp=True,
    optimizer="SGD",
    pretrained=False,
    exist_ok=True,
    plots=False,
    save=True,
    save_period=-1,
    verbose=True,
)

# Rows to train (A0/A7 filled from existing JSON later)
TRAIN_ROWS = [
    {"id": "A1", "tag": "a1_spd", "spd": True, "ghost": False, "simam": False, "yaml": YAML_DIR / "a1_spd.yaml"},
    {"id": "A2", "tag": "a2_ghost", "spd": False, "ghost": True, "simam": False, "yaml": YAML_DIR / "a2_ghost.yaml"},
    {"id": "A3", "tag": "a3_simam", "spd": False, "ghost": False, "simam": True, "yaml": YAML_DIR / "a3_simam.yaml"},
    {"id": "A4", "tag": "a4_spd_ghost", "spd": True, "ghost": True, "simam": False, "yaml": YAML_DIR / "a4_spd_ghost.yaml"},
    {"id": "A5", "tag": "a5_spd_simam", "spd": True, "ghost": False, "simam": True, "yaml": YAML_DIR / "a5_spd_simam.yaml"},
    {"id": "A6", "tag": "a6_ghost_simam", "spd": False, "ghost": True, "simam": True, "yaml": YAML_DIR / "a6_ghost_simam.yaml"},
]


def done_flag(tag: str, seed: int) -> Path:
    return RESULTS / f"{tag}_seed{seed}.DONE"


def seed_json(tag: str, seed: int) -> Path:
    return RESULTS / f"{tag}_seed{seed}.json"


def cleanup(rd: Path) -> None:
    w = rd / "weights"
    if not w.exists():
        return
    for p in w.iterdir():
        if p.name != "best.pt":
            try:
                p.unlink()
            except OSError:
                pass


def train_one(tag: str, yaml_path: Path, seed: int) -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    Path(PROJECT).mkdir(parents=True, exist_ok=True)
    name = f"{tag}_seed{seed}"
    rd = Path(PROJECT) / name
    best = rd / "weights" / "best.pt"
    out = seed_json(tag, seed)

    if done_flag(tag, seed).exists() and out.exists():
        print(f"[SKIP] {name}", flush=True)
        return json.loads(out.read_text())

    last = rd / "weights" / "last.pt"
    print(f"\n{'='*60}\n[TRAIN] {name}\n{'='*60}", flush=True)
    if last.exists():
        print(f"[RESUME] {name} from {last}", flush=True)
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(str(yaml_path))
        model.train(project=PROJECT, name=name, seed=seed, deterministic=True, **TRAIN_KW)
    cleanup(rd)
    if not best.exists():
        raise FileNotFoundError(best)

    model = YOLO(str(best))
    metrics = model.val(
        data=DATA, split="test", imgsz=640, batch=16, device=0, workers=0, plots=False, verbose=False
    )
    box = metrics.box
    speed = getattr(metrics, "speed", {}) or {}
    total_ms = (
        float(speed.get("preprocess", 0) or 0)
        + float(speed.get("inference", 0) or 0)
        + float(speed.get("postprocess", 0) or 0)
    )
    rec = {
        "tag": tag,
        "seed": seed,
        "precision": float(box.mp) * 100,
        "recall": float(box.mr) * 100,
        "map50": float(box.map50) * 100,
        "map50_95": float(box.map) * 100,
        "parameters": int(get_num_params(model.model)),
        "gflops": float(get_flops(model.model, imgsz=640)),
        "weights_mb": best.stat().st_size / (1024 * 1024),
        "fps": 1000.0 / total_ms if total_ms > 0 else float("nan"),
        "best_pt": str(best),
    }
    out.write_text(json.dumps(rec, indent=2))
    done_flag(tag, seed).write_text("ok\n")
    print(f"[DONE] {name}: P={rec['precision']:.2f} mAP50={rec['map50']:.2f}", flush=True)
    del model
    torch.cuda.empty_cache()
    return rec


def fmt_pm(vals, d=2):
    a = np.asarray(vals, float)
    return f"{a.mean():.{d}f}±{a.std(ddof=0):.{d}f}"


def load_baseline_yolo11n():
    recs = []
    for seed in SEEDS:
        p = Path(f"/root/autodl-tmp/runs/baseline_results/YOLOv11n_seed{seed}.json")
        recs.append(json.loads(p.read_text()))
    return recs


def load_sgs():
    recs = []
    for seed in SEEDS:
        p = Path(f"/root/autodl-tmp/runs/improve_results/improve_v1_seed{seed}.json")
        recs.append(json.loads(p.read_text()))
    return recs


def row_from_recs(name, spd, ghost, simam, recs):
    return {
        "name": name,
        "spd": spd,
        "ghost": ghost,
        "simam": simam,
        "P": fmt_pm([r["precision"] for r in recs]),
        "R": fmt_pm([r["recall"] for r in recs]),
        "mAP50": fmt_pm([r["map50"] for r in recs]),
        "mAP50_95": fmt_pm([r["map50_95"] for r in recs]),
        "weights_mb": float(np.mean([r["weights_mb"] for r in recs])),
        "parameters": int(np.median([r["parameters"] for r in recs])),
        "gflops": float(np.mean([r["gflops"] for r in recs])),
        "FPS": fmt_pm([r["fps"] for r in recs]),
    }


def aggregate():
    rows = [
        row_from_recs("YOLOv11n", False, False, False, load_baseline_yolo11n()),
    ]
    for meta in TRAIN_ROWS:
        recs = [json.loads(seed_json(meta["tag"], s).read_text()) for s in SEEDS]
        rows.append(row_from_recs(meta["id"], meta["spd"], meta["ghost"], meta["simam"], recs))
    rows.append(row_from_recs("SGS-Net", True, True, True, load_sgs()))
    write_table(rows)
    (RESULTS / "ablation_summary.json").write_text(json.dumps(rows, indent=2))


def write_table(rows):
    # Same metric columns as baseline_table.md; SPD/Ghost/SimAM kept for ablation.
    lines = [
        "# SGS-Net Ablation (test, seeds 0/26/42)",
        "",
        "| Model | SPD | Ghost | SimAM | P/% | R/% | mAP@50/% | mAP@50:95/% | Weights/MB | Parameters | GFLOPs | FPS |",
        "|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_lines = [
        "model,spd,ghost,simam,P,R,mAP50,mAP50_95,weights_mb,parameters,gflops,fps"
    ]
    for r in rows:
        mark = lambda b: "✓" if b else ""
        spd, ghost, simam = mark(r["spd"]), mark(r["ghost"]), mark(r["simam"])
        lines.append(
            f"| {r['name']} | {spd} | {ghost} | {simam} | "
            f"{r['P']} | {r['R']} | {r['mAP50']} | {r['mAP50_95']} | "
            f"{r['weights_mb']:.2f} | {r['parameters']:,} | {r['gflops']:.2f} | {r['FPS']} |"
        )
        csv_lines.append(
            f"{r['name']},{int(r['spd'])},{int(r['ghost'])},{int(r['simam'])},"
            f"{r['P']},{r['R']},{r['mAP50']},{r['mAP50_95']},"
            f"{r['weights_mb']:.2f},{r['parameters']},{r['gflops']:.2f},{r['FPS']}"
        )
    text = "\n".join(lines) + "\n"
    out1 = RESULTS / "ablation_table.md"
    out2 = Path("/root/autodl-tmp/SGS-Net/ablation/ablation_table.md")
    out1.write_text(text)
    out2.parent.mkdir(parents=True, exist_ok=True)
    out2.write_text(text)
    (RESULTS / "ablation_table.csv").write_text("\n".join(csv_lines) + "\n")
    print(text)

def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    log = RESULTS / "ablation.log"

    def slog(msg):
        print(msg, flush=True)
        with open(log, "a") as f:
            f.write(msg + "\n")

    for meta in TRAIN_ROWS:
        slog(f">>> {meta['id']} {meta['tag']}")
        try:
            for seed in SEEDS:
                train_one(meta["tag"], meta["yaml"], seed)
        except Exception as e:
            slog(f"[FAIL] {meta['id']}: {e}\n{traceback.format_exc()}")
            raise
    slog("All ablation trains done. Aggregating...")
    aggregate()
    slog("Wrote ablation_table.md")


if __name__ == "__main__":
    main()
