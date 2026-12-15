#!/usr/bin/env python3
"""Multi-seed YOLO11n improve supervisor (skill gates on test P / mAP50 / params)."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/ultralytics")
os.environ.setdefault("PYTHONPATH", "/root/autodl-tmp/ultralytics")

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

DATA = "/root/autodl-tmp/maize-leaf-yolo-merged/data.yaml"
PROJECT = "/root/autodl-tmp/runs/improve"
RESULTS = Path("/root/autodl-tmp/runs/improve_results")
SEEDS = [0, 26, 42]

# Frozen YOLOv11n baseline (test mean over seeds)
TARGET_P = 77.24619795022609
TARGET_MAP50 = 75.86069914770538
BASELINE_PARAMS = 2583517  # from baseline_table.md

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

# Ordered combos to try until gates pass
VERSIONS = [
    {
        "ver": "v1",
        "yaml": "/root/autodl-tmp/improve/yolo11n_improve_v1.yaml",
        "modules": ["SPDConv", "C3k2_Ghost", "C2PSA_SimAM"],
        "name_hint": "SGS-Net",
        "full_name": "SPD–Ghost–SimAM Network",
    },
    {
        "ver": "v2",
        "yaml": "/root/autodl-tmp/improve/yolo11n_improve_v2.yaml",
        "modules": ["HWD", "C3k2_PConv", "C2PSA_SimAM"],
        "name_hint": "HPS-Net",
        "full_name": "HWD–PConv–SimAM Network",
    },
    {
        "ver": "v3",
        "yaml": "/root/autodl-tmp/improve/yolo11n_improve_v3.yaml",
        "modules": ["GhostConv", "C3k2_PConv", "C2PSA_SimAM"],
        "name_hint": "GPS-Net",
        "full_name": "Ghost–PConv–SimAM Network",
    },
    {
        "ver": "v4",
        "yaml": "/root/autodl-tmp/improve/yolo11n_improve_v4.yaml",
        "modules": ["SPDConv", "C3k2_PConv", "C2PSA_SimAM"],
        "name_hint": "SPS-Net",
        "full_name": "SPD–PConv–SimAM Network",
    },
    {
        "ver": "v5",
        "yaml": "/root/autodl-tmp/improve/yolo11n_improve_v5.yaml",
        "modules": ["HWD", "C3k2_Ghost", "C2PSA_SimAM"],
        "name_hint": "HGS-Net",
        "full_name": "HWD–Ghost–SimAM Network",
    },
]


def run_dir(ver: str, seed: int) -> Path:
    return Path(PROJECT) / f"improve_{ver}_seed{seed}"


def done_flag(ver: str, seed: int) -> Path:
    return RESULTS / f"improve_{ver}_seed{seed}.DONE"


def seed_json(ver: str, seed: int) -> Path:
    return RESULTS / f"improve_{ver}_seed{seed}.json"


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


def param_gate(yaml_path: str) -> int:
    m = YOLO(yaml_path)
    # Match training nc=7
    m.model.nc = 7
    n = int(get_num_params(m.model))
    # Rebuild with data to get exact nc wiring like train
    m2 = YOLO(yaml_path)
    # quick override via train would change; instead parse with dummy
    del m
    torch.cuda.empty_cache()
    # Count after forcing yaml nc — Ultralytics overrides nc on train; approximate with building DetectionModel
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import YAML

    cfg = YAML.load(yaml_path)
    cfg["nc"] = 7
    dm = DetectionModel(cfg, ch=3, nc=7, verbose=False)
    n = int(get_num_params(dm))
    del dm, m2
    torch.cuda.empty_cache()
    return n


def smoke_forward(yaml_path: str) -> None:
    m = YOLO(yaml_path)
    m.model.train()
    x = torch.zeros(1, 3, 640, 640)
    # move to cpu smoke
    m.model.cpu()(x)
    del m


def train_seed(ver: str, yaml_path: str, seed: int) -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    Path(PROJECT).mkdir(parents=True, exist_ok=True)
    name = f"improve_{ver}_seed{seed}"
    rd = run_dir(ver, seed)
    best = rd / "weights" / "best.pt"
    out = seed_json(ver, seed)

    if done_flag(ver, seed).exists() and out.exists():
        print(f"[SKIP] {name} already DONE", flush=True)
        return json.loads(out.read_text())

    print(f"\n{'='*60}\n[TRAIN] {name}\n{'='*60}", flush=True)
    model = YOLO(yaml_path)
    model.train(project=PROJECT, name=name, seed=seed, deterministic=True, **TRAIN_KW)
    cleanup(rd)
    if not best.exists():
        raise FileNotFoundError(best)

    model = YOLO(str(best))
    metrics = model.val(
        data=DATA, split="test", imgsz=640, batch=16, device=0, workers=0, plots=False, verbose=False
    )
    n_params = int(get_num_params(model.model))
    gflops = float(get_flops(model.model, imgsz=640))
    box = metrics.box
    speed = getattr(metrics, "speed", {}) or {}
    total_ms = float(speed.get("preprocess", 0) or 0) + float(speed.get("inference", 0) or 0) + float(
        speed.get("postprocess", 0) or 0
    )
    fps = 1000.0 / total_ms if total_ms > 0 else float("nan")
    rec = {
        "ver": ver,
        "seed": seed,
        "precision": float(box.mp) * 100,
        "recall": float(box.mr) * 100,
        "map50": float(box.map50) * 100,
        "map50_95": float(box.map) * 100,
        "parameters": n_params,
        "gflops": gflops,
        "weights_mb": best.stat().st_size / (1024 * 1024),
        "fps": fps,
        "best_pt": str(best),
    }
    out.write_text(json.dumps(rec, indent=2))
    done_flag(ver, seed).write_text("ok\n")
    print(
        f"[DONE] {name}: P={rec['precision']:.2f} mAP50={rec['map50']:.2f} params={rec['parameters']}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return rec


def summarize(ver: str, meta: dict, recs: list) -> dict:
    summary = {
        "ver": ver,
        "modules": meta["modules"],
        "name_hint": meta["name_hint"],
        "full_name": meta["full_name"],
        "mean_P": float(np.mean([r["precision"] for r in recs])),
        "std_P": float(np.std([r["precision"] for r in recs])),
        "mean_mAP50": float(np.mean([r["map50"] for r in recs])),
        "std_mAP50": float(np.std([r["map50"] for r in recs])),
        "mean_mAP50_95": float(np.mean([r["map50_95"] for r in recs])),
        "mean_R": float(np.mean([r["recall"] for r in recs])),
        "parameters": int(np.median([r["parameters"] for r in recs])),
        "gflops": float(np.mean([r["gflops"] for r in recs])),
        "weights_mb": float(np.mean([r["weights_mb"] for r in recs])),
        "fps": float(np.mean([r["fps"] for r in recs])),
        "TARGET_P": TARGET_P,
        "TARGET_MAP50": TARGET_MAP50,
        "BASELINE_PARAMS": BASELINE_PARAMS,
    }
    summary["pass_P"] = summary["mean_P"] > TARGET_P
    summary["pass_mAP50"] = summary["mean_mAP50"] > TARGET_MAP50
    summary["pass_params"] = summary["parameters"] < BASELINE_PARAMS
    summary["passed"] = bool(summary["pass_P"] and summary["pass_mAP50"] and summary["pass_params"])
    return summary


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    log = RESULTS / "supervisor.log"

    def slog(msg: str):
        print(msg, flush=True)
        with open(log, "a") as f:
            f.write(msg + "\n")

    for meta in VERSIONS:
        ver, yaml_path = meta["ver"], meta["yaml"]
        slog(f"\n>>> Trying {ver}: {meta['modules']}")
        try:
            n = param_gate(yaml_path)
            slog(f"[{ver}] params={n} baseline={BASELINE_PARAMS} gate={'PASS' if n < BASELINE_PARAMS else 'FAIL'}")
            if n >= BASELINE_PARAMS:
                slog(f"[{ver}] skip train — params not lower")
                (RESULTS / f"improve_{ver}_summary.json").write_text(
                    json.dumps({"ver": ver, "passed": False, "reason": "params", "parameters": n}, indent=2)
                )
                continue
            smoke_forward(yaml_path)
            slog(f"[{ver}] smoke forward OK")
        except Exception as e:
            slog(f"[{ver}] setup FAIL: {e}\n{traceback.format_exc()}")
            continue

        recs = []
        try:
            for seed in SEEDS:
                recs.append(train_seed(ver, yaml_path, seed))
        except Exception as e:
            slog(f"[{ver}] train FAIL: {e}\n{traceback.format_exc()}")
            continue

        summary = summarize(ver, meta, recs)
        (RESULTS / f"improve_{ver}_summary.json").write_text(json.dumps(summary, indent=2))
        slog(
            f"[{ver}] P={summary['mean_P']:.2f} (>{TARGET_P:.2f}? {summary['pass_P']}) "
            f"mAP50={summary['mean_mAP50']:.2f} (>{TARGET_MAP50:.2f}? {summary['pass_mAP50']}) "
            f"params={summary['parameters']} (<{BASELINE_PARAMS}? {summary['pass_params']}) "
            f"PASSED={summary['passed']}"
        )
        if summary["passed"]:
            (RESULTS / "WINNER.json").write_text(json.dumps(summary, indent=2))
            slog(f"*** GATES PASSED → {meta['name_hint']} ({meta['full_name']}) ***")
            return

        slog(f"[{ver}] postmortem: failed gates → try next combo")

    slog("All versions exhausted without passing gates.")


if __name__ == "__main__":
    main()
