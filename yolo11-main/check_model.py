"""Check the seven-class architecture and optionally the supplied trained weights."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    checks = []
    expected = {'yolo11n.yaml':2583517, 'sgs-net.yaml':1815357, 'a1_spd.yaml':2215517, 'a2_ghost.yaml':2183357, 'a3_simam.yaml':2583517, 'a4_spd_ghost.yaml':1815357, 'a5_spd_simam.yaml':2215517, 'a6_ghost_simam.yaml':2183357}
    for name, count in expected.items():
        model = YOLO(str(ROOT / 'configs' / name), verbose=False)
        model.model.eval().fuse(verbose=False)
        actual = sum(p.numel() for p in model.model.parameters())
        assert actual == count, (name, actual, count)
        model.model.eval()
        with torch.no_grad():
            output = model.model(torch.zeros(1,3,64,64))
        pred = output[0] if isinstance(output, tuple) else output
        assert torch.isfinite(pred).all(), name
        checks.append({'model':name,'parameters':actual,'finite_forward':True})
    if args.weights_dir:
        for seed in (0,26,42):
            path = args.weights_dir / f'SGS-Net_seed{seed}.pt'
            model = YOLO(str(path))
            model.model.eval().fuse(verbose=False)
            assert sum(p.numel() for p in model.model.parameters()) == 1815357
            assert len(model.names) == 7
            model.model.eval()
            with torch.no_grad():
                output = model.model(torch.zeros(1,3,64,64))
            pred = output[0] if isinstance(output, tuple) else output
            assert torch.isfinite(pred).all(), path.name
            checks.append({'weights':path.name,'finite_forward':True})
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
