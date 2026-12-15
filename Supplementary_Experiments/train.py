"""Run YOLO11n and SGS-Net on the frozen maize splits and record test metrics."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, stdev


SOURCES = ('rf', 'md', 'mixed')
MODELS = ('yolo11n', 'sgs_net')
SEEDS = (0, 26, 42)
METRICS = ('precision', 'recall', 'map50', 'map50_95')


def write_json(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2), encoding='utf-8')
    pending.replace(path)


def test_checkpoint(model, data, expected, device, output, name, classes=None, split='test'):
    test = model.val(
        data=str(data), split=split, imgsz=640, batch=16, device=device,
        workers=0, plots=False, project=str(output / split), name=name,
        exist_ok=True, classes=classes,
    ).box
    record = dict(zip(METRICS, map(float, (test.mp, test.mr, test.map50, test.map))))
    record['class_ap'] = {
        expected[int(cls)]: {'ap50': float(ap50), 'ap50_95': float(ap)}
        for cls, ap50, ap in zip(test.ap_class_index, test.ap50, test.ap)
    }
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--sgs', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--ultralytics', type=Path, help='repository with SGS-Net modules')
    parser.add_argument('--device', default='0')
    parser.add_argument('--source', choices=SOURCES, action='append')
    parser.add_argument('--smoke', action='store_true', help='test both networks for one epoch on the first chosen dataset')
    args = parser.parse_args()
    sources = args.source or SOURCES
    args.data = args.data.resolve()
    args.sgs = args.sgs.resolve(strict=True)
    args.out = args.out.resolve()
    audit = json.loads((args.data / 'audit.json').read_text(encoding='utf-8'))
    if audit['problems']:
        raise SystemExit('The data audit has unresolved problems.')
    if args.ultralytics:
        sys.path.insert(0, str(args.ultralytics.resolve(strict=True)))
    import torch
    from ultralytics import YOLO

    if args.device != 'cpu' and not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable. Start the AutoDL instance with GPU access.')

    output = args.out / ('smoke' if args.smoke else 'formal')
    output.mkdir(parents=True, exist_ok=True)
    for source in (sources[:1] if args.smoke else sources):
        data = args.data / source / 'data.yaml'
        expected = audit['datasets'][source]['classes']
        for model in MODELS:
            config = 'yolo11n.yaml' if model == 'yolo11n' else str(args.sgs)
            for seed in (SEEDS[:1] if args.smoke else SEEDS):
                name = f'{source}_{model}_seed{seed}'
                result = output / f'{name}.json'
                print(f'Start {name}', flush=True)
                if result.exists():
                    continue
                weights = output / name / 'weights' / 'best.pt'
                last = weights.with_name('last.pt')
                if last.exists():
                    checkpoint = YOLO(str(last))
                    if checkpoint.ckpt.get('optimizer') is not None and checkpoint.ckpt['epoch'] >= 0:
                        checkpoint.train(resume=True, device=args.device)
                else:
                    YOLO(config).train(
                        data=str(data), project=str(output), name=name, exist_ok=True,
                        device=args.device, seed=seed, deterministic=True, imgsz=640, batch=16,
                        epochs=1 if args.smoke else 250, patience=60, workers=0, cache=False,
                        amp=True, optimizer='SGD', pretrained=False, plots=False,
                        mosaic=1.0, close_mosaic=10, mixup=0.0, copy_paste=0.0,
                        translate=0.1, scale=0.5, degrees=0.0, fliplr=0.5, flipud=0.0,
                        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
                    )
                if not weights.exists():
                    raise RuntimeError(f'Missing checkpoint {weights}')
                trained = YOLO(str(weights))
                if list(trained.names.values()) != expected:
                    raise ValueError(f'Checkpoint class names differ from {source} config: {trained.names}')
                split = 'val' if args.smoke else 'test'
                write_json(result, test_checkpoint(trained, data, expected, args.device, output, name, split=split))

    if not args.smoke:
        summary = {}
        paired = {}
        mixed_names = audit['datasets']['mixed']['classes'] if 'mixed' in sources else []
        for source in sources:
            for model in MODELS:
                paths = [output / f'{source}_{model}_seed{seed}.json' for seed in SEEDS]
                if all(path.exists() for path in paths):
                    records = [json.loads(path.read_text(encoding='utf-8')) for path in paths]
                    summary[f'{source}_{model}'] = {
                        key: {'mean': mean(record[key] for record in records),
                              'sd': stdev(record[key] for record in records)} for key in METRICS
                    }
                    if source == 'mixed' or not mixed_names:
                        continue
                    classes = [mixed_names.index(c) for c in audit['datasets'][source]['classes']]
                    comparisons = []
                    for seed, record in zip(SEEDS, records):
                        mixed_weights = output / f'mixed_{model}_seed{seed}' / 'weights' / 'best.pt'
                        if not mixed_weights.exists() or not (output / f'mixed_{model}_seed{seed}.json').exists():
                            continue
                        name = f'mixed_{model}_seed{seed}_on_{source}'
                        result = output / f'{name}.json'
                        if not result.exists():
                            data = args.data / f'mixed_on_{source}' / 'data.yaml'
                            metrics = test_checkpoint(YOLO(str(mixed_weights)), data, mixed_names,
                                                      args.device, output, name, classes)
                            write_json(result, metrics)
                        metrics = json.loads(result.read_text(encoding='utf-8'))
                        comparisons.append({'seed': seed, **{key: metrics[key] - record[key] for key in METRICS}})
                    if len(comparisons) == len(SEEDS):
                        paired[f'{source}_{model}'] = {'mixed_minus_single': comparisons,
                                                      'mean': {key: mean(row[key] for row in comparisons)
                                                               for key in METRICS}}
        write_json(output / 'summary.json', summary)
        if mixed_names:
            write_json(output / 'paired_summary.json', paired)


if __name__ == '__main__':
    main()
