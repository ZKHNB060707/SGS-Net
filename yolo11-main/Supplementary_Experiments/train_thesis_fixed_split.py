"""Compare original merged weights with source-only runs on the original splits."""

import csv
import json
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

from train import METRICS, SEEDS, test_checkpoint, write_json


ROOT = Path('/root/autodl-tmp')
DATA = ROOT / 'maize_thesis_fixed_split'
OUT = ROOT / 'runs/maize_thesis_fixed_comparison'
ORIGINAL_YAML = ROOT / 'maize-leaf-yolo-merged/data.yaml'
SOURCES = ('rf', 'md')
MODELS = {'yolo11n': 'baseline/YOLOv11n', 'sgs_net': 'improve/improve_v1'}
RUNTIME_ARGS = {
    'mode', 'task', 'model', 'data', 'project', 'name', 'save_dir', 'device',
    'exist_ok', 'resume', 'val', 'split', 'save', 'plots',
}


def original_weights(model, seed):
    return ROOT / 'runs' / f'{MODELS[model]}_seed{seed}/weights/best.pt'


def check_inputs(yolo, names):
    with (DATA / 'coverage.csv').open(encoding='utf-8-sig', newline='') as stream:
        counts = {(row['source'], row['split']): row for row in csv.DictReader(stream)}
    expected = {'rf': {'train': 2792, 'val': 805, 'test': 417},
                'md': {'train': 3945, 'val': 1121, 'test': 543}}
    classes = {}
    for source, splits in expected.items():
        for split, size in splits.items():
            row = counts[source, split]
            data_list = DATA / source / f'{split}.txt'
            if int(row['images']) != size or len(data_list.read_text().splitlines()) != size:
                raise ValueError(f'Original {source}/{split} list must contain {size} images')
        classes[source] = [i for i, name in enumerate(names) if int(counts[source, 'test'][name])]
    if len(classes['rf']) != 5 or len(classes['md']) != 7:
        raise ValueError(f'Unexpected class coverage in the original test subsets: {classes}')

    settings = {}
    for model in MODELS:
        for seed in SEEDS:
            path = original_weights(model, seed)
            checkpoint = yolo(str(path))
            args = checkpoint.ckpt['train_args']
            if (Path(args['data']).resolve() != ORIGINAL_YAML.resolve()
                    or int(args['seed']) != seed
                    or list(checkpoint.names.values()) != names
                    or args.get('classes') is not None):
                raise ValueError(f'Original training metadata does not match the comparison: {path}')
            settings[model, seed] = {k: v for k, v in args.items() if k not in RUNTIME_ARGS}
            print(f'Checked original {model}, seed {seed}: {path}', flush=True)
    return classes, settings


def score(yolo, weights, data, names, classes, name):
    target = OUT / f'{name}.json'
    if target.is_file():
        return json.loads(target.read_text(encoding='utf-8'))
    print(f'Evaluating {name}', flush=True)
    record = test_checkpoint(yolo(str(weights)), data, names, '0', OUT, name, classes=classes)
    write_json(target, record)
    return record


def fit(yolo, model, seed, source, settings):
    name = f'{source}_{model}_seed{seed}'
    weights = OUT / name / 'weights'
    best = weights / 'best.pt'
    last = weights / 'last.pt'
    if (OUT / f'{name}.json').is_file():
        return best
    print(f'Start {name}', flush=True)
    if last.is_file():
        checkpoint = yolo(str(last))
        epoch = checkpoint.ckpt.get('epoch', -1)
        if checkpoint.ckpt.get('optimizer') is not None and 0 <= epoch < settings['epochs'] - 1:
            checkpoint.train(resume=True, device=0)
    else:
        config = 'yolo11n.yaml'
        if model == 'sgs_net':
            config = ROOT / 'improve/yolo11n_improve_v1.yaml'
            if not config.is_file():
                config = ROOT / 'SGS-Net/ablation/yaml/yolo11n_improve_v1.yaml'
        yolo(str(config)).train(
            **deepcopy(settings), data=str(DATA / source / 'data.yaml'),
            project=str(OUT), name=name, device=0, exist_ok=True, save=True, plots=False,
        )
    if not best.is_file():
        raise FileNotFoundError(best)
    return best


def main():
    import sys
    sys.path.insert(0, str(ROOT / 'ultralytics'))
    import torch
    import yaml
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    if not torch.cuda.is_available():
        raise SystemExit('No CUDA GPU available')
    raw_names = yaml.safe_load(ORIGINAL_YAML.read_text(encoding='utf-8-sig'))['names']
    names = [raw_names[i] for i in range(len(raw_names))]
    classes, settings = check_inputs(YOLO, names)
    for config in settings.values():
        get_cfg(overrides=config)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'inherited_settings.json', {
        f'{model}_seed{seed}': settings[model, seed] for model in MODELS for seed in SEEDS
    })

    merged = {}
    for source in SOURCES:
        for model in MODELS:
            for seed in SEEDS:
                merged[source, model, seed] = score(
                    YOLO, original_weights(model, seed), DATA / source / 'data.yaml', names,
                    classes[source], f'merged_{model}_seed{seed}_on_{source}',
                )

    summary = {}
    for source in SOURCES:
        for model in MODELS:
            records = []
            for seed in SEEDS:
                name = f'{source}_{model}_seed{seed}'
                best = fit(YOLO, model, seed, source, settings[model, seed])
                single = score(YOLO, best, DATA / source / 'data.yaml', names, classes[source], name)
                combined = merged[source, model, seed]
                records.append({'seed': seed, 'single': single, 'merged': combined,
                                'delta': {metric: combined[metric] - single[metric] for metric in METRICS}})
            summary[f'{source}_{model}'] = {
                'per_seed': records,
                'mean_delta': {metric: mean(row['delta'][metric] for row in records) for metric in METRICS},
                'sd_delta': {metric: stdev(row['delta'][metric] for row in records) for metric in METRICS},
            }
            write_json(OUT / 'paired_summary.json', summary)
    print('All fixed-split comparisons finished.', flush=True)


if __name__ == '__main__':
    main()
