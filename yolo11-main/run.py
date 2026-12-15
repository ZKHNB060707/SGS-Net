"""Portable entry point for the supplied SGS-Net implementation (AGPL-3.0)."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'val', 'predict'))
    parser.add_argument('--model', help='Local model YAML for training, or local .pt weights for val/predict.')
    parser.add_argument('--data', help='Dataset YAML; required for train and val.')
    parser.add_argument('--source', help='Image file or directory; required for predict.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='0', help='CUDA device index, or cpu.')
    parser.add_argument('--project', default='runs/sgs-net')
    parser.add_argument('--name', help='Output directory name.')
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    args = parser.parse_args()
    if args.mode in ('train', 'val') and (not args.data or not Path(args.data).is_file()):
        parser.error('--data must point to an existing dataset YAML.')
    if args.mode == 'predict' and (not args.source or not Path(args.source).exists()):
        parser.error('--source must point to an existing image or directory.')
    model_path = Path(args.model) if args.model else ROOT / 'configs/sgs-net.yaml'
    if not model_path.is_file():
        parser.error(f'Model file does not exist: {model_path}')
    if args.mode != 'train' and model_path.suffix != '.pt':
        parser.error('Use --model with trained .pt weights for val/predict.')
    sys.path.insert(0, str(ROOT))
    from ultralytics import YOLO
    model = YOLO(str(model_path.resolve()))
    common = dict(device=args.device, project=str(Path(args.project).resolve()), name=args.name or f'{model_path.stem}_{args.mode}_seed{args.seed}')
    if args.mode == 'train':
        model.train(cfg=str(ROOT / 'configs/train.yaml'), data=str(Path(args.data).resolve()), seed=args.seed, **common)
    elif args.mode == 'val':
        model.val(data=str(Path(args.data).resolve()), split=args.split, imgsz=640, batch=16, workers=0, **common)
    else:
        model.predict(source=args.source, imgsz=640, save=True, **common)


if __name__ == '__main__':
    main()
