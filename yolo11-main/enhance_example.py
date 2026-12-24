"""Reconstructed illustration of the SGS-Net offline augmentation plan.

This standalone example is separate from the original training pipeline.
Each operation starts from the same image. Output is for inspection only.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def transform_boxes(labels, matrix, w, h):
    """Clip transformed rectangles to the canvas, then fit YOLO boxes."""
    frame = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    result = []
    for cls, x, y, bw, bh in labels:
        corners = np.float32([[w*(x+i*bw/2), h*(y+j*bh/2)]
                              for i, j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        polygon = cv2.transform(corners[None], matrix)[0]
        area, points = cv2.intersectConvexConvex(frame, cv2.convexHull(polygon))
        if area <= 0 or points is None:
            continue
        xy = np.clip(points.reshape(-1, 2) / [w,h], 0, 1)
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        if np.all(hi > lo):
            result.append([int(cls), *((lo+hi)/2), *(hi-lo)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Extracted maize-leaf-yolo-merged directory')
    parser.add_argument('--image', help='Training image filename, including extension')
    parser.add_argument('--out', type=Path, default=Path('augmentation_example'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    root = args.data.resolve()
    out = args.out.resolve()
    if out == root or root in out.parents:
        parser.error('Choose a new output folder outside the dataset.')
    folder = root/'images/train'
    if args.image and Path(args.image).name != args.image:
        parser.error('Pass a filename without directories.')
    source = folder/args.image if args.image else next(iter(sorted(folder.glob('*.jpg'))), None)
    if not source or not source.is_file() or not source.stat().st_size:
        parser.error('Missing or empty training image. Use the complete extracted dataset.')
    im = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        parser.error('Image decoding failed.')
    label = root/'labels/train'/(source.stem+'.txt')
    boxes = np.loadtxt(label, ndmin=2)
    if (boxes.shape[1] != 5 or not np.isfinite(boxes).all()
            or not np.isin(boxes[:,0], np.arange(7)).all()
            or (boxes[:,1:] < 0).any() or (boxes[:,1:] > 1).any()
            or (boxes[:,3:] <= 0).any()):
        parser.error('Expected nonempty, normalized seven-class YOLO detection labels.')
    h,w = im.shape[:2]
    rng = np.random.default_rng(args.seed)
    dx,dy = rng.uniform(-.1,.1,2)*[w,h]
    angle = float(rng.uniform(-15,15))
    contrast = float(rng.uniform(.7,1.4))
    sigma = float(rng.uniform(3,15))
    k = int(rng.choice([3,5]))
    kernel = np.zeros((k,k), np.float32)
    kernel[k//2,:] = 1/k
    out.mkdir(parents=True,exist_ok=False)
    for sub in ['images','labels']:
        (out/sub).mkdir()
    info = dict(reconstructed_example=True,source=source.name,seed=args.seed,
                translation_px=[dx,dy],rotation_deg=angle,contrast=contrast,
                noise_sigma=sigma,horizontal_blur_kernel=k,box_counts={})

    def save(name, image, rows):
        ok, buf = cv2.imencode('.png',image)
        if not ok:
            raise ValueError(name)
        buf.tofile(out/'images'/(name+'.png'))
        text = ''.join(str(int(row[0]))+' '+' '.join(f'{n:.9f}' for n in row[1:])+'\n' for row in rows)
        (out/'labels'/(name+'.txt')).write_text(text, encoding='utf8')
        info['box_counts'][name] = len(rows)

    save('original',im,boxes)
    for name,axis,column in [('horizontal_flip',1,1),('vertical_flip',0,2)]:
        rows = boxes.copy()
        rows[:,column] = 1-rows[:,column]
        save(name,cv2.flip(im,axis),rows)
    for name,m in [('translation',np.array([[1.,0.,dx],[0.,1.,dy]])),
                   ('rotation',cv2.getRotationMatrix2D((w/2,h/2),angle,1))]:
        pixel_matrix = m.copy()
        pixel_matrix[:,2] += m[:,:2] @ np.array([.5,.5]) - .5
        view = cv2.warpAffine(im,pixel_matrix,(w,h),borderValue=(114,114,114))
        save(name,view,transform_boxes(boxes,m,w,h))
    save('contrast',np.clip((im.astype(np.float32)-127.5)*contrast+127.5,0,255).astype('uint8'),boxes)
    save('gaussian_noise',np.clip(im+rng.normal(0,sigma,im.shape),0,255).astype('uint8'),boxes)
    save('motion_blur',cv2.filter2D(im,-1,kernel),boxes)
    (out/'example.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(out)


if __name__ == '__main__':
    main()
