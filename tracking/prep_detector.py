"""Build a YOLO dataset (players + ball) from SoccerTrack drone bbox labels.

Detector training uses only folds 0-2 (clips 0-35, first 18 min); folds 3-4 are the test
set for the real-tracking experiment. Frames are downscaled to 1920x1080 (the detector's
inference resolution) and cut into 640x640 tiles so the tiny ball (~7 px) keeps its size.

Output: data/detector/{images,labels}/{train,val}, data/detector/data.yaml
"""
import pathlib

import cv2
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/soccertrack/kaggle/top_view'
OUT = ROOT / 'data/detector'
SCALE = 0.5
TILE = 640
STEP_TRAIN = 45          # every 45th frame (1.5 s)
TRAIN_CLIPS = range(0, 30)
VAL_CLIPS = range(30, 36)
XS = (0, 640, 1280)
YS = (0, 440)


def boxes_for(d, row):
    """[(cls, x0, y0, x1, y1)] at 1920x1080 for annotation row (1-based)."""
    if row not in d.index:
        return []
    r = d.loc[row]
    out = []
    for (t, p) in dict.fromkeys((a, b) for a, b, _ in d.columns):
        l, tp, w, h = (r[(t, p, k)] for k in ('bb_left', 'bb_top', 'bb_width', 'bb_height'))
        if np.isnan(l):
            continue
        cls = 1 if t == 'BALL' else 0
        if cls == 1:                         # pad the ball box a little (labels are tight, ~12 px)
            cx, cy = l + w / 2, tp + h / 2
            w = h = max(w, h, 16)
            l, tp = cx - w / 2, cy - h / 2
        out.append((cls, l * SCALE, tp * SCALE, (l + w) * SCALE, (tp + h) * SCALE))
    return out


def main():
    clips = sorted(p.stem for p in (RAW / 'videos').glob('*.mp4'))
    for split, rng in (('train', TRAIN_CLIPS), ('val', VAL_CLIPS)):
        (OUT / 'images' / split).mkdir(parents=True, exist_ok=True)
        (OUT / 'labels' / split).mkdir(parents=True, exist_ok=True)
        n = 0
        for ci in rng:
            name = clips[ci]
            d = pd.read_csv(RAW / 'annotations' / f'{name}.csv', header=[0, 1, 2], index_col=0)
            cap = cv2.VideoCapture(str(RAW / 'videos' / f'{name}.mp4'))
            k = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                if k % STEP_TRAIN == 0:
                    img = cv2.resize(f, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
                    bx = boxes_for(d, k + 1 + (3 if name.endswith('0630_0660') and k >= 310 else 0))
                    for x0 in XS:
                        for y0 in YS:
                            lines = []
                            for c, a, b, cc, dd in bx:
                                a2, b2 = max(a, x0), max(b, y0)
                                c2, d2 = min(cc, x0 + TILE), min(dd, y0 + TILE)
                                if c2 - a2 < 2 or d2 - b2 < 2:
                                    continue
                                if (c2 - a2) * (d2 - b2) < 0.5 * (cc - a) * (dd - b):
                                    continue
                                lines.append(f'{c} {((a2 + c2) / 2 - x0) / TILE:.6f} {((b2 + d2) / 2 - y0) / TILE:.6f} '
                                             f'{(c2 - a2) / TILE:.6f} {(d2 - b2) / TILE:.6f}')
                            stem = f'{name}_{k:03d}_{x0}_{y0}'
                            cv2.imwrite(str(OUT / 'images' / split / f'{stem}.jpg'),
                                        img[y0:y0 + TILE, x0:x0 + TILE], [cv2.IMWRITE_JPEG_QUALITY, 95])
                            (OUT / 'labels' / split / f'{stem}.txt').write_text('\n'.join(lines))
                            n += 1
                k += 1
        print(split, n, 'tiles')
    (OUT / 'data.yaml').write_text(f'path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n  1: ball\n')


if __name__ == '__main__':
    main()
