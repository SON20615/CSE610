"""S1b: Per-frame pitch->pixel homography for every drone video frame.

The drone yaws and drifts by up to ~120 px (~4 m) within a 30 s clip, so a single
homography from drone_keypoints.json is not enough (and those keypoints do not match
the video frames: corner errors of ~30-40 px). Each frame is fitted by aligning the
projected pitch markings to the white lines in the image (lib/line_fit.py), starting
from the previous frame's fit.

Output: data/processed/homography_per_frame.csv
  clip, video_frame (0-based), u0..v3 = pixel position of pitch corners
  (0,0), (105,0), (105,68), (0,68); quality (mean capped residual, px); reinit
"""
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_pitch_coords import RAW, OUT, fit_homography  # noqa: E402
from lib.homography import apply  # noqa: E402
from lib.line_fit import CORNERS, LineFitter, iter_frames  # noqa: E402

SCALE = 0.5            # fit on 1920x1080 frames; within ~0.1 m of full-resolution fits
REINIT_QUALITY = 1.5   # px; a good fit scores ~0.35-0.5
TMP = OUT / 'homography_tracks'


def track_clip(video):
    out = TMP / f'{video.stem}.csv'
    if out.exists():
        return video.stem, 'cached'
    t0 = time.time()
    _, H_static, _ = fit_homography()
    fitter = LineFitter(SCALE)
    cur, rows = None, []
    for i, rgb in iter_frames(video, scale=SCALE):
        dist = fitter.distance_map(rgb)
        reinit = cur is None
        if not reinit:
            cur = fitter.refine(cur, dist, scales=(8.0, 3.0))
            q = fitter.quality(fitter.residuals(cur, dist))
            reinit = q > REINIT_QUALITY
        if reinit:
            cur = fitter.refine(H_static, dist)
            q = fitter.quality(fitter.residuals(cur, dist))
        rows.append([video.stem, i, *apply(cur, CORNERS).ravel(), q, reinit])
    cols = ['clip', 'video_frame', 'u0', 'v0', 'u1', 'v1', 'u2', 'v2', 'u3', 'v3', 'quality', 'reinit']
    pd.DataFrame(rows, columns=cols).to_csv(out, index=False, float_format='%.3f')
    return video.stem, f'{len(rows)} frames in {time.time() - t0:.0f}s'


def main(workers=6):
    TMP.mkdir(parents=True, exist_ok=True)
    videos = sorted((RAW / 'top_view/videos').glob('*.mp4'))
    with Pool(workers) as pool:
        for name, msg in pool.imap_unordered(track_clip, videos):
            print(name, msg, flush=True)
    df = pd.concat([pd.read_csv(p) for p in sorted(TMP.glob('*.csv'))], ignore_index=True)
    df.to_csv(OUT / 'homography_per_frame.csv', index=False, float_format='%.3f')
    print('frames', len(df), 'quality median %.2f p99 %.2f max %.2f reinit %d' % (
        df.quality.median(), df.quality.quantile(.99), df.quality.max(), df.reinit.sum()))


if __name__ == '__main__':
    main()
