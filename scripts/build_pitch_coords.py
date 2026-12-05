"""S1: Convert SoccerTrack drone bbox labels (pixels) to pitch coordinates (metres).

Run track_homography.py first: positions are converted with a separate homography
for every frame (the drone yaws/drifts by up to ~4 m at the pitch edge per clip).
The static homography from drone_keypoints.json only initialises that tracking and
is kept for comparison.

Label frame f (1-based, as in the CSVs) is decoder frame f-1 (0-based); verified on
fast-moving ball frames (ball contrast 144 at offset 0 vs <=11 at +-1 frame).

Outputs
  data/processed/homography_drone.json        static H from keypoints, fit errors
  data/processed/soccertrack_pitch_coords.csv one row per video frame, x/y in metres
  reports/homography_overlay.jpg               projected pitch lines + labels on 3 frames
  reports/homography_overlay_zoom.jpg          full-resolution crops of both penalty areas
  reports/homography_summary.json              numbers used in the report

Pitch frame: x in [0,105] along the length, y in [0,68]; (0,0) is the corner that
appears bottom-right in the drone video.
"""
import json
import pathlib
import subprocess

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from lib.homography import PITCH_LENGTH as L, PITCH_WIDTH as W, apply, fit, load_keypoints

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/soccertrack/kaggle'
OUT = ROOT / 'data/processed'
REP = ROOT / 'reports'
FPS = 2997 / 100
CLIP_FRAMES = 900

# In drone_keypoints.json the pixel stored under "(0, 34)" is actually the left goal
# post (0, 30.34): it maps to (0.04, 30.28) under the fit from the other 64 points,
# and the matching right post (105, 30.34) exists while (0, 30.34) does not.
KEY_FIXES = {(0.0, 34.0): (0.0, 30.34)}


def fit_homography():
    P, U = load_keypoints(RAW / 'drone_keypoints.json')
    for bad, good in KEY_FIXES.items():
        P[(P == bad).all(1)] = good
    H = fit(U, P)
    Hinv = fit(P, U)
    err_m = np.linalg.norm(apply(H, U) - P, axis=1)
    err_px = np.linalg.norm(apply(Hinv, P) - U, axis=1)
    loo = [np.linalg.norm(apply(fit(np.delete(U, i, 0), np.delete(P, i, 0)), U[i:i + 1]) - P[i])
           for i in range(len(P))]
    stats = dict(n_keypoints=len(P), keypoint_fixes={str(k): str(v) for k, v in KEY_FIXES.items()},
                 err_m_mean=err_m.mean(), err_m_p95=np.percentile(err_m, 95), err_m_max=err_m.max(),
                 err_px_mean=err_px.mean(), err_px_max=err_px.max(),
                 loo_err_m_mean=float(np.mean(loo)), loo_err_m_max=float(np.max(loo)))
    return H, Hinv, {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in stats.items()}


def per_frame_homographies():
    """pixel->pitch homography for every (clip, video_frame), from track_homography.py."""
    from lib.line_fit import CORNERS
    t = pd.read_csv(OUT / 'homography_per_frame.csv')
    uv = t[['u0', 'v0', 'u1', 'v1', 'u2', 'v2', 'u3', 'v3']].values.reshape(-1, 4, 2)
    Hs = np.stack([fit(c, CORNERS) for c in uv])
    return {(c, f): (H, q) for c, f, H, q in zip(t['clip'], t['video_frame'], Hs, t['quality'])}


def apply_many(Hs, pts):
    """Hs [N,3,3], pts [N,K,2] -> [N,K,2]."""
    q = np.einsum('nij,nkj->nki', Hs, np.concatenate([pts, np.ones(pts.shape[:2] + (1,))], 2))
    return q[..., :2] / q[..., 2:3]


def convert_clips(H_static, frame_H):
    rows, static_err = [], []
    clips = sorted((RAW / 'top_view/annotations').glob('*.csv'))
    extra_rows = 0
    for ci, path in enumerate(clips):
        d = pd.read_csv(path, header=[0, 1, 2], index_col=0)
        extra_rows += int((d.index > CLIP_FRAMES).sum())
        d = d[d.index <= CLIP_FRAMES].reindex(range(1, CLIP_FRAMES + 1))
        out = pd.DataFrame({
            'global_frame': ci * CLIP_FRAMES + d.index.values - 1,
            'clip': path.stem,
            'label_frame': d.index.values,        # 1-based, as in the CSV
            'video_frame': d.index.values - 1,    # 0-based decoder index (see frame-offset check)
        })
        out['time_s'] = out['global_frame'] / FPS
        Hq = [frame_H[(path.stem, f)] for f in out['video_frame']]
        Hs = np.stack([h for h, _ in Hq])
        out['homography_quality_px'] = [q for _, q in Hq]
        ents = list(dict.fromkeys((t, p) for t, p, _ in d.columns))
        uv = np.stack([np.c_[(d[t][p]['bb_left'] + d[t][p]['bb_width'] / 2).values,
                             (d[t][p]['bb_top'] + d[t][p]['bb_height'] / 2).values] for t, p in ents], 1)
        xy = apply_many(Hs, uv)
        xy_static = apply(H_static, uv.reshape(-1, 2)).reshape(uv.shape)
        static_err.append(np.linalg.norm(xy - xy_static, axis=2).ravel())
        for k, (team, pid) in enumerate(ents):
            name = 'ball' if team == 'BALL' else f't{team}_p{int(pid):02d}'
            out[f'{name}_x'] = xy[:, k, 0]
            out[f'{name}_y'] = xy[:, k, 1]
        rows.append(out)
    df = pd.concat(rows, ignore_index=True)
    e = np.concatenate(static_err)
    e = e[~np.isnan(e)]
    static_vs_tracked = dict(median_m=float(np.median(e)), p95_m=float(np.percentile(e, 95)), max_m=float(e.max()))
    return df, extra_rows, static_vs_tracked


def boundary_check(df):
    """Player displacement across clip boundaries vs. within clips (metres per frame)."""
    pcols = [c[:-2] for c in df.columns if c.startswith('t') and c.endswith('_x')]
    X = df[[f'{p}_x' for p in pcols]].values
    Y = df[[f'{p}_y' for p in pcols]].values
    step = np.nanmedian(np.hypot(np.diff(X, axis=0), np.diff(Y, axis=0)), axis=1)
    at_boundary = (df['label_frame'].values[1:] == 1)
    return dict(within_clip_median_m=float(np.nanmedian(step[~at_boundary])),
                within_clip_p99_m=float(np.nanpercentile(step[~at_boundary], 99)),
                boundary_median_m=float(np.nanmedian(step[at_boundary])),
                boundary_max_m=float(np.nanmax(step[at_boundary])))


def pitch_lines():
    """Polylines of the standard pitch markings in metres."""
    def seg(a, b, n=50):
        return np.linspace(a, b, n)

    def arc(c, r, t0, t1, n=120):
        t = np.linspace(t0, t1, n)
        return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]
    lines = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float), seg([L / 2, 0], [L / 2, W]),
             arc((L / 2, W / 2), 9.15, 0, 2 * np.pi)]
    for x0, s in ((0, 1), (L, -1)):
        lines.append(np.array([[x0, 13.84], [x0 + s * 16.5, 13.84], [x0 + s * 16.5, 54.16], [x0, 54.16]]))
        lines.append(np.array([[x0, 24.84], [x0 + s * 5.5, 24.84], [x0 + s * 5.5, 43.16], [x0, 43.16]]))
        a = np.arccos(5.5 / 9.15)
        lines.append(arc((x0 + s * 11, W / 2), 9.15, -a, a) if s == 1 else arc((x0 - 11, W / 2), 9.15, np.pi - a, np.pi + a))
    return [np.vstack([seg(p, q, 20) for p, q in zip(l[:-1], l[1:])]) if len(l) < 10 else l for l in lines]


def overlay(frame_H, df, clips_frames):
    tiles, zooms = [], []
    for clip, frame in clips_frames:
        Hinv = np.linalg.inv(frame_H[(clip, frame - 1)][0])
        video = RAW / 'top_view/videos' / f'{clip}.mp4'
        raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', f'select=eq(n\\,{frame - 1})',
                                       '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
        img = Image.frombytes('RGB', (3840, 2160), raw)
        dr = ImageDraw.Draw(img)
        for l in pitch_lines():
            dr.line([tuple(p) for p in apply(Hinv, l)], fill=(255, 0, 255), width=2)
        r = df[(df['clip'] == clip) & (df.label_frame == frame)].iloc[0]
        for c in [c[:-2] for c in df.columns if c.endswith('_x')]:
            if np.isnan(r[f'{c}_x']):
                continue
            u, v = apply(Hinv, [[r[f'{c}_x'], r[f'{c}_y']]])[0]
            col = (255, 255, 0) if c == 'ball' else ((255, 60, 60) if c.startswith('t0') else (60, 160, 255))
            dr.ellipse([u - 22, v - 22, u + 22, v + 22], outline=col, width=5)
        dr.text((40, 30), f'{clip}  label_frame={frame}', fill=(255, 255, 255), font_size=70)
        tiles.append(img.resize((1920, 1080)))
        for x0, x1 in ((0, 22), (L - 22, L)):        # both penalty areas, full resolution
            box = apply(Hinv, [[x0, 8], [x1, 8], [x1, 60], [x0, 60]])
            l, t = box.min(0).astype(int)
            r, b = box.max(0).astype(int)
            zooms.append(img.crop((max(l, 0), max(t, 0), min(r, 3840), min(b, 2160))).resize((600, 1400)))
    sheet = Image.new('RGB', (1920, 1080 * len(tiles)))
    for i, t in enumerate(tiles):
        sheet.paste(t, (0, 1080 * i))
    sheet.save(REP / 'homography_overlay.jpg', quality=85)
    zs = Image.new('RGB', (600 * len(zooms), 1400))
    for i, z in enumerate(zooms):
        zs.paste(z, (600 * i, 0))
    zs.save(REP / 'homography_overlay_zoom.jpg', quality=90)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    H, Hinv, fit_stats = fit_homography()
    json.dump(dict(pixel_to_pitch=H.tolist(), pitch_to_pixel=Hinv.tolist(), **fit_stats),
              open(OUT / 'homography_drone.json', 'w'), indent=2)
    frame_H = per_frame_homographies()
    df, extra_rows, static_vs_tracked = convert_clips(H, frame_H)
    df.to_csv(OUT / 'soccertrack_pitch_coords.csv', index=False, float_format='%.4f')

    xs = df[[c for c in df.columns if c.endswith('_x')]].values
    ys = df[[c for c in df.columns if c.endswith('_y')]].values
    margin = 3.0
    outside = ((xs < -margin) | (xs > L + margin) | (ys < -margin) | (ys > W + margin)).sum()
    hq = df['homography_quality_px']
    summary = dict(static_keypoint_fit=fit_stats, frames=len(df),
                   tracked_homography_quality_px=dict(median=float(hq.median()), p99=float(hq.quantile(.99)),
                                                      max=float(hq.max()), frames_over_1px=int((hq > 1).sum())),
                   static_vs_tracked_position_diff=static_vs_tracked, dropped_extra_label_rows=extra_rows,
                   ball_missing_frames=int(df.ball_x.isna().sum()),
                   points_outside_pitch_by_3m=int(outside),
                   x_range=[float(np.nanmin(xs)), float(np.nanmax(xs))],
                   y_range=[float(np.nanmin(ys)), float(np.nanmax(ys))],
                   clip_boundary=boundary_check(df))
    json.dump(summary, open(REP / 'homography_summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))

    clips = sorted(df['clip'].unique())
    overlay(frame_H, df, [(clips[0], 391), (clips[30], 451), (clips[-1], 900)])


if __name__ == '__main__':
    main()
