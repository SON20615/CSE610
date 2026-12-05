"""Refine a pitch->pixel homography by aligning projected pitch markings to the
white lines visible in the drone video (chamfer matching on a distance transform).

All homographies map pitch metres -> full-resolution (3840x2160) video pixels, even
when the line mask is computed on a downscaled frame (`scale` < 1).
"""
import subprocess

import numpy as np
from scipy import ndimage, optimize

from .homography import PITCH_LENGTH as L, PITCH_WIDTH as W, apply, fit

VIDEO_W, VIDEO_H = 3840, 2160
CORNERS = np.array([[0, 0], [L, 0], [L, W], [0, W]], float)


def pitch_line_set(step=0.25):
    """Named pitch markings as dense point lists (metres)."""
    def seg(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.linalg.norm(b - a) / step))
        return np.linspace(a, b, n)

    def arc(c, r, t0, t1):
        n = max(8, int(r * abs(t1 - t0) / step))
        t = np.linspace(t0, t1, n)
        return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]

    s = {
        'touch_y0': seg([0, 0], [L, 0]), 'touch_y68': seg([0, W], [L, W]),
        'goal_x0': seg([0, 0], [0, W]), 'goal_x105': seg([L, 0], [L, W]),
        'halfway': seg([L / 2, 0], [L / 2, W]), 'centre_circle': arc((L / 2, W / 2), 9.15, 0, 2 * np.pi),
    }
    a = np.arccos(5.5 / 9.15)
    for x0, sg, tag in ((0, 1, 'x0'), (L, -1, 'x105')):
        x16, x5 = x0 + sg * 16.5, x0 + sg * 5.5
        s[f'pen_box_{tag}'] = np.vstack([seg([x0, 13.84], [x16, 13.84]), seg([x16, 13.84], [x16, 54.16]),
                                         seg([x16, 54.16], [x0, 54.16])])
        s[f'goal_box_{tag}'] = np.vstack([seg([x0, 24.84], [x5, 24.84]), seg([x5, 24.84], [x5, 43.16]),
                                          seg([x5, 43.16], [x0, 43.16])])
        s[f'pen_arc_{tag}'] = (arc((x0 + 11, W / 2), 9.15, -a, a) if sg == 1
                               else arc((x0 - 11, W / 2), 9.15, np.pi - a, np.pi + a))
    return s


def decode_frames(video, idx, scale=1.0):
    """Decode selected frames (0-based) as uint8 RGB arrays, optionally downscaled."""
    w, h = int(VIDEO_W * scale), int(VIDEO_H * scale)
    expr = '+'.join(f'eq(n\\,{i})' for i in idx)
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', f'select={expr},scale={w}:{h}',
                                   '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def iter_frames(video, step=1, scale=1.0):
    """Stream every `step`-th frame as (frame_idx, rgb)."""
    w, h = int(VIDEO_W * scale), int(VIDEO_H * scale)
    vf = (f'select=not(mod(n\\,{step})),' if step > 1 else '') + f'scale={w}:{h}'
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', vf, '-fps_mode', 'passthrough',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    n, size = 0, w * h * 3
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield n * step, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        n += 1
    p.wait()


class LineFitter:
    def __init__(self, scale=1.0, step=0.25):
        self.scale = scale
        self.pts = np.vstack(list(pitch_line_set(step).values()))
        self.half_width = 2.5 * scale          # painted lines are ~5-8 px wide at 4K
        self.box = max(11, int(41 * scale) | 1)

    def line_mask(self, rgb):
        """White, low-saturation pixels clearly brighter than their surroundings."""
        f = rgb.astype(np.float32)
        lo = f.min(2)                          # white is bright in every channel, grass is not
        sat = f.max(2) - lo
        tophat = lo - ndimage.uniform_filter(lo, self.box)
        return (tophat > 18) & (sat < 70)

    def distance_map(self, rgb):
        """Zero on the centre of a painted line, growing towards its edges and beyond."""
        mask = self.line_mask(rgb)
        out = ndimage.distance_transform_edt(~mask)
        inside = ndimage.distance_transform_edt(mask)
        return (out + np.clip(self.half_width - inside, 0, None) * mask).astype(np.float32)

    def residuals(self, Hinv, dist, pts=None):
        """Distance (full-res px) from each projected pitch-line point to the nearest painted line."""
        pts = self.pts if pts is None else pts
        uv = apply(Hinv, pts) * self.scale
        h, w = dist.shape
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        d = np.full(len(pts), 50.0 * self.scale, np.float32)
        d[ok] = ndimage.map_coordinates(dist, [uv[ok, 1], uv[ok, 0]], order=1)
        return d / self.scale

    def refine(self, Hinv0, dist, scales=(30.0, 8.0, 3.0)):
        """Robust least squares over the pixel positions of the 4 pitch corners (8 dof)."""
        p = apply(Hinv0, CORNERS).ravel()
        for s in scales:
            p = optimize.least_squares(lambda q: self.residuals(fit(CORNERS, q.reshape(4, 2)), dist), p,
                                       loss='cauchy', f_scale=s, diff_step=1e-4, max_nfev=3000).x
        return fit(CORNERS, p.reshape(4, 2))

    @staticmethod
    def quality(r):
        """Mean residual (px) with each point capped at 20 px; ~0.5 means a good fit."""
        return float(np.minimum(r, 20).mean())
