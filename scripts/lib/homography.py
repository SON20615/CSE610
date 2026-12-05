"""Pixel <-> pitch (metres) homography for the SoccerTrack drone view (numpy only)."""
import ast
import json
import numpy as np

PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0


def load_keypoints(path):
    """Return (pitch_xy [N,2] metres, pixel_uv [N,2])."""
    raw = json.load(open(path))
    pitch = np.array([ast.literal_eval(k) for k in raw], dtype=float)
    pixel = np.array(list(raw.values()), dtype=float)
    return pitch, pixel


def _normalize(p):
    c = p.mean(0)
    s = np.sqrt(2) / np.sqrt(((p - c) ** 2).sum(1)).mean()
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return T, apply(T, p)


def fit(src, dst):
    """Normalized DLT: H maps src -> dst (both [N,2], N>=4)."""
    Ts, s = _normalize(src)
    Td, d = _normalize(dst)
    A = []
    for (x, y), (u, v) in zip(s, d):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    H = np.linalg.svd(np.asarray(A))[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def apply(H, p):
    p = np.asarray(p, dtype=float)
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]
