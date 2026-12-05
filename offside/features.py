"""Per-frame features for Module A and tracker-noise simulation."""
import numpy as np

from .data import PITCH_L, PITCH_W, CLIP_FRAMES

N_ENT = 23          # 22 players + ball
ENT_FEATS = 11      # x, y, vx, vy, speed, dx_ball, dy_ball, dist_ball, valid, team0, team1/ball flags below
FRAME_FEATS = 8


def _vel(a, clip_id):
    """Centred-free backward difference inside a clip (metres/frame); 0 at clip start."""
    v = np.zeros_like(a)
    v[1:] = a[1:] - a[:-1]
    start = np.r_[True, clip_id[1:] != clip_id[:-1]]
    v[start] = 0
    return v


def build_features(players, ball, clip_id):
    """players [N,22,2], ball [N,2] (NaN = missing) -> X [N, 23*ENT_FEATS + FRAME_FEATS] float32.

    Only past and current frames are used for every feature, so the model can run causally.
    """
    N = len(ball)
    ent = np.concatenate([players, ball[:, None]], 1)              # [N,23,2]
    valid = ~np.isnan(ent[..., 0])
    # forward fill missing values within a clip (causal), then zero for leading gaps
    filled = ent.copy()
    for k in range(N_ENT):
        for c in range(2):
            col = filled[:, k, c]
            idx = np.where(valid[:, k], np.arange(N), 0)
            np.maximum.accumulate(idx, out=idx)
            col[:] = col[idx]
    filled = np.nan_to_num(filled, nan=0.0)
    v = _vel(filled, clip_id)
    v[~valid] = 0
    v = np.clip(v, -1.5, 1.5)                                    # >45 m/s is a tracking jump
    sp = np.linalg.norm(v, axis=-1, keepdims=True)
    rel = filled - filled[:, 22:23]
    dist = np.linalg.norm(rel, axis=-1, keepdims=True)
    pos = (filled - [PITCH_L / 2, PITCH_W / 2]) / [PITCH_L / 2, PITCH_W / 2]
    team = np.zeros((N, N_ENT, 2), np.float32)
    team[:, :11, 0] = 1
    team[:, 11:22, 1] = 1                                        # ball: both zero
    F = np.concatenate([pos, v * 10, sp * 10, rel / 20, np.minimum(dist, 40) / 20, valid[..., None], team], -1)
    # frame-level: ball acceleration, speed change, nearest player distance of each team, ball valid
    bv = v[:, 22]
    ba = _vel(bv, clip_id)
    bsp = sp[:, 22, 0]
    dsp = np.r_[0, np.diff(bsp)]
    pd0 = dist[:, :11, 0].min(1)
    pd1 = dist[:, 11:22, 0].min(1)
    G = np.stack([ba[:, 0] * 10, ba[:, 1] * 10, np.linalg.norm(ba, axis=1) * 10, dsp * 10,
                  np.minimum(pd0, 20) / 10, np.minimum(pd1, 20) / 10,
                  valid[:, 22].astype(float), np.minimum(np.minimum(pd0, pd1), 20) / 10], 1)
    X = np.concatenate([F.reshape(N, -1), G], 1).astype(np.float32)
    return X


def simulate_tracker_noise(players, ball, clip_id, rng, pos_sigma=0.3, ball_sigma=0.4,
                           ball_drop=0.10, player_drop=0.01, id_swap_rate=0.002):
    """Simulated online-tracker errors on pitch coordinates (metres).

    - slowly varying position error (AR(1), sigma pos_sigma) + white jitter
    - ball dropouts in bursts (total rate ~ball_drop), short player dropouts
    - occasional identity swaps between nearby teammates for ~1-3 s
    """
    P = players.copy()
    B = ball.copy()
    N = len(B)
    a = 0.95

    def ar(shape, sigma):
        e = rng.normal(0, sigma * np.sqrt(1 - a * a), shape).astype(np.float32)
        for t in range(1, shape[0]):
            e[t] += a * e[t - 1]
        return e
    P += ar((N, 22, 2), pos_sigma) + rng.normal(0, 0.05, (N, 22, 2)).astype(np.float32)
    B += ar((N, 2), ball_sigma) + rng.normal(0, 0.1, (N, 2)).astype(np.float32)
    # ball dropout bursts: mean length 15 frames
    n_burst = int(N * ball_drop / 15)
    for s in rng.integers(0, N, n_burst):
        B[s:s + rng.integers(5, 30)] = np.nan
    n_burst = int(N * 22 * player_drop / 10)
    for s, k in zip(rng.integers(0, N, n_burst), rng.integers(0, 22, n_burst)):
        P[s:s + rng.integers(3, 20), k] = np.nan
    # id swaps between the two closest teammates
    for s in rng.integers(0, N, int(N * id_swap_rate)):
        k = rng.integers(0, 22)
        base = 0 if k < 11 else 11
        d = np.linalg.norm(P[s, base:base + 11] - P[s, k], axis=1)
        d[k - base] = np.inf
        j = base + int(np.nanargmin(d)) if np.isfinite(np.nanmin(d)) else k
        e = min(N, s + rng.integers(30, 90))
        e = s + int(np.argmax(clip_id[s:e] != clip_id[s])) if (clip_id[s:e] != clip_id[s]).any() else e
        P[s:e, [k, j]] = P[s:e, [j, k]]
    return P, B
