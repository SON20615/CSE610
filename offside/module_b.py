"""Module B: Set Transformer that finds the attackers beyond the offside line.

Input  : the kick frame from Module A (or the labelled one) and the passing team, and the
         tracks of all 22 players + ball over frames kick-2 .. kick+2.
         Coordinates are expressed in the attacking frame (x' > 0 = towards the goal the
         passing team attacks), so one model serves both teams.
Output : per-player offside logit (main), event offside True/False logit and the offside
         line x' (auxiliary heads).

Training uses labelled kicks of the training folds with augmentation:
  kick-frame jitter of +-3 frames (robustness to Module A timing), y-flip, simulated
  tracker noise (same simulator as Module A).

Run:  .venv/bin/python -m offside.module_b      (after offside.module_a)
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Match, N_FOLDS, ATTACK_SIGN, PITCH_L, PITCH_W, ROOT
from .features import simulate_tracker_noise
from .rule import offside_line
from .module_a import event_teams, TRAIN_NOISE_SEEDS, EVAL_NOISE_SEED
import os

# MODULE_B_GEO=1: add per-frame geometric features (distance to the second-last defender
# and to the halfway line) to every token -> results/module_b_geo
GEO = os.environ.get('MODULE_B_GEO') == '1'
OUT = ROOT / ('results/module_b_geo' if GEO else 'results/module_b')
HALF = 2
SEEDS = (0, 1, 2)
EPOCHS = 150
JITTER = 3
TOK_FEATS = 3 * (2 * HALF + 1) + 4 + (2 * HALF + 1 if GEO else 0)  # per frame x', y', valid; role(3); x'-ball x'; [x'-line x']


def tokens(P, B, clip_id, g, team, pos_g, flip_y=False):
    """Build [23, TOK_FEATS] token features for a kick at video frame g by `team`."""
    s = ATTACK_SIGN[team]
    T = 2 * HALF + 1
    rows = []
    c = clip_id[g]
    for dt in range(-HALF, HALF + 1):
        h = int(np.clip(g + dt, c * 900, c * 900 + 899))
        h = pos_g(h)
        rows.append(np.concatenate([P[h], B[h][None]], 0))
    E = np.stack(rows, 1)                                     # [23,T,2]
    valid = ~np.isnan(E[..., 0])
    # fill missing frames with the nearest valid frame of the same entity
    for k in range(23):
        if valid[k].any() and not valid[k].all():
            idx = np.where(valid[k])[0]
            for t in range(T):
                E[k, t] = E[k, idx[np.argmin(abs(idx - t))]]
    E = np.nan_to_num(E, nan=0.0)
    x = s * (E[..., 0] - PITCH_L / 2) / (PITCH_L / 2)
    y = (E[..., 1] - PITCH_W / 2) / (PITCH_W / 2)
    if flip_y:
        y = -y
    if team == 1:   # attackers first
        order = np.r_[11:22, 0:11, 22]
    else:
        order = np.r_[0:11, 11:22, 22]
    x, y, valid = x[order], y[order], valid[order]
    role = np.zeros((23, 3), np.float32)
    role[:11, 0] = 1
    role[11:22, 1] = 1
    role[22, 2] = 1
    bx = x[22, HALF] if valid[22].any() else 0.0
    f = np.concatenate([x, y, valid.astype(np.float32), role, (x[:, HALF:HALF + 1] - bx)], 1)
    if GEO:
        dxs = np.where(valid[11:22], x[11:22], -np.inf)             # defenders, per frame
        line = -np.sort(-dxs, axis=0)[1]                             # second-last defender x'
        line = np.where(np.isfinite(line), line, 0.0)
        f = np.concatenate([f, (x - line[None]) * 10], 1)          # metres/5.25 scale
    return f.astype(np.float32), order


class SAB(nn.Module):
    def __init__(self, d, h=4):
        super().__init__()
        self.att = nn.MultiheadAttention(d, h, batch_first=True, dropout=0.1)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x):
        a = self.n1(x)
        x = x + self.att(a, a, a, need_weights=False)[0]
        return x + self.ff(self.n2(x))


class SetTransformer(nn.Module):
    def __init__(self, d_in=TOK_FEATS, d=64, layers=3):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        self.sabs = nn.ModuleList([SAB(d) for _ in range(layers)])
        self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.pma = nn.MultiheadAttention(d, 4, batch_first=True)
        self.player = nn.Linear(d, 1)
        self.event = nn.Linear(d, 1)
        self.line = nn.Linear(d, 1)

    def forward(self, x):                      # x [B,23,F]
        h = self.emb(x)
        for s in self.sabs:
            h = s(h)
        z = self.pma(self.seed.expand(len(x), -1, -1), h, h, need_weights=False)[0][:, 0]
        return self.player(h)[..., 0], self.event(z)[:, 0], self.line(z)[:, 0]


def gt_line(m, e, team):
    P = m.players[e['gpos']]
    return ATTACK_SIGN[team] * (offside_line(P, team) - PITCH_L / 2) / (PITCH_L / 2)


def build_train_set(m, events, teams, rng, sources, n_aug):
    X, Y, YE, YL, M = [], [], [], [], []
    for e in events:
        team = teams[e['g']]
        line = gt_line(m, e, team)
        for _ in range(n_aug):
            P, B = sources[rng.integers(len(sources))]
            g = e['g'] + int(rng.integers(-JITTER, JITTER + 1))
            g = int(np.clip(g, e['clip_id'] * 900, e['clip_id'] * 900 + 899))
            f, order = tokens(P, B, m.clip_id, g, team, m.pos_g, flip_y=bool(rng.integers(2)))
            y = np.isin(order, e['offside']).astype(np.float32)
            X.append(f)
            Y.append(y)
            YE.append(float(len(e['offside']) > 0))
            YL.append(line if np.isfinite(line) else 0.0)
            M.append(np.r_[np.ones(11), np.zeros(12)].astype(np.float32))
    return [torch.tensor(np.array(a)) for a in (X, Y, YE, YL, M)]


def train_one(args):
    test_fold, seed = args
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Match()
    teams = event_teams(m)
    sources = [(m.players, m.ball)] + [simulate_tracker_noise(m.players, m.ball, m.clip_id,
                                                              np.random.default_rng(s)) for s in TRAIN_NOISE_SEEDS]
    val_fold = (test_fold + 1) % N_FOLDS
    tr = [e for e in m.events if m.fold_of_clip(e['clip_id']) not in (test_fold, val_fold)]
    model = SetTransformer()
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    for ep in range(EPOCHS):
        X, Y, YE, YL, M = build_train_set(m, tr, teams, rng, sources, 4)
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            b = perm[i:i + 64]
            p, ev, ln = model(X[b])
            pw = torch.full_like(Y[b], 1.0) + 4.0 * Y[b]           # positives are rare
            loss = (F.binary_cross_entropy_with_logits(p, Y[b], weight=pw * M[b], reduction='sum')
                    / M[b].sum()
                    + 0.3 * F.binary_cross_entropy_with_logits(ev, YE[b])
                    + 0.3 * F.smooth_l1_loss(ln, YL[b], beta=0.05))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    torch.save(model.state_dict(), OUT / f'model_f{test_fold}_s{seed}.pt')
    return test_fold, seed


def load_models(f):
    ms = []
    for s in SEEDS:
        mdl = SetTransformer()
        mdl.load_state_dict(torch.load(OUT / f'model_f{f}_s{s}.pt'))
        mdl.eval()
        ms.append(mdl)
    return ms


def predict(models, m, P, B, g, team):
    """Ensemble player probabilities for a kick at g. Returns {entity index: prob}, event prob, line x (m)."""
    f, order = tokens(P, B, m.clip_id, g, team, m.pos_g)
    with torch.no_grad():
        outs = [mdl(torch.tensor(f)[None]) for mdl in models]
    p = torch.sigmoid(torch.stack([o[0][0] for o in outs])).mean(0).numpy()
    ev = float(torch.sigmoid(torch.stack([o[1][0] for o in outs])).mean())
    ln = float(torch.stack([o[2][0] for o in outs]).mean())
    line_x = ATTACK_SIGN[team] * ln * (PITCH_L / 2) + PITCH_L / 2
    return {int(order[k]): float(p[k]) for k in range(11)}, ev, line_x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(f, s) for f in range(N_FOLDS) for s in SEEDS if not (OUT / f'model_f{f}_s{s}.pt').exists()]
    t0 = time.time()
    if jobs:
        with Pool(min(15, len(jobs))) as pool:
            for f, s in pool.imap_unordered(train_one, jobs):
                print(f'fold {f} seed {s} done  {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
