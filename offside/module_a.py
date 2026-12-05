"""Module A: 1D TCN kick (pass) detector + passer team, trained with 5 temporal folds.

Fixed-lag causal model: the score for frame t is emitted once frame t+LAG has been seen
(LAG = 8 frames, ~0.27 s). Kicks are decided by peak picking (local max over +-PEAK
frames above a threshold tuned on an inner validation fold, refractory NMS of 10 frames).

Out-of-fold predictions are written for two inputs:
  clean  - labelled tracks
  noisy  - labelled tracks + simulated tracker noise (fixed evaluation seed)

Run:  .venv/bin/python -m offside.module_a
Output: results/module_a/preds_{clean,noisy}.json, results/module_a/metrics.json
"""
import json
import os
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Match, passing_team, N_FOLDS, FPS, ROOT
from .features import build_features, simulate_tracker_noise, N_ENT, ENT_FEATS

OUT = ROOT / 'results/module_a'
LAG = 8
PEAK = 5
TOL = 5
SEEDS = (0, 1, 2)
STEPS = 2500
CROP = 384
EVAL_NOISE_SEED = 12345
TRAIN_NOISE_SEEDS = (101, 102)


# ---------------------------------------------------------------- data variants
def event_teams(m):
    """Passing team per GT event: team of labelled offside players, else nearest player to ball."""
    out = {}
    for e in m.events:
        if e['offside']:
            out[e['g']] = int(e['offside'][0] >= 11)
        else:
            out[e['g']] = passing_team(m.players[e['gpos']], m.ball_at(e['gpos']))[0]
    return out


def variants(m, noise_seeds):
    """Feature arrays for flips (x-flip swaps teams so team 1 keeps attacking +x) and noise."""
    team = np.full(m.n, -1, np.int64)
    for g, t in event_teams(m).items():
        team[max(0, g - 3):g + 4] = t
    out = []
    sources = [(m.players, m.ball)]
    for s in noise_seeds:
        sources.append(simulate_tracker_noise(m.players, m.ball, m.clip_id, np.random.default_rng(s)))
    for P, B in sources:
        for fx in (False, True):
            for fy in (False, True):
                P2, B2 = P.copy(), B.copy()
                tm = team.copy()
                if fx:
                    P2[..., 0] = 105 - P2[..., 0]
                    B2[..., 0] = 105 - B2[..., 0]
                    P2 = np.concatenate([P2[:, 11:], P2[:, :11]], 1)
                    tm = np.where(tm >= 0, 1 - tm, -1)
                if fy:
                    P2[..., 1] = 68 - P2[..., 1]
                    B2[..., 1] = 68 - B2[..., 1]
                out.append((build_features(P2, B2, m.clip_id), tm))
    return out


# ---------------------------------------------------------------- model
class TCN(nn.Module):
    def __init__(self, d_in, ch=128, dil=(1, 2, 4, 8, 16, 32), drop=0.2):
        super().__init__()
        self.inp = nn.Conv1d(d_in, ch, 1)
        self.convs = nn.ModuleList([nn.Conv1d(ch, ch, 3, dilation=d) for d in dil])
        self.norms = nn.ModuleList([nn.GroupNorm(8, ch) for _ in dil])
        self.dil = dil
        self.drop = nn.Dropout(drop)
        self.head = nn.Conv1d(ch, 3, 1)          # kick logit, team logit (team 1), unused spare

    def forward(self, x):                        # x [B,T,D] -> [B,T,3], causal
        h = self.inp(x.transpose(1, 2))
        for conv, norm, d in zip(self.convs, self.norms, self.dil):
            h = h + self.drop(F.gelu(norm(conv(F.pad(h, (2 * d, 0))))))
        return self.head(h).transpose(1, 2)


def shuffle_players(x, rng):
    """Permute player blocks within each team (model must not rely on id order)."""
    B, T, D = x.shape
    ent = x[..., :N_ENT * ENT_FEATS].reshape(B, T, N_ENT, ENT_FEATS)
    for b in range(B):
        perm = np.r_[rng.permutation(11), 11 + rng.permutation(11), 22]
        ent[b] = ent[b][:, perm]
    return x


def gaussian_target(kick, sigma=1.5):
    k = np.arange(-6, 7)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    t = np.convolve(kick, w, mode='same')
    return np.clip(t, 0, 1).astype(np.float32)


def train_one(args):
    test_fold, seed = args
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Match()
    val_fold = (test_fold + 1) % N_FOLDS
    fold = np.array([m.fold_of_clip(c) for c in m.clip_id])
    var = variants(m, TRAIN_NOISE_SEEDS)
    target = gaussian_target(m.kick)
    tr_idx = np.where((fold != test_fold) & (fold != val_fold))[0]
    # contiguous training segments
    segs = np.split(tr_idx, np.where(np.diff(tr_idx) != 1)[0] + 1)
    segs = [s for s in segs if len(s) > CROP + LAG]
    mean = var[0][0][tr_idx].mean(0)
    std = var[0][0][tr_idx].std(0) + 1e-3
    model = TCN(var[0][0].shape[1])
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
    for step in range(STEPS):
        xs, ys, ts = [], [], []
        for _ in range(16):
            s = segs[rng.integers(len(segs))]
            a = s[0] + rng.integers(0, len(s) - CROP - LAG)
            X, tm = var[rng.integers(len(var))]
            xs.append((X[a:a + CROP + LAG] - mean) / std)
            ys.append(target[a:a + CROP])                     # output at t+LAG predicts frame t
            ts.append(tm[a:a + CROP])
        x = torch.tensor(shuffle_players(np.stack(xs), rng))
        y = torch.tensor(np.stack(ys))
        tt = torch.tensor(np.stack(ts))
        out = model(x)[:, LAG:]
        w = 1 + 30 * y
        loss = F.binary_cross_entropy_with_logits(out[..., 0], y, weight=w)
        mask = tt >= 0
        if mask.any():
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(out[..., 1][mask], tt[mask].float())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    res = {}
    with torch.no_grad():
        for name, src in (('clean', (m.players, m.ball)),
                          ('noisy', simulate_tracker_noise(m.players, m.ball, m.clip_id,
                                                           np.random.default_rng(EVAL_NOISE_SEED)))):
            X = (build_features(*src, m.clip_id) - mean) / std
            o = model(torch.tensor(X)[None])[0].numpy()
            # align: output at t+LAG belongs to frame t
            kick = np.full(m.n, -20.0, np.float32)
            team = np.zeros(m.n, np.float32)
            kick[:-LAG] = o[LAG:, 0]
            team[:-LAG] = o[LAG:, 1]
            res[name] = (1 / (1 + np.exp(-kick)), 1 / (1 + np.exp(-team)))
    np.savez_compressed(OUT / f'scores_f{test_fold}_s{seed}.npz',
                        **{f'{k}_{i}': v[i] for k, v in res.items() for i in range(2)})
    return test_fold, seed


# ---------------------------------------------------------------- decoding / metrics
def pick_peaks(score, clip_id, thr):
    """Local maxima over +-PEAK frames, above thr, refractory 10 frames, within a clip."""
    n = len(score)
    cand = []
    for t in np.where(score > thr)[0]:
        lo, hi = max(0, t - PEAK), min(n, t + PEAK + 1)
        if score[t] >= score[lo:hi][clip_id[lo:hi] == clip_id[t]].max():
            cand.append(t)
    keep = []
    for t in sorted(cand, key=lambda t: -score[t]):
        if all(abs(t - k) > 10 for k in keep):
            keep.append(t)
    return sorted(keep)


def match(pred, gt, tol=TOL):
    """One-to-one matching by smallest time difference. Returns list of (p, g)."""
    gs = np.sort(np.asarray(gt))
    pairs = []
    for p in pred:
        lo, hi = np.searchsorted(gs, p - tol), np.searchsorted(gs, p + tol, side='right')
        pairs += [(abs(p - int(g)), p, int(g)) for g in gs[lo:hi]]
    pairs.sort()
    up, ug, out = set(), set(), []
    for _, p, g in pairs:
        if p not in up and g not in ug:
            up.add(p)
            ug.add(g)
            out.append((p, g))
    return out


def kick_metrics(pred, pred_team, gt, gt_team, tol=TOL):
    mt = match(pred, gt, tol)
    tp = sum(pred_team[p] == gt_team[g] for p, g in mt)
    P = tp / max(len(pred), 1)
    R = tp / max(len(gt), 1)
    err = [abs(p - g) for p, g in mt]
    return dict(n_pred=len(pred), n_gt=len(gt), matched=len(mt), team_correct=int(tp),
                precision=P, recall=R, jF1=2 * P * R / max(P + R, 1e-9),
                timing_mae_frames=float(np.mean(err)) if err else None,
                team_acc=tp / max(len(mt), 1))


def assemble():
    m = Match()
    fold = np.array([m.fold_of_clip(c) for c in m.clip_id])
    teams = event_teams(m)
    gt = [e['g'] for e in m.events]
    out, metrics = {}, {}
    for cond in ('clean', 'noisy'):
        score = np.zeros(m.n, np.float32)
        tprob = np.zeros(m.n, np.float32)
        thr_used = {}
        for f in range(N_FOLDS):
            zs = [np.load(OUT / f'scores_f{f}_s{s}.npz') for s in SEEDS]
            sc = np.mean([z[f'{cond}_0'] for z in zs], 0)
            tp_ = np.mean([z[f'{cond}_1'] for z in zs], 0)
            # threshold from the inner validation fold of the same models (clean input)
            vf = (f + 1) % N_FOLDS
            vsc = np.mean([z['clean_0'] for z in zs], 0)
            vtp = np.mean([z['clean_1'] for z in zs], 0)
            vmask = fold == vf
            vgt = [g for g in gt if vmask[g]]
            best = (-1, 0.5)
            for thr in np.arange(0.15, 0.85, 0.025):
                pk = [p for p in pick_peaks(np.where(vmask, vsc, 0), m.clip_id, thr)]
                pt = {p: int(vtp[p] > 0.5) for p in pk}
                j = kick_metrics(pk, pt, vgt, teams)['jF1']
                if j > best[0]:
                    best = (j, thr)
            thr_used[f] = float(best[1])
            mask = fold == f
            score[mask] = sc[mask]
            tprob[mask] = tp_[mask]
            score_f = np.where(mask, sc, 0)
            for p in pick_peaks(score_f, m.clip_id, best[1]):
                out.setdefault(cond, []).append(dict(g=int(p), team=int(tp_[p] > 0.5), score=float(sc[p]),
                                                     fold=f))
        preds = sorted(out[cond], key=lambda d: d['g'])
        out[cond] = preds
        pk = [d['g'] for d in preds]
        pt = {d['g']: d['team'] for d in preds}
        met = kick_metrics(pk, pt, gt, teams)
        met['thresholds'] = thr_used
        met['tol1'] = kick_metrics(pk, pt, gt, teams, tol=1)['jF1']
        met['tol3'] = kick_metrics(pk, pt, gt, teams, tol=3)['jF1']
        met['latency_frames'] = LAG + PEAK
        met['latency_ms'] = (LAG + PEAK) / FPS * 1000
        metrics[cond] = met
        np.save(OUT / f'score_{cond}.npy', score)
        np.save(OUT / f'team_{cond}.npy', tprob)
    json.dump(out, open(OUT / 'preds.json', 'w'))
    model = TCN(N_ENT * ENT_FEATS + 8)
    metrics['params'] = sum(p.numel() for p in model.parameters())
    json.dump(metrics, open(OUT / 'metrics.json', 'w'), indent=2)
    print(json.dumps(metrics, indent=2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if '--assemble' not in sys.argv:
        jobs = [(f, s) for f in range(N_FOLDS) for s in SEEDS
                if not (OUT / f'scores_f{f}_s{s}.npz').exists()]
        t0 = time.time()
        with Pool(min(15, len(jobs) or 1)) as pool:
            for f, s in pool.imap_unordered(train_one, jobs):
                print(f'fold {f} seed {s} done  {time.time() - t0:.0f}s', flush=True)
    assemble()


if __name__ == '__main__':
    main()
