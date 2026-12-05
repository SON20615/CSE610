"""Real-tracking experiment: rule-based vs learned modules on tracks from the video.

Clips  0-23 (folds 0-1): training         (detector was trained on clips 0-35)
Clips 24-35 (fold 2)   : validation / tuning
Clips 36-59 (folds 3-4): test, never seen by the detector, the tracker settings or any model

Kick detectors (all decide from tracker output on the test clips)
  rule_gt     rule, parameters tuned on labelled tracks (clips 0-35)
  rule_real   rule, parameters tuned on tracker tracks (clips 0-35)
  A_sim       Module A trained on labelled + simulated-noise tracks, threshold on tracker val
  A_real      Module A trained on labelled + simulated-noise + tracker tracks, threshold on tracker val
Offside judges
  rule        level tolerance tuned on tracker tracks (clips 0-35, labelled kicks)
  B_real      Module B+ (geometric tokens) trained on labelled + noise + tracker tracks,
              threshold on tracker val
Predicted players are tracker slots; they are mapped to labelled player ids at the kick
frame by Hungarian matching on pitch position (2 m gate) for scoring only.

Run:  .venv/bin/python -m tracking.eval_real
"""
import json
import os
import time
from multiprocessing import Pool

os.environ['MODULE_B_GEO'] = '1'

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from offside.data import Match, ROOT, ATTACK_SIGN, PITCH_L
from offside.features import build_features, simulate_tracker_noise
from offside.rule import judge, offside_line
from offside import module_a as A
from offside import module_b as MB
from offside import rule_kick as RK
from offside.evaluate import Scorer, boundary_players

OUT = ROOT / 'results/real_tracking'
TRAIN = range(0, 24)
VAL = range(24, 36)
TEST = range(36, 60)
SEEDS = (0, 1, 2)
TRACKS = ROOT / 'data/tracking/tracks.npz'


def load():
    m = Match()
    z = np.load(TRACKS)
    return m, z['players'], z['ball']


def clip_mask(m, rng):
    return np.isin(m.clip_id, list(rng))


# ------------------------------------------------------------------ Module A
def flips(P, B, team):
    out = []
    for fx in (False, True):
        for fy in (False, True):
            P2, B2, tm = P.copy(), B.copy(), team.copy()
            if fx:
                P2[..., 0] = 105 - P2[..., 0]
                B2[..., 0] = 105 - B2[..., 0]
                P2 = np.concatenate([P2[:, 11:], P2[:, :11]], 1)
                tm = np.where(tm >= 0, 1 - tm, -1)
            if fy:
                P2[..., 1] = 68 - P2[..., 1]
                B2[..., 1] = 68 - B2[..., 1]
            out.append((P2, B2, tm))
    return out


def train_a(args):
    variant, seed = args
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m, TP, TB = load()
    team = np.full(m.n, -1, np.int64)
    for g, t in A.event_teams(m).items():
        team[max(0, g - 3):g + 4] = t
    sources = [(m.players, m.ball)] + [simulate_tracker_noise(m.players, m.ball, m.clip_id, np.random.default_rng(s))
                                       for s in A.TRAIN_NOISE_SEEDS]
    if variant == 'A_real':
        sources.append((TP, TB))
    feats = [[(build_features(P, B, m.clip_id), tm) for P, B, tm in flips(P0, B0, team)] for P0, B0 in sources]
    target = A.gaussian_target(m.kick)
    tr_idx = np.where(clip_mask(m, TRAIN))[0]
    segs = [s for s in np.split(tr_idx, np.where(np.diff(tr_idx) != 1)[0] + 1) if len(s) > A.CROP + A.LAG]
    mean = feats[0][0][0][tr_idx].mean(0)
    std = feats[0][0][0][tr_idx].std(0) + 1e-3
    model = A.TCN(feats[0][0][0].shape[1])
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=A.STEPS)
    for step in range(A.STEPS):
        xs, ys, ts = [], [], []
        for _ in range(16):
            s = segs[rng.integers(len(segs))]
            a = s[0] + rng.integers(0, len(s) - A.CROP - A.LAG)
            src = feats[rng.integers(len(feats))]
            X, tm = src[rng.integers(len(src))]
            xs.append((X[a:a + A.CROP + A.LAG] - mean) / std)
            ys.append(target[a:a + A.CROP])
            ts.append(tm[a:a + A.CROP])
        x = torch.tensor(A.shuffle_players(np.stack(xs), rng))
        y = torch.tensor(np.stack(ys))
        tt = torch.tensor(np.stack(ts))
        out = model(x)[:, A.LAG:]
        loss = F.binary_cross_entropy_with_logits(out[..., 0], y, weight=1 + 30 * y)
        mask = tt >= 0
        if mask.any():
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(out[..., 1][mask], tt[mask].float())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        X = (build_features(TP, TB, m.clip_id) - mean) / std
        o = model(torch.tensor(X)[None])[0].numpy()
    kick = np.full(m.n, -20.0, np.float32)
    tp = np.zeros(m.n, np.float32)
    kick[:-A.LAG] = o[A.LAG:, 0]
    tp[:-A.LAG] = o[A.LAG:, 1]
    np.savez_compressed(OUT / f'{variant}_s{seed}.npz', kick=1 / (1 + np.exp(-kick)), team=1 / (1 + np.exp(-tp)))
    return variant, seed


def a_preds(m, variant):
    zs = [np.load(OUT / f'{variant}_s{s}.npz') for s in SEEDS]
    sc = np.mean([z['kick'] for z in zs], 0)
    tp = np.mean([z['team'] for z in zs], 0)
    teams = A.event_teams(m)
    vm = clip_mask(m, VAL)
    vgt = [e['g'] for e in m.events if vm[e['g']]]
    best = (-1, 0.5)
    for thr in np.arange(0.1, 0.9, 0.025):
        pk = A.pick_peaks(np.where(vm, sc, 0), m.clip_id, thr)
        j = A.kick_metrics(pk, {p: int(tp[p] > 0.5) for p in pk}, vgt, teams)['jF1']
        if j > best[0]:
            best = (j, float(thr))
    tm = clip_mask(m, TEST)
    pk = A.pick_peaks(np.where(tm, sc, 0), m.clip_id, best[1])
    return [dict(g=int(p), team=int(tp[p] > 0.5)) for p in pk], dict(threshold=best[1], val_jF1=best[0])


# ------------------------------------------------------------------ rule kick
def rule_kick_preds(m, P, B, tuneP, tuneB):
    """Tune on clips 0-35 of (tuneP, tuneB), detect on the test clips of (P, B)."""
    teams = A.event_teams(m)

    def prep(PP, BB):
        sig = {(w, k): RK.ball_signals(BB, m.clip_id, w, k) for w in RK.WS for k in RK.KS}
        bf = BB.copy()
        for c in range(60):
            idx = np.where(m.clip_id == c)[0]
            ok = ~np.isnan(BB[idx, 0])
            if ok.sum() >= 2:
                t = np.arange(len(idx))
                for j in range(2):
                    bf[idx, j] = np.interp(t, t[ok], BB[idx][ok, j])
        dist, team = RK.nearest_player(PP, bf)
        return sig, dist, team
    sig, dist, team = prep(tuneP, tuneB)
    tr = clip_mask(m, range(0, 36))
    gtr = [e['g'] for e in m.events if tr[e['g']]]
    best = (-1, None)
    import itertools
    for (w, k), a, r, s in itertools.product(sig, RK.A_THR, RK.R_THR, RK.S_THR):
        pk = [p for p in RK.detect(*sig[(w, k)], dist, m.clip_id, a, r, s) if tr[p]]
        j = A.kick_metrics(pk, {p: int(team[p]) for p in pk}, gtr, teams)['jF1']
        if j > best[0]:
            best = (j, dict(w=w, k=k, a=a, r=r, s=s))
    p = best[1]
    sig, dist, team = prep(P, B)
    tm = clip_mask(m, TEST)
    pk = [q for q in RK.detect(*sig[(p['w'], p['k'])], dist, m.clip_id, p['a'], p['r'], p['s']) if tm[q]]
    return [dict(g=int(q), team=int(team[q])) for q in pk], dict(params=p, tune_jF1=best[0])


# ------------------------------------------------------------------ slot <-> labelled id
def slot_map(m, TP, g):
    """{slot: labelled entity} at video frame g (2 m gate, same team only)."""
    G = m.players[m.pos_g(g)]
    Pp = TP[g]
    out = {}
    for t in (0, 1):
        gi = [k for k in range(t * 11, t * 11 + 11) if not np.isnan(G[k, 0])]
        pi = [k for k in range(t * 11, t * 11 + 11) if not np.isnan(Pp[k, 0])]
        if not gi or not pi:
            continue
        D = np.hypot(G[gi, None, 0] - Pp[None, pi, 0], G[gi, None, 1] - Pp[None, pi, 1])
        r, c = linear_sum_assignment(D)
        for a, b in zip(r, c):
            if D[a, b] < 2.0:
                out[pi[b]] = gi[a]
    return out


def to_ids(m, TP, g, slots):
    mp = slot_map(m, TP, g)
    return [mp.get(s, ('unmatched', s)) for s in slots]


# ------------------------------------------------------------------ Module B
def ball_near(B, m, g, search=15):
    c = m.clip_id[g]
    for d in range(search + 1):
        for h in (g - d, g + d):
            if 0 <= h < m.n and m.clip_id[h] == c and not np.isnan(B[h, 0]):
                return B[h]
    return np.array([np.nan, np.nan], np.float32)


def train_b(seed):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m, TP, TB = load()
    teams = A.event_teams(m)
    srcs = [(m.players, m.ball, m.pos_g, False)] + \
           [(*simulate_tracker_noise(m.players, m.ball, m.clip_id, np.random.default_rng(s)), m.pos_g, False)
            for s in A.TRAIN_NOISE_SEEDS] + [(TP, TB, (lambda h: h), True)]
    tr = [e for e in m.events if e['clip_id'] in TRAIN]
    model = MB.SetTransformer()
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, MB.EPOCHS)
    for ep in range(MB.EPOCHS):
        X, Y, YE, YL, M = [], [], [], [], []
        for e in tr:
            team = teams[e['g']]
            line = MB.gt_line(m, e, team)
            for _ in range(4):
                P, B, pg, real = srcs[rng.integers(len(srcs))]
                g = int(np.clip(e['g'] + rng.integers(-MB.JITTER, MB.JITTER + 1), e['clip_id'] * 900, e['clip_id'] * 900 + 899))
                f, order = MB.tokens(P, B, m.clip_id, g, team, pg, flip_y=bool(rng.integers(2)))
                if real:
                    mp = slot_map(m, P, g)
                    y = np.array([float(mp.get(int(k), -1) in e['offside']) for k in order], np.float32)
                else:
                    y = np.isin(order, e['offside']).astype(np.float32)
                X.append(f)
                Y.append(y)
                YE.append(float(len(e['offside']) > 0))
                YL.append(line if np.isfinite(line) else 0.0)
                M.append(np.r_[np.ones(11), np.zeros(12)].astype(np.float32))
        X, Y, YE, YL, M = [torch.tensor(np.array(a)) for a in (X, Y, YE, YL, M)]
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            b = perm[i:i + 64]
            p, ev, ln = model(X[b])
            loss = (F.binary_cross_entropy_with_logits(p, Y[b], weight=(1 + 4 * Y[b]) * M[b], reduction='sum') / M[b].sum()
                    + 0.3 * F.binary_cross_entropy_with_logits(ev, YE[b]) + 0.3 * F.smooth_l1_loss(ln, YL[b], beta=0.05))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    torch.save(model.state_dict(), OUT / f'B_real_s{seed}.pt')
    return 'B_real', seed


def b_models():
    ms = []
    for s in SEEDS:
        mdl = MB.SetTransformer()
        mdl.load_state_dict(torch.load(OUT / f'B_real_s{s}.pt'))
        mdl.eval()
        ms.append(mdl)
    return ms


def b_prob(models, m, P, B, g, team):
    f, order = MB.tokens(P, B, m.clip_id, g, team, lambda h: h)
    with torch.no_grad():
        p = torch.sigmoid(torch.stack([mdl(torch.tensor(f)[None])[0][0] for mdl in models])).mean(0).numpy()
    return {int(order[k]): float(p[k]) for k in range(11)}


# ------------------------------------------------------------------ evaluation
def evaluate(m, TP, TB, kicks, judge_fn, test=True):
    """Score one (kick list, judge) pair on the test clips."""
    rng_ = TEST if test else VAL
    gt_ev = [e for e in m.events if e['clip_id'] in rng_]
    gt_g = [e['g'] for e in gt_ev]
    by_g = {e['g']: e for e in gt_ev}
    teams = A.event_teams(m)
    pairs = {p: g for p, g in A.match([k['g'] for k in kicks], gt_g)}
    s = Scorer()
    for k in kicks:
        g, team = k['g'], k['team']
        pred = to_ids(m, TP, g, judge_fn(g, team))
        if g in pairs:
            e = by_g[pairs[g]]
            s.add(pred, e['offside'], 0, boundary_players(m, e, teams[e['g']]))
        else:
            s.add(pred, [], 0)
    for e in gt_ev:
        if e['g'] not in set(pairs.values()):
            s.add([], e['offside'], 0)
    return s.result()


def categories(m):
    B = m.ball.copy()
    for c in range(60):
        idx = np.arange(c * 900, (c + 1) * 900)
        ok = ~np.isnan(B[idx, 0])
        t = np.arange(900)
        for j in range(2):
            B[idx, j] = np.interp(t, t[ok], m.ball[idx][ok, j])
    gts = sorted(e['g'] for e in m.events)
    cat = {}
    for i, g in enumerate(gts):
        c = m.clip_id[g]
        end = max(min(gts[i + 1] if i + 1 < len(gts) else g + 90, g + 90, (c + 1) * 900 - 1), g + 1)
        dist = np.linalg.norm(B[g:end + 1] - B[g], axis=1).max()
        sp = np.linalg.norm(B[min(g + 4, (c + 1) * 900 - 1)] - B[g]) / 4 * 29.97
        cat[g] = ('short' if dist < 10 else 'mid' if dist < 25 else 'long', 'slow' if sp < 8 else 'fast')
    return cat


def kick_report(m, kicks, cat):
    teams = A.event_teams(m)
    gt = [e['g'] for e in m.events if e['clip_id'] in TEST]
    pk = [k['g'] for k in kicks]
    pt = {k['g']: k['team'] for k in kicks}
    r = A.kick_metrics(pk, pt, gt, teams)
    r['tol1'] = A.kick_metrics(pk, pt, gt, teams, tol=1)['jF1']
    mt = {g: p for p, g in A.match(pk, gt)}
    for ax, keys in ((0, ('short', 'mid', 'long')), (1, ('slow', 'fast'))):
        for key in keys:
            gs = [g for g in gt if cat[g][ax] == key]
            hit = sum(1 for g in gs if g in mt and pt[mt[g]] == teams[g])
            r[f'recall_{key}'] = hit / max(len(gs), 1)
            r[f'n_{key}'] = len(gs)
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs_a = [(v, s) for v in ('A_sim', 'A_real') for s in SEEDS if not (OUT / f'{v}_s{s}.npz').exists()]
    jobs_b = [s for s in SEEDS if not (OUT / f'B_real_s{s}.pt').exists()]
    t0 = time.time()
    with Pool(len(jobs_a) + len(jobs_b) or 1) as pool:
        rs = [pool.apply_async(train_a, (j,)) for j in jobs_a] + [pool.apply_async(train_b, (s,)) for s in jobs_b]
        for r in rs:
            print('done', r.get(), f'{time.time() - t0:.0f}s', flush=True)

    m, TP, TB = load()
    teams = A.event_teams(m)
    cat = categories(m)
    gt_kicks_test = [dict(g=e['g'], team=teams[e['g']]) for e in m.events if e['clip_id'] in TEST]
    kicks, info = {}, {}
    kicks['rule_gt'], info['rule_gt'] = rule_kick_preds(m, TP, TB, m.players, m.ball)
    kicks['rule_real'], info['rule_real'] = rule_kick_preds(m, TP, TB, TP, TB)
    for v in ('A_sim', 'A_real'):
        kicks[v], info[v] = a_preds(m, v)
    kick_res = {k: kick_report(m, v, cat) for k, v in kicks.items()}

    # judges ---------------------------------------------------------
    tr35 = [e for e in m.events if e['clip_id'] < 36]
    best = (-1, 0.0)
    for tol in np.round(np.arange(0, 1.51, 0.05), 2):
        s = Scorer()
        for e in tr35:
            g = e['g']
            pred = to_ids(m, TP, g, judge(TP[g], ball_near(TB, m, g), teams[g], tol)[0])
            s.add(pred, e['offside'], 0)
        if s.result()['player']['f1'] > best[0]:
            best = (s.result()['player']['f1'], float(tol))
    tol = best[1]
    rule_judge = lambda g, team: judge(TP[g], ball_near(TB, m, g), team, tol)[0]
    models = b_models()
    cache = {}

    def bp(g, team):
        if (g, team) not in cache:
            cache[(g, team)] = b_prob(models, m, TP, TB, g, team)
        return cache[(g, team)]
    val_kicks = [dict(g=e['g'], team=teams[e['g']]) for e in m.events if e['clip_id'] in VAL]
    bestb = (-1, 0.5)
    for thr in np.round(np.arange(0.1, 0.91, 0.05), 2):
        r = evaluate(m, TP, TB, val_kicks, lambda g, t: [k for k, p in bp(g, t).items() if p > thr], test=False)
        if r['player']['f1'] > bestb[0]:
            bestb = (r['player']['f1'], float(thr))
    thr = bestb[1]
    b_judge = lambda g, team: [k for k, p in bp(g, team).items() if p > thr]

    off = {}
    for kname, kl in [('gt_kick', gt_kicks_test)] + list(kicks.items()):
        off[kname] = dict(rule=evaluate(m, TP, TB, kl, rule_judge), B_real=evaluate(m, TP, TB, kl, b_judge))
    # reference: labelled tracks + labelled kicks on the same test clips (rule judge)
    ref = Scorer()
    for e in m.events:
        if e['clip_id'] in TEST:
            ref.add(judge(m.players[e['gpos']], m.ball_at(e['gpos']), teams[e['g']], tol)[0], e['offside'], 0)
    res = dict(kick=kick_res, kick_info=info, offside=off, rule_tol=tol, b_threshold=thr,
               reference_labelled_tracks_gt_kick_rule=ref.result(),
               n_test_events=len(gt_kicks_test),
               n_test_offside_players=sum(len(e['offside']) for e in m.events if e['clip_id'] in TEST))
    json.dump(res, open(OUT / 'results.json', 'w'), indent=2, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
