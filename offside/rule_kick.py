"""Rule-based kick (pass) detection baseline, compared with Module A.

A kick at frame t is declared when
  - the ball velocity changes sharply: |v(t+k) - v(t-k)| > a_thr  (m/frame, on ball
    positions smoothed with a centred moving average of w frames),
  - it is a local maximum of that change within +-5 frames (same clip),
  - the nearest player is within r_thr metres of the ball at t, and
  - the ball moves at more than s_thr m/frame afterwards.
Kicking team = team of the nearest player. Refractory period 10 frames.

Parameters are grid-searched on the four training folds (clean tracks), the fifth fold is
predicted: same 5-fold protocol and same jF1@5 metric as Module A. Detected kicks are then
fed to the rule-based offside judge for the end-to-end comparison.

Run:  .venv/bin/python -m offside.rule_kick
Output: results/rule_kick/{preds.json,metrics.json}, results/kick_comparison.md
"""
import itertools
import json

import numpy as np

from .data import Match, N_FOLDS, ROOT, CLIP_FRAMES
from .features import simulate_tracker_noise
from .module_a import event_teams, kick_metrics, match, EVAL_NOISE_SEED, PEAK
from .rule import judge

OUT = ROOT / 'results/rule_kick'
WS = (1, 3, 5)
KS = (2, 3, 4)
A_THR = (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)
R_THR = (1.0, 1.5, 2.0, 3.0)
S_THR = (0.0, 0.1, 0.2, 0.3)


def ball_signals(ball, clip_id, w, k):
    """Velocity change and post-kick speed per frame (NaN-safe, never crossing clips)."""
    n = len(ball)
    dv = np.zeros(n, np.float32)
    post = np.zeros(n, np.float32)
    for c in np.unique(clip_id):
        idx = np.where(clip_id == c)[0]
        b = ball[idx].astype(np.float64)
        ok = ~np.isnan(b[:, 0])
        if ok.sum() < 2:
            continue
        t = np.arange(len(b))
        b = np.stack([np.interp(t, t[ok], b[ok, j]) for j in range(2)], 1)   # fill gaps
        if w > 1:
            ker = np.ones(w) / w
            b = np.stack([np.convolve(np.pad(b[:, j], w // 2, mode='edge'), ker, 'valid') for j in range(2)], 1)
        v = np.gradient(b, axis=0)
        vf = np.roll(v, -k, 0)
        vb = np.roll(v, k, 0)
        d = np.linalg.norm(vf - vb, axis=1)
        d[:k] = 0
        d[-k:] = 0
        sp = np.linalg.norm(vf, axis=1)
        sp[-k:] = 0
        # frames where the ball itself was missing get no detection
        miss = ~ok
        d[miss] = 0
        dv[idx] = d
        post[idx] = sp
    return dv, post


def nearest_player(players, ball):
    d = np.linalg.norm(players - ball[:, None], axis=2)
    d = np.where(np.isnan(d), np.inf, d)
    j = d.argmin(1)
    return d[np.arange(len(d)), j], (j >= 11).astype(int)


def detect(dv, post, dist, clip_id, a, r, s, mask=None):
    cand = np.where((dv > a) & (dist < r) & (post > s) if mask is None else
                    (dv > a) & (dist < r) & (post > s) & mask)[0]
    keep = []
    for t in cand:
        lo, hi = max(0, t - PEAK), min(len(dv), t + PEAK + 1)
        same = clip_id[lo:hi] == clip_id[t]
        if dv[t] >= dv[lo:hi][same].max():
            keep.append(t)
    out = []
    for t in sorted(keep, key=lambda t: -dv[t]):
        if all(abs(t - u) > 10 for u in out):
            out.append(t)
    return sorted(out)


def run(m, players, ball, params_by_fold=None):
    fold = np.array([m.fold_of_clip(c) for c in m.clip_id])
    teams = event_teams(m)
    gt = [e['g'] for e in m.events]
    sig = {(w, k): ball_signals(ball, m.clip_id, w, k) for w in WS for k in KS}
    # nearest player at the (smoothed-free) ball position, ball gaps interpolated within clip
    bfill = ball.copy()
    for c in np.unique(m.clip_id):
        idx = np.where(m.clip_id == c)[0]
        ok = ~np.isnan(ball[idx, 0])
        if ok.sum() >= 2:
            t = np.arange(len(idx))
            for j in range(2):
                bfill[idx, j] = np.interp(t, t[ok], ball[idx][ok, j])
    dist, team = nearest_player(players, bfill)
    tune = params_by_fold is None
    if tune:
        # detections never cross clips and folds are whole clips, so detect once per setting
        # and restrict to the training folds afterwards
        params_by_fold = {}
        best = {f: (-1, None) for f in range(N_FOLDS)}
        for (w, k), a, r, s in itertools.product(sig, A_THR, R_THR, S_THR):
            dv, post = sig[(w, k)]
            allp = np.array(detect(dv, post, dist, m.clip_id, a, r, s), int)
            for f in range(N_FOLDS):
                pk = [int(p) for p in allp if fold[p] != f]
                g_tr = [g for g in gt if fold[g] != f]
                j = kick_metrics(pk, {p: int(team[p]) for p in pk}, g_tr, teams)['jF1']
                if j > best[f][0]:
                    best[f] = (j, dict(w=w, k=k, a=a, r=r, s=s))
        params_by_fold = {f: b[1] for f, b in best.items()}
    preds = []
    for f in range(N_FOLDS):
        p = params_by_fold[f]
        dv, post = sig[(p['w'], p['k'])]
        for t in detect(dv, post, dist, m.clip_id, p['a'], p['r'], p['s'], fold == f):
            preds.append(dict(g=int(t), team=int(team[t]), fold=f))
    pk = [d['g'] for d in preds]
    pt = {d['g']: d['team'] for d in preds}
    met = kick_metrics(pk, pt, gt, teams)
    met['tol3'] = kick_metrics(pk, pt, gt, teams, tol=3)['jF1']
    met['tol1'] = kick_metrics(pk, pt, gt, teams, tol=1)['jF1']
    lat = [p['k'] + PEAK for p in params_by_fold.values()]
    met['latency_frames'] = float(np.mean(lat))
    return preds, met, params_by_fold


def offside_end_to_end(m, players, ball, preds, tol_by_fold):
    """Rule-based offside judge on the given kicks; same accounting as offside.evaluate."""
    from .evaluate import Scorer, boundary_players
    teams = event_teams(m)
    gt_g = [e['g'] for e in m.events]
    ev_by_g = {e['g']: e for e in m.events}
    pairs = {p: g for p, g in match([d['g'] for d in preds], gt_g)}
    s = Scorer()
    for d in preds:
        g, team = d['g'], d['team']
        f = m.fold_of_clip(m.clip_id[g])
        h = m.pos_g(g)
        b = ball[h]
        if np.isnan(b[0]):
            near = [x for x in range(max(0, h - 15), min(m.n, h + 16))
                    if m.clip_id[x] == m.clip_id[h] and not np.isnan(ball[x, 0])]
            b = ball[min(near, key=lambda x: abs(x - h))] if near else b
        pred = judge(players[h], b, team, tol_by_fold[str(f)] if str(f) in tol_by_fold else tol_by_fold[f])[0]
        if g in pairs:
            e = ev_by_g[pairs[g]]
            s.add(pred, e['offside'], f, boundary_players(m, e, teams[e['g']]))
        else:
            s.add(pred, [], f)
    matched = set(pairs.values())
    for e in m.events:
        if e['g'] not in matched:
            s.add([], e['offside'], m.fold_of_clip(e['clip_id']))
    return s.result()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = Match()
    noisy = simulate_tracker_noise(m.players, m.ball, m.clip_id, np.random.default_rng(EVAL_NOISE_SEED))
    res = {}
    preds_c, met_c, params = run(m, m.players, m.ball)                 # tuned on clean training folds
    preds_n, met_n, _ = run(m, *noisy, params_by_fold=params)          # same parameters, noisy input
    preds_nt, met_nt, params_nt = run(m, *noisy)                       # re-tuned on noisy training folds
    json.dump(dict(clean=preds_c, noisy=preds_n, noisy_retuned=preds_nt), open(OUT / 'preds.json', 'w'))
    final = json.load(open(ROOT / 'results/final_results.json'))
    tol = final['tuned']['rule_tol_m']
    a_preds = json.load(open(ROOT / 'results/module_a/preds.json'))
    res['kick'] = dict(rule_clean=met_c, rule_noisy=met_n, rule_noisy_retuned=met_nt,
                       moduleA_clean=final['module_a']['clean'], moduleA_noisy=final['module_a']['noisy'],
                       rule_params=params, rule_params_noisy_retuned=params_nt)
    res['offside_rule_judge'] = dict(
        gt_kick_clean=final['conditions']['C1_gt_kick_clean']['rule'],
        rule_kick_clean=offside_end_to_end(m, m.players, m.ball, preds_c, tol),
        moduleA_kick_clean=offside_end_to_end(m, m.players, m.ball, a_preds['clean'], tol),
        rule_kick_noisy=offside_end_to_end(m, *noisy, preds_n, tol),
        rule_kick_noisy_retuned=offside_end_to_end(m, *noisy, preds_nt, tol),
        moduleA_kick_noisy=offside_end_to_end(m, *noisy, a_preds['noisy'], tol))
    json.dump(res, open(OUT / 'metrics.json', 'w'), indent=2, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
