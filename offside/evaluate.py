"""2 x 3 comparison: rule-based vs Module B under three input conditions.

  C1  GT kick frame + GT team      + labelled tracks
  C2  Module A kick + Module A team + labelled tracks
  C3  Module A kick + Module A team + tracks with simulated tracker noise
      (Module A itself also ran on the noisy tracks)

Everything is out-of-fold over 5 contiguous temporal folds (12 clips = 6 min each).
Tuned per test fold, never on it:
  rule     : level tolerance (m), on the other four folds, C1
  Module B : decision threshold, on the inner validation fold, C1

Metrics
  player level : TP / FP / FN over (kick, attacker) pairs; a missed kick turns its labelled
                 offside players into FN, a false kick turns its predicted players into FP
  event level  : "any attacker offside" per kick, same accounting
  boundary     : attackers within 1 m of the labelled-track offside line at a labelled kick

Run:  .venv/bin/python -m offside.evaluate
Output: results/final_results.json, results/final_results.md
"""
import json

import numpy as np

from .data import Match, N_FOLDS, ATTACK_SIGN, ROOT
from .features import simulate_tracker_noise
from .rule import judge, offside_line
from .module_a import event_teams, match, EVAL_NOISE_SEED
from . import module_b as MB

RES = ROOT / 'results'
TOLS = np.round(np.arange(0, 1.01, 0.05), 2)
THRS = np.round(np.arange(0.1, 0.91, 0.05), 2)


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return dict(precision=round(p, 3), recall=round(r, 3), f1=round(2 * p * r / max(p + r, 1e-9), 3),
                tp=int(tp), fp=int(fp), fn=int(fn))


class Scorer:
    def __init__(self):
        self.pt = self.pf = self.pn = 0
        self.et = self.ef = self.en = self.etn = 0
        self.bc = self.bt = 0
        self.fold = {f: [0, 0, 0] for f in range(N_FOLDS)}

    def add(self, pred, gt, fold, boundary=()):
        pred, gt = set(pred), set(gt)
        self.pt += len(pred & gt)
        self.pf += len(pred - gt)
        self.pn += len(gt - pred)
        f = self.fold[fold]
        f[0] += len(pred & gt)
        f[1] += len(pred - gt)
        f[2] += len(gt - pred)
        if pred and gt:
            self.et += 1
        elif pred:
            self.ef += 1
        elif gt:
            self.en += 1
        else:
            self.etn += 1
        for k in boundary:
            self.bt += 1
            self.bc += (k in pred) == (k in gt)

    def result(self):
        fold_f1 = [prf(*v)['f1'] for v in self.fold.values()]
        r = dict(player=prf(self.pt, self.pf, self.pn), event=prf(self.et, self.ef, self.en),
                 event_tn=self.etn, player_f1_fold_mean=round(float(np.mean(fold_f1)), 3),
                 player_f1_fold_std=round(float(np.std(fold_f1)), 3),
                 boundary_acc=round(self.bc / max(self.bt, 1), 3), boundary_n=self.bt)
        return r


def boundary_players(m, e, team):
    P = m.players[e['gpos']]
    line = offside_line(P, team)
    s = ATTACK_SIGN[team]
    return [k for k in range(team * 11, team * 11 + 11)
            if not np.isnan(P[k, 0]) and abs(s * (P[k, 0] - line)) < 1.0]


def main():
    m = Match()
    teams = event_teams(m)
    fold_of_g = lambda g: m.fold_of_clip(m.clip_id[g])
    noisy = simulate_tracker_noise(m.players, m.ball, m.clip_id, np.random.default_rng(EVAL_NOISE_SEED))
    clean = (m.players, m.ball)
    preds_a = json.load(open(RES / 'module_a/preds.json'))
    a_metrics = json.load(open(RES / 'module_a/metrics.json'))
    models = {f: MB.load_models(f) for f in range(N_FOLDS)}

    def ball_at(B, g, search=15):
        c = m.clip_id[g]
        for d in range(search + 1):
            for h in (g - d, g + d):
                if 0 <= h < m.n and m.clip_id[h] == c and not np.isnan(B[h, 0]):
                    return B[h]
        return np.array([np.nan, np.nan], np.float32)

    def rule_pred(src, g, team, tol):
        P, B = src
        h = m.pos_g(g)
        return judge(P[h], ball_at(B, h), team, tol)[0]

    # Module B probabilities are cached per (condition, g, team)
    cacheB = {}

    def b_prob(cond, src, g, team):
        key = (cond, g, team)
        if key not in cacheB:
            cacheB[key] = MB.predict(models[fold_of_g(g)], m, *src, g, team)
        return cacheB[key]

    # ---------------- tuning (C1 only)
    tol_by_fold, thr_by_fold = {}, {}
    for f in range(N_FOLDS):
        best = (-1, 0)
        for tol in TOLS:
            s = Scorer()
            for e in m.events:
                if fold_of_g(e['g']) != f:
                    s.add(rule_pred(clean, e['g'], teams[e['g']], tol), e['offside'], 0)
            if s.result()['player']['f1'] > best[0]:
                best = (s.result()['player']['f1'], tol)
        tol_by_fold[f] = float(best[1])
        vf = (f + 1) % N_FOLDS
        best = (-1, 0.5)
        val = [e for e in m.events if fold_of_g(e['g']) == vf]
        # models of test fold f never saw fold vf (their inner validation fold)
        probs = [(MB.predict(models[f], m, *clean, e['g'], teams[e['g']]), e) for e in val]
        for thr in THRS:
            s = Scorer()
            for (pp, _, _), e in probs:
                s.add([k for k, p in pp.items() if p > thr], e['offside'], 0)
            if s.result()['player']['f1'] > best[0]:
                best = (s.result()['player']['f1'], thr)
        thr_by_fold[f] = float(best[1])

    # ---------------- evaluation
    gt_g = [e['g'] for e in m.events]
    ev_by_g = {e['g']: e for e in m.events}
    conditions = {
        'C1_gt_kick_clean': ([(g, teams[g]) for g in gt_g], clean),
        'C2_moduleA_kick_clean': ([(d['g'], d['team']) for d in preds_a['clean']], clean),
        'C3_moduleA_kick_noisy': ([(d['g'], d['team']) for d in preds_a['noisy']], noisy),
    }
    results = {}
    for cond, (inst, src) in conditions.items():
        pairs = {p: g for p, g in match([g for g, _ in inst], gt_g)} if not cond.startswith('C1') \
            else {g: g for g in gt_g}
        team_of = dict(inst)
        sr, sb, sbe = Scorer(), Scorer(), Scorer()
        matched_gt = set(pairs.values())
        line_err = []
        for g, team in inst:
            f = fold_of_g(g)
            pr = rule_pred(src, g, team, tol_by_fold[f])
            pp, pev, pline = b_prob(cond, src, g, team)
            pb = [k for k, p in pp.items() if p > thr_by_fold[f]]
            pbe = pb if pev > 0.5 else []                 # gate player ids with the event head
            if g in pairs:
                e = ev_by_g[pairs[g]]
                bnd = boundary_players(m, e, teams[e['g']])
                gt = e['offside']
                gl = offside_line(m.players[e['gpos']], teams[e['g']])
                if np.isfinite(gl) and team == teams[e['g']]:
                    line_err.append(abs(pline - gl))
            else:
                bnd, gt = (), []
            sr.add(pr, gt, f, bnd)
            sb.add(pb, gt, f, bnd)
            sbe.add(pbe, gt, f, bnd)
        for e in m.events:                                # missed kicks
            if e['g'] not in matched_gt:
                f = fold_of_g(e['g'])
                for s in (sr, sb, sbe):
                    s.add([], e['offside'], f)
        results[cond] = dict(n_decisions=len(inst), n_matched=len(pairs),
                             rule=sr.result(), module_b=sb.result(), module_b_event_gated=sbe.result(),
                             module_b_line_mae_m=round(float(np.mean(line_err)), 3) if line_err else None)
    out = dict(module_a=a_metrics, tuned=dict(rule_tol_m=tol_by_fold, module_b_thr=thr_by_fold),
               conditions=results, n_events=len(m.events),
               n_offside_events=sum(bool(e['offside']) for e in m.events),
               n_offside_players=sum(len(e['offside']) for e in m.events))
    json.dump(out, open(RES / ('final_results_geo.json' if MB.GEO else 'final_results.json'), 'w'), indent=2)
    write_md(out)
    print(json.dumps(out['conditions'], indent=1))


def write_md(o):
    L = ['# Final results', '',
         f"Events {o['n_events']}, events with offside {o['n_offside_events']}, offside players {o['n_offside_players']}.", '',
         '## Module A (kick + team)', '',
         '| input | jF1@5 | P | R | team acc | timing MAE (frames) | jF1@3 | jF1@1 |', '|---|---|---|---|---|---|---|---|']
    for c in ('clean', 'noisy'):
        a = o['module_a'][c]
        L.append(f"| {c} | {a['jF1']:.3f} | {a['precision']:.3f} | {a['recall']:.3f} | {a['team_acc']:.3f} | "
                 f"{a['timing_mae_frames']:.2f} | {a['tol3']:.3f} | {a['tol1']:.3f} |")
    L += ['', '## Offside (player level F1 / event level F1 / boundary acc)', '',
          '| condition | rule | Module B | Module B (event-gated) |', '|---|---|---|---|']
    for c, r in o['conditions'].items():
        cell = lambda x: f"{x['player']['f1']:.3f} / {x['event']['f1']:.3f} / {x['boundary_acc']:.3f}"
        L.append(f"| {c} | {cell(r['rule'])} | {cell(r['module_b'])} | {cell(r['module_b_event_gated'])} |")
    (RES / ('final_results_geo.md' if MB.GEO else 'final_results.md')).write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
