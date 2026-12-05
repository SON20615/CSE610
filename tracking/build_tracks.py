"""Turn raw detector/ByteTrack output into model-ready tracks (same layout as offside.data.Match).

Everything here is causal (uses only the current and past frames), as it would be live:
  team   : colour classifier (team 0 / team 1 / other = referee or false box) trained on
           tracked boxes of the detector-training clips 0-35 matched to labelled boxes;
           a track's team is the running mean of its per-frame probabilities
  slots  : each team has 11 slots; a new track takes a free slot, a slot is freed after the
           track has been lost for 60 frames; extra tracks are ignored
  ball   : per frame the ball detection nearest to the last ball position (gated), or the
           most confident one (conf >= 0.3) when the ball was lost
  metres : static pixel->pitch homography (as soccertrack_pitch_coords.csv), box centres

Output: data/tracking/tracks.npz  players [N,22,2], ball [N,2], slot_track [N,22]
        reports/tracking_quality.json
"""
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import KNeighborsClassifier

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAWT = ROOT / 'data/tracking/raw'
ANN = ROOT / 'data/raw/soccertrack/kaggle/top_view/annotations'
H = np.array(json.load(open(ROOT / 'data/processed/homography_drone.json'))['pixel_to_pitch'])
TRAIN_CLIPS = range(0, 36)
CLIP_FRAMES = 900
SLOT_FREE_AFTER = 60


def to_pitch(uv):
    uv = np.asarray(uv, float).reshape(-1, 2)
    q = np.c_[uv, np.ones(len(uv))] @ H.T
    return q[:, :2] / q[:, 2:3]


def gt_boxes(name):
    """{frame(0-based video): [(team, pid, cx, cy)]} with the labeler's frame offsets."""
    d = pd.read_csv(ANN / f'{name}.csv', header=[0, 1, 2], index_col=0)
    ents = list(dict.fromkeys((t, p) for t, p, _ in d.columns))
    out = {}
    for k in range(CLIP_FRAMES):
        row = k + 1 + (3 if name.endswith('0630_0660') and k >= 310 else 0)
        if row not in d.index:
            continue
        r = d.loc[row]
        lst = []
        for t, p in ents:
            l, tp, w, h = (r[(t, p, a)] for a in ('bb_left', 'bb_top', 'bb_width', 'bb_height'))
            if not np.isnan(l):
                lst.append((t, p, l + w / 2, tp + h / 2))
        out[k] = lst
    return out


def team_training_set(clips):
    X, y = [], []
    for ci in TRAIN_CLIPS:
        z = np.load(RAWT / f'{clips[ci]}.npz')
        P, C = z['players'], z['colour']
        gt = gt_boxes(clips[ci])
        for f in range(0, CLIP_FRAMES, 5):
            idx = np.where(P[:, 0] == f)[0]
            g = [b for b in gt.get(f, []) if b[0] != 'BALL']
            if not len(idx):
                continue
            cx = (P[idx, 3] + P[idx, 5]) / 2
            cy = (P[idx, 4] + P[idx, 6]) / 2
            if g:
                G = np.array([[b[2], b[3]] for b in g])
                D = np.hypot(cx[:, None] - G[None, :, 0], cy[:, None] - G[None, :, 1])
                r, c = linear_sum_assignment(D)
                lab = np.full(len(idx), 2)
                for i, j in zip(r, c):
                    if D[i, j] < 40:
                        lab[i] = int(g[j][0])
            else:
                lab = np.full(len(idx), 2)
            X.append(C[idx])
            y.append(lab)
    return np.concatenate(X), np.concatenate(y)


def build_clip(z, clf):
    P, C, B = z['players'], z['colour'], z['balls']
    out_p = np.full((CLIP_FRAMES, 22, 2), np.nan, np.float32)
    out_tid = np.full((CLIP_FRAMES, 22), -1, np.int32)
    out_b = np.full((CLIP_FRAMES, 2), np.nan, np.float32)
    prob = clf.predict_proba(C) if len(C) else np.zeros((0, 3))
    psum, cnt = {}, {}
    slots = {0: {}, 1: {}}               # team -> {slot: [track_id, last_seen]}
    track_slot = {}
    last_ball, last_ball_f = None, -999
    for f in range(CLIP_FRAMES):
        idx = np.where(P[:, 0] == f)[0]
        for i in idx:
            tid = int(P[i, 1])
            psum[tid] = psum.get(tid, 0) + prob[i]
            cnt[tid] = cnt.get(tid, 0) + 1
            pr = psum[tid] / cnt[tid]
            team = int(np.argmax(pr))
            if tid in track_slot and track_slot[tid][0] != team:       # team changed: release slot
                ot, os_ = track_slot.pop(tid)
                slots[ot].pop(os_, None)
            if team == 2:
                continue
            if tid not in track_slot:
                free = [s for s in range(11) if s not in slots[team]]
                if not free:
                    continue
                track_slot[tid] = (team, free[0])
            t, s = track_slot[tid]
            slots[t][s] = [tid, f]
            cx, cy = (P[i, 3] + P[i, 5]) / 2, (P[i, 4] + P[i, 6]) / 2
            out_p[f, t * 11 + s] = to_pitch([cx, cy])[0]
            out_tid[f, t * 11 + s] = tid
        for t in (0, 1):                                              # free stale slots
            for s in [s for s, (tid, last) in slots[t].items() if f - last > SLOT_FREE_AFTER]:
                tid = slots[t].pop(s)[0]
                track_slot.pop(tid, None)
        bi = np.where(B[:, 0] == f)[0]
        chosen = None
        if len(bi):
            cxy = np.c_[(B[bi, 2] + B[bi, 4]) / 2, (B[bi, 3] + B[bi, 5]) / 2]
            conf = B[bi, 1]
            if last_ball is not None and f - last_ball_f <= 15:
                d = np.hypot(*(cxy - last_ball).T)
                ok = (d < 120 * (f - last_ball_f)) & (conf >= 0.1)
                if ok.any():
                    chosen = cxy[np.argmin(np.where(ok, d, np.inf))]
            if chosen is None and conf.max() >= 0.3:
                chosen = cxy[np.argmax(conf)]
        if chosen is not None:
            last_ball, last_ball_f = chosen, f
            out_b[f] = to_pitch(chosen)[0]
    return out_p, out_b, out_tid


def quality(players, ball, tid, gt_players, gt_ball, clip_id, test_mask):
    """Detection / position / identity quality against the labelled pitch coordinates."""
    res = {}
    for name, mask in (('all', np.ones(len(ball), bool)), ('test_clips_36_59', test_mask)):
        gb = gt_ball[mask]
        pb = ball[mask]
        has = ~np.isnan(gb[:, 0])
        det = ~np.isnan(pb[:, 0])
        err = np.hypot(*(pb - gb).T)
        hit = has & det & (err < 1.0)
        res[name] = dict(
            ball_gt_frames=int(has.sum()),
            ball_recall_1m=float(hit.sum() / has.sum()),
            ball_precision_1m=float(hit.sum() / max(det.sum(), 1)),
            ball_err_median_m=float(np.nanmedian(err[has & det])),
        )
        # players: Hungarian per frame (sampled), 1.5 m gate, id switches per labelled player
        gp, pp, tt = gt_players[mask], players[mask], tid[mask]
        cid = clip_id[mask]
        matched = tot = det_p = 0
        errs = []
        last = {}
        switches = 0
        for f in range(0, len(gp)):
            G = gp[f]
            Pp = pp[f]
            gv = ~np.isnan(G[:, 0])
            pv = ~np.isnan(Pp[:, 0])
            tot += gv.sum()
            det_p += pv.sum()
            if not gv.any() or not pv.any():
                continue
            gi, pi = np.where(gv)[0], np.where(pv)[0]
            D = np.hypot(G[gi, None, 0] - Pp[None, pi, 0], G[gi, None, 1] - Pp[None, pi, 1])
            r, c = linear_sum_assignment(D)
            for a, b in zip(r, c):
                if D[a, b] < 1.5:
                    matched += 1
                    errs.append(D[a, b])
                    key = (cid[f], gi[a])
                    t = (tt[f, pi[b]], pi[b] // 11 == gi[a] // 11)
                    if key in last and last[key][0] != t[0]:
                        switches += 1
                    last[key] = t
        res[name].update(player_recall_1p5m=float(matched / tot), player_precision_1p5m=float(matched / max(det_p, 1)),
                         player_err_median_m=float(np.median(errs)), id_switches=int(switches))
    return res


def main():
    from offside.data import Match
    m = Match()
    clips = m.clips
    X, y = team_training_set(clips)
    clf = KNeighborsClassifier(15).fit(X, y)
    # team-classifier accuracy on held-out clips (36-59) for the report
    Xt, yt = [], []
    P_all, B_all, T_all = [], [], []
    for ci, name in enumerate(clips):
        z = np.load(RAWT / f'{name}.npz')
        p, b, t = build_clip(z, clf)
        P_all.append(p)
        B_all.append(b)
        T_all.append(t)
    players = np.concatenate(P_all)
    ball = np.concatenate(B_all)
    tid = np.concatenate(T_all)
    np.savez_compressed(ROOT / 'data/tracking/tracks.npz', players=players, ball=ball, slot_track=tid)
    test_mask = m.clip_id >= 36
    q = quality(players, ball, tid, m.players, m.ball, m.clip_id, test_mask)
    q['team_classifier_train_samples'] = int(len(y))
    q['team_classifier_train_class_counts'] = np.bincount(y).tolist()
    (ROOT / 'reports').mkdir(exist_ok=True)
    json.dump(q, open(ROOT / 'reports/tracking_quality.json', 'w'), indent=2)
    print(json.dumps(q, indent=2))


if __name__ == '__main__':
    main()
