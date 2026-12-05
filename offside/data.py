"""Shared data loading for the offside pipeline.

Positions come from data/processed/soccertrack_pitch_coords.csv (metres, x in [0,105]
along the length, y in [0,68]). Labels come from labels/pass_offside/<split>/<clip>.json
written by tools/pass_offside_labeler.py.

Entity order everywhere: index 0-10 = team 0 players id 0-10, 11-21 = team 1 players
id 0-10, ball kept separately.

Attack direction (checked over the whole 30 min, no change of ends):
  team 0 goalkeeper (id 0) stays near x~92 -> team 0 attacks towards x = 0
  team 1 goalkeeper (id 10) stays near x~20 -> team 1 attacks towards x = 105
"""
import glob
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
COORDS = ROOT / 'data/processed/soccertrack_pitch_coords.csv'
LABELS = ROOT / 'labels/pass_offside'
FPS = 2997 / 100
CLIP_FRAMES = 900
PITCH_L, PITCH_W = 105.0, 68.0
ATTACK_SIGN = {0: -1.0, 1: +1.0}   # direction of attack along x for each team
N_FOLDS = 5


def ent_index(team, pid):
    return int(team) * 11 + int(pid)


class Match:
    """All 60 clips as one continuous array (clip boundaries kept in `clip_id`)."""

    def __init__(self):
        d = pd.read_csv(COORDS)
        self.clips = sorted(d['clip'].unique())
        cidx = {c: i for i, c in enumerate(self.clips)}
        self.clip_id = d['clip'].map(cidx).values
        self.frame = d['video_frame'].values
        P = np.stack([np.stack([d[f't{t}_p{i:02d}_x'].values, d[f't{t}_p{i:02d}_y'].values], -1)
                      for t in (0, 1) for i in range(11)], 1)
        self.players = P.astype(np.float32)                      # [N,22,2]
        self.ball = np.stack([d['ball_x'].values, d['ball_y'].values], -1).astype(np.float32)  # [N,2]
        self.n = len(d)
        self.team = np.array([0] * 11 + [1] * 11)
        self.load_labels()

    def gidx(self, clip, frame):
        return self.clips.index(clip) * CLIP_FRAMES + int(frame)

    def load_labels(self):
        ev = []
        for path in sorted(glob.glob(str(LABELS / '*' / '*.json'))):
            js = json.load(open(path))
            ci = self.clips.index(js['clip'])
            for e in js['events']:
                # positions are looked up through the annotation row actually used while labelling
                # (csv_row is 1-based; differs from frame+1 only in clip 0630_0660 after frame ~310)
                pos_frame = int(e['csv_row']) - 1
                off = sorted(ent_index(o['team'], o['id']) for o in e['offside_players'])
                ev.append(dict(clip=js['clip'], clip_id=ci, split=js['split'], frame=int(e['frame']),
                               g=ci * CLIP_FRAMES + int(e['frame']),
                               gpos=ci * CLIP_FRAMES + min(pos_frame, CLIP_FRAMES - 1),
                               offside=off))
        self.events = sorted(ev, key=lambda e: e['g'])
        self.kick = np.zeros(self.n, np.float32)
        for e in self.events:
            self.kick[e['g']] = 1

    def pos_g(self, g):
        """Row of the position arrays to use for video frame g (labeler KNOWN_OFFSETS: in clip
        0630_0660 the annotation rows run 3 ahead from frame ~310 on)."""
        c, f = divmod(int(g), CLIP_FRAMES)
        if self.clips[c] == 'D_20220220_1_0630_0660' and f >= 310:
            f = min(f + 3, CLIP_FRAMES - 1)
        return c * CLIP_FRAMES + f

    def fold_of_clip(self, ci):
        """5 contiguous temporal folds of 12 clips (6 min) each."""
        return ci * N_FOLDS // len(self.clips)

    def ball_at(self, g, search=15):
        """Ball position at global frame g, or the nearest labelled one within the same clip."""
        c = self.clip_id[g]
        for d in range(search + 1):
            for h in (g - d, g + d):
                if 0 <= h < self.n and self.clip_id[h] == c and not np.isnan(self.ball[h, 0]):
                    return self.ball[h]
        return np.array([np.nan, np.nan], np.float32)


def passing_team(players, ball):
    """Team of the player closest to the ball (rule used for the kicking team)."""
    d = np.linalg.norm(players - ball[None], axis=1)
    d = np.where(np.isnan(d), np.inf, d)
    return int(np.argmin(d) >= 11), int(np.argmin(d))
