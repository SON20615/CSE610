#!/usr/bin/env python3
"""Pass / offside labelling tool for TeamTrack soccer_top (drone BEV video).

Browse the frames of each 30 s clip, mark the frame where a pass is played,
and click the players who are beyond the offside line at that moment.
Players are identified by the (team, id) pairs already in the TeamTrack csv.

Run (system python3 has OpenCV with a Qt GUI and numpy):
    python3 tools/pass_offside_labeler.py                 # all splits, chronological
    python3 tools/pass_offside_labeler.py --split train --clip 0030_0060
    python3 tools/pass_offside_labeler.py --export labels/pass_offside.csv
    python3 tools/pass_offside_labeler.py --summary

Keys (press h in the tool to show them on screen):
    d / Right   next frame            a / Left   previous frame
    w / Up      +10 frames            s / Down   -10 frames
    space       play / pause          n / p      next / previous clip
    m           mark a pass at this frame (or select the existing one)
    left click  on a player (at a pass frame): toggle "beyond offside line"
    x           delete the pass at this frame
    , / .       jump to previous / next marked pass in this clip
    - / = / 0   shift box<->frame alignment by -1 / +1 row / reset
    g           toggle a vertical guide line that follows the mouse
    h           toggle help             Esc         save and quit
Clicking the timeline bar at the bottom seeks to that frame.

Labels are saved after every change to <labels>/<split>/<clip>.json:
    {"events": [{"frame": 0-based video frame, "csv_row": annotation row used,
                 "match_time_s": ..., "offside_players": [{"team": "1", "id": "3"}, ...]}]}
An empty offside_players list means "pass with nobody offside".
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(PROJECT, "teamtrack", "soccer_top")
DEFAULT_LABELS = os.path.join(PROJECT, "labels", "pass_offside")
SPLITS = ("train", "val", "test")
WIN = "pass/offside labeler"

# Video frame k (0-based) is shown with csv row k + 1 + offset.
# Measured 2026-11-27 by matching labelled centres to moving pixels: every clip fits offset 0
# except 0630_0660, whose labels run 3 rows ahead from roughly frame 310 on (±1 row).
KNOWN_OFFSETS = {"D_20220220_1_0630_0660": [(0, 0), (310, 3)]}

COL = {"0": (40, 40, 230), "1": (230, 140, 30), "BALL": (0, 230, 255)}
SEL = (255, 0, 255)


@dataclass
class Clip:
    split: str
    name: str
    video: str
    ann: str

    @property
    def start_s(self) -> float:  # D_20220220_1_0030_0060 -> 30
        return float(self.name.split("_")[-2])


def find_clips(root: str, splits) -> list[Clip]:
    clips = []
    for split in splits:
        for v in sorted(glob.glob(os.path.join(root, split, "videos", "*.mp4"))):
            name = os.path.splitext(os.path.basename(v))[0]
            a = os.path.join(root, split, "annotations", name + ".csv")
            if os.path.exists(a):
                clips.append(Clip(split, name, v, a))
    return sorted(clips, key=lambda c: c.start_s)


class Annotations:
    """TeamTrack csv (3-row header TeamID/PlayerID/Attributes, index = frame row starting at 1)."""

    ATTRS = ("bb_left", "bb_top", "bb_width", "bb_height")

    def __init__(self, path: str):
        # parsed with the csv module: pandas on the system python drags in numpy-1.x builds of numexpr/bottleneck
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        teams, pids, attrs = rows[0][1:], rows[1][1:], rows[2][1:]
        data = [r for r in rows[3:] if r and r[0] and r[0] != "frame"]
        cols = {(t, p, a): j for j, (t, p, a) in enumerate(zip(teams, pids, attrs))}
        ents = sorted({(t, p) for t, p, _ in cols},
                      key=lambda e: (e[0] == "BALL", e[0], int(e[1]) if e[1].isdigit() else 99))
        vals = np.array([[float(v) if v else np.nan for v in r[1:]] for r in data], float)
        self.entities = ents
        self.rows = np.array([int(float(r[0])) for r in data])
        idx = [[cols[(t, p, a)] for a in self.ATTRS] for t, p in ents]
        self.boxes = vals[:, idx]  # (n_rows, n_entities, 4) = left, top, width, height in 4K pixels
        self._row_pos = {int(r): i for i, r in enumerate(self.rows)}

    def at_row(self, row: int):
        i = self._row_pos.get(int(row))
        return None if i is None else self.boxes[i]


class FrameSource:
    """Frame-accurate reader with a cache of display-sized frames."""

    def __init__(self, path: str, scale: float, cache: int = 120):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 29.97
        self.scale, self.cache_size = scale, cache
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.next_pos = 0

    def _read_next(self) -> np.ndarray | None:
        ok, f = self.cap.read()
        if not ok:
            return None
        k = self.next_pos
        self.next_pos += 1
        img = cv2.resize(f, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.cache[k] = img
        self.cache.move_to_end(k)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return img

    def get(self, k: int) -> np.ndarray:
        k = int(np.clip(k, 0, self.n - 1))
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        if not (self.next_pos <= k <= self.next_pos + 30):  # short forward jumps just keep decoding
            # stepping backwards is common, so decode a block ending at k
            start = k if k > self.next_pos else max(0, k - 30)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            self.next_pos = start
        img = None
        while self.next_pos <= k:
            img = self._read_next()
            if img is None:
                break
        return img if img is not None else np.zeros((10, 10, 3), np.uint8)


class LabelStore:
    def __init__(self, labels_dir: str, clip: Clip, fps: float, n_frames: int):
        self.path = os.path.join(labels_dir, clip.split, clip.name + ".json")
        self.clip, self.fps, self.n_frames = clip, fps, n_frames
        self.events: dict[int, dict] = {}
        if os.path.exists(self.path):
            with open(self.path) as f:
                for e in json.load(f).get("events", []):
                    self.events[int(e["frame"])] = e

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        data = {
            "dataset": "TeamTrack soccer_top",
            "split": self.clip.split,
            "clip": self.clip.name,
            "video": os.path.relpath(self.clip.video, PROJECT),
            "fps": self.fps,
            "n_frames": self.n_frames,
            "frame_convention": "frame = 0-based video frame; csv_row = TeamTrack csv 'frame' index used for the boxes",
            "events": [self.events[k] for k in sorted(self.events)],
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)

    def mark(self, frame: int, csv_row: int, offset: int) -> dict:
        if frame not in self.events:
            self.events[frame] = {
                "frame": frame,
                "csv_row": csv_row,
                "label_offset": offset,
                "clip_time_s": round(frame / self.fps, 3),
                "match_time_s": round(self.clip.start_s + frame / self.fps, 3),
                "offside_players": [],
            }
            self.save()
        return self.events[frame]

    def toggle(self, frame: int, team: str, pid: str) -> bool:
        lst = self.events[frame]["offside_players"]
        item = {"team": team, "id": pid}
        if item in lst:
            lst.remove(item)
            on = False
        else:
            lst.append(item)
            lst.sort(key=lambda d: (d["team"], int(d["id"]) if d["id"].isdigit() else 99))
            on = True
        self.save()
        return on

    def delete(self, frame: int):
        if self.events.pop(frame, None) is not None:
            self.save()


class Labeler:
    TIMELINE_H = 26

    def __init__(self, clips: list[Clip], labels_dir: str, scale: float, start: int = 0):
        self.clips, self.labels_dir, self.scale = clips, labels_dir, scale
        self.ci = -1
        self.playing, self.show_help, self.guide = False, False, False
        self.mouse = (0, 0)
        self.msg, self.msg_t = "", 0.0
        self.open_clip(start)

    # ---- clip / frame state -------------------------------------------------
    def open_clip(self, i: int):
        i = int(np.clip(i, 0, len(self.clips) - 1))
        if i == self.ci:
            return
        if getattr(self, "src", None) is not None:
            self.src.cap.release()
        self.ci, self.clip = i, self.clips[i]
        self.src = FrameSource(self.clip.video, self.scale)
        self.ann = Annotations(self.clip.ann)
        self.store = LabelStore(self.labels_dir, self.clip, self.src.fps, self.src.n)
        self.k, self.manual_offset, self.playing = 0, 0, False
        self.note(f"opened {self.clip.split}/{self.clip.name}  ({len(self.store.events)} passes labelled)")

    def offset(self, k: int) -> int:
        base = 0
        for start, off in KNOWN_OFFSETS.get(self.clip.name, []):
            if k >= start:
                base = off
        return base + self.manual_offset

    def csv_row(self, k: int) -> int:
        return k + 1 + self.offset(k)

    def seek(self, k: int):
        self.k = int(np.clip(k, 0, self.src.n - 1))

    def note(self, s: str):
        self.msg, self.msg_t = s, time.time()

    # ---- hit testing --------------------------------------------------------
    def player_at(self, x: float, y: float):
        boxes = self.ann.at_row(self.csv_row(self.k))
        if boxes is None:
            return None
        X, Y = x / self.scale, y / self.scale  # back to 4K pixels
        best, best_d = None, 18 / self.scale
        for (t, p), (l, tp, w, h) in zip(self.ann.entities, boxes):
            if t == "BALL" or np.isnan(l):
                continue
            if l - 4 <= X <= l + w + 4 and tp - 4 <= Y <= tp + h + 4:
                return (t, p)
            d = np.hypot(X - (l + w / 2), Y - (tp + h / 2))
            if d < best_d:
                best, best_d = (t, p), d
        return best

    # ---- input --------------------------------------------------------------
    def on_click(self, x: int, y: int):
        img_h = int(round(self.src.get(self.k).shape[0]))
        if y >= img_h:  # timeline
            w = self.src.get(self.k).shape[1]
            self.seek(round(x / max(w - 1, 1) * (self.src.n - 1)))
            self.playing = False
            return
        if self.k not in self.store.events:
            self.note("no pass at this frame - press m first")
            return
        hit = self.player_at(x, y)
        if hit is None:
            self.note("no player under the cursor")
            return
        on = self.store.toggle(self.k, *hit)
        self.note(f"{hit[0]}-{hit[1]} {'added to' if on else 'removed from'} offside list")

    def on_key(self, key: int) -> bool:
        """Return False to quit."""
        if key == -1:
            return True
        ch = chr(key).lower() if 0 < key < 128 else ""
        # arrow key codes: GTK builds 65361-65364, Qt builds 0x1000012-0x1000015
        LEFT, UP, RIGHT, DOWN = (65361, 0x1000012), (65362, 0x1000013), (65363, 0x1000014), (65364, 0x1000015)
        if key == 27:
            self.store.save()
            return False
        if ch == "d" or key in RIGHT:
            self.seek(self.k + 1); self.playing = False
        elif ch == "a" or key in LEFT:
            self.seek(self.k - 1); self.playing = False
        elif ch == "w" or key in UP:
            self.seek(self.k + 10); self.playing = False
        elif ch == "s" or key in DOWN:
            self.seek(self.k - 10); self.playing = False
        elif ch == " ":
            self.playing = not self.playing
        elif ch == "n":
            self.open_clip(self.ci + 1)
        elif ch == "p":
            self.open_clip(self.ci - 1)
        elif ch == "m":
            self.playing = False
            new = self.k not in self.store.events
            self.store.mark(self.k, self.csv_row(self.k), self.offset(self.k))
            self.note(f"pass marked at frame {self.k}" if new else f"pass at frame {self.k} selected")
        elif ch == "x":
            if self.k in self.store.events:
                self.store.delete(self.k)
                self.note(f"pass at frame {self.k} deleted")
        elif ch in ",.":
            ev = sorted(self.store.events)
            tgt = [f for f in ev if f < self.k] if ch == "," else [f for f in ev if f > self.k]
            if tgt:
                self.seek(tgt[-1] if ch == "," else tgt[0]); self.playing = False
        elif ch == "-":
            self.manual_offset -= 1; self.note(f"label offset {self.offset(self.k):+d}")
        elif ch == "=":
            self.manual_offset += 1; self.note(f"label offset {self.offset(self.k):+d}")
        elif ch == "0":
            self.manual_offset = 0; self.note(f"label offset {self.offset(self.k):+d}")
        elif ch == "g":
            self.guide = not self.guide
        elif ch == "h":
            self.show_help = not self.show_help
        return True

    # ---- drawing ------------------------------------------------------------
    def render(self) -> np.ndarray:
        img = self.src.get(self.k).copy()
        H, W = img.shape[:2]
        s = self.scale
        ev = self.store.events.get(self.k)
        selected = {(d["team"], d["id"]) for d in ev["offside_players"]} if ev else set()
        boxes = self.ann.at_row(self.csv_row(self.k))
        if boxes is not None:
            for (t, p), (l, tp, w, h) in zip(self.ann.entities, boxes):
                if np.isnan(l):
                    continue
                p1, p2 = (int(l * s), int(tp * s)), (int((l + w) * s), int((tp + h) * s))
                if (t, p) in selected:
                    cv2.rectangle(img, (p1[0] - 3, p1[1] - 3), (p2[0] + 3, p2[1] + 3), SEL, 3)
                cv2.rectangle(img, p1, p2, COL.get(t, (200, 200, 200)), 1)
                if t != "BALL":  # dark outline keeps the id readable on grass
                    org = (p1[0], p1[1] - 3)
                    cv2.putText(img, f"{t}-{p}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, f"{t}-{p}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                SEL if (t, p) in selected else COL[t], 1, cv2.LINE_AA)
        if self.guide:
            cv2.line(img, (self.mouse[0], 0), (self.mouse[0], H - 1), (255, 255, 255), 1)

        # status bar
        t_clip = self.k / self.src.fps
        lines = [
            f"[{self.ci + 1}/{len(self.clips)}] {self.clip.split}/{self.clip.name}   frame {self.k}/{self.src.n - 1}"
            f"   t={t_clip:5.2f}s  match {self.clip.start_s + t_clip:7.2f}s   csv row {self.csv_row(self.k)}"
            f" (offset {self.offset(self.k):+d})   {'PLAY' if self.playing else 'pause'}"
            f"   passes in clip: {len(self.store.events)}",
        ]
        if ev:
            ids = ", ".join(f"{d['team']}-{d['id']}" for d in ev["offside_players"]) or "(none)"
            lines.append(f"PASS @ frame {self.k}  offside: {ids}   [click players to toggle, x deletes]")
        if boxes is None:
            lines.append("no annotation row for this frame")
        if self.msg and time.time() - self.msg_t < 4:
            lines.append(self.msg)
        self._text_block(img, lines, (6, 6), highlight=1 if ev else None)
        if self.show_help:
            self._text_block(img, __doc__.split("Keys")[1].split("Labels are saved")[0].splitlines()[1:], (6, 90))

        # timeline with pass markers
        bar = np.full((self.TIMELINE_H, W, 3), 40, np.uint8)
        xk = lambda f: int(round(f / max(self.src.n - 1, 1) * (W - 1)))
        for f, e in self.store.events.items():
            cv2.line(bar, (xk(f), 2), (xk(f), self.TIMELINE_H - 3), SEL if e["offside_players"] else (0, 200, 0), 2)
        cv2.line(bar, (xk(self.k), 0), (xk(self.k), self.TIMELINE_H - 1), (255, 255, 255), 1)
        return np.vstack([img, bar])

    @staticmethod
    def _text_block(img, lines, org, highlight=None):
        x, y = org
        for i, line in enumerate(lines):
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x - 3, y + i * 20 - 2), (x + tw + 3, y + i * 20 + th + 6), (0, 0, 0), -1)
            cv2.putText(img, line, (x, y + i * 20 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        SEL if i == highlight else (255, 255, 255), 1, cv2.LINE_AA)

    # ---- main loop ----------------------------------------------------------
    def run(self):
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)

        def mouse(event, x, y, flags, param):
            self.mouse = (x, y)
            if event == cv2.EVENT_LBUTTONDOWN:
                self.on_click(x, y)

        cv2.setMouseCallback(WIN, mouse)
        try:
            while True:
                t0 = time.time()
                cv2.imshow(WIN, self.render())
                if self.playing:
                    wait = max(1, int(1000 / self.src.fps - (time.time() - t0) * 1000))
                else:
                    wait = 30
                if not self.on_key(cv2.waitKeyEx(wait)):
                    break
                if self.playing:
                    if self.k >= self.src.n - 1:
                        self.playing = False
                    else:
                        self.seek(self.k + 1)
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.store.save()
            cv2.destroyAllWindows()


# ---- non-GUI helpers ---------------------------------------------------------
def load_all_labels(labels_dir: str):
    for path in sorted(glob.glob(os.path.join(labels_dir, "*", "*.json"))):
        with open(path) as f:
            data = json.load(f)
        for e in data.get("events", []):
            yield data, e


def export_csv(labels_dir: str, out: str):
    rows = []
    for data, e in load_all_labels(labels_dir):
        ids = ";".join(f"{d['team']}-{d['id']}" for d in e["offside_players"])
        rows.append([data["split"], data["clip"], e["frame"], e["csv_row"], e["clip_time_s"], e["match_time_s"],
                     len(e["offside_players"]), ids])
    rows.sort(key=lambda r: r[5])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "clip", "frame", "csv_row", "clip_time_s", "match_time_s", "n_offside", "offside_players"])
        w.writerows(rows)
    print(f"wrote {len(rows)} passes to {out}")


def summary(labels_dir: str, clips: list[Clip]):
    done = {}
    for data, e in load_all_labels(labels_dir):
        d = done.setdefault((data["split"], data["clip"]), [0, 0])
        d[0] += 1
        d[1] += bool(e["offside_players"])
    for split in SPLITS:
        cs = [c for c in clips if c.split == split]
        n_pass = sum(done.get((split, c.name), [0, 0])[0] for c in cs)
        n_off = sum(done.get((split, c.name), [0, 0])[1] for c in cs)
        n_clip = sum((split, c.name) in done for c in cs)
        print(f"{split:5s}: clips with labels {n_clip}/{len(cs)}, passes {n_pass}, passes with offside players {n_off}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, help="TeamTrack soccer_top folder")
    ap.add_argument("--labels", default=DEFAULT_LABELS, help="where label json files are written")
    ap.add_argument("--split", default="all", choices=("all",) + SPLITS)
    ap.add_argument("--clip", default=None, help="start at the first clip whose name contains this, e.g. 0030_0060")
    ap.add_argument("--scale", type=float, default=0.42, help="display scale of the 3840x2160 video (0.42 fits 1920x1080)")
    ap.add_argument("--export", metavar="CSV", help="write all labels to one csv and exit")
    ap.add_argument("--summary", action="store_true", help="print labelling progress and exit")
    args = ap.parse_args()

    clips = find_clips(args.root, SPLITS if args.split == "all" else (args.split,))
    if not clips:
        sys.exit(f"no clips found under {args.root}")
    if args.export:
        return export_csv(args.labels, args.export)
    if args.summary:
        return summary(args.labels, clips)
    start = 0
    if args.clip:
        matches = [i for i, c in enumerate(clips) if args.clip in c.name]
        if not matches:
            sys.exit(f"no clip matches {args.clip!r}")
        start = matches[0]
    Labeler(clips, args.labels, args.scale, start).run()


if __name__ == "__main__":
    main()
