"""Run the fine-tuned detector + ByteTrack on every drone clip (online, frame by frame).

Per frame the detector (imgsz 1920 on the half-resolution frame) gives player and ball
boxes. Players go through ByteTrack (track ids restart in every clip, as each clip is a
separate video). Balls are kept as raw detections (top 5 by confidence) and resolved later.
For every tracked player a small colour descriptor of the jersey region is stored for the
team classifier.

Output: data/tracking/raw/<clip>.npz
  players: [M, 8]  frame, track_id, conf, x0, y0, x1, y1 (4K px)  (+ colour [M, 14])
  balls:   [K, 6]  frame, conf, x0, y0, x1, y1 (4K px)
"""
import argparse
import pathlib
import sys
import time
from argparse import Namespace
from multiprocessing import Pool

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/soccertrack/kaggle/top_view/videos'
OUT = ROOT / 'data/tracking/raw'
WEIGHTS = ROOT / 'results/detector/yolov8n_st/weights/best_openvino_model'   # OpenVINO export of best.pt (same outputs, ~16x faster on CPU)
IMGSZ = (1088, 1920)
SCALE = 0.5
TRACK_ARGS = Namespace(tracker_type='bytetrack', track_high_thresh=0.2, track_low_thresh=0.1,
                       new_track_thresh=0.2, track_buffer=60, match_thresh=0.8, fuse_score=False)


def colour(frame, x0, y0, x1, y1):
    """Jersey colour descriptor: mean Lab + mean BGR + 8-bin hue histogram (saturation weighted)."""
    w, h = x1 - x0, y1 - y0
    a, b = int(x0 + 0.25 * w), int(x1 - 0.25 * w)
    c, d = int(y0 + 0.2 * h), int(y0 + 0.65 * h)
    crop = frame[max(c, 0):max(d, c + 1), max(a, 0):max(b, a + 1)]
    if crop.size == 0:
        return np.zeros(14, np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0)
    bgr = crop.reshape(-1, 3).mean(0)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    hist = np.histogram(hsv[:, 0], bins=8, range=(0, 180), weights=hsv[:, 1] / 255)[0]
    hist = hist / max(hist.sum(), 1e-6)
    return np.r_[lab / 255, bgr / 255, hist].astype(np.float32)


def run_clip(name):
    out = OUT / f'{name}.npz'
    if out.exists():
        return name, 'cached'
    import torch
    torch.set_num_threads(4)
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker
    t0 = time.time()
    model = YOLO(str(WEIGHTS), task='detect')
    tracker = BYTETracker(TRACK_ARGS)
    cap = cv2.VideoCapture(str(RAW / f'{name}.mp4'))
    P, C, B, D = [], [], [], []   # D: raw player detections (frame, conf, box) for re-tracking offline
    k = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        small = cv2.resize(f, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        r = model.predict(small, imgsz=IMGSZ, conf=0.05, verbose=False)[0]
        boxes = r.boxes.cpu().numpy()
        cls = boxes.cls.astype(int)
        bm = cls == 1
        if bm.any():
            bb = boxes[bm]
            order = np.argsort(-bb.conf)[:5]
            for i in order:
                B.append([k, bb.conf[i], *(bb.xyxy[i] / SCALE)])
        pm = (cls == 0) & (boxes.conf >= TRACK_ARGS.track_low_thresh)
        for i in np.where(cls == 0)[0]:
            D.append([k, boxes.conf[i], *(boxes.xyxy[i] / SCALE)])
        tr = tracker.update(boxes[pm], small)
        for x0, y0, x1, y1, tid, sc, _, _ in tr:
            x0, y0, x1, y1 = np.array([x0, y0, x1, y1]) / SCALE
            P.append([k, tid, sc, x0, y0, x1, y1])
            C.append(colour(f, x0, y0, x1, y1))
        k += 1
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, players=np.array(P, np.float32).reshape(-1, 7),
                        colour=np.array(C, np.float32).reshape(-1, 14),
                        balls=np.array(B, np.float32).reshape(-1, 6),
                        player_dets=np.array(D, np.float32).reshape(-1, 6), n_frames=k)
    return name, f'{k} frames in {time.time() - t0:.0f}s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--clips', default=None, help='comma separated substrings')
    a = ap.parse_args()
    names = sorted(p.stem for p in RAW.glob('*.mp4'))
    if a.clips:
        names = [n for n in names if any(s in n for s in a.clips.split(','))]
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for name, msg in pool.imap_unordered(run_clip, names):
            print(name, msg, f'(total {time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
