"""Saathi paper 2: when the person is lost, crop round the last known place, zoom in and look again.   Honnaraju B, NMIT Bengaluru
DEVELOPMENT SET ONLY (GMDCSA-24), YOLOv8n-pose, limit 0.40 as in paper 1. Causal. Numbers only; no picture is saved.
way 'crop'   : the enlarged crop as it is
way 'rotate' : the same crop also turned 90 degrees left and right (pose models know standing people best); the surest of the three counts"""
import os, sys, time
import cv2, numpy as np, pandas as pd
import explain_study as E

LIM, SIDE = .40, 1.8                                   # detection limit; crop side = 1.8 x the longer side of the last box
COLS = ['t', 'way', 'found', 'conf', 'x1', 'y1', 'x2', 'y2', 'angle', 'zoom', 'ms']


def torso(K):
    if (K[[5, 6, 11, 12], 2] < .4).any(): return np.nan
    return float(E.angle(((K[5, :2] + K[6, :2]) / 2)[None], ((K[11, :2] + K[12, :2]) / 2)[None])[0])


def look(pose, ims):
    out = []
    for q in pose(ims, conf=LIM, classes=[0], verbose=False):
        if not len(q.boxes): out.append(None); continue
        B = q.boxes.xyxy.cpu().numpy(); j = int(np.argmax((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]))); out.append((float(q.boxes.conf[j]), B[j], q.keypoints.data.cpu().numpy()[j]))
    return out


def back(r, turn, w, h):
    """Box and keypoints found in a turned crop, back in the upright crop (w x h)."""
    c, b, K = r; K = K.copy(); P = np.array([[b[0], b[1]], [b[2], b[3]]], float)
    if turn: f = (lambda p: np.c_[p[:, 1], h - p[:, 0]]) if turn == 1 else (lambda p: np.c_[w - p[:, 1], p[:, 0]]); P = f(P); K[:, :2] = f(K[:, :2])
    return c, np.r_[P.min(0), P.max(0)], K


def clip(pose, path, c, t, B):
    cap = cv2.VideoCapture(path); fps = cap.get(5) or 30; step = max(1, round(fps / 10)); i = k = 0; last = {'crop': None, 'rotate': None}; rows = []
    while k < len(t) and cap.grab():
        if i % step == 0:
            seen = np.isfinite(B[k, 0])
            if seen: last = {w: B[k, :4].copy() for w in last}
            elif last['crop'] is not None:
                ok, im = cap.retrieve(); H, W = im.shape[:2]
                for way in last:
                    x1, y1, x2, y2 = last[way]; s = SIDE * max(x2 - x1, y2 - y1); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    a, b = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)); e, f = int(min(W, cx + s / 2)), int(min(H, cy + s / 2)); cr = im[b:f, a:e].copy(); h, w = cr.shape[:2]; t0 = time.perf_counter()
                    ims = [cr] + ([cv2.rotate(cr, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(cr, cv2.ROTATE_90_COUNTERCLOCKWISE)] if way == 'rotate' else [])
                    R = [back(r, n, w, h) for n, r in enumerate(look(pose, ims)) if r is not None]; ms = 1000 * (time.perf_counter() - t0); r = dict(t=t[k], way=way, found=int(bool(R)), zoom=max(W, H) / max(w, h), ms=ms)
                    if R:
                        cf, bb, K = max(R, key=lambda q: q[0]); bb = bb + [a, b, a, b]; last[way] = bb; r.update(conf=cf, x1=bb[0], y1=bb[1], x2=bb[2], y2=bb[3], angle=torso(K))
                    rows.append(r)
            k += 1
        i += 1
    return pd.DataFrame(rows).reindex(columns=COLS)


def main(root, videos, out, weights):
    import torch; from ultralytics import YOLO
    torch.set_num_threads(2); os.makedirs(out, exist_ok=True); pose = YOLO(weights); E.MODEL = 'yolov8n'; C = pd.read_csv(f'{root}/clips.csv'); C = C[C.role == 'development']; n = 0
    look(pose, [np.zeros((640, 640, 3), np.uint8)])
    for _, c in C.iterrows():
        fn = f'{out}/{c.file}.csv'
        if os.path.exists(fn): continue
        t, B, K = E.load(root, c, LIM); kind, no = c['clip'].split('_')
        d = clip(pose, f'{videos}/{c.subject}/{kind}/{no}.mp4', c, t, B) if (~np.isfinite(B[:, 0])).any() else pd.DataFrame(columns=COLS); d.to_csv(fn, index=False); n += len(d)
    print('done', len(C), 'clips', n, 'looks')


if __name__ == '__main__': main(*sys.argv[1:5])
