# %% [markdown]
# # Saathi fall study: does the lying rule, frozen after GMDCSA-24, hold on datasets it has not seen?
# Development set: GMDCSA-24 (the two repairs were chosen on it). Test sets: UR Fall Detection (URFD, downloaded
# automatically) and CAUCAFall (optional, downloaded by hand). NOTHING below may be tuned on the test sets.
#   python -u fall_study.py                    all datasets found, models n s m x
#   UAV_QUICK=1 python -u fall_study.py        trial: 6 clips per dataset, model n only
# Finished clips are skipped when the program is started again. No picture or video is written, only numbers.
# Author: Honnaraju B, NMIT Bengaluru

# %% Settings (frozen)
import os, re, glob, csv, time, json, subprocess, urllib.request, zipfile
from math import sqrt
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA, OUT = os.path.join(HERE, 'data'), os.path.join(HERE, 'results')
QUICK = os.environ.get('UAV_QUICK') == '1'
MODELS = ['n'] if QUICK else ['n', 's', 'm', 'x']
if QUICK: OUT += '_quick'
FPS = 10                 # frames analysed per second, close to a laptop's speed
CONFIRM_S = 2.0          # lying this long -> "Are you okay?"
SHORT_S = 1.0            # second, shorter limit. Added on 22 Dec 2026 after a 6-clip trial showed that URFD films only about
                         # 1.3-1.6 s of lying after a fall, so the 2 s limit cannot be reached there. Fixed BEFORE the full run.
GAP_S = 1.0              # repair 1: detection gaps up to this long are bridged
ANGLE, WIDE = 60, 1.3    # degrees from upright; box width / height
os.makedirs(DATA, exist_ok=True); os.makedirs(os.path.join(OUT, 'frames'), exist_ok=True)


# %% Datasets -> list of dict(dataset, subject, clip, path, kind, group, lie_t, lie_s)
def fetch(url, path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path + '.part'); os.replace(path + '.part', path)
    return path


def gmdcsa():
    root = os.path.join(DATA, 'gmdcsa24')
    if not os.path.isdir(root):
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos', root], check=True)
        subprocess.run(['rm', '-rf', os.path.join(root, '.git')])       # saves about 1 GB of disk
    rows = []
    for f in sorted(glob.glob(root + '/Subject */*/*.mp4')):
        sub, kind, name = f.split(os.sep)[-3:]
        note = next((','.join(l.split(',')[4:]) for l in open(f'{root}/{sub}/{kind}.csv', encoding='utf-8', errors='replace') if l.split(',')[0].strip() == name), '').lower()
        if kind == 'Fall':
            g = 'fall, ends on bed' if re.search(r'fall[^;,]*on the bed', note) and not re.search('floor|ground', note) else 'fall to floor'
        else:
            g = 'daily, lying' if 'sleeping[' in note else 'daily, other'
        m = re.search(r'fall(?:ing)?\s*\([a-z]+\)?\s*\[\s*([\d.]+)', note)
        rows.append(dict(dataset='GMDCSA-24 (development)', subject=sub, clip=f'{kind}_{name[:-4]}', path=f, kind=kind.lower(), group=g,
                         lie_t=float(m[1]) if m else np.nan, lie_s=np.nan))
    return rows


def urfd():
    base, root = 'https://fenix.ur.edu.pl/~mkepski/ds/data/', os.path.join(DATA, 'urfd'); os.makedirs(root, exist_ok=True)
    lab, labs = {}, {}
    for k in ('falls', 'adls'):
        d = pd.read_csv(fetch(base + f'urfall-cam0-{k}.csv', f'{root}/{k}.csv'), header=None)
        for seq, g in d.groupby(0):
            lab[str(seq)] = g[g[2] == 1][1].to_numpy()                                 # frames labelled "lying on the ground"
            labs[str(seq)] = dict(zip(g[1].astype(int), g[2].astype(int)))             # -1 not lying, 0 falling, 1 lying
    rows = []
    for kind, n in (('fall', 30), ('adl', 40)):
        for i in range(1, n + 1):
            s = f'{kind}-{i:02d}'; f = fetch(base + f'{s}-cam0.mp4', f'{root}/{s}.mp4'); L = lab.get(s, np.array([]))
            fps = cv2.VideoCapture(f).get(cv2.CAP_PROP_FPS) or 30
            rows.append(dict(dataset='URFD (test)', subject='-', clip=s, path=f, kind=kind, group='fall to floor' if kind == 'fall' else ('daily, lying' if len(L) else 'daily, other'),
                             lie_t=L.min() / fps if len(L) else np.nan, lie_s=len(L) / fps,
                             fps=fps, labels=labs.get(s, {})))
    return rows


def cauca():
    """Unzip CAUCAFall (Mendeley Data, doi 10.17632/7w7fccy7ky) into data/caucafall. Uses its .avi videos."""
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, 'caucafall', '**', '*.avi'), recursive=True)):
        act, sub = f.split(os.sep)[-2], f.split(os.sep)[-3]; fall = 'fall' in act.lower()
        rows.append(dict(dataset='CAUCAFall (test)', subject=sub, clip=f'{sub}_{act}'.replace(' ', '_'), path=f, kind='fall' if fall else 'adl',
                         group='fall to floor' if fall else 'daily, other', lie_t=np.nan, lie_s=np.nan))
    return rows


# %% Measure every clip once per model (the slow part)
def torso_angle(kp, kc):                                     # same function as in saathi_eldercare.py
    if min(kc[5], kc[6], kc[11], kc[12]) < 0.4: return np.nan
    sh, hp = (kp[5] + kp[6]) / 2, (kp[11] + kp[12]) / 2
    return float(np.degrees(np.arctan2(abs(hp[0] - sh[0]), hp[1] - sh[1])))   # 0 = upright, 180 = head down (corrected 31 Dec 2026)


def colour_half(im):
    """URFD videos show the depth map beside the colour picture: keep the more colourful half."""
    w = im.shape[1] // 2; sat = [cv2.cvtColor(x, cv2.COLOR_BGR2HSV)[..., 1].mean() for x in (im[:, :w], im[:, w:])]
    return int(np.argmax(sat))


def measure(r, pose, det, m):
    fn = os.path.join(OUT, 'frames', re.sub(r'[^A-Za-z0-9]+', '_', f"{r['dataset']}_{r['subject']}_{r['clip']}_{m}") + '.csv')
    if os.path.exists(fn): return pd.read_csv(fn)
    cap = cv2.VideoCapture(r['path']); fps = cap.get(5) or 30; step = max(1, round(fps / FPS)); N = int(cap.get(7)); rows = []; i = 0; half = None; bed = None
    bedat = {0, (N // 2) // step * step, max(0, (N - 1) // step * step)}
    while cap.grab():
        if i % step == 0:
            ok, im = cap.retrieve()
            if not ok: break
            if im.shape[1] / im.shape[0] > 2.2:
                half = colour_half(im) if half is None else half; w = im.shape[1] // 2; im = im[:, half * w:(half + 1) * w].copy()
            H, W = im.shape[:2]; q = pose(im, conf=0.4, classes=[0], verbose=False)[0]; row = dict(t=i / fps, seen=0)
            if len(q.boxes):
                B = q.boxes.xyxy.cpu().numpy(); j = int(np.argmax((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]))); b = B[j]
                row.update(seen=1, x1=b[0] / W, y1=b[1] / H, x2=b[2] / W, y2=b[3] / H, wh=(b[2] - b[0]) / (b[3] - b[1]),
                           angle=torso_angle(q.keypoints.xy.cpu().numpy()[j], q.keypoints.conf.cpu().numpy()[j]))
            rows.append(row)
            if i in bedat:                                   # stand-in for the bed rectangle a family would draw once
                z = det(im, conf=0.25, classes=[59], verbose=False)[0].boxes
                for bb, c in zip(z.xyxy.cpu().numpy(), z.conf.cpu().numpy()):
                    if bed is None or c > bed[0]: bed = (float(c), bb[0] / W, bb[1] / H, bb[2] / W, bb[3] / H)
        i += 1
    d = pd.DataFrame(rows).reindex(columns=['t', 'seen', 'x1', 'y1', 'x2', 'y2', 'wh', 'angle'])
    for k, v in zip(('bx1', 'by1', 'bx2', 'by2'), bed[1:] if bed else [np.nan] * 4): d[k] = v
    d.to_csv(fn, index=False); return pd.read_csv(fn)


# %% The rules
def longest(t, m, gap):
    s = l = None; best = 0.0
    for a, b in zip(t, m):
        if b: s = a if s is None else s; l = a; best = max(best, a - s)
        elif s is not None and a - l > gap: s = None
    return best


def masks(d):
    seen = d.seen == 1; ang = d.angle > ANGLE; wide = seen & (d.wh > WIDE); old = ang | (d.angle.isna() & wide); new = ang | wide
    cx, cy = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2
    inb = (cx >= d.bx1) & (cx <= d.bx2) & (((cy >= d.by1) & (cy <= d.by2)) | ((d.y2 >= d.by1) & (d.y2 <= d.by2)))
    return {'A original': (old, 0), 'B + bridge gaps': (old, GAP_S), 'C + wide box': (new, GAP_S),
            'A with bed zone': (old & ~inb, 0), 'C with bed zone': (new & ~inb, GAP_S)}


def rules(d):
    return {n: longest(d.t, m, g) for n, (m, g) in masks(d).items()}


def frame_counts(d, r):
    """Frame by frame against URFD's own labels: is the person judged lying (gaps bridged as in the rule)?"""
    lab = np.array([r['labels'].get(int(round(t * r['fps'])) + 1, 0) for t in d.t]); out = {}
    for n, (m, g) in masks(d).items():
        last, st = -1e9, []
        for t, b in zip(d.t, m):
            last = t if b else last; st.append(bool(b) or t - last <= g if g else bool(b))
        st = np.array(st); out[n] = (int(st[lab == 1].sum()), int((lab == 1).sum()), int(st[lab == -1].sum()), int((lab == -1).sum()))
    return out


def boot(pairs, B=2000):
    """Pooled share with a 95% interval from resampling clips (frames of one clip are not independent)."""
    a = np.array([p for p in pairs if p[1] > 0], float)
    if not len(a): return ''
    g = np.random.default_rng(0); x = a[g.integers(0, len(a), (B, len(a)))].sum(1); v = 100 * x[:, 0] / x[:, 1]
    return f'{100 * a[:, 0].sum() / a[:, 1].sum():.0f}% [{np.percentile(v, 2.5):.0f}-{np.percentile(v, 97.5):.0f}] ({len(a)} clips)'


def wilson(k, n, z=1.96):
    if not n: return ''
    p = k / n; q = 1 + z * z / n; c = (p + z * z / 2 / n) / q; h = z * sqrt(p * (1 - p) / n + z * z / 4 / n / n) / q
    return f'{k}/{n} = {100 * p:.0f}% [{max(0, 100 * (c - h)):.0f}-{min(100, 100 * (c + h)):.0f}]'


# %% Run
if __name__ == '__main__':
    import torch
    from ultralytics import YOLO
    clips = []
    for name, f in (('GMDCSA-24', gmdcsa), ('URFD', urfd), ('CAUCAFall', cauca)):
        try:
            c = f(); print(f'{name}: {len(c)} clips', flush=True)
            if QUICK: c = [x for x in c if x['kind'] == 'fall'][:3] + [x for x in c if x['kind'] != 'fall'][:3]
            clips += c
        except Exception as e:
            print(f'{name}: skipped ({type(e).__name__}: {e})', flush=True)
    dev = 0 if torch.cuda.is_available() else 'cpu'; print('device', dev, flush=True)
    det = YOLO('yolov8n.pt'); det.to(dev if dev == 'cpu' else f'cuda:{dev}'); res = []; fc = []
    for m in MODELS:
        pose = YOLO(f'yolov8{m}-pose.pt'); pose.to(dev if dev == 'cpu' else f'cuda:{dev}'); t0 = time.time()
        for i, r in enumerate(clips):
            d = measure(r, pose, det, m); after = d[d.t >= r['lie_t']] if r['lie_t'] == r['lie_t'] else d.iloc[0:0]
            res.append({**{k: r[k] for k in ('dataset', 'subject', 'clip', 'kind', 'group', 'lie_t', 'lie_s')}, 'model': m, 'dur': d.t.max(),
                        'seen_all': d.seen.mean(), 'seen_after_fall': after.seen.mean() if len(after) else np.nan, **rules(d)})
            if r.get('labels'):
                fc += [dict(model=m, clip=r['clip'], kind=r['kind'], rule=n, lying_found=a, lying_frames=b, false_lying=c, other_frames=e) for n, (a, b, c, e) in frame_counts(d, r).items()]
            if i % 25 == 24: print(f'  yolov8{m}-pose {i + 1}/{len(clips)}  {time.time() - t0:.0f} s', flush=True)
    R = pd.DataFrame(res); R.to_csv(os.path.join(OUT, 'clips.csv'), index=False)

    names = ['A original', 'B + bridge gaps', 'C + wide box', 'A with bed zone', 'C with bed zone']; rows = []
    for (ds, m), g in R.groupby(['dataset', 'model'], sort=False):
        for lim in (CONFIRM_S, SHORT_S):
            # a fall can only be caught if enough of it is on film: 1 s of falling + the limit (GMDCSA gives the start of
            # the fall), or the limit itself in lying time (URFD labels it); CAUCAFall gives neither, so all its falls count
            floor = g.group == 'fall to floor'
            long = floor & ((g.lie_s >= lim) if 'URFD' in ds else ((g.dur - g.lie_t >= lim + 1) | g.lie_t.isna()))
            for n in names:
                hit = g[n] >= lim; f = lambda q: wilson(int((hit & q).sum()), int(q.sum()))
                rows.append({'dataset': ds, 'model': f'yolov8{m}-pose', 'limit_s': lim, 'rule': n, 'falls to floor caught': f(floor), 'same, enough footage': f(long),
                             'daily clips flagged': f(g.kind != 'fall'), 'daily lying flagged': f(g.group == 'daily, lying'), 'daily other flagged': f(g.group == 'daily, other')})
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    if fc:
        Q = pd.DataFrame(fc); Q.to_csv(os.path.join(OUT, 'urfd_frames.csv'), index=False)
        U = pd.DataFrame([{'model': f'yolov8{m}-pose', 'rule': n, 'lying frames recognised (falls)': boot(g[g.kind == 'fall'][['lying_found', 'lying_frames']].to_numpy()),
                           'other frames wrongly lying (daily)': boot(g[g.kind != 'fall'][['false_lying', 'other_frames']].to_numpy())} for (m, n), g in Q.groupby(['model', 'rule'], sort=False)])
        U.to_csv(os.path.join(OUT, 'urfd_frame_summary.csv'), index=False); print('URFD, frame by frame\n', U.to_string(), '\n')
    V = R[R.group == 'fall to floor'].groupby(['dataset', 'model'], sort=False)[['seen_all', 'seen_after_fall']].mean().round(3); V.to_csv(os.path.join(OUT, 'person_seen.csv'))
    pd.set_option('display.width', 250, 'display.max_columns', 20); print(S.to_string()); print('\nShare of frames in which the person is detected (falls to the floor)\n', V.to_string())
    json.dump(dict(FPS=FPS, CONFIRM_S=CONFIRM_S, SHORT_S=SHORT_S, GAP_S=GAP_S, ANGLE=ANGLE, WIDE=WIDE, models=MODELS), open(os.path.join(OUT, 'settings.json'), 'w'))
    z = os.path.join(HERE, os.path.basename(OUT).replace('results', 'fall_study_results') + '.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as Z:
        for f in glob.glob(OUT + '/**/*', recursive=True):
            if os.path.isfile(f): Z.write(f, os.path.relpath(f, HERE))
    print('\nDONE. Send this file back:', z)
