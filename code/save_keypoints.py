"""Save everything the pose model sees, once, for the later explainability paper.      Honnaraju B, NMIT Bengaluru
Keep this file beside fall_study.py (which is only read, never changed), then in a notebook:
    !python save_keypoints.py            start in the background (you may close the browser)
    !python save_keypoints.py status     see progress
Nothing is trained and no picture or video is saved. Finished clips are skipped if it is started again.

results_keypoints/clips.csv             one row per clip: labels, picture size, role (development / test), group for splitting
results_keypoints/frames/<clip>_<model>.csv.gz
    one row per person per analysed frame; person = -1 means nobody was found in that frame
    t seconds | person | conf | x1 y1 x2 y2 box | x0 y0 c0 ... x16 y16 c16: the 17 COCO keypoints and their confidence (pixels)
"""
import os, re, subprocess, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
MODELS = os.environ.get('KP_MODELS', 'yolov8n yolov8x').split()   # smallest and largest model of the paper
CONF = 0.10                                                       # lowest limit of the paper; higher limits = drop rows later
LOG, PID, OUT = 'kp_log.txt', 'kp_pid.txt', 'results_keypoints'
COLS = ['t', 'person', 'conf', 'x1', 'y1', 'x2', 'y2'] + [f'{a}{k}' for k in range(17) for a in 'xyc']


def alive():
    try: return 'save_keypoints.py' in open(f"/proc/{open(PID).read().strip()}/cmdline").read()
    except OSError: return False


def name(r): return re.sub(r'[^A-Za-z0-9]+', '_', f"{r['dataset']}_{r['subject']}_{r['clip']}")


def save(F, cv2, np, pd, r, pose, m):
    """Same frames, same colour half and same model call as fall_study.py."""
    fn = os.path.join(OUT, 'frames', f'{name(r)}_{m}.csv.gz')
    if os.path.exists(fn): return
    cap = cv2.VideoCapture(r['path']); fps = cap.get(5) or 30; step = max(1, round(fps / F.FPS)); rows = []; i = 0; half = None
    while cap.grab():
        if i % step == 0:
            ok, im = cap.retrieve()
            if not ok: break
            if im.shape[1] / im.shape[0] > 2.2:
                half = F.colour_half(im) if half is None else half; w = im.shape[1] // 2; im = im[:, half * w:(half + 1) * w].copy()
            q = pose(im, conf=CONF, classes=[0], verbose=False)[0]; n = len(q.boxes)
            if n:
                B = q.boxes.xyxy.cpu().numpy(); S = q.boxes.conf.cpu().numpy(); K = q.keypoints.data.cpu().numpy()
                for j in range(n): rows.append([i / fps, j, S[j], *B[j], *K[j].reshape(-1)])
            else: rows.append([i / fps, -1] + [np.nan] * (len(COLS) - 2))
        i += 1
    if not rows: raise OSError(f"no frame could be read from {r['path']}")
    pd.DataFrame(rows, columns=COLS).to_csv(fn + '.part', index=False, float_format='%.5g', compression='gzip'); os.replace(fn + '.part', fn)


def clip_table(cv2, pd, clips):
    rows = []
    for r in clips:
        cap = cv2.VideoCapture(r['path']); W, H = int(cap.get(3)), int(cap.get(4))
        if H and W / H > 2.2: W //= 2
        # frames of one person must never be on both sides of a split; URFD gives no person number here, so its clips are kept whole
        g = r['subject'] if r['subject'] != '-' else r['clip']
        rows.append({**{k: r[k] for k in ('dataset', 'subject', 'clip', 'kind', 'group', 'lie_t', 'lie_s')}, 'fps': cap.get(5), 'W': W, 'H': H,
                     'role': 'development' if 'GMDCSA' in r['dataset'] else 'test', 'split_group': f"{r['dataset'].split()[0]}_{g}", 'file': name(r)})
    pd.DataFrame(rows).to_csv(OUT + '/clips.csv', index=False)


def work():
    import cv2, numpy as np, pandas as pd, torch
    from ultralytics import YOLO
    import fall_study as F
    os.makedirs(OUT + '/frames', exist_ok=True); clips = []; bad = []
    for ds, f in (('GMDCSA-24', F.gmdcsa), ('URFD', F.urfd), ('CAUCAFall', F.cauca)):
        try: c = f(); print(f'{ds}: {len(c)} clips', flush=True); clips += c[:int(os.environ.get('KP_N', 9999))]
        except Exception as e: print(f'{ds}: skipped ({type(e).__name__}: {e})', flush=True)
    clip_table(cv2, pd, clips); dev = 0 if torch.cuda.is_available() else 'cpu'; print('device', dev, flush=True)
    for m in MODELS:
        pose = YOLO(f'{m}-pose.pt'); pose.to(dev if dev == 'cpu' else f'cuda:{dev}'); t0 = time.time()
        for i, r in enumerate(clips):
            try: save(F, cv2, np, pd, r, pose, m)
            except OSError as e: bad.append(str(e)); print('  PROBLEM:', e, flush=True)
            if i % 25 == 24 or i == len(clips) - 1: print(f'  {m} {i + 1}/{len(clips)}  {time.time() - t0:.0f} s', flush=True)
    with zipfile.ZipFile('keypoints.zip', 'w', zipfile.ZIP_DEFLATED) as Z:
        for a, _, fs in os.walk(OUT):
            for x in fs:
                if not x.endswith('.part'): Z.write(os.path.join(a, x))
    print(f'ALL DONE: {len(clips)} clips, {len(MODELS)} models, {len(bad)} problems. Keep a copy of keypoints.zip ({os.path.getsize("keypoints.zip") / 1e6:.0f} MB)')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'start'
    if what == 'work': work()
    elif what == 'status': print('RUNNING' if alive() else 'NOT RUNNING'); print(''.join(open(LOG).readlines()[-12:]) if os.path.exists(LOG) else 'Not started yet')
    elif alive(): print('Already running. To see progress:  !python save_keypoints.py status')
    elif not os.path.exists('fall_study.py'): print('Put this file in the saathi_study folder, beside fall_study.py')
    elif not any(x.lower().endswith('.avi') for _, _, fs in os.walk('data/caucafall') for x in fs): print('The CAUCAFall videos are not in data/caucafall any more. Tell Claude before going on.')
    else:
        p = subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), 'work'], stdout=open(LOG, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        open(PID, 'w').write(str(p.pid)); print('Started. Wait 2 minutes, then run:  !python save_keypoints.py status')
