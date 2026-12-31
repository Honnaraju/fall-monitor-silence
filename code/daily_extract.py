"""More daily videos for the false-alarm test: the "look again" step of Monitor 2 on CAUCAFall and URFD.      Honnaraju B, NMIT Bengaluru
Keep this file in saathi_study, beside fall_study.py, results_keypoints/ and the Le2i files. In a notebook:
    !python daily_extract.py            start in the background (you may close the browser)
    !python daily_extract.py status     see progress
Only numbers are saved, nothing is scored. Finished videos are skipped if it is started again. crop_dev.py is the locked file, unchanged."""
import os, subprocess, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
KP, OUT, LOG, PID, ZIP = 'results_keypoints', 'results_again', 'daily_log.txt', 'daily_pid.txt', 'daily_looks.zip'
MODELS = os.environ.get('DAILY_MODELS', 'yolov8n yolov8x').split()


def alive():
    try: return 'daily_extract.py' in open(f"/proc/{open(PID).read().strip()}/cmdline").read()
    except OSError: return False


def work():
    import cv2, numpy as np, pandas as pd, torch; from ultralytics import YOLO
    import fall_study as F, save_keypoints as S, explain_study as E, crop_dev as X
    os.makedirs(OUT, exist_ok=True); real = cv2.VideoCapture

    class Half:
        """URFD shows the depth map beside the colour picture: give only the colour half, the same half as save_keypoints.py."""
        def __init__(s, p):
            s.c = real(p); a = real(p); ok, im = a.read(); s.h = F.colour_half(im) if ok and im.shape[1] / im.shape[0] > 2.2 else None
        def get(s, k): return s.c.get(k)
        def grab(s): return s.c.grab()
        def retrieve(s):
            ok, im = s.c.retrieve()
            if ok and s.h is not None: w = im.shape[1] // 2; im = im[:, s.h * w:(s.h + 1) * w].copy()
            return ok, im
    C = pd.read_csv(KP + '/clips.csv').set_index('file'); clips = [r for f in (F.cauca, F.urfd) for r in f()]
    print(len(clips), 'videos found:', pd.Series([r['dataset'] + ' ' + r['kind'] for r in clips]).value_counts().to_dict(), flush=True)
    miss = [S.name(r) for r in clips if S.name(r) not in C.index]; bad = 0
    if miss or len(clips) != 170: print('PROBLEM: expected 170 videos; not in the body-point file:', miss[:5], flush=True)
    dev = 0 if torch.cuda.is_available() else 'cpu'; print('device', dev, flush=True); cv2.VideoCapture = Half
    for m in MODELS:
        pose = YOLO(f'{m}-pose.pt'); pose.to(dev if dev == 'cpu' else f'cuda:{dev}'); E.MODEL = m; t0 = time.time()
        for i, r in enumerate(clips):
            n = S.name(r); fn = f'{OUT}/{n}_{m}.csv'
            try:
                if n in C.index and not os.path.exists(fn):
                    c = C.loc[n].copy(); c['file'] = n; t, B, K = E.load(KP, c, X.LIM); X.clip(pose, r['path'], c, t, B).to_csv(fn + '.part', index=False); os.replace(fn + '.part', fn)
            except Exception as e: bad += 1; print('  PROBLEM:', n, type(e).__name__, e, flush=True)
            if i % 20 == 19 or i == len(clips) - 1: print(f'  {m} {i + 1}/{len(clips)}  {time.time() - t0:.0f} s', flush=True)
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as Z:
        for x in sorted(os.listdir(OUT)):
            if x.endswith('.csv'): Z.write(f'{OUT}/{x}')
        Z.write(LOG) if os.path.exists(LOG) else None
    print(f'ALL DONE: {len(clips)} videos, {len(MODELS)} models, {bad} problems. Send {ZIP} to Claude.')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'start'; need = [f for f in ('fall_study.py', 'save_keypoints.py', 'explain_study.py', 'crop_dev.py', KP + '/clips.csv') if not os.path.exists(f)]
    if what == 'work': work()
    elif what == 'status': print('RUNNING' if alive() else 'NOT RUNNING'); print(''.join([l for l in open(LOG, errors='replace') if 'mp3float' not in l][-15:]) if os.path.exists(LOG) else 'Not started yet')
    elif alive(): print('Already running. To see progress:  !python daily_extract.py status')
    elif need: print('These are missing in this folder:', need)
    else:
        p = subprocess.Popen([sys.executable, '-X', 'faulthandler', '-u', os.path.abspath(__file__), 'work'], stdout=open(LOG, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        open(PID, 'w').write(str(p.pid)); print('Started. Wait 2 minutes, then run:  !python daily_extract.py status')
