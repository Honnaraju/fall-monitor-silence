"""Le2i, step 1: save what the pose model sees. Nothing is judged or scored here.      Honnaraju B, NMIT Bengaluru
Put the files of this zip in saathi_study, beside fall_study.py. In a notebook:
    !python le2i_extract.py            check the labels, then start in the background (you may close the browser)
    !python le2i_extract.py status     see progress
Only numbers are saved. Finished videos are skipped if it is started again.
save_keypoints.py, explain_study.py and crop_dev.py are the locked files of 24 December 2026, unchanged."""
import os, re, subprocess, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
ROOT, OUT, LOG, PID, ZIP = 'data/le2i', 'results_le2i', 'le2i_log.txt', 'le2i_pid.txt', 'le2i_keypoints.zip'
MODELS = os.environ.get('LE2I_MODELS', 'yolov8n yolov8x').split()


def alive():
    try: return 'le2i_extract.py' in open(f"/proc/{open(PID).read().strip()}/cmdline").read()
    except OSError: return False


def label(p):
    """First two lines of a Le2i label file: frame where the fall starts, frame where it ends (0 0 = no fall). Anything else = unclear."""
    if p is None: return 'no file', 0, 0
    L = [x.strip() for x in open(p, errors='replace').read().splitlines() if x.strip()]
    if len(L) < 2 or not (re.fullmatch(r'\d+', L[0]) and re.fullmatch(r'\d+', L[1])): return 'unclear', 0, 0
    a, b = int(L[0]), int(L[1])
    return ('adl', 0, 0) if a == b == 0 else ('fall', a, b) if 0 < a < b else ('unclear', a, b)


def table():
    import cv2, pandas as pd
    vids, txts = [], {}
    for a, _, fs in os.walk(ROOT):
        room = next((x for x in a.split(os.sep) if re.fullmatch(r'(?i)(coffee_room|home|office|lecture_?room)[ _]?\d*', x.replace(' ', '_'))), '?').replace(' ', '_')
        for f in fs:
            s, e = os.path.splitext(f); key = (room, re.sub(r'\W+', '', s).lower())
            if e.lower() in ('.avi', '.mp4'): vids.append((room, s, key, os.path.join(a, f)))
            elif e.lower() == '.txt' and 'readme' not in s.lower(): txts.setdefault(key, os.path.join(a, f))
    num = lambda s: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', s)]; rows = []
    for room, s, key, p in sorted(vids, key=lambda v: (v[0], num(v[1]))):
        cap = cv2.VideoCapture(p); fps = cap.get(5) or 25; n = int(cap.get(7)); kind, a, b = label(txts.get(key))
        if kind == 'fall' and b > n: kind = 'unclear'
        rows.append(dict(dataset='Le2i (test)', subject=room, clip=re.sub(r'\W+', '_', s).strip('_'), path=p, kind=kind, fps=fps, frames=n, W=int(cap.get(3)), H=int(cap.get(4)), fall_start=a, fall_end=b,
                         lie_t=(b - 1) / fps if kind == 'fall' else float('nan'), after_s=(n - b) / fps if kind == 'fall' else float('nan'), label_file=txts.get(key, '')))
    d = pd.DataFrame(rows)
    if len(d): assert not d.duplicated(['subject', 'clip']).any(), 'two videos with the same name in one room'
    return d


def check(d):
    if not len(d): print('No videos found in', ROOT); return False
    print(d.groupby('subject').kind.value_counts().unstack(fill_value=0).to_string()); print('total', len(d), 'videos | picture sizes', sorted(set(zip(d.W, d.H))), '| frames per second', sorted(set(d.fps.round(1))))
    f = d[d.kind == 'fall']; print('falls with at least 1 s of film after the fall:', int((f.after_s >= 1).sum()), '| 2 s:', int((f.after_s >= 2).sum()), '| 3 s:', int((f.after_s >= 3).sum()), 'of', len(f))
    u = d[d.kind.isin(['unclear', 'no file'])]; print('left out (no label file, or label not clear):', len(u))
    for r in u.head(12).itertuples(): print('  ', r.subject, r.clip, '|', r.kind, '|', open(r.label_file, errors='replace').read(60).replace('\n', ' / ') if r.label_file else '-')
    return bool(len(f)) and (d.kind == 'adl').any()


def work():
    import cv2, numpy as np, pandas as pd, torch; from ultralytics import YOLO
    import fall_study as F, save_keypoints as S, explain_study as E, crop_dev as X
    os.makedirs(OUT + '/frames', exist_ok=True); os.makedirs(OUT + '/again', exist_ok=True); S.OUT = OUT; d = table(); d['file'] = [S.name(r) for _, r in d.iterrows()]
    if not check(d): print('STOPPED: falls or daily videos are missing. Send this text to Claude.'); return
    d.drop(columns=['path', 'label_file']).to_csv(OUT + '/clips.csv', index=False); use = d[d.kind.isin(['fall', 'adl'])]
    dev = 0 if torch.cuda.is_available() else 'cpu'; print('device', dev, flush=True); bad = 0
    for m in MODELS:
        pose = YOLO(f'{m}-pose.pt'); pose.to(dev if dev == 'cpu' else f'cuda:{dev}'); E.MODEL = m; t0 = time.time()
        for i, (_, c) in enumerate(use.iterrows()):
            fn = f'{OUT}/again/{c.file}_{m}.csv'
            try:
                S.save(F, cv2, np, pd, c, pose, m)
                if not os.path.exists(fn):
                    t, B, K = E.load(OUT, c, X.LIM); a = X.clip(pose, c.path, c, t, B); a.to_csv(fn + '.part', index=False); os.replace(fn + '.part', fn)
            except Exception as e: bad += 1; print('  PROBLEM:', c.file, type(e).__name__, e, flush=True)
            if i % 20 == 19 or i == len(use) - 1: print(f'  {m} {i + 1}/{len(use)}  {time.time() - t0:.0f} s', flush=True)
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as Z:
        for a, _, fs in os.walk(OUT):
            for x in fs:
                if not x.endswith('.part'): Z.write(os.path.join(a, x))
        Z.write(LOG) if os.path.exists(LOG) else None
    print(f'ALL DONE: {len(use)} videos, {len(MODELS)} models, {bad} problems. Send {ZIP} ({os.path.getsize(ZIP) / 1e6:.0f} MB) to Claude.')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'start'
    need = [f for f in ('fall_study.py', 'save_keypoints.py', 'explain_study.py', 'crop_dev.py') if not os.path.exists(f)]
    if what == 'work': work()
    elif what == 'status': print('RUNNING' if alive() else 'NOT RUNNING'); print(''.join(open(LOG).readlines()[-14:]) if os.path.exists(LOG) else 'Not started yet')
    elif alive(): print('Already running. To see progress:  !python le2i_extract.py status')
    elif need: print('These files are missing in this folder:', need)
    elif not check(table()): print('NOT STARTED. Send this text to Claude.')
    else:
        p = subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), 'work'], stdout=open(LOG, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        open(PID, 'w').write(str(p.pid)); print('\nStarted. Wait 2 minutes, then run:  !python le2i_extract.py status')
