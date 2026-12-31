"""Le2i, step 1b: the video reader crashed on the server (segmentation fault). This finds a safe way to open the videos, then runs
le2i_extract.py unchanged. Only HOW a file is opened changes: no picture is altered, nothing is judged or scored.   Honnaraju B, NMIT Bengaluru
    !python le2i_fix.py            start in the background (you may close the browser)
    !python le2i_fix.py status     see progress"""
import os, shutil, signal, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
LOG, PID = 'le2i_fix_log.txt', 'le2i_fix_pid.txt'
WAYS = {'plain': 'files as they are', 'one': 'files as they are, one thread', 'nosound': 'copies without the sound track', 'lossless': 'copies without sound, pictures stored again without loss'}
NOISE = ('Header missing', 'mp3float', 'Extension modules')


def alive():
    try: return 'le2i_fix.py' in open(f"/proc/{open(PID).read().strip()}/cmdline").read()
    except OSError: return False


def copy_path(p, way): return os.path.join('data', 'le2i_' + way, os.path.relpath(p, 'data/le2i')) if way in ('nosound', 'lossless') else p


def ffmpeg():
    x = shutil.which('ffmpeg')
    if x: return x
    for again in (0, 1):
        try: import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            if again: return None
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '-q', 'imageio-ffmpeg'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            import importlib, site; sys.path.append(site.getusersitepackages()); importlib.invalidate_caches()


def make(paths, way):
    x = ffmpeg()
    if not x: print('  ffmpeg is not available', flush=True); return False
    for p in paths:
        q = copy_path(p, way)
        if os.path.exists(q): continue
        if shutil.disk_usage('.').free < 3e9: print('  less than 3 GB of disk is free, copying stopped', flush=True); return False
        os.makedirs(os.path.dirname(q), exist_ok=True); part = q + '.part.avi'
        r = subprocess.run([x, '-v', 'error', '-nostdin', '-y', '-i', p, '-map', '0:v:0', '-an', '-vsync', '0', '-c:v', 'copy' if way == 'nosound' else 'ffv1', part], capture_output=True, text=True)
        if r.returncode: print('  copy failed:', p, r.stderr[-200:], flush=True); return False
        os.replace(part, q)
    return True


def child(what, way, *more):
    env = {**os.environ, 'OPENCV_FFMPEG_LOGLEVEL': '-8'}
    if way == 'one': env.update(OPENCV_FFMPEG_CAPTURE_OPTIONS='threads;1', OPENCV_FFMPEG_THREADS='1')
    return subprocess.Popen([sys.executable, '-X', 'faulthandler', '-u', os.path.abspath(__file__), what, way, *map(str, more)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, errors='replace', env=env)


def follow(p, show):
    keep = []
    for l in p.stdout:
        if any(n in l for n in NOISE): continue
        keep.append(l.rstrip())
        if show: print(l, end='', flush=True)
    return p.wait(), keep


def usable():
    import le2i_extract as L
    d = L.table(); return d[d.kind.isin(['fall', 'adl'])].reset_index(drop=True)


def test(way, start):
    """Read every picture that will be used, in the same set-up as the real run. Results of the model are thrown away."""
    import cv2, numpy, pandas, torch; from ultralytics import YOLO
    import fall_study, save_keypoints, explain_study, crop_dev
    d = usable(); dev = 0 if torch.cuda.is_available() else 'cpu'; pose = YOLO('yolov8n-pose.pt'); pose.to(dev if dev == 'cpu' else f'cuda:{dev}')
    for i in range(start, len(d)):
        r = d.iloc[i]; print('AT', i, flush=True); cap = cv2.VideoCapture(copy_path(r.path, way)); fps = cap.get(5); n = 0
        step = max(1, round(fps / fall_study.FPS)) if fps else 1
        while cap.grab():
            if n % step == 0:
                ok, im = cap.retrieve()
                if not ok: break
                if n < 3 * step: pose(im, conf=.4, classes=[0], verbose=False)
            n += 1
        if abs(n - r.frames) > 2: print('COUNT', r.subject, r.clip, 'pictures read', n, 'of', r.frames, flush=True)
        print('OK' if n and abs(fps - r.fps) < 1e-3 and n >= .9 * r.frames else 'ODD', i, r.subject, r.clip, 'pictures', n, 'of', r.frames, 'fps', round(fps, 3), flush=True)


def go():
    import le2i_extract as L
    import cv2; print('OpenCV', cv2.__version__, '| Python', sys.version.split()[0])
    d = usable(); print(len(d), 'videos to read', flush=True); best = None
    for way, words in WAYS.items():
        print(f'\nWay "{way}": {words}', flush=True)
        if way in ('nosound', 'lossless') and not make(list(d.path), way): continue
        i, crash, good, odd, last, count = 0, [], 0, [], [], []
        while i < len(d) and len(crash) < 3:
            code, out = follow(child('test', way, i), False); at = [int(l.split()[1]) for l in out if l.startswith('AT ')]
            good += sum(l.startswith('OK ') for l in out); odd += [l for l in out if l.startswith('ODD ')]; count += [l for l in out if l.startswith('COUNT ')]
            if code == 0: break
            crash.append((code, d.path[at[-1]] if at else 'before the first video')); last = [l for l in out if l[:3] not in ('AT ', 'OK ', 'ODD', 'COU')][-12:]
            if not at: break
            i = at[-1] + 1
        print(f'  read well: {good} | odd: {len(odd)} | crashes: {len(crash)}', flush=True)
        for l in odd[:5] + count[:5]: print('   ', l)
        for c in crash: print('    crash', *c)
        if last: print('    ' + '\n    '.join(last), flush=True)
        if good == len(d): best = way; break
    if not best: print('\nSTOPPED: no way read all videos. Send this text to Claude.'); return
    print(f'\nUsing way "{best}" for the real run', flush=True); before = -1
    done = lambda: sum(len([f for f in os.listdir(f'{L.OUT}/{s}') if not f.endswith('.part')]) for s in ('frames', 'again') if os.path.isdir(f'{L.OUT}/{s}'))
    while True:
        code, out = follow(child('work', best), True)
        if code == 0: return
        now = done(); print(f'  the reader stopped (code {code}) with {now} files saved', flush=True)
        if now <= before: print('STOPPED: no progress after a restart. Send this text to Claude.'); return
        before = now


def work(way):
    import le2i_extract as L
    first = L.table                                    # labels, frames and times still come from the original files
    def table():
        d = first(); u = d.kind.isin(['fall', 'adl'])
        d.loc[u, 'path'] = [copy_path(p, way) for p in d.path[u]]; return d
    L.table, L.LOG = table, LOG; L.work()


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'start'
    need = [f for f in ('fall_study.py', 'le2i_extract.py', 'save_keypoints.py', 'explain_study.py', 'crop_dev.py') if not os.path.exists(f)]
    if what == 'test': test(sys.argv[2], int(sys.argv[3]))
    elif what == 'work': work(sys.argv[2])
    elif what == 'go': go()
    elif what == 'status': print('RUNNING' if alive() else 'NOT RUNNING'); print(''.join(open(LOG, errors='replace').readlines()[-45:]) if os.path.exists(LOG) else 'Not started yet')
    elif alive(): print('Already running. To see progress:  !python le2i_fix.py status')
    elif need: print('These files are missing in this folder:', need)
    else:
        env = {**os.environ, 'OPENCV_FFMPEG_LOGLEVEL': '-8'}
        p = subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), 'go'], stdout=open(LOG, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        open(PID, 'w').write(str(p.pid)); print('Started. Wait 3 minutes, then run:  !python le2i_fix.py status')
