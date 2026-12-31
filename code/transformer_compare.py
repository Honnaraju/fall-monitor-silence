"""Saathi paper 2: the published pose transformer (BenAbdennour et al., IEEE Access 2026), rebuilt from the text of the paper.   Honnaraju B, NMIT Bengaluru
Keep this file in saathi_study, beside results_keypoints/ and results_le2i/. In a terminal:
    python transformer_compare.py            start in the background (you may close the browser)
    python transformer_compare.py status     see progress
It reads only the saved YOLOv8n body points; no video is opened and no old file is changed.

Network: 17 points x (x, y, confidence) -> 256, fixed sine positions, 3 encoder layers (4 heads, 256, dropout 0.1, norm after), mean over time, 256-32-1.
Training: AdamW 5e-4, weight decay 1e-5, batch 64, binary cross-entropy. Window 4 s (40 frames at 10 per second).
Our own choices, not in the paper: 40 epochs, training windows every 0.5 s, test windows every 1 s, a frame without a person is all zeros,
  window labels 'clip' (every window of a fall video = fall, as in the paper) or 'event' (fall once 1 s has passed since the marked start).
Every version is trained twice: 'right' uses the true eye points; 'mixed' repeats the column mix-up of explain_study.py (box corners read as eyes).
Results: transformer_scores.csv, one row per clip and version; the highest window score of the clip."""
import os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
LOG, PID, OUT, W = 'transformer_log.txt', 'transformer_pid.txt', 'transformer_scores.csv', 40
EPOCHS = int(os.environ.get('TR_EPOCHS', 40)); SEEDS = range(int(os.environ.get('TR_SEEDS', 3)))


def alive():
    try: return 'transformer_compare.py' in open(f"/proc/{open(PID).read().strip()}/cmdline").read()
    except OSError: return False


def data():
    import pandas as pd
    A = pd.read_csv('results_keypoints/clips.csv').assign(root='results_keypoints'); B = pd.read_csv('results_le2i/clips.csv').assign(root='results_le2i', group='', role='le2i'); B = B[B.kind.isin(['fall', 'adl'])]
    A = A[(A.group != 'fall, ends on bed') & ~(A.dataset.str.contains('GMDCSA') & (A.kind == 'fall') & A.lie_t.isna())]; out = []
    for r in pd.concat([A, B]).itertuples():
        d = pd.read_csv(f'{r.root}/frames/{r.file}_yolov8n.csv.gz'); T = np.sort(d.t.unique()); d = d[(d.person >= 0) & (d.conf >= .4)].copy()
        d['area'] = (d.x2 - d.x1) * (d.y2 - d.y1); d = d.sort_values('area').groupby('t').tail(1).set_index('t').reindex(T); X = {}
        for eye in ('right', 'mixed'):      # pandas renames the eye columns x1 y1 x2 y2 to x1.1 y1.1 x2.1 y2.1, because the box corners have the same names
            c = [(n + '.1' if eye == 'right' and n + '.1' in d.columns else n, r.W if a == 'x' else r.H if a == 'y' else 1) for k in range(17) for a, n in ((a, f'{a}{k}') for a in 'xyc')]
            X[eye] = np.nan_to_num(np.stack([d[n].to_numpy(float) / s for n, s in c], 1)).astype('float32')
        t0 = None if r.kind != 'fall' or 'CAUCA' in r.dataset or r.root == 'results_le2i' or r.lie_t != r.lie_t else float(r.lie_t)
        out.append(dict(file=r.file, dataset=r.dataset.split()[0], subject=str(r.subject), kind=r.kind, t0=t0, X=X))
    return out


def windows(X, step):
    if len(X) < W: X = np.concatenate([X, np.repeat(X[-1:], W - len(X), 0)])
    s = list(range(0, len(X) - W + 1, step)); s += [len(X) - W] if s[-1] != len(X) - W else []
    return np.stack([X[i:i + W] for i in s]), np.array(s)


def labels(c, s, kind):
    if c['kind'] != 'fall': return np.zeros(len(s))
    return np.ones(len(s)) if kind == 'clip' or c['t0'] is None else ((s + W) * .1 >= c['t0'] + 1).astype(float)


def work():
    import torch, torch.nn as nn, pandas as pd
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; D = data(); print(len(D), 'clips', pd.Series([c['dataset'] + ' ' + c['kind'] for c in D]).value_counts().to_dict(), '| device', dev, flush=True)

    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.p = nn.Linear(51, 256); s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 256, .1, batch_first=True), 3, enable_nested_tensor=False)
            s.h = nn.Sequential(nn.Linear(256, 32), nn.ReLU(), nn.Dropout(.1), nn.Linear(32, 1)); t = torch.arange(W)[:, None]; w = torch.exp(torch.arange(0, 256, 2) * (-np.log(1e4) / 256))
            q = torch.zeros(W, 256); q[:, 0::2] = torch.sin(t * w); q[:, 1::2] = torch.cos(t * w); s.register_buffer('q', q)
        def forward(s, x): return s.h(s.e(s.p(x) * 16 + s.q).mean(1))[:, 0]
    print('parameters', sum(p.numel() for p in Net().parameters()), '(the paper gives 1208897)', flush=True)

    def train(cl, eye, kind, seed):
        torch.manual_seed(seed); a = [windows(c['X'][eye], 5) for c in cl]; X = torch.tensor(np.concatenate([w for w, _ in a])).to(dev)
        y = torch.tensor(np.concatenate([labels(c, s, kind) for c, (_, s) in zip(cl, a)]), dtype=torch.float32).to(dev); m = Net().to(dev); o = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=1e-5); f = nn.BCEWithLogitsLoss()
        for _ in range(EPOCHS):
            for b in torch.randperm(len(X), device=dev).split(64): o.zero_grad(); f(m(X[b]), y[b]).backward(); o.step()
        return m.eval()

    @torch.no_grad()
    def score(ms, c, eye): w = torch.tensor(windows(c['X'][eye], 10)[0]).to(dev); return float(torch.stack([torch.sigmoid(m(w)) for m in ms]).mean(0).max())
    G = [c for c in D if c['dataset'] == 'GMDCSA-24']; O = [c for c in D if c['dataset'] in ('CAUCAFall', 'URFD')]; L = [c for c in D if c['dataset'] == 'Le2i']; R = []; t0 = time.time()
    put = lambda v, eye, kind, cs, ms: R.extend(dict(version=v, eyes=eye, labels=kind, file=c['file'], dataset=c['dataset'], kind=c['kind'], score=score(ms, c, eye)) for c in cs)
    for eye in ('right', 'mixed'):
        for kind in ('event', 'clip'):
            for s in sorted({c['subject'] for c in G}): put('one person left out', eye, kind, [c for c in G if c['subject'] == s], [train([c for c in G if c['subject'] != s], eye, kind, k) for k in SEEDS])
            put('trained on GMDCSA-24', eye, kind, O + L, [train(G, eye, kind, k) for k in SEEDS]); put('trained on three datasets', eye, kind, L, [train(G + O, eye, kind, k) for k in SEEDS])
            print(f'  {eye} eyes, {kind} labels done, {time.time() - t0:.0f} s', flush=True)
    pd.DataFrame(R).to_csv(OUT, index=False); print(f'ALL DONE: {len(R)} rows. Send {OUT} to Claude.')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'start'; need = [f for f in ('results_keypoints/clips.csv', 'results_le2i/clips.csv') if not os.path.exists(f)]
    if what == 'work': work()
    elif what == 'status': print('RUNNING' if alive() else 'NOT RUNNING'); print(''.join(open(LOG, errors='replace').readlines()[-15:]) if os.path.exists(LOG) else 'Not started yet')
    elif alive(): print('Already running. To see progress:  python transformer_compare.py status')
    elif need: print('These are missing in this folder:', need)
    else:
        p = subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), 'work'], stdout=open(LOG, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        open(PID, 'w').write(str(p.pid)); print('Started. Wait 2 minutes, then run:  python transformer_compare.py status')
