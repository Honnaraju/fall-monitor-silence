"""Count falls caught and daily clips flagged by every monitor of the paper (Tables 3, 4, 6 and 7,; the bed rule is reported in results/bed_rule_test.csv).
Needs, in this folder: results_keypoints/ (save_keypoints.py), results_le2i/ (le2i_extract.py), results_again/ (daily_extract.py), explain_study.py
    python score_monitors.py        writes clip_results.csv (one row per clip) and prints the tables"""
import numpy as np, pandas as pd
from math import comb
from sklearn.ensemble import RandomForestClassifier
import explain_study as E

A = pd.read_csv('results_keypoints/clips.csv').assign(root='results_keypoints'); L = pd.read_csv('results_le2i/clips.csv').assign(root='results_le2i', group='')
C = pd.concat([A, L[L.kind.isin(['fall', 'adl'])]]).set_index('file', drop=False); D = C.dataset.str
S = {'Le2i falls (84)': C[D.contains('Le2i') & (C.kind == 'fall') & (C.after_s >= 2)], 'Le2i falls (96)': C[D.contains('Le2i') & (C.kind == 'fall')], 'Le2i daily (31)': C[D.contains('Le2i') & (C.kind == 'adl')],
     'CAUCAFall falls (50)': C[D.contains('CAUCA') & (C.kind == 'fall')], 'CAUCAFall+URFD daily (90)': C[(D.contains('CAUCA') | D.contains('URFD')) & (C.kind == 'adl')],
     'lying on purpose (16)': C[C.group == 'daily, lying'][lambda d: d.dataset.str.contains('URFD')], 'URFD falls (30)': C[D.contains('URFD') & (C.kind == 'fall')]}
DEV = C[D.contains('GMDCSA') & ((C.kind == 'adl') | ((C.group == 'fall to floor') & C.lie_t.notna()))]
SET = dict(angle=60, ratio=1.3, wait=2.0, gap=1.0, margin=.03)
_p = {}


def prepare(m, f, limit=.4):
    """Per analysed frame: torso angle, box ratio, box edges, and what the look-again step found."""
    if (m, f, limit) in _p: return _p[m, f, limit]
    c = C.loc[f]; d = pd.read_csv(f'{c.root}/frames/{f}_{m}.csv.gz'); T = np.sort(d.t.unique()); d = d[(d.person >= 0) & (d.conf >= limit)].copy(); d['area'] = (d.x2 - d.x1) * (d.y2 - d.y1)
    d = d.sort_values('area').groupby('t').tail(1).set_index('t').reindex(T)
    a = np.degrees(np.arctan2(((d.x5 + d.x6) - (d.x11 + d.x12)).abs(), (d.y11 + d.y12) - (d.y5 + d.y6))).to_numpy(); a = np.where((d[['c5', 'c6', 'c11', 'c12']].min(axis=1) >= .4).to_numpy(), a, np.nan)
    r = ((d.x2 - d.x1) / (d.y2 - d.y1)).to_numpy(); x1, x2 = d.x1.to_numpy().copy(), d.x2.to_numpy().copy(); seen = np.isfinite(x1); la, lr, lf = np.full(len(T), np.nan), np.full(len(T), np.nan), np.zeros(len(T), bool)
    g = pd.read_csv(f"{'results_le2i/again' if c.root == 'results_le2i' else 'results_again'}/{f}_{m}.csv")
    for q in g[(g.way == 'rotate') & (g.found == 1)].itertuples():
        i = int(np.argmin(abs(T - q.t)))
        if abs(T[i] - q.t) < .03 and not seen[i]: lf[i], la[i], lr[i], x1[i], x2[i] = True, q.angle, (q.x2 - q.x1) / (q.y2 - q.y1), q.x1, q.x2
    own = d.x1.to_numpy(), d.x2.to_numpy(); _p[m, f, limit] = T, a, r, seen, la, lr, lf, x1, x2, own; return _p[m, f, limit]


def longest(t, on, gap):
    """Longest stretch of 'on' frames; gap = seconds of 'off' frames that are bridged (+0.1 s = one frame step)."""
    best, s, p, k = 0., None, None, None
    for i in np.flatnonzero(on):
        if s is None or not (i == k + 1 or (gap and t[i] - p <= gap + .1 + 1e-6)): s = t[i]
        p, k = t[i], i; best = max(best, p - s)
    return best


def alert(m, f, look=False, memory=None, limit=.4, **kw):
    q = {**SET, **kw}; T, a, r, seen, la, lr, lf, x1, x2, own = prepare(m, f, limit); W = C.W[f]
    with np.errstate(invalid='ignore'): on = ((a > q['angle']) | (r > q['ratio'])) & seen; lk = lf & ((la > q['angle']) | (lr > q['ratio']))
    if not look: lf, lk, (x1, x2) = np.zeros(len(T), bool), np.zeros(len(T), bool), own
    lying = on | lk; found = seen | lf; out = lying.copy()
    if memory:
        last = -1
        for i in range(len(T)):
            if found[i]: last = i
            elif last >= 0 and x1[last] > q['margin'] * W and x2[last] < W - q['margin'] * W: out[i] = memory == 'any' or lying[(T >= T[last] - 1 - 1e-9) & (np.arange(len(T)) <= last)].any()
    return longest(T, out, q['gap']) >= q['wait'] - 1e-6


def forest(m, drop_edge):
    """Random forest on GMDCSA-24, mean of three seeds; returns f(clip) = fall score per frame."""
    E.MODEL = m; get = lambda f: E.load(C.root[f], C.loc[f]); X, y = [], []
    for f in DEV.index: t, B, K = get(f); X.append(E.features(t, B, K, C.W[f], C.H[f])); y.append(E.labels(C.loc[f], t))
    X, y = np.concatenate(X), np.concatenate(y); k = np.isfinite(y); X, y = X[k], y[k].astype(int); med = np.nanmedian(X, 0); cols = [j for j in range(10) if not (drop_edge and j == 3)]; fill = lambda Z: np.where(np.isnan(Z), med, Z)[:, cols]
    R = [RandomForestClassifier(200, max_depth=8, min_samples_leaf=10, class_weight='balanced', random_state=s, n_jobs=-1).fit(fill(X), y) for s in range(3)]

    def score(f): t, B, K = get(f); return t, np.mean([q.predict_proba(fill(E.features(t, B, K, C.W[f], C.H[f])))[:, 1] for q in R], 0)
    return score


def mcnemar(a, b): p, q = int((a & ~b).sum()), int((~a & b).sum()); n = p + q; return 1. if not n else min(1., 2 * sum(comb(n, i) for i in range(min(p, q) + 1)) / 2 ** n)


if __name__ == '__main__':
    files = list(dict.fromkeys(f for d in S.values() for f in d.index)); rows = []
    for m in ('yolov8n', 'yolov8x'):
        F = {'monitor 1': forest(m, True), 'rule C + original forest': forest(m, False)}
        for f in files:
            r = {'rule C': alert(m, f), 'rule C, limit 0.10': alert(m, f, limit=.1), 'rule C + look again': alert(m, f, look=True), 'rule C + event memory': alert(m, f, memory='any'), 'monitor 2': alert(m, f, look=True, memory='any'), 'monitor 2, memory only after lying': alert(m, f, look=True, memory='lying')}
            for n, g in F.items(): t, p = g(f); r[n] = r['rule C'] or longest(t, p >= .7, 0) >= 2 - 1e-6
            rows.append(dict(model=m, file=f, dataset=C.dataset[f], kind=C.kind[f], **r))
    R = pd.DataFrame(rows); R.to_csv('clip_results.csv', index=False); mon = list(R.columns[4:]); pd.set_option('display.width', 250, 'display.max_columns', 20)
    for m, g in R.groupby('model'):
        g = g.set_index('file'); print('\n' + m); print(pd.DataFrame({s: g.loc[d.index, mon].sum() for s, d in S.items()}).to_string())
        for s in ('Le2i falls (84)', 'CAUCAFall falls (50)', 'CAUCAFall+URFD daily (90)'): h = g.loc[S[s].index]; print(s, 'monitor 2 against rule C: p =', f"{mcnemar(h['monitor 2'].to_numpy(bool), h['rule C'].to_numpy(bool)):.4f}")
    print('\nTable 7, yolov8n: rule C and monitor 2'); u, v = S['Le2i falls (84)'].index, S['CAUCAFall+URFD daily (90)'].index
    for kw in ({}, dict(angle=50), dict(angle=70), dict(ratio=1.1), dict(ratio=1.5), dict(wait=1.5), dict(wait=2.5), dict(wait=3.), dict(gap=.5), dict(gap=1.5), dict(margin=.01), dict(margin=.10)):
        print(kw or 'as fixed', '| Le2i falls', *[sum(alert('yolov8n', f, **o, **kw) for f in u) for o in ({}, dict(look=True, memory='any'))], '| flagged', *[sum(alert('yolov8n', f, **o, **kw) for f in v) for o in ({}, dict(look=True, memory='any'))])
