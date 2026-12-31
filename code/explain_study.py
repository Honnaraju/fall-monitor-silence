"""Saathi paper 2: why did the monitor stay silent? Compare explanation methods on pose features.
Honnaraju B, NMIT Bengaluru.   Needs results_keypoints/ (made by save_keypoints.py), scikit-learn, shap, lime.
    python explain_study.py pilot [folder] [yolov8n|yolov8x]     GMDCSA-24 only, one person left out at a time (choices were made here)
    python explain_study.py test  [folder] [yolov8n|yolov8x]     trained on GMDCSA-24, run ONCE on CAUCAFall (main) and URFD (second)
[folder] is the one that holds results_keypoints. Nothing may be changed after the first test run.
"""
import os, sys, time
import numpy as np, pandas as pd

MODEL, CONF, KC, WIN = 'yolov8n', 0.10, 0.40, 2.0      # pose model, detection limit, keypoint limit, seconds of history
GROUPS = dict(head=range(0, 5), torso=(5, 6, 11, 12), arms=range(7, 11), legs=range(13, 17))
FEATS = ['torso angle', 'box width/height', 'body height vs standing', 'lower edge of box', 'leg angle', 'head above feet',
         'movement', 'share of frames seen', 'detection confidence', 'keypoint confidence']
TOP, PER_CLIP, NOISE = 3, 3, 0.02                       # features removed, frames explained per clip, keypoint noise / box height
KNOWN = dict(posture=[0, 4, 5], box=[1, 2, 3], motion=[6], visibility=[7, 8, 9])   # feature groups spoiled in the known-cause test
SURE, TRIES = 0.70, 50                                  # known cause: start from frames with a clear fall score; donor rows tried
METHODS = ['SHAP', 'LIME', 'LIME continuous', 'Occlusion', 'Occlusion balanced', 'Rule only', 'Random']
# LIME: the package's default (quartile bins). LIME continuous: slope x standardised value, so that it is a contribution too.
# Occlusion: one feature set to its training median, which is mostly ordinary activity. Occlusion balanced: the feature is replaced
# by values from 25 ordinary and 25 on-floor training frames, the same half-and-half starting point that SHAP has here.


def angle(a, b): return np.degrees(np.arctan2(abs(a[:, 0] - b[:, 0]), b[:, 1] - a[:, 1]))   # CORRECTED 31 Dec 2026: a is the upper part; 180 = head down. The old abs() made head-down look upright


def load(root, c, limit=CONF):
    """One row per analysed frame: the largest person at or above the limit, as in the paper."""
    d = pd.read_csv(f'{root}/frames/{c.file}_{MODEL}.csv.gz'); t = np.sort(d.t.unique()); p = d[(d.person >= 0) & (d.conf >= limit)].copy()
    p['area'] = (p.x2 - p.x1) * (p.y2 - p.y1); p = p.sort_values('area').groupby('t').tail(1).set_index('t').reindex(t)
    # CORRECTED 31 Dec 2026: box corners and eye points share the names x1, y1, x2, y2; pandas calls the eye points x1.1, y1.1, x2.1, y2.1
    K = np.stack([p[[f'{a}{k}.1' if a in 'xy' and k in (1, 2) else f'{a}{k}' for k in range(17)]].to_numpy(float) for a in 'xyc'], 2)
    return t, p[['x1', 'y1', 'x2', 'y2', 'conf']].to_numpy(float), K


def features(t, B, K, W, H, hide=None, noise=0.0, rng=None):
    """Ten features a caregiver could understand, from the last WIN seconds only (no future frames)."""
    B, K = B.copy(), K.copy(); h = B[:, 3] - B[:, 1]
    if noise: K[:, :, :2] += rng.normal(size=K[:, :, :2].shape) * (noise * np.nan_to_num(h))[:, None, None]
    if hide: K[:, list(GROUPS[hide]), 2] = 0
    ok = K[:, :, 2] >= KC; xy = np.where(ok[:, :, None], K[:, :, :2], np.nan)
    both = lambda i, j: (xy[:, i] + xy[:, j]) / 2                # missing if either side is missing
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore', RuntimeWarning)
        sh, hp, an = both(5, 6), both(11, 12), np.nanmean(xy[:, 15:17], 1); hd = np.nanmean(xy[:, :5], 1)
        ref = pd.Series(h).expanding().quantile(.95).to_numpy()  # tallest box so far stands for "standing"
        mv = np.r_[np.nan, np.nanmean(np.linalg.norm(np.diff(xy, axis=0), axis=2), 1)] / ref
        F = np.c_[angle(sh, hp), (B[:, 2] - B[:, 0]) / h, h / ref, B[:, 3] / H, angle(hp, an), (an[:, 1] - hd[:, 1]) / ref, mv,
                  np.isfinite(h).astype(float), np.nan_to_num(B[:, 4]), np.where(np.isfinite(h), np.nan_to_num(K[:, :, 2]).mean(1), np.nan)]
        X = np.full(F.shape, np.nan)
        for i in range(len(t)):
            w = F[(t > t[i] - WIN) & (t <= t[i])]; X[i] = np.nanmedian(w, 0); X[i, 7:9] = w[:, 7:9].mean(0)
    return X


def longest(t, m, gap=0):
    s = l = None; best = 0.0
    for a, b in zip(t, m):
        if b: s = a if s is None else s; l = a; best = max(best, a - s)
        elif s is not None and a - l > gap: s = None
    return best


def paper_rules(t, B, K):
    """Rules A and C of paper 1, at its own detection limit of 0.40."""
    s = np.nan_to_num(B[:, 4]) >= .4; ok = (K[:, [5, 6, 11, 12], 2] >= .4).all(1) & s
    a = np.where(ok, angle((K[:, 5, :2] + K[:, 6, :2]) / 2, (K[:, 11, :2] + K[:, 12, :2]) / 2), np.nan); w = s & ((B[:, 2] - B[:, 0]) / (B[:, 3] - B[:, 1]) > 1.3)
    ang = a > 60; return longest(t, ang | (np.isnan(a) & w)), longest(t, ang | w, 1.0)


def labels(c, t):
    """1 = on the floor, 0 = ordinary activity, nan = not counted (falling itself, or no label)."""
    if c.kind != 'fall': return np.zeros(len(t))
    if 'GMDCSA' in c.dataset: return np.where(t >= c.lie_t + 1, 1, np.where(t < c.lie_t, 0, np.nan))
    if 'URFD' in c.dataset: return np.where((t >= c.lie_t - 1e-6) & (t < c.lie_t + c.lie_s), 1, np.nan)
    return np.where(t > t.max() - 2, 1, np.nan)                        # CAUCAFall: no time of the fall, last 2 s of the clip


def run(root, mode='pilot'):
    import shap; from lime.lime_tabular import LimeTabularExplainer; from sklearn.ensemble import RandomForestClassifier
    from scipy.stats import spearmanr
    C = pd.read_csv(f'{root}/clips.csv'); C = C[C.group != 'fall, ends on bed']; C['subject'] = C.subject.astype(str)
    C = C[(C.kind != 'fall') | C.lie_t.notna() | C.dataset.str.contains('CAUCA')]
    if mode == 'pilot': C = C[C.role == 'development']
    D = []
    for i, c in C.reset_index(drop=True).iterrows():
        t, B, K = load(root, c); D.append(dict(old=load(root, c, .40)[1:], c=c, t=t, B=B, K=K, X=features(t, B, K, c.W, c.H), y=labels(c, t)))
    dev = [d for d in D if d['c'].role == 'development']; clips, ex, agree, kc = [], [], [], []; rng = np.random.default_rng(0); r2 = np.random.default_rng(1)
    if mode == 'pilot': folds = [(s, [d for d in dev if d['c'].subject != s], [d for d in dev if d['c'].subject == s]) for s in sorted({d['c'].subject for d in dev})]
    else: folds = [(s, dev, [d for d in D if d['c'].dataset == s]) for s in sorted({d['c'].dataset for d in D if d['c'].role == 'test'})]
    for sub, tr, te in folds:
        X = np.concatenate([d['X'] for d in tr]); y = np.concatenate([d['y'] for d in tr]); k = np.isfinite(y); X, y = X[k], y[k].astype(int)
        med = np.nanmedian(X, 0); fill = lambda Z: np.where(np.isnan(Z), med, Z); X = fill(X)
        rf = RandomForestClassifier(200, max_depth=8, min_samples_leaf=10, class_weight='balanced', random_state=0, n_jobs=1).fit(X, y); P = lambda Z: rf.predict_proba(Z)[:, 1]
        tree = shap.TreeExplainer(rf); lime = {k: LimeTabularExplainer(X, feature_names=FEATS, discretize_continuous=k, random_state=0) for k in (True, False)}
        neg, pos = X[y == 0], X[y == 1]; n1, p1 = rng.permutation(len(neg)), rng.permutation(len(pos)); bal = np.r_[neg[n1[50:75]], pos[p1[50:75]]]; neg, pos = neg[n1[:50]], pos[p1[:50]]   # scoring rows and reference rows are different

        def explain(x, m, r):
            if m == 'SHAP': v = np.asarray(tree.shap_values(x[None], check_additivity=False)); return v[0, :, 1] if v.ndim == 3 else v[1][0]
            if m.startswith('LIME'):
                L = lime[m == 'LIME']; v = np.array([v for _, v in sorted(L.explain_instance(x, rf.predict_proba, num_features=len(x), num_samples=500).as_map()[1])])
                return v if m == 'LIME' else v * (x - L.scaler.mean_) / L.scaler.scale_
            if m == 'Occlusion balanced':
                Z = np.repeat(x[None], len(x) * len(bal), 0); j = np.repeat(np.arange(len(x)), len(bal)); Z[np.arange(len(Z)), j] = np.tile(bal, (len(x), 1))[np.arange(len(Z)), j]
                return P(x[None])[0] - P(Z).reshape(len(x), -1).mean(1)
            if m == 'Occlusion':
                Z = np.repeat(x[None], len(x), 0); Z[np.arange(len(x)), np.arange(len(x))] = med; q = P(np.r_[x[None], Z]); return q[0] - q[1:]
            if m == 'Rule only': v = np.zeros(len(x)); v[0], v[1] = (x[0] - 60) / 60, (x[1] - 1.3) / 1.3; return v
            return r.normal(size=len(x))

        for d in te:
            c, t = d['c'], d['t']; p = P(fill(d['X'])); A, R3 = paper_rules(t, *d['old'])
            cid = f"{c.subject}/{c['clip']}"; unit = c.subject if 'CAUCA' in c.dataset else cid   # whole people are resampled in CAUCAFall, whole clips elsewhere
            clips.append(dict(dataset=c.dataset, subject=c.subject, clip=c['clip'], lie_s=c.lie_s, kind=c.kind, group=c.group, A=A, C=R3, RF=longest(t, p >= .5), y=d['y'], p=p))
            if c.kind != 'fall': continue
            for state, idx in (('caught', np.where((d['y'] == 1) & (p >= .5))[0]), ('silent', np.where((d['y'] == 1) & (p < .5))[0])):
                if not len(idx): continue
                pick = idx[np.unique(np.linspace(0, len(idx) - 1, PER_CLIP).round().astype(int))]
                Xn = fill(features(t, d['B'], d['K'], c.W, c.H, noise=NOISE, rng=rng)); Xh = {g: fill(features(t, d['B'], d['K'], c.W, c.H, hide=g)) for g in ('legs', 'torso')}
                for i in pick:
                    x = fill(d['X'])[i]; V = {}
                    for m in METHODS:
                        t0 = time.perf_counter(); v = explain(x, m, rng); ms = 1000 * (time.perf_counter() - t0); V[m] = v
                        # caught: what pushed the score up -> put values of ordinary activity there, the score should fall
                        # silent: what held it down        -> put values of people on the floor there, the score should rise
                        top = np.argsort(-v if state == 'caught' else v)[:TOP]; Z = (neg if state == 'caught' else pos).copy(); q = np.repeat(x[None], len(Z), 0); q[:, top] = Z[:, top]
                        eff = (P(x[None])[0] - P(q).mean()) * (1 if state == 'caught' else -1); s = lambda a: spearmanr(v, a)[0]
                        ex.append(dict(dataset=c.dataset, unit=unit, clip=cid, t=t[i], state=state, method=m, p=p[i], effect=eff, ms=ms, noise=s(explain(Xn[i], m, rng)),
                                       legs=s(explain(Xh['legs'][i], m, rng)), torso=s(explain(Xh['torso'][i], m, rng)), top1=FEATS[top[0]], seen=x[7]))
                    agree.append(dict(dataset=c.dataset, state=state, clip=cid, **{f'{a}~{b}': spearmanr(V[a], V[b])[0] for a, b in (('SHAP', 'LIME'), ('SHAP', 'LIME continuous'), ('SHAP', 'Occlusion balanced'), ('LIME', 'Occlusion balanced'))}))
            # known cause: take a clearly caught frame, give ONE group of features the values of an ordinary frame until the score drops
            # below 0.5, and see whether the method blames that group (its most blamed feature lies in it)
            sure = np.where((d['y'] == 1) & (p >= SURE))[0]
            for i in (sure[np.unique(np.linspace(0, len(sure) - 1, PER_CLIP).round().astype(int))] if len(sure) else []):
                x = fill(d['X'])[i]
                for g, cols in KNOWN.items():
                    Z = np.repeat(x[None], TRIES, 0); Z[:, cols] = X[y == 0][r2.choice((y == 0).sum(), TRIES)][:, cols]; hit = np.where(P(Z) < .5)[0]
                    if not len(hit): kc.append(dict(dataset=c.dataset, unit=unit, clip=cid, group=g, method='-', silenced=0)); continue
                    for m in METHODS: v = explain(Z[hit[0]], m, r2); kc.append(dict(dataset=c.dataset, unit=unit, clip=cid, group=g, method=m, silenced=1, named=float(np.argmin(v) in cols)))
        print('done', sub, flush=True)
    return pd.DataFrame(clips), pd.DataFrame(ex), pd.DataFrame(agree), pd.DataFrame(kc)


def ci(d, col, B=2000):
    """Mean over units (clips, or people in CAUCAFall), with a 95% interval from resampling whole units."""
    a = d.groupby('unit')[col].mean().dropna().to_numpy(); g = np.random.default_rng(0); b = a[g.integers(0, len(a), (B, len(a)))].mean(1)
    return f'{a.mean():.2f} [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]'


def report(R0, E0, A0, K0, out='.', tag='pilot'):
    from sklearn.metrics import roc_auc_score
    S = []; T = []
    for ds in R0.dataset.unique():
        R, E, A, K = (q[q.dataset == ds] for q in (R0, E0, A0, K0)); print('\n=====', ds)
        y = np.concatenate(list(R.y)); p = np.concatenate(list(R.p)); k = np.isfinite(y); L = 1.0 if 'URFD' in ds else 2.0; e = 1e-6
        f = (R.kind == 'fall') & ((R.lie_s >= 1 - e) if 'URFD' in ds else True); dl = R.kind != 'fall'
        print('clips', len(R), '| frames counted', k.sum(), 'on floor', int((y == 1).sum()), '| frame AUC %.3f' % roc_auc_score(y[k], p[k]))
        print('silent on-floor frames: %.1f%%' % (100 * (p[y == 1] < .5).mean()), '| daily/other frames alarmed: %.1f%%' % (100 * (p[y == 0] >= .5).mean()))
        print(f'at the {L:.0f} s limit:'); print(pd.DataFrame({r: {'falls caught': f'{(R[r][f] >= L - e).sum()}/{f.sum()}', 'daily flagged': f'{(R[r][dl] >= L - e).sum()}/{dl.sum()}'} for r in ('A', 'C', 'RF')}).to_string())
        t = pd.DataFrame([{'dataset': ds, 'state': s, 'method': m, 'units': g.unit.nunique(), 'frames': len(g), 'effect of top 3': ci(g, 'effect'), 'same after noise': ci(g, 'noise'), 'legs hidden': ci(g, 'legs'),
                           'torso hidden': ci(g, 'torso'), 'ms': round(g.ms.median(), 1)} for (s, m), g in E.groupby(['state', 'method'], sort=False)]); S.append(t); print(t.drop(columns='dataset').to_string())
        for st in ('caught', 'silent'):                                    # paired: same frames, difference to SHAP
            w = E[E.state == st].pivot_table(index=['unit', 'clip', 't'], columns='method', values='effect')
            for m in METHODS[1:]:
                if len(w): print(f'{st}: SHAP minus {m}:', ci((w.SHAP - w[m]).rename('d').reset_index(), 'd'))
        n = K.drop_duplicates(['clip', 'group']).groupby('group').size(); q = K[(K.method == '-') | (K.method == 'SHAP')]
        print('known cause, frames silenced / tried:', {g: f'{int(z.silenced.sum())}/{len(z)}' for g, z in q.groupby('group', sort=False)})
        q = K[K.method != '-']; u = pd.DataFrame([{'dataset': ds, 'method': m, 'groups with 10+ frames, equal weight': f"{np.mean([z.named.mean() for _, z in g.groupby('group') if len(z) >= 10] or [np.nan]):.2f}", 'all': ci(g, 'named'), **{h: ci(z, 'named') for h, z in g.groupby('group', sort=False)}} for m, g in q.groupby('method', sort=False)])
        T.append(u); print(u.drop(columns='dataset').to_string())
        print(A.drop(columns=['clip', 'dataset']).groupby('state').mean().round(2).to_string())
        print(E[~E.method.isin(['Rule only', 'Random'])].groupby(['state', 'method']).top1.value_counts(normalize=True).mul(100).round(0).groupby(level=[0, 1]).head(3).to_string())
    pd.concat(S).to_csv(f'{out}/{tag}_methods.csv', index=False); pd.concat(T).to_csv(f'{out}/{tag}_known_cause.csv', index=False)
    E0.to_csv(f'{out}/{tag}_frames.csv', index=False); K0.to_csv(f'{out}/{tag}_known_cause_frames.csv', index=False); R0.drop(columns=['y', 'p']).to_csv(f'{out}/{tag}_clips.csv', index=False)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'pilot'; root = sys.argv[2] if len(sys.argv) > 2 else '.'; MODEL = sys.argv[3] if len(sys.argv) > 3 else MODEL
    if mode not in ('pilot', 'test'): sys.exit('Use: python explain_study.py pilot|test [folder] [yolov8n|yolov8x]')
    report(*run(os.path.join(root, 'results_keypoints'), mode), tag=f'{mode}_{MODEL}')
