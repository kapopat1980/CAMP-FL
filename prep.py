"""Build three naturally partitioned federated datasets with chronological per-client splits.
keyboard : Tiny Shakespeare, one client per speaking role, next-character prediction (20-char context)
health   : WISDM v1.1 smartphone accelerometer, one client per user, 6-class activity recognition
recsys   : MovieTweetings 200K snapshot, one client per user, context-aware binary 'like' prediction
Splits are chronological within each client: first 60% train, next 15% validation, last 25% test.
"""
import numpy as np, collections, hashlib, datetime, json
rng = np.random.default_rng(2026)
TR, VA = 0.60, 0.15

def split_idx(n):
    a, b = int(n * TR), int(n * (TR + VA))
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)

def pad(lst, dtype):
    K = len(lst); N = max(len(x) for x in lst); shp = lst[0].shape[1:]
    out = np.zeros((K, N) + shp, dtype=dtype)
    for k, x in enumerate(lst): out[k, :len(x)] = x
    return out, np.array([len(x) for x in lst], dtype=np.int32)

def save(name, parts, meta):
    d = {}
    for s in ['tr', 'va', 'te']:
        X, n = pad([p[s][0] for p in parts], parts[0][s][0].dtype)
        Y, _ = pad([p[s][1] for p in parts], np.int32)
        d['X' + s], d['Y' + s], d['n' + s] = X, Y, n
    rec = [p['rec'] if 'rec' in p else np.linspace(0, 1, len(p['tr'][1])).astype(np.float32) for p in parts]
    d['Rtr'], _ = pad(rec, np.float32)
    np.savez_compressed(f'data/{name}.npz', **d)
    meta.update(clients=len(parts), **{f'n_{s}': int(d['n' + s].sum()) for s in ['tr', 'va', 'te']})
    print(name, meta)
    return meta

# ---------------- keyboard ----------------
def keyboard(ctx=20, cap=(1500, 400, 600)):
    t = open('data/shakespeare.txt').read()
    vocab = sorted(set(t)); c2i = {c: i for i, c in enumerate(vocab)}
    spk = collections.OrderedDict()
    for b in t.split('\n\n'):
        ls = b.strip().split('\n')
        if len(ls) < 2 or not ls[0].endswith(':'): continue
        spk.setdefault(ls[0][:-1], []).append(' '.join(x.strip() for x in ls[1:]))
    parts = []
    for name, utts in spk.items():
        s = ' '.join(utts)
        if len(s) < 2000: continue
        ids = np.array([c2i[c] for c in s], dtype=np.int32)
        pos = np.arange(ctx, len(ids))
        tr, va, te = split_idx(len(pos))
        p = {}
        for key, ix, c in zip(['tr', 'va', 'te'], [tr, va, te], cap):
            ix = pos[ix]
            if len(ix) > c: ix = np.sort(rng.choice(ix, c, replace=False))
            X = np.stack([ids[i - ctx:i] for i in ix]).astype(np.int32)
            p[key] = (X, ids[ix])
        parts.append(p)
    return save('keyboard', parts, dict(task='next-char', classes=len(vocab), ctx=ctx))

# ---------------- health ----------------
ACTS = ['Walking', 'Jogging', 'Upstairs', 'Downstairs', 'Sitting', 'Standing']
def window_feats(w):
    mag = np.linalg.norm(w, axis=1, keepdims=True)
    s = np.concatenate([w, mag], 1)
    f = [s.mean(0), s.std(0), s.min(0), s.max(0), np.median(s, 0),
         np.percentile(s, 75, 0) - np.percentile(s, 25, 0),
         np.abs(np.diff(s, axis=0)).mean(0), (s ** 2).mean(0) / 100.0]
    c = np.corrcoef(w.T); f.append(c[np.triu_indices(3, 1)])
    sp = np.abs(np.fft.rfft(mag[:, 0] - mag[:, 0].mean()))[1:21]
    f.append(np.log1p(sp))
    return np.nan_to_num(np.concatenate(f))

def health(W=80, step=40):
    rows = collections.defaultdict(list)
    for line in open('data/wisdm_raw.txt').read().replace(';', '\n').split('\n'):
        x = line.strip().strip(',').split(',')
        if len(x) != 6: continue
        try: rows[int(x[0])].append((ACTS.index(x[1]), float(x[3]), float(x[4]), float(x[5])))
        except ValueError: continue
    parts = []
    for u in sorted(rows):
        a = np.array(rows[u])
        # contiguous runs of the same activity, in recording order
        p = {k: ([], []) for k in ['tr', 'va', 'te']}; rec = []
        for act in range(6):
            wins = []
            idx = np.where(a[:, 0] == act)[0]
            if len(idx) < W * 4: continue
            brk = np.where(np.diff(idx) != 1)[0]
            for seg in np.split(idx, brk + 1):
                for st in range(0, len(seg) - W + 1, step):
                    wins.append(window_feats(a[seg[st:st + W], 1:]))
            if len(wins) < 8: continue
            wins = np.array(wins, dtype=np.float32)
            tr, va, te = split_idx(len(wins))
            # drop one window at each boundary: 50%-overlapping windows would otherwise leak
            for key, ix in zip(['tr', 'va', 'te'], [tr[:-1], va[1:-1], te[1:]]):
                p[key][0].append(wins[ix]); p[key][1].append(np.full(len(ix), act, np.int32))
            rec.append(np.arange(len(tr) - 1) / max(len(tr) - 2, 1))
        if not p['tr'][0]: continue
        q = {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in p.items()}
        if min(len(q[k][1]) for k in q) < 10: continue
        q['rec'] = np.concatenate(rec).astype(np.float32)
        parts.append(q)
    # federated standardisation: global mean/std from aggregated per-client sufficient statistics
    S = sum(q['tr'][0].sum(0) for q in parts); S2 = sum((q['tr'][0] ** 2).sum(0) for q in parts)
    N = sum(len(q['tr'][0]) for q in parts); mu = S / N; sd = np.sqrt(np.maximum(S2 / N - mu ** 2, 1e-8))
    for q in parts:
        for k in ['tr', 'va', 'te']: q[k] = (((q[k][0] - mu) / sd).astype(np.float32), q[k][1])
    return save('health', parts, dict(task='activity', classes=6, features=int(parts[0]['tr'][0].shape[1])))

# ---------------- recsys ----------------
def recsys(min_r=50, buckets=2048, thr=8, src='200K', name='recsys', cap=None):
    genres, mv = [], {}
    for line in open(f'data/mt_{src}_movies.dat', encoding='utf-8', errors='ignore'):
        x = line.rstrip('\n').split('::')
        if len(x) < 3: continue
        g = [y for y in x[2].split('|') if y]
        for y in g:
            if y not in genres: genres.append(y)
        try: yr = int(x[1].strip()[-5:-1])
        except ValueError: yr = 2000
        mv[x[0]] = (g, yr)
    G = len(genres); gi = {g: i for i, g in enumerate(genres)}
    byu = collections.defaultdict(list)
    for line in open(f'data/mt_{src}_ratings.dat'):
        u, m, r, ts = line.strip().split('::'); byu[u].append((int(ts), m, int(r)))
    parts = []
    for u in sorted(byu, key=lambda z: int(z)):
        ev = sorted(byu[u])
        if len(ev) < min_r: continue
        if cap: ev = ev[-cap:]   # keep the most recent `cap` interactions
        X, Y = [], []
        for ts, m, r in ev:
            g, yr = mv.get(m, ([], 2000))
            dt = datetime.datetime.utcfromtimestamp(ts)
            h = int(hashlib.md5(m.encode()).hexdigest(), 16) % buckets   # hashed item id: no central vocabulary
            gv = np.zeros(G); gv[[gi[y] for y in g]] = 1
            ctx = [np.sin(2 * np.pi * dt.hour / 24), np.cos(2 * np.pi * dt.hour / 24),
                   np.sin(2 * np.pi * dt.weekday() / 7), np.cos(2 * np.pi * dt.weekday() / 7),
                   (yr - 2000) / 30.0, (dt.year - yr) / 30.0]
            X.append(np.concatenate([[h], gv, ctx])); Y.append(int(r >= thr))
        X = np.array(X, dtype=np.float32); Y = np.array(Y, dtype=np.int32)
        tr, va, te = split_idx(len(Y))
        parts.append({k: (X[ix], Y[ix]) for k, ix in zip(['tr', 'va', 'te'], [tr, va, te])})
    pos = np.mean(np.concatenate([p['tr'][1] for p in parts]))
    return save(name, parts, dict(task='like', classes=2, buckets=buckets, genres=G, pos_rate=float(pos)))

if __name__ == '__main__':
    import sys, os
    want = sys.argv[1:] or ['keyboard', 'health', 'recsys']
    meta = json.load(open('data/meta.json')) if os.path.exists('data/meta.json') else {}
    builders = {'keyboard': keyboard, 'health': health, 'recsys': recsys,
                # long-horizon drift benchmark: MovieTweetings 'latest' (2013-2021), users with >= 100 ratings, last 1,000 kept
                'recsys_long': lambda: recsys(min_r=100, src='latest', name='recsys_long', cap=1000)}
    for w in want: meta[w] = builders[w]()
    json.dump(meta, open('data/meta.json', 'w'), indent=1)
