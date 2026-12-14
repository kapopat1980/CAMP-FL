"""Federated personalisation benchmark: CAMP-FL vs. eight baselines (JAX, CPU).
Usage: python fl.py <dataset> <method> <seed> [key=value ...]
"""
import sys, json, time, functools
import numpy as np, jax, jax.numpy as jnp
from jax import lax, random
jax.config.update('jax_default_matmul_precision', 'float32')

# ---------------------------------------------------------------- configuration
DS_CFG = {  # rounds, clients/round, local steps, batch, lr, fine-tune steps
    'keyboard': dict(R=300, m=10, S=20, B=32, lr=0.5, F=20),
    'health':   dict(R=100, m=10, S=20, B=32, lr=0.1, F=20),
    'recsys':   dict(R=100, m=50, S=10, B=16, lr=0.1, F=10),
    'recsys_long': dict(R=200, m=100, S=10, B=16, lr=0.1, F=10),
}
HEAD = ('Wh', 'bh')

def load(name):
    d = np.load(f'data/{name}.npz'); meta = json.load(open('data/meta.json'))[name]
    return {k: jnp.asarray(d[k]) for k in d.files}, meta

def glorot(k, shp):
    lim = np.sqrt(6.0 / (shp[0] + shp[1])); return random.uniform(k, shp, minval=-lim, maxval=lim)

def make_model(name, meta):
    C = meta['classes']
    if name == 'keyboard':
        dims = [(meta['ctx'] * 16, 256), (256, 128)]; emb = (C, 16)
    elif name == 'health':
        dims = [(meta['features'], 128), (128, 64)]; emb = None
    else:
        dims = [(16 + meta['genres'] + 6, 64), (64, 32)]; emb = (meta['buckets'], 16)
    def init(key):
        ks = random.split(key, 5); p = {}
        if emb: p['E'] = 0.1 * random.normal(ks[0], emb)
        p['W1'] = glorot(ks[1], dims[0]); p['b1'] = jnp.zeros(dims[0][1])
        p['W2'] = glorot(ks[2], dims[1]); p['b2'] = jnp.zeros(dims[1][1])
        p['Wh'] = glorot(ks[3], (dims[1][1], C)); p['bh'] = jnp.zeros(C)
        return p
    def feats(p, X):
        if name == 'keyboard': h = p['E'][X].reshape(X.shape[0], -1)
        elif name.startswith('recsys'): h = jnp.concatenate([p['E'][X[:, 0].astype(jnp.int32)], X[:, 1:]], 1)
        else: h = X
        h = jax.nn.relu(h @ p['W1'] + p['b1'])
        return jax.nn.relu(h @ p['W2'] + p['b2'])
    def logits(p, X): return feats(p, X) @ p['Wh'] + p['bh']
    return init, feats, logits

# ---------------------------------------------------------------- engine
class FL:
    def __init__(self, name, seed, **over):
        self.name = name; self.D, self.meta = load(name)
        self.cfg = dict(DS_CFG[name]); self.cfg.update(over)
        self.init, self.feats, self.logits = make_model(name, self.meta)
        self.K = int(self.D['ntr'].shape[0]); self.key = random.PRNGKey(seed); self.seed = seed
        self.w0 = self.init(random.PRNGKey(1000 + seed))
        self.wt = (self.D['ntr'] / self.D['ntr'].sum()).astype(jnp.float32)

    # ---- primitives (single client; vmapped by callers)
    def loss(self, p, X, Y):
        lg = self.logits(p, X)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(lg), Y[:, None], 1))

    def batch(self, key, X, Y, n, R=None, kappa=0.0):
        B = self.cfg['B']
        if kappa > 0:
            lg = jnp.where(jnp.arange(X.shape[0]) < n, kappa * R, -1e9)
            idx = random.categorical(key, lg, shape=(B,))
        else:
            idx = jnp.floor(random.uniform(key, (B,)) * n).astype(jnp.int32)
        return X[idx], Y[idx]

    def sgd(self, p, X, Y, n, key, steps, lr, mask=None, anchor=None, lam=0.0):
        g_fn = jax.grad(self.loss)
        def step(p, k):
            xb, yb = self.batch(k, X, Y, n)
            g = g_fn(p, xb, yb)
            if anchor is not None: g = jax.tree.map(lambda a, b, c: a + lam * (b - c), g, p, anchor)
            if mask is not None: g = {k_: g[k_] * mask[k_] for k_ in g}
            return jax.tree.map(lambda a, b: a - lr * b, p, g), None
        p, _ = lax.scan(step, p, random.split(key, steps)); return p

    def mask(self, head):  # 1 on trainable part
        return {k: (1.0 if (k in HEAD) == head else 0.0) for k in self.w0}

    def tr(self, sel=None):
        D = self.D
        if sel is None: return D['Xtr'], D['Ytr'], D['ntr']
        return D['Xtr'][sel], D['Ytr'][sel], D['ntr'][sel]

    def avg(self, P, sel, w0=None, key=None):
        dp_clip, dp_sigma = self.cfg.get('dp_clip', 0.0), self.cfg.get('dp_sigma', 0.0)
        if dp_clip > 0 and w0 is not None:
            # DP-FedAvg style: clip each client's update to L2 norm dp_clip, average uniformly, add Gaussian noise
            D = jax.tree.map(lambda a, b: a - b, P, w0)
            nrm = jnp.sqrt(sum(jnp.sum(x.reshape(x.shape[0], -1) ** 2, 1) for x in jax.tree.leaves(D)))
            sc = jnp.minimum(1.0, dp_clip / (nrm + 1e-12))
            D = jax.tree.map(lambda x: x * sc.reshape((-1,) + (1,) * (x.ndim - 1)), D)
            mm = sc.shape[0]; ks = random.split(key, len(jax.tree.leaves(D)))
            leaves, tdef = jax.tree.flatten(D)
            noisy = [x.mean(0) + dp_sigma * dp_clip / mm * random.normal(k, x.shape[1:]) for x, k in zip(leaves, ks)]
            return jax.tree.map(lambda a, d: a + d, w0, jax.tree.unflatten(tdef, noisy))
        w = self.wt[sel] / self.wt[sel].sum()
        return jax.tree.map(lambda a: jnp.tensordot(w, a, 1), P)

    def stack(self, p, k): return jax.tree.map(lambda a: jnp.broadcast_to(a, (k,) + a.shape), p)

    # ---- evaluation (per-client probability arrays)
    def probs(self, P, split, stacked=True):
        X = self.D['X' + split]
        f = lambda p, x: jax.nn.softmax(self.logits(p, x))
        return jax.vmap(f)(P, X) if stacked else jax.vmap(f, (None, 0))(P, X)

    def metrics(self, Pr, split):
        Y, n = self.D['Y' + split], self.D['n' + split]
        valid = jnp.arange(Y.shape[1])[None] < n[:, None]
        hit1 = (jnp.argmax(Pr, -1) == Y) & valid
        top3 = jnp.any(jnp.argsort(-Pr, -1)[..., :3] == Y[..., None], -1) & valid
        nll = -jnp.log(jnp.take_along_axis(Pr, Y[..., None], -1)[..., 0] + 1e-9) * valid
        acc = np.asarray(hit1.sum(1) / n); t3 = np.asarray(top3.sum(1) / n)
        # macro-F1 per client
        C = Pr.shape[-1]; pred = jnp.argmax(Pr, -1)
        oh_p = jax.nn.one_hot(pred, C) * valid[..., None]; oh_y = jax.nn.one_hot(Y, C) * valid[..., None]
        tp = (oh_p * oh_y).sum(1); fp = (oh_p * (1 - oh_y)).sum(1); fn = ((1 - oh_p) * oh_y).sum(1)
        present = (oh_y.sum(1) > 0)
        f1 = jnp.where(present, 2 * tp / jnp.maximum(2 * tp + fp + fn, 1e-9), 0.0)
        mf1 = np.asarray(f1.sum(1) / jnp.maximum(present.sum(1), 1))
        return dict(acc=acc, top3=t3, f1=mf1, nll=np.asarray(nll.sum(1) / n),
                    pooled=float(hit1.sum() / n.sum()))

# ---------------------------------------------------------------- methods
def run(name, method, seed, **hp):
    fl = FL(name, seed, **{k: v for k, v in hp.items() if k in DS_CFG[name] or k.startswith('dp_')})
    c = fl.cfg; R, m, S, lr, F = c['R'], c['m'], c['S'], c['lr'], c['F']
    K = fl.K; key = fl.key; w = fl.w0
    Xa, Ya, na = fl.tr(); Ra = fl.D['Rtr']
    H = fl.mask(True); Bk = fl.mask(False)
    t0 = time.time(); hist = []
    vsgd = jax.vmap(fl.sgd, (None, 0, 0, 0, 0, None, None, None, None, None))
    up_params = sum(int(np.prod(v.shape)) for v in w.values())

    def select(k): return random.choice(k, K, (m,), replace=False)

    if method == 'local':
        T = hp.get('T', R * S * m // K)
        P = jax.jit(lambda ks: vsgd(w, Xa, Ya, na, ks, T, lr, None, None, 0.0))(random.split(key, K))
        Pv, Pt = fl.probs(P, 'va'), fl.probs(P, 'te'); up_params = 0

    elif method in ('fedavg', 'fedavg_ft', 'perfedavg', 'ditto', 'pfedme'):
        lam = hp.get('lam', {'ditto': 0.1, 'pfedme': 15.0}.get(method, 0.0))
        alpha = hp.get('alpha', lr * 0.5)
        V = fl.stack(w, K) if method == 'ditto' else None

        def client_fedavg(w, X, Y, n, k): return fl.sgd(w, X, Y, n, k, S, lr)
        def client_perfed(w, X, Y, n, k):
            g_fn = jax.grad(fl.loss)
            def step(p, kk):
                k1, k2 = random.split(kk)
                x1, y1 = fl.batch(k1, X, Y, n); x2, y2 = fl.batch(k2, X, Y, n)
                tmp = jax.tree.map(lambda a, g: a - alpha * g, p, g_fn(p, x1, y1))
                return jax.tree.map(lambda a, g: a - lr * g, p, g_fn(tmp, x2, y2)), None
            return lax.scan(step, w, random.split(k, S))[0]
        def client_pfedme(w, X, Y, n, k, K_in=5, plr=None):
            plr = plr or min(lr, 0.5 / max(lam, 1e-6)); g_fn = jax.grad(fl.loss)
            def step(carry, kk):
                wl, th = carry; xb, yb = fl.batch(kk, X, Y, n)
                def inner(th, _):
                    g = g_fn(th, xb, yb)
                    return jax.tree.map(lambda t, gg, a: t - plr * (gg + lam * (t - a)), th, g, wl), None
                th = lax.scan(inner, th, None, length=K_in)[0]
                wl = jax.tree.map(lambda a, t: a - lr * lam * (a - t) / max(lam, 1.0), wl, th)
                return (wl, th), None
            (wl, th), _ = lax.scan(step, (w, w), random.split(k, S)); return wl, th
        cf = {'perfedavg': client_perfed}.get(method, client_fedavg)

        @jax.jit
        def rnd(w, V, k):
            k1, k2, k3 = random.split(k, 3); sel = select(k1); X, Y, n = fl.tr(sel)
            ks = random.split(k2, m)
            if method == 'pfedme':
                Wl, _ = jax.vmap(client_pfedme, (None, 0, 0, 0, 0))(w, X, Y, n, ks)
            else:
                Wl = jax.vmap(cf, (None, 0, 0, 0, 0))(w, X, Y, n, ks)
            if method == 'ditto':
                Vs = jax.tree.map(lambda a: a[sel], V)
                Vs = jax.vmap(fl.sgd, (0, 0, 0, 0, 0, None, None, None, None, None))(
                    Vs, X, Y, n, random.split(k3, m), S, lr, None, w, lam)
                V = jax.tree.map(lambda a, b: a.at[sel].set(b), V, Vs)
            return fl.avg(Wl, sel, w, k3), V

        for r in range(R):
            key, k = random.split(key); w, V = rnd(w, V, k)
        key, k = random.split(key); ks = random.split(k, K)
        if method == 'fedavg':
            P = fl.stack(w, K)
        elif method == 'fedavg_ft':
            P = jax.jit(lambda ks: vsgd(w, Xa, Ya, na, ks, hp.get('F', F), lr, None, None, 0.0))(ks)
        elif method == 'perfedavg':
            P = jax.jit(lambda ks: vsgd(w, Xa, Ya, na, ks, hp.get('F', F), alpha, None, None, 0.0))(ks)
        elif method == 'pfedme':
            P = jax.jit(lambda ks: jax.vmap(client_pfedme, (None, 0, 0, 0, 0))(w, Xa, Ya, na, ks)[1])(ks)
        elif method == 'ditto':  # final personalisation pass for every client
            P = jax.jit(lambda V, ks: jax.vmap(fl.sgd, (0, 0, 0, 0, 0, None, None, None, None, None))(
                V, Xa, Ya, na, ks, S, lr, None, w, lam))(V, ks)
        Pv, Pt = fl.probs(P, 'va'), fl.probs(P, 'te')

    elif method == 'fedrep':
        Eh = hp.get('Eh', 10)
        Hd = {k: jnp.broadcast_to(w[k], (K,) + w[k].shape) for k in HEAD}
        def client(w, h, X, Y, n, k):
            k1, k2 = random.split(k); p = dict(w); p.update(h)
            p = fl.sgd(p, X, Y, n, k1, Eh, lr, H)
            p = fl.sgd(p, X, Y, n, k2, S, lr, Bk)
            return p
        @jax.jit
        def rnd(w, Hd, k):
            k1, k2 = random.split(k); k3 = random.fold_in(k, 99); sel = select(k1); X, Y, n = fl.tr(sel)
            P = jax.vmap(client, (None, 0, 0, 0, 0, 0))(w, {h: Hd[h][sel] for h in HEAD}, X, Y, n, random.split(k2, m))
            Hd = {h: Hd[h].at[sel].set(P[h]) for h in HEAD}
            Pb = dict(P); Pb.update({h: jnp.broadcast_to(w[h], (m,) + w[h].shape) for h in HEAD})   # heads are not uploaded
            wn = fl.avg(Pb, sel, w, k3); wn.update({h: w[h] for h in HEAD})
            return wn, Hd
        for r in range(R):
            key, k = random.split(key); w, Hd = rnd(w, Hd, k)
        key, k = random.split(key)
        def final(w, h, X, Y, n, kk):
            p = dict(w); p.update(h); return fl.sgd(p, X, Y, n, kk, Eh, lr, H)
        P = jax.jit(jax.vmap(final, (None, 0, 0, 0, 0, 0)))(w, Hd, Xa, Ya, na, random.split(k, K))
        Pv, Pt = fl.probs(P, 'va'), fl.probs(P, 'te')
        up_params = sum(int(np.prod(v.shape)) for kk, v in w.items() if kk not in HEAD)

    elif method == 'fedala':
        TOP = ('W2', 'b2', 'Wh', 'bh'); ala_steps = hp.get('ala_steps', 5); eta_ala = hp.get('eta_ala', 1.0)
        L = fl.stack(w, K)
        def ala(theta, w, X, Y, n, k):
            Wt = {t: jnp.ones_like(w[t]) for t in TOP}
            def comb(Wt): p = dict(w); p.update({t: theta[t] + (w[t] - theta[t]) * Wt[t] for t in TOP}); return p
            def step(Wt, kk):
                xb, yb = fl.batch(kk, X, Y, n)
                g = jax.grad(lambda Wt: fl.loss(comb(Wt), xb, yb))(Wt)
                return {t: jnp.clip(Wt[t] - eta_ala * g[t], 0, 1) for t in TOP}, None
            Wt = lax.scan(step, Wt, random.split(k, ala_steps))[0]
            return comb(Wt)
        def client(theta, w, X, Y, n, k):
            k1, k2 = random.split(k); p = ala(theta, w, X, Y, n, k1); return fl.sgd(p, X, Y, n, k2, S, lr)
        @jax.jit
        def rnd(w, L, k):
            k1, k2 = random.split(k); k3 = random.fold_in(k, 99); sel = select(k1); X, Y, n = fl.tr(sel)
            P = jax.vmap(client, (0, None, 0, 0, 0, 0))(jax.tree.map(lambda a: a[sel], L), w, X, Y, n, random.split(k2, m))
            L = jax.tree.map(lambda a, b: a.at[sel].set(b), L, P)
            return fl.avg(P, sel, w, k3), L
        for r in range(R):
            key, k = random.split(key); w, L = rnd(w, L, k)
        key, k = random.split(key)
        P = jax.jit(jax.vmap(client, (0, None, 0, 0, 0, 0)))(L, w, Xa, Ya, na, random.split(k, K))
        Pv, Pt = fl.probs(P, 'va'), fl.probs(P, 'te')

    elif method.startswith('camp'):
        # ---------------- CAMP-FL (proposed) ----------------
        alpha = hp.get('alpha', lr * 0.5); kappa = hp.get('kappa', 1.0); Eh = hp.get('Eh', 10)
        mu = hp.get('mu', 0.01); Fa = hp.get('F', 50); meta = hp.get('meta', 'fomaml'); beta = hp.get('beta', 1.0)
        variant = hp.get('variant', 'full')   # full | no_temporal | no_gate | no_global | expert_G/A/B | scalar_gate
        if variant == 'no_temporal': kappa = 0.0
        Hd = {k: jnp.broadcast_to(w[k], (K,) + w[k].shape) for k in HEAD}
        lam_p = hp.get('lam_p', 0.1); use_P = hp.get('P', 0); gate_mode = hp.get('gate', 'hier')
        V = fl.stack(w, K) if use_P else None
        g_fn = jax.grad(fl.loss)
        def client(w, h, X, Y, n, Rr, k):
            def step(p, kk):
                k1, k2 = random.split(kk)
                xq, yq = fl.batch(k2, X, Y, n, Rr, kappa)
                if meta == 'reptile':   # temporal Reptile: recency-weighted inner SGD, server takes the meta-step
                    return jax.tree.map(lambda a, g: a - lr * g, p, g_fn(p, xq, yq)), None
                xs, ys = fl.batch(k1, X, Y, n)   # first-order MAML with a recency-weighted (temporal) query batch
                tmp = jax.tree.map(lambda a, g: a - alpha * g, p, g_fn(p, xs, ys))
                return jax.tree.map(lambda a, g: a - lr * g, p, g_fn(tmp, xq, yq)), None
            k1, k2 = random.split(k)
            wl = lax.scan(step, w, random.split(k1, S))[0]
            p = dict(wl); p.update(h)   # personal head on the freshly meta-updated backbone, anchored to global head
            p = fl.sgd(p, X, Y, n, k2, Eh, lr, H, wl, mu)
            return wl, {t: p[t] for t in HEAD}
        @jax.jit
        def rnd(w, Hd, V, k):
            k1, k2, k3 = random.split(k, 3); sel = select(k1); X, Y, n = fl.tr(sel)
            Wl, Hs = jax.vmap(client, (None, 0, 0, 0, 0, 0, 0))(w, {h: Hd[h][sel] for h in HEAD}, X, Y, n, Ra[sel], random.split(k2, m))
            Hd = {h: Hd[h].at[sel].set(Hs[h]) for h in HEAD}
            if use_P:   # persistent on-device personal model, proximal to the received meta-model
                Vs = jax.vmap(fl.sgd, (0, 0, 0, 0, 0, None, None, None, None, None))(
                    jax.tree.map(lambda a: a[sel], V), X, Y, n, random.split(k3, m), S, lr, None, w, lam_p)
                V = jax.tree.map(lambda a, b: a.at[sel].set(b), V, Vs)
            wa = fl.avg(Wl, sel, w, k3)
            return jax.tree.map(lambda a, b: a + beta * (b - a), w, wa), Hd, V
        for r in range(R):
            key, k = random.split(key); w, Hd, V = rnd(w, Hd, V, k)
        key, k = random.split(key); kA, kB = random.split(k)
        # Expert A: meta-initialisation rapidly adapted on-device
        PA = jax.jit(lambda ks: vsgd(w, Xa, Ya, na, ks, Fa, alpha, None, None, 0.0))(random.split(kA, K))
        # Expert A0: shallow adaptation (a quarter of the steps) -- lets the gate choose the adaptation depth
        PA0 = jax.jit(lambda ks: vsgd(w, Xa, Ya, na, ks, max(1, Fa // 4), alpha, None, None, 0.0))(random.split(kA, K))
        # Expert B: shared global backbone + persistent personal head
        def final(w, h, X, Y, n, kk):
            p = dict(w); p.update(h); return fl.sgd(p, X, Y, n, kk, Eh, lr, H, w, mu)
        PB = jax.jit(jax.vmap(final, (None, 0, 0, 0, 0, 0)))(w, Hd, Xa, Ya, na, random.split(kB, K))
        # Expert G: the population (meta-)model itself, a safe fallback for data-poor or drifting users
        PG = fl.stack(w, K)
        EXP = [PG, PA, PB, PA0]
        if use_P:   # Expert P: persistent personal model after a final proximal refresh
            key, kP = random.split(key)
            PP = jax.jit(lambda V, ks: jax.vmap(fl.sgd, (0, 0, 0, 0, 0, None, None, None, None, None))(
                V, Xa, Ya, na, ks, S, lr, None, w, lam_p))(V, random.split(kP, K))
            EXP.append(PP)
        ev = {s_: [fl.probs(P_, s_) for P_ in EXP] for s_ in ('va', 'te')}
        # Context vector: predictive context (confidence, entropy, agreement of experts) + app context
        def ctx(ps, X):
            ent = lambda p: -jnp.sum(p * jnp.log(p + 1e-9), -1) / jnp.log(p.shape[-1])
            z = [jnp.ones(ps[0].shape[:-1])]
            z += [p.max(-1) for p in ps] + [ent(p) for p in ps]
            z += [(ps[i].argmax(-1) == ps[j].argmax(-1)).astype(jnp.float32) for i in range(len(ps)) for j in range(i + 1, len(ps))]
            if name.startswith('recsys'): z += [X[..., -6 + j] for j in range(4)]   # time-of-day / day-of-week context
            return jnp.stack(z, -1)
        def fuse(variant):
            allE = list(range(len(EXP)))
            experts = {'no_global': [e for e in allE if e != 0], 'no_depth': [e for e in allE if e != 3],
                       'no_personal_head': [e for e in allE if e != 2], 'no_personal_model': [e for e in allE if e != 4],
                       'expert_G': [0], 'expert_A': [1], 'expert_B': [2], 'expert_A0': [3], 'expert_P': [4]}.get(variant, allE)
            cv, ct = ctx([ev['va'][e] for e in experts], fl.D['Xva']), ctx([ev['te'][e] for e in experts], fl.D['Xte'])
            Sv, St = jnp.stack([ev['va'][e] for e in experts], -2), jnp.stack([ev['te'][e] for e in experts], -2)
            if variant == 'scalar_gate': cv, ct = cv[..., :1], ct[..., :1]
            E = len(experts)
            REGS = jnp.array([1e-3, 1e-2, 1e-1, 1.0])
            def gate_nll(A, c, Sx, y, wts):
                g = jax.nn.softmax(c @ A, -1)[..., None]; p = (g * Sx).sum(-2)
                ll = jnp.log(jnp.take_along_axis(p, y[:, None], 1)[:, 0] + 1e-9)
                return -(ll * wts).sum() / jnp.maximum(wts.sum(), 1.0)
            def fit_one(c, Sx, y, wts, reg, A0, steps=300, lr_g=0.5):
                # ridge shrinks the personal gate towards the federated (population) gate A0
                obj = lambda A: gate_nll(A, c, Sx, y, wts) + reg * jnp.sum((A - A0) ** 2)
                lr_e = lr_g / (1.0 + 2.0 * reg)
                return lax.fori_loop(0, steps, lambda i, A: A - lr_e * jax.grad(obj)(A), A0)
            def fit_gate(c, Sx, y, n, A0):
                # per-client ridge strength chosen by 2-fold (interleaved) cross-validation on the validation slice
                idx = jnp.arange(y.shape[0]); valid = (idx < n).astype(jnp.float32)
                f0, f1 = valid * (idx % 2 == 0), valid * (idx % 2 == 1)
                def cv_loss(reg):
                    B0 = fit_one(c, Sx, y, f0, reg, A0); B1 = fit_one(c, Sx, y, f1, reg, A0)
                    return gate_nll(B0, c, Sx, y, f1) + gate_nll(B1, c, Sx, y, f0)
                losses = jax.vmap(cv_loss)(REGS)
                keep = gate_nll(A0, c, Sx, y, valid) * 2.0          # candidate: keep the federated gate unchanged
                best = jnp.argmin(losses); use_keep = keep <= losses[best]
                Ai = fit_one(c, Sx, y, valid, REGS[best], A0)
                return jnp.where(use_keep, A0, Ai)
            def fed_gate(cv, Sv, Y, n, rounds=300, lr_g=0.5):
                # federated gate: FedSGD over all clients' validation slices; only gate gradients (d x E numbers) are shared
                valid = (jnp.arange(Y.shape[1])[None] < n[:, None]).astype(jnp.float32)
                pw = n / n.sum()
                def step(A, _):
                    g = jax.vmap(jax.grad(gate_nll), (None, 0, 0, 0, 0))(A, cv, Sv, Y, valid)
                    return A - lr_g * jnp.tensordot(pw, g, 1), None
                return lax.scan(step, jnp.zeros((cv.shape[-1], E)), None, length=rounds)[0]
            if variant == 'no_gate' or E == 1:
                gv = jnp.full(Sv.shape[:-1] + (1,), 1.0 / E); gt = jnp.full(St.shape[:-1] + (1,), 1.0 / E)
            else:
                gm = 'local' if variant == 'local_gate' else ('federated' if variant == 'federated_gate' else gate_mode)
                if gm == 'local':
                    A0 = jnp.zeros((cv.shape[-1], E))
                else:
                    A0 = jax.jit(fed_gate)(cv, Sv, fl.D['Yva'], fl.D['nva'])
                if gm == 'federated':
                    A = jnp.broadcast_to(A0, (K,) + A0.shape)
                else:
                    A = jax.jit(jax.vmap(fit_gate, (0, 0, 0, 0, None)))(cv, Sv, fl.D['Yva'], fl.D['nva'], A0)
                gv = jax.nn.softmax(jnp.einsum('knd,kde->kne', cv, A), -1)[..., None]
                gt = jax.nn.softmax(jnp.einsum('knd,kde->kne', ct, A), -1)[..., None]
            vt = (jnp.arange(St.shape[1])[None] < fl.D['nte'][:, None])[..., None]
            return (gv * Sv).sum(-2), (gt * St).sum(-2), (jnp.sum(gt[..., 0] * vt, (0, 1)) / fl.D['nte'].sum()).tolist()
        Pv, Pt, gmean = fuse('full')
        abl = {}
        if hp.get('ablate', 1):
            for vname in ['no_gate', 'local_gate', 'federated_gate', 'scalar_gate', 'no_global', 'no_depth', 'no_personal_head'] + (['no_personal_model', 'expert_P'] if use_P else []) + ['expert_G', 'expert_A0', 'expert_A', 'expert_B']:
                _, pt, _ = fuse(vname); mt_ = fl.metrics(pt, 'te')
                abl[vname] = {k_: mt_[k_].tolist() for k_ in ('acc', 'top3', 'f1')}
        hist.append(dict(mean_gate_test=gmean, ablations=abl))
    else:
        raise ValueError(method)

    jax.block_until_ready(Pt)
    mv, mt = fl.metrics(Pv, 'va'), fl.metrics(Pt, 'te')
    out = dict(dataset=name, method=method, seed=seed, hp={k: v for k, v in hp.items()}, time=time.time() - t0,
               uplink_params=up_params, val_acc=float(mv['acc'].mean()), extra=hist,
               test={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in mt.items()})
    a = mt['acc']; q = np.sort(a)[:max(1, len(a) // 10)].mean()
    print(f"{name:9s} {method:12s} s{seed} {json.dumps(hp):40s} val={out['val_acc']:.4f} test={a.mean():.4f} "
          f"top3={mt['top3'].mean():.4f} f1={mt['f1'].mean():.4f} worst10={q:.4f} t={out['time']:.0f}s", ({k: round(float(np.mean(v['acc'])), 4) for k, v in hist[0]['ablations'].items()} if hist else ''), flush=True)
    return out

if __name__ == '__main__':
    name, method, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    hp = {}
    for kv in sys.argv[4:]:
        k, v = kv.split('=')
        try: v = int(v)
        except ValueError:
            try: v = float(v)
            except ValueError: pass
        hp[k] = v
    out = run(name, method, seed, **hp)
    tag = '_'.join(f'{k}{v}' for k, v in sorted(hp.items()))
    json.dump(out, open(f'results/{name}_{method}_s{seed}_{tag}.json', 'w'))
