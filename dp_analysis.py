"""Differential-privacy study: accuracy under user-level DP-FedAvg-style clipping + Gaussian noise."""
import json, glob, collections, numpy as np, logging
logging.disable(logging.WARNING)
from dp_eps import eps
NAMES = {'fedavg': 'FedAvg', 'fedavg_ft': 'FedAvg-FT', 'perfedavg': 'Per-FedAvg', 'pfedme': 'pFedMe', 'ditto': 'Ditto',
         'fedrep': 'FedRep', 'fedala': 'FedALA', 'camp': 'CAMP-FL (ours)'}
CFG = {'keyboard': (99, 10, 300), 'health': (36, 10, 100), 'recsys': (691, 50, 100), 'recsys_long': (1772, 100, 200)}
R = collections.defaultdict(dict)
for f in glob.glob('results/*dp_sigma*.json'):
    r = json.load(open(f))
    if r['seed'] not in (1, 2, 3, 4, 5): continue
    R[(r['dataset'], r['method'], r['hp']['dp_sigma'])][r['seed']] = r['test']
base = json.load(open('results/summary.json'))
out = {}
for (ds, m, sg), v in sorted(R.items()):
    a = np.array([v[s]['acc'] for s in sorted(v)])
    mu = a.mean(1)
    w10 = np.array([np.sort(x)[:max(1, len(x) // 10)].mean() for x in a])
    out.setdefault(ds, {}).setdefault(str(sg), {})[m] = dict(acc=mu.mean(), sd=mu.std(ddof=1) if len(mu) > 1 else 0.0, worst10=w10.mean(), n=len(mu),
                                                          nodp=base.get(ds, {}).get(m, {}).get('acc'))
for ds in out:
    K, m, Rr = CFG[ds]
    out[ds]['eps'] = {sg: eps(m / K, Rr, float(sg), 1.0 / K) for sg in out[ds] if sg != 'eps'}
json.dump(out, open('results/dp_summary.json', 'w'), indent=1, default=float)
for ds in out:
    for sg in [k for k in out[ds] if k != 'eps']:
        print(ds, 'sigma', sg, 'eps', round(out[ds]['eps'][sg], 1))
        for m in NAMES:
            if m in out[ds][sg]:
                o = out[ds][sg][m]
                print(f"   {NAMES[m]:16s} {o['acc']*100:6.2f} ± {o['sd']*100:4.2f}  w10 {o['worst10']*100:6.2f}  noDP {o['nodp']*100 if o['nodp'] else float('nan'):6.2f}  n={o['n']}")
