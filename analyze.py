import json, glob, numpy as np, collections
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
DS = ['keyboard', 'health', 'recsys']
DS_ALL = DS + ['recsys_long']   # long-horizon extension (run on Kaggle GPU)
NAMES = {'local': 'Local-only', 'fedavg': 'FedAvg', 'fedavg_ft': 'FedAvg-FT', 'perfedavg': 'Per-FedAvg', 'pfedme': 'pFedMe',
         'ditto': 'Ditto', 'fedrep': 'FedRep', 'fedala': 'FedALA', 'camp': 'CAMP-FL (ours)'}
M = list(NAMES)
SEEDS = [1, 2, 3, 4, 5]
R = collections.defaultdict(dict)   # (ds, method) -> seed -> result
ABL = collections.defaultdict(dict)
for f in glob.glob('results/*.json'):
    if 'selected' in f: continue
    r = json.load(open(f))
    if not isinstance(r, dict) or 'seed' not in r or r['seed'] not in SEEDS: continue
    if 'dp_sigma' in r.get('hp', {}) or r.get('dataset') not in DS_ALL: continue
    if r['method'] == 'camp':
        if r['hp'].get('meta') == 'reptile': ABL[r['dataset']].setdefault('reptile_meta', {})[r['seed']] = r['test']; continue
        if r['hp'].get('kappa') == 0.0: ABL[r['dataset']].setdefault('no_temporal', {})[r['seed']] = r['test']; continue
        for k, v in r['extra'][0]['ablations'].items(): ABL[r['dataset']].setdefault(k, {})[r['seed']] = v
        ABL[r['dataset']].setdefault('gate', {})[r['seed']] = r['extra'][0]['mean_gate_test']
    R[(r['dataset'], r['method'])][r['seed']] = r
d = json.load(open('data/meta.json'))
nte = {ds: np.load(f'data/{ds}.npz')['nte'] for ds in DS_ALL}
ntr = {ds: np.load(f'data/{ds}.npz')['ntr'] for ds in DS_ALL}

def per_client(ds, m, key='acc'):
    return np.array([R[(ds, m)][s]['test'][key] for s in SEEDS if s in R[(ds, m)]])   # seeds x clients

def summ(a):  # a: seeds x clients
    mean = a.mean(1); w10 = np.array([np.sort(x)[:max(1, len(x) // 10)].mean() for x in a])
    return mean.mean(), mean.std(ddof=1) if len(mean) > 1 else 0, w10.mean(), w10.std(ddof=1) if len(w10) > 1 else 0

out = {}
lines = []
for ds in DS_ALL:
    out[ds] = {}
    camp = per_client(ds, 'camp').mean(0) if R[(ds, 'camp')] else None
    if camp is None: continue
    pvals = {}
    for m in M:
        if not R[(ds, m)]: continue
        a = per_client(ds, m); f1 = per_client(ds, m, 'f1'); t3 = per_client(ds, m, 'top3')
        mu, sd, w, wsd = summ(a)
        pooled = np.mean([R[(ds, m)][s]['test']['pooled'] for s in R[(ds, m)]])
        row = dict(acc=mu, acc_sd=sd, worst10=w, worst10_sd=wsd, f1=f1.mean(1).mean(), f1_sd=f1.mean(1).std(ddof=1),
                   top3=t3.mean(1).mean(), top3_sd=t3.mean(1).std(ddof=1), pooled=pooled,
                   std_clients=a.std(1).mean(), uplink=R[(ds, m)][SEEDS[0]]['uplink_params'], n_seeds=len(a),
                   time=np.mean([R[(ds, m)][s]['time'] for s in R[(ds, m)]]))
        if m != 'camp':
            base = a.mean(0); diff = camp - base
            p = wilcoxon(camp, base, alternative='greater').pvalue if np.any(diff != 0) else 1.0
            row['p'] = p; row['win_frac'] = float(np.mean(diff > 0)); row['tie_frac'] = float(np.mean(diff == 0))
            # seed-level: does CAMP beat it in every seed?
            cs = [s_ for s_ in SEEDS if s_ in R[(ds, 'camp')] and s_ in R[(ds, m)]]
            row['seed_wins'] = int(sum(np.mean(R[(ds, 'camp')][s_]['test']['acc']) > np.mean(R[(ds, m)][s_]['test']['acc']) for s_ in cs))
            pvals[m] = p
        out[ds][m] = row
    # Holm correction
    order = sorted(pvals, key=pvals.get); k = len(order)
    for i, m in enumerate(order):
        out[ds][m]['p_holm'] = min(1.0, max(pvals[mm] * (k - j) for j, mm in enumerate(order[:i + 1])))
    # ablations
    out[ds]['ablation'] = {}
    for v, sd_ in ABL[ds].items():
        if v == 'gate': out[ds]['gate'] = np.mean([sd_[s] for s in sd_], 0).tolist(); continue
        a = np.array([sd_[s]['acc'] for s in SEEDS if s in sd_])
        mu, sdv, w, _ = summ(a)
        out[ds]['ablation'][v] = dict(acc=mu, acc_sd=sdv, worst10=w, n=len(a))
json.dump(out, open('results/summary.json', 'w'), indent=1, default=float)
for ds in DS_ALL:
    print('==', ds)
    for m in M:
        if m in out[ds]:
            r = out[ds][m]
            print(f"{NAMES[m]:16s} acc {r['acc']*100:6.2f}±{r['acc_sd']*100:4.2f} w10 {r['worst10']*100:6.2f} f1 {r['f1']*100:6.2f} top3 {r['top3']*100:6.2f} "
                  f"p={r.get('p_holm', float('nan')):.2e} win={r.get('win_frac', 0):.2f} seedwins={r.get('seed_wins', '-')} n={r['n_seeds']} t={r['time']:.0f}")
    for v, r in out[ds]['ablation'].items(): print(f"   abl {v:18s} {r['acc']*100:6.2f}±{r['acc_sd']*100:4.2f} w10 {r['worst10']*100:6.2f} n={r['n']}")
    print('   gate', out[ds].get('gate'))
