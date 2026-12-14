"""End-to-end runner (used for the Kaggle / GPU extension experiments).

Examples
  python run_benchmark.py --datasets recsys_long                 # tuning (seed 0) + 5 seeds, all methods, CAMP-FL + kappa=0 ablation
  python run_benchmark.py --datasets keyboard --dp-only --sigmas 1.0 2.0   # differential-privacy study only
Results are written to results/*.json (one file per run); existing files are skipped, so the script can be resumed.
"""
import argparse, json, os, subprocess, sys, glob, itertools

BASE = {'keyboard': (300, 20, 10, 99), 'health': (100, 20, 10, 36), 'recsys': (100, 10, 50, 691), 'recsys_long': (200, 10, 100, 1772)}
GRID = {'local': lambda d: [{'T': int(0.5 * BASE[d][0] * BASE[d][1] * BASE[d][2] / BASE[d][3] * x)} for x in (1, 2, 4)],
        'fedavg': lambda d: [{}], 'fedavg_ft': lambda d: [{'F': v} for v in (5, 20, 50)], 'perfedavg': lambda d: [{'F': v} for v in (1, 5, 20)],
        'pfedme': lambda d: [{'lam': v} for v in (1.0, 15.0)], 'ditto': lambda d: [{'lam': v} for v in (0.01, 0.1, 1.0)],
        'fedrep': lambda d: [{'Eh': v} for v in (5, 10, 30)], 'fedala': lambda d: [{'eta_ala': v} for v in (0.1, 1.0)]}

def fname(d, m, s, hp):
    return f"results/{d}_{m}_s{s}_{'_'.join(f'{k}{v}' for k, v in sorted(hp.items()))}.json"

def run(d, m, s, hp):
    if os.path.exists(fname(d, m, s, hp)): return
    cmd = [sys.executable, 'fl.py', d, m, str(s)] + [f'{k}={v}' for k, v in hp.items()]
    for attempt in (1, 2):                                 # retry once; never let one failed run stop the study
        print(' '.join(cmd), f'(attempt {attempt})', flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(fname(d, m, s, hp)):
            print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else 'ok', flush=True); return
        print(f'FAILED (exit {r.returncode}):', flush=True); print('\n'.join((r.stdout + r.stderr).strip().splitlines()[-25:]), flush=True)
    with open('results/failed_runs.txt', 'a') as fh: fh.write(' '.join(cmd) + '\n')

def best_hp(d, m):
    best = None
    for hp in GRID[m](d):
        if not os.path.exists(fname(d, m, 0, hp)): continue
        r = json.load(open(fname(d, m, 0, hp)))
        if best is None or r['val_acc'] > best[0]: best = (r['val_acc'], hp)
    return best[1]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument('--sigmas', nargs='*', type=float, default=[])
    ap.add_argument('--dp-only', action='store_true')
    a = ap.parse_args(); os.makedirs('results', exist_ok=True)
    for d in a.datasets:
        for m in GRID:                                     # 1. tune baselines on development seed 0 (validation accuracy)
            for hp in GRID[m](d): run(d, m, 0, hp)
        sel = {m: best_hp(d, m) for m in GRID}
        json.dump(sel, open(f'results/selected_hp_{d}.json', 'w'), indent=1)
        if not a.dp_only:
            for s in a.seeds:                              # 2. final runs
                for m in GRID: run(d, m, s, sel[m])
                run(d, 'camp', s, {})
                run(d, 'camp', s, {'kappa': 0.0, 'ablate': 0})
        for sig in a.sigmas:                               # 3. user-level DP (clip 1.0); CAMP-FL uses its local gate so all traffic is noised
            for s in a.seeds:
                for m in GRID:
                    if m != 'local': run(d, m, s, dict(sel[m], dp_clip=1.0, dp_sigma=sig))
                run(d, 'camp', s, {'ablate': 0, 'gate': 'local', 'dp_clip': 1.0, 'dp_sigma': sig})
    print('done')
