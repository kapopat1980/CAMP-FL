import json, glob, numpy as np, collections
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from analyze import R, ABL, NAMES, M, DS, SEEDS, per_client, ntr, out
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9})
TITLE = {'keyboard': 'Keyboard (next character)', 'health': 'Health (activity recognition)', 'recsys': 'Recommender (like prediction)'}
COL = {m: c for m, c in zip(M, ['#9e9e9e', '#6d8fb3', '#86b0d6', '#e0b35a', '#c98b6b', '#8fbf8f', '#b08fc7', '#d98c8c', '#0f6b6b'])}

# Fig 2: accuracy with error bars
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, ds in zip(axs, DS):
    ms = [m for m in M if m in out[ds]]
    mu = [out[ds][m]['acc'] * 100 for m in ms]; sd = [out[ds][m]['acc_sd'] * 100 for m in ms]
    ax.bar(range(len(ms)), mu, yerr=sd, color=[COL[m] for m in ms], capsize=2, edgecolor='k', lw=0.4)
    lo = sorted(mu)[1] - 3 if ds != 'keyboard' else min(mu[1:]) - 3
    ax.set_ylim(max(0, min(mu) - 2) if ds == 'keyboard' else lo, max(mu) + 1.2)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels([NAMES[m].replace(' (ours)', '') for m in ms], rotation=60, ha='right', fontsize=7.5)
    ax.set_title(TITLE[ds], fontsize=9.5); ax.set_ylabel('Mean per-user accuracy (%)'); ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig('figures/fig2_accuracy.png', dpi=220); plt.close()

# Fig 3: per-user accuracy distributions (box plots) for the strongest methods
show = ['fedavg', 'fedavg_ft', 'perfedavg', 'ditto', 'fedrep', 'fedala', 'camp']
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, ds in zip(axs, DS):
    data = [per_client(ds, m).mean(0) * 100 for m in show]
    bp = ax.boxplot(data, patch_artist=True, showfliers=True, flierprops=dict(markersize=2), medianprops=dict(color='k'))
    for p, m in zip(bp['boxes'], show): p.set_facecolor(COL[m])
    ax.set_xticks(range(1, len(show) + 1)); ax.set_xticklabels([NAMES[m].replace(' (ours)', '') for m in show], rotation=60, ha='right', fontsize=7.5)
    ax.set_title(TITLE[ds], fontsize=9.5); ax.set_ylabel('Per-user accuracy (%)'); ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig('figures/fig3_per_user.png', dpi=220); plt.close()

# Fig 4: ablations
AB = [('full', 'CAMP-FL (full)'), ('no_temporal', 'κ = 0 (no recency)'), ('federated_gate', 'Federated gate only'), ('local_gate', 'Local gate only'),
      ('scalar_gate', 'Context-free gate'), ('no_gate', 'Uniform fusion'), ('no_global', 'w/o expert G'), ('no_depth', 'w/o expert A₀'),
      ('no_personal_head', 'w/o expert B'), ('expert_G', 'Expert G alone'), ('expert_A', 'Expert A alone'), ('expert_B', 'Expert B alone')]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, ds in zip(axs, DS):
    vals = []; labs = []
    for k, l in AB:
        if k == 'full': v = out[ds]['camp']['acc'] * 100
        elif k in out[ds]['ablation']: v = out[ds]['ablation'][k]['acc'] * 100
        else: continue
        vals.append(v); labs.append(l)
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=['#0f6b6b'] + ['#9cc9c9'] * (len(vals) - 1), edgecolor='k', lw=0.4)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=7.5)
    ax.set_xlim(min(vals) - 0.6 if ds != 'keyboard' else sorted(vals)[0] - 0.5, max(vals) + 0.4)
    if ds != 'keyboard': ax.set_xlim(sorted(vals)[1] - 0.8, max(vals) + 0.4)
    ax.axvline(vals[0], color='k', ls=':', lw=0.8); ax.set_title(TITLE[ds], fontsize=9.5); ax.set_xlabel('Mean per-user accuracy (%)')
plt.tight_layout(); plt.savefig('figures/fig4_ablation.png', dpi=220); plt.close()

# Fig 5: average gate weights
EN = ['G (population)', 'A (deep adapt.)', 'B (personal head)', 'A₀ (shallow adapt.)']
fig, ax = plt.subplots(figsize=(6.2, 2.6)); left = np.zeros(3)
cols = ['#9e9e9e', '#86b0d6', '#b08fc7', '#e0b35a']
for e in range(4):
    v = np.array([out[ds]['gate'][e] for ds in DS])
    ax.barh(range(3), v, left=left, color=cols[e], edgecolor='k', lw=0.4, label=EN[e])
    for j in range(3):
        if v[j] > 0.06: ax.text(left[j] + v[j] / 2, j, f'{v[j]:.2f}', ha='center', va='center', fontsize=8)
    left += v
ax.set_yticks(range(3)); ax.set_yticklabels([TITLE[d].split(' (')[0] for d in DS]); ax.set_xlim(0, 1); ax.set_xlabel('Mean gate weight on test predictions')
ax.legend(ncol=4, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.32), frameon=False)
plt.tight_layout(); plt.savefig('figures/fig5_gate.png', dpi=220); plt.close()

# Fig 6: gain vs user data size, relative to the strongest baseline on each dataset
fig, axs = plt.subplots(1, 3, figsize=(11, 3.0)); gains = {}
for ax, ds in zip(axs, DS):
    base = max([m for m in out[ds] if m not in ('camp', 'ablation', 'gate')], key=lambda m: out[ds][m]['acc'])
    g = (per_client(ds, 'camp').mean(0) - per_client(ds, base).mean(0)) * 100
    n = ntr[ds]; rk = np.argsort(np.argsort(n, kind='stable'), kind='stable'); b = (rk * 3) // len(n); q = [int(n[b == k].min()) for k in range(3)] + [int(n.max())]
    mu = [g[b == k].mean() for k in range(3)]; se = [g[b == k].std(ddof=1) / np.sqrt((b == k).sum()) for k in range(3)]
    gains[ds] = dict(base=base, bins=[int(x) for x in q], mean=mu, se=se)
    ax.bar(range(3), mu, yerr=se, color=['#c9e2e2', '#7fb8b8', '#0f6b6b'], edgecolor='k', lw=0.4, capsize=3)
    ax.axhline(0, color='k', lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels(['Least data', 'Middle', 'Most data'])
    ax.set_title(f'{TITLE[ds].split(" (")[0]}: vs. {NAMES[base]}', fontsize=9.5); ax.set_ylabel('Accuracy gain (pp)')
plt.tight_layout(); plt.savefig('figures/fig6_gain_vs_size.png', dpi=220); plt.close()
json.dump(gains, open('results/gains_by_size.json', 'w'), indent=1, default=float)
print('figs done')
