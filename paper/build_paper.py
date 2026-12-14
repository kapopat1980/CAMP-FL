import json, re, sys, numpy as np, jax
import os; sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'paper'))
import paper_text as T
from analyze import out, NAMES, M, DS
meta = json.load(open('data/meta.json'))
gains = json.load(open('results/gains_by_size.json'))
NARR = json.load(open('paper/narrative.json'))
spec = []
order = []
def cite(text):
    def rep(m):
        keys = [k.strip() for k in m.group(1).split(',')]
        nums = []
        for k in keys:
            assert k in T.REFS, k
            if k not in order: order.append(k)
            nums.append(order.index(k) + 1)
        nums = sorted(nums)
        # compress ranges
        parts = []; i = 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
            parts.append(f'{nums[i]}–{nums[j]}' if j - i >= 2 else ', '.join(str(x) for x in nums[i:j + 1]))
            i = j + 1
        return '[' + ', '.join(parts) + ']'
    return re.sub(r'\{cite:([^}]*)\}', rep, text)
def P(t): spec.append({'t': 'p', 'text': cite(t)})
def H1(t): spec.append({'t': 'h1', 'text': t})
def H2(t): spec.append({'t': 'h2', 'text': t})
def B(t): spec.append({'t': 'bullet', 'text': cite(t)})
eqn = [0]
def EQ(t): eqn[0] += 1; spec.append({'t': 'eq', 'text': t, 'n': eqn[0]})
def IMG(path, ratio, cap, w=620): spec.append({'t': 'img', 'path': path, 'ratio': ratio, 'w': w, 'alt': cap[:80]}); spec.append({'t': 'cap', 'text': cite(cap)})
def TAB(cap, rows, widths=None, note=None, fs=17): spec.append({'t': 'cap', 'text': cite(cap), 'keepNext': True}); spec.append({'t': 'table', 'rows': rows, 'widths': widths, 'note': note, 'fs': fs})
def f(x, d=2): return f'{x * 100:.{d}f}'

# ---------------- front matter
spec.append({'t': 'title', 'text': T.TITLE})
spec.append({'t': 'center', 'text': NARR['authors'], 'size': 22})
spec.append({'t': 'center', 'text': NARR['affil'], 'size': 20})
spec.append({'t': 'center', 'text': NARR['corr'], 'size': 20})
H1('Abstract')
P(T.ABSTRACT.replace('{DP_SENTENCE}', NARR.get('dp_abstract', '')).replace('{LONG}', NARR.get('abstract_long', '')))
P('**Keywords:** ' + T.KEYWORDS)
# ---------------- 1 Introduction
H1('1 Introduction')
for t in T.INTRO: P(t)
for t in T.CONTRIB: B(t)
P(T.INTRO_END)
# ---------------- 2 Related work
H1('2 Related Work')
for h, ps in T.RELATED.items():
    H2(h)
    for t in ps: P(t)
rows = [['Method', 'Meta-learned init.', 'Persistent personal params', 'Multiple personalisation mechanisms', 'Per-prediction (context) fusion', 'Recency-aware', 'Uplink vs FedAvg']]
rows += [['Per-FedAvg {cite:fallah}', 'Yes', 'No', 'No', 'No', 'No', 'Same'], ['pFedMe {cite:dinh}', 'No', 'Yes (full)', 'No', 'No', 'No', 'Same'],
         ['Ditto {cite:ditto}', 'No', 'Yes (full)', 'No', 'No', 'No', 'Same'], ['FedRep {cite:fedrep}', 'No', 'Yes (head)', 'No', 'No', 'No', 'Smaller'],
         ['FedALA {cite:fedala}', 'No', 'Yes (full)', 'No', 'No', 'No', 'Same'], ['FedCP {cite:fedcp}', 'No', 'Yes (head + policy)', 'No', 'Yes (features)', 'No', 'Larger'],
         ['FedEM {cite:fedem}', 'No', 'Mixture weights', 'Yes (shared components)', 'No', 'No', 'Larger (M models)'],
         ['pFedHN {cite:pfedhn}', 'No', 'Client embedding', 'No', 'No', 'No', 'Different'],
         ['FedDrift {cite:feddrift}', 'No', 'Cluster id', 'Yes (clusters)', 'No', 'Yes', 'Larger'],
         ['**CAMP-FL (ours)**', '**Yes (temporal)**', '**Yes (head + gate)**', '**Yes (4 experts)**', '**Yes (context gate)**', '**Yes**', '**Same (+ tiny gate)**']]
TAB('**Table 1.** Positioning of CAMP-FL against representative personalised FL methods.', [[cite(c) for c in r] for r in rows],
    widths=[0.16, 0.12, 0.15, 0.16, 0.15, 0.1, 0.16], fs=16)
# ---------------- 3 Problem
H1('3 Problem Formulation')
for t in T.PROBLEM: P(t)
EQ(T.EQ_GOAL)
for t in T.PROBLEM2: P(t)
# ---------------- 4 Method
H1('4 The Proposed CAMP-FL Algorithm')
H2('4.1 Overview')
for t in T.METHOD_OVERVIEW: P(t)
IMG('figures/fig1_architecture.png', 6.2 / 11, '**Fig. 1.** Architecture of CAMP-FL. Only the shared meta-parameters *w* are exchanged during training; the personal head, the gate refinement and all raw interactions remain on the device. At deployment four experts are fused by a gate driven by predictive and application context.')
secs = list(T.METHOD_SECTIONS.items())
H2(secs[0][0]); [P(t) for t in secs[0][1]]; EQ(T.EQ_META); [P(t) for t in T.META_AFTER]
H2(secs[1][0]); [P(t) for t in secs[1][1]]; EQ(T.EQ_HEAD); [P(t) for t in T.HEAD_AFTER]
H2(secs[2][0]); [P(t) for t in secs[2][1]]; [B(t) for t in T.EXPERTS]; P(T.EXPERTS_AFTER)
H2(secs[3][0]); [P(t) for t in secs[3][1]]; EQ(T.EQ_CTX); [P(t) for t in T.CTX_AFTER]; EQ(T.EQ_FUSE); [P(t) for t in T.GATE_AFTER]
H2('4.6 Algorithm')
spec.append({'t': 'code', 'lines': T.ALGO})
H2('4.7 Communication, computation and privacy')
for t in T.COMPLEXITY: P(t)
# ---------------- 5 Setup
H1('5 Experimental Setup')
items = list(T.SETUP.items())
H2(items[0][0]); [P(t) for t in items[0][1]]
rows = [['Workload', 'Source (public)', 'Users', 'Task / classes', 'Train / val / test samples', 'Input', 'Partition']]
nm = {'keyboard': ('Mobile keyboard', 'Tiny Shakespeare corpus, one user per speaking role', 'Next character / 65', '20-character context'),
      'health': ('Health monitoring', 'WISDM v1.1 smartphone accelerometer (20 Hz)', 'Activity / 6', '4 s window, 55 features'),
      'recsys': ('Recommendation', 'MovieTweetings (200K snapshot), users with ≥ 50 ratings', 'Like (rating ≥ 8) / 2', 'hashed item, 26 genres, 6 context')}
nm['recsys_long'] = ('Recommendation, long horizon', 'MovieTweetings (latest, 2013–2021), users with ≥ 100 ratings, last 1,000 kept', 'Like (rating ≥ 8) / 2', 'hashed item, 28 genres, 6 context')
for ds in ['keyboard', 'health', 'recsys', 'recsys_long']:
    m = meta[ds]; a = nm[ds]
    rows.append([a[0], a[1], str(m['clients']), a[2], f"{m['n_tr']:,} / {m['n_va']:,} / {m['n_te']:,}", a[3], 'natural, chronological'])
TAB('**Table 2.** Federated mobile workloads used in this study. All splits are chronological within each user (60% / 15% / 25%).', rows,
    widths=[0.13, 0.25, 0.07, 0.13, 0.17, 0.13, 0.12], fs=16)
for t in NARR['data_details']: P(t)
if 'long_data' in NARR: P(NARR['long_data'])
H2(items[1][0]); [P(t) for t in items[1][1]]
H2(items[2][0]); [P(t) for t in items[2][1]]
sel = json.load(open('results/selected_hp.json'))
def hpstr(ds, m):
    v = sel.get(f'{ds}|{m}');
    if not v or not v[1]: return 'default'
    return ', '.join(f'{k}={x}' for k, x in v[1].items())
selL = json.load(open('results/selected_hp_recsys_long.json'))
def hpL(m): v = selL.get(m); return ', '.join(f'{k}={x}' for k, x in v.items()) if v else 'default'
rows = [['Setting', 'Keyboard', 'Health', 'Recommender', 'Rec. long'],
        ['Rounds R / clients per round m', '300 / 10', '100 / 10', '100 / 50', '200 / 100'], ['Local steps S / batch size', '20 / 32', '20 / 32', '10 / 16', '10 / 16'],
        ['Learning rate η (SGD)', '0.5', '0.1', '0.1', '0.1'],
        ['Local-only steps T (grid ×1, ×2, ×4 of base)', hpstr('keyboard', 'local'), hpstr('health', 'local'), hpstr('recsys', 'local'), hpL('local')],
        ['FedAvg-FT steps F ∈ {5, 20, 50}', hpstr('keyboard', 'fedavg_ft'), hpstr('health', 'fedavg_ft'), hpstr('recsys', 'fedavg_ft'), hpL('fedavg_ft')],
        ['Per-FedAvg steps F ∈ {1, 5, 20}', hpstr('keyboard', 'perfedavg'), hpstr('health', 'perfedavg'), hpstr('recsys', 'perfedavg'), hpL('perfedavg')],
        ['pFedMe λ ∈ {1, 15}', hpstr('keyboard', 'pfedme'), hpstr('health', 'pfedme'), hpstr('recsys', 'pfedme'), hpL('pfedme')],
        ['Ditto λ ∈ {0.01, 0.1, 1}', hpstr('keyboard', 'ditto'), hpstr('health', 'ditto'), hpstr('recsys', 'ditto'), hpL('ditto')],
        ['FedRep head steps ∈ {5, 10, 30}', hpstr('keyboard', 'fedrep'), hpstr('health', 'fedrep'), hpstr('recsys', 'fedrep'), hpL('fedrep')],
        ['FedALA ALA rate ∈ {0.1, 1}', hpstr('keyboard', 'fedala'), hpstr('health', 'fedala'), hpstr('recsys', 'fedala'), hpL('fedala')],
        ['CAMP-FL (fixed, not tuned)', 'κ=1, α=η/2, F=50, E_h=10, μ=0.01, R_g=300', 'same', 'same', 'same']]
TAB('**Table 3.** Shared training configuration and hyper-parameters selected on validation data (development seed 0). “default” denotes the first grid value or the method’s standard setting.', rows, widths=[0.28, 0.24, 0.16, 0.16, 0.16], fs=15)
H2(items[3][0]); [P(t) for t in items[3][1]]
H2(items[4][0]); [P(t.replace('{JAXV}', jax.__version__)) for t in items[4][1]]
# ---------------- 6 Results
H1('6 Results')
H2('6.1 Overall accuracy')
for t in NARR['res_overall']: P(t)
rows = [['Method', 'Keyboard acc.', 'Keyboard top-3', 'Health acc.', 'Health macro-F1', 'Recsys acc.', 'Recsys macro-F1', 'Avg. rank']]
ranks = {m: [] for m in M}
for ds in DS:
    srt = sorted(M, key=lambda m: -out[ds][m]['acc'])
    for i, m in enumerate(srt): ranks[m].append(i + 1)
best = {ds: max(M, key=lambda m: out[ds][m]['acc']) for ds in DS}
def cell(ds, m, k):
    s = f"{f(out[ds][m][k])} ± {f(out[ds][m][k + '_sd'])}"
    return f'**{s}**' if (k == 'acc' and best[ds] == m) else s
for m in M:
    rows.append([NAMES[m], cell('keyboard', m, 'acc'), cell('keyboard', m, 'top3'), cell('health', m, 'acc'), cell('health', m, 'f1'),
                 cell('recsys', m, 'acc'), cell('recsys', m, 'f1'), f'{np.mean(ranks[m]):.2f}'])
TAB('**Table 4.** Mean per-user test accuracy, keyboard top-3 accuracy and macro-F1 (%; mean ± standard deviation over five seeds). The best accuracy per workload is in bold; the average rank is computed from accuracy across the three workloads (lower is better).', rows,
    widths=[0.16, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.08], fs=15)
IMG('figures/fig2_accuracy.png', 3.4 / 11, '**Fig. 2.** Mean per-user test accuracy (error bars: standard deviation over five seeds). Axes are truncated to make differences between personalised methods visible.', w=640)
H2('6.2 Fairness and worst-off users')
for t in NARR['res_fair']: P(t)
rows = [['Method', 'Keyboard worst-10%', 'Health worst-10%', 'Recsys worst-10%', 'Keyboard std across users', 'Health std across users', 'Recsys std across users']]
bw = {ds: max(M, key=lambda m: out[ds][m]['worst10']) for ds in DS}
for m in M:
    rows.append([NAMES[m]] + [(lambda s: f'**{s}**' if bw[ds] == m else s)(f"{f(out[ds][m]['worst10'])}") for ds in DS] + [f(out[ds][m]['std_clients']) for ds in DS])
TAB('**Table 5.** Mean accuracy of the worst-performing 10% of users and the standard deviation of accuracy across users (%; averaged over five seeds; best worst-10% in bold).', rows,
    widths=[0.19, 0.135, 0.135, 0.135, 0.135, 0.135, 0.135], fs=15)
IMG('figures/fig3_per_user.png', 3.4 / 11, '**Fig. 3.** Distribution of per-user test accuracy (averaged over seeds) for the strongest methods.', w=640)
H2('6.3 Statistical significance')
for t in NARR['res_stats']: P(t)
rows = [['CAMP-FL vs.', 'Keyboard: users better / p (Holm)', 'Keyboard: seeds won', 'Health: users better / p (Holm)', 'Health: seeds won', 'Recsys: users better / p (Holm)', 'Recsys: seeds won']]
def pfmt(p): return '< 0.001' if p < 1e-3 else f'{p:.3f}'
for m in M[:-1]:
    r = [NAMES[m]]
    for ds in DS:
        o = out[ds][m]; r += [f"{o['win_frac'] * 100:.0f}% / {pfmt(o['p_holm'])}", f"{o['seed_wins']}/5"]
    rows.append(r)
TAB('**Table 6.** One-sided Wilcoxon signed-rank tests of per-user accuracy (CAMP-FL > baseline), Holm-corrected over eight comparisons, with the fraction of users for whom CAMP-FL is more accurate and the number of seeds in which CAMP-FL has the higher mean accuracy.', rows,
    widths=[0.16, 0.16, 0.1, 0.16, 0.1, 0.16, 0.1], fs=15)
H2('6.4 Ablation study')
for t in NARR['res_abl']: P(t)
IMG('figures/fig4_ablation.png', 3.6 / 11, '**Fig. 4.** Ablation of CAMP-FL (mean per-user accuracy over five seeds). The dotted line marks the full method.', w=640)
H2('6.5 How the gate personalises')
for t in NARR['res_gate']: P(t)
IMG('figures/fig5_gate.png', 2.6 / 6.2, '**Fig. 5.** Average gate weight assigned to each expert on test predictions.', w=430)
H2('6.6 Users with little data')
for t in NARR['res_size']: P(t)
IMG('figures/fig6_gain_vs_size.png', 3.0 / 11, '**Fig. 6.** Accuracy gain of CAMP-FL over the strongest baseline of each workload, by tercile of users’ training-set size (error bars: standard error over users).', w=640)
H2('6.7 Communication and computation')
for t in NARR['res_cost']: P(t)
rows = [['Method', 'Keyboard uplink / round / client', 'Health uplink', 'Recsys uplink', 'Persistent on-device state', 'Relative local compute per round']]
cost_note = {'local': ('none', '—'), 'fedavg': ('none', '1×'), 'fedavg_ft': ('none', '1× (+F steps once)'), 'perfedavg': ('none', '2×'),
             'pfedme': ('none', '≈ 5× (inner loop)'), 'ditto': ('full personal model', '2×'), 'fedrep': ('head', '≈ 1.3×'),
             'fedala': ('full local model', '≈ 1.3×'), 'camp': ('head + gate (≤ 76 values)', '≈ 2.5× (+F+F/4 steps once)')}
for m in M:
    rows.append([NAMES[m]] + [f"{out[ds][m]['uplink']:,}" for ds in DS] + list(cost_note[m]))
TAB('**Table 7.** Parameters uploaded per participating client per training round, persistent personal state and approximate local computation relative to FedAvg (forward–backward passes per local step). CAMP-FL additionally runs the one-off federated gate phase described in Section 4.7.', rows,
    widths=[0.16, 0.16, 0.13, 0.13, 0.22, 0.2], fs=15)
if 'res_dp' in NARR:
    H2('6.8 Accuracy under differential privacy')
    for t in NARR['res_dp']: P(t)
    dpj = json.load(open('results/dp_summary.json'))['recsys']; sigs = sorted([k for k in dpj if k != 'eps'], key=float)
    rows = [['Method', 'No DP acc.'] + [f'\u03c3 = {float(s):g} (\u03b5 \u2248 {dpj["eps"][s]:.1f}) acc.' for s in sigs] + [f'\u03c3 = {float(s):g} worst-10%' for s in sigs]]
    for m in ['fedavg', 'fedavg_ft', 'perfedavg', 'pfedme', 'ditto', 'fedrep', 'fedala', 'camp']:
        rows.append([NAMES[m], f(out['recsys'][m]['acc'])] + [f"{f(dpj[s][m]['acc'])} \u00b1 {f(dpj[s][m]['sd'])}" for s in sigs] + [f(dpj[s][m]['worst10']) for s in sigs])
    TAB('**Table 8.** Recommender workload under user-level differential privacy (clip norm 1, noise multiplier \u03c3; \u03b5 from a R\u00e9nyi-DP accountant at \u03b4 = 1/691). Mean per-user accuracy (%) over five seeds.', rows,
        widths=[0.18, 0.12, 0.19, 0.19, 0.16, 0.16], fs=15)
if 'res_long' in NARR:
    H2('6.9 Long-horizon benchmark with multi-year habit drift')
    P(NARR['res_long'][0])
    L = out['recsys_long']
    rows = [['Method', 'Accuracy', 'Worst-10%', 'Macro-F1', 'CAMP-FL better for users', 'p (Holm)', 'Seeds won by CAMP-FL']]
    for m in M:
        o = L[m]; acc = f"{f(o['acc'])} ± {f(o['acc_sd'])}"
        if m == 'camp': acc = f'**{acc}**'
        rows.append([NAMES[m], acc, (f"**{f(o['worst10'])}**" if m == 'camp' else f(o['worst10'])), f(o['f1'])] +
                    ([f"{o['win_frac'] * 100:.0f}%", pfmt(o['p_holm']), f"{o['seed_wins']}/5"] if m != 'camp' else ['—', '—', '—']))
    TAB('**Table 9.** Long-horizon recommender (MovieTweetings 2013–2021, 1,772 users): mean per-user test accuracy, worst-10%-user accuracy and macro-F1 (%; mean over five seeds), with one-sided Wilcoxon signed-rank tests (Holm-corrected) of CAMP-FL against each baseline.', rows,
        widths=[0.17, 0.15, 0.12, 0.12, 0.16, 0.13, 0.15], fs=15)
    P(NARR['res_long'][1])
    if len(NARR['res_long']) > 2:
        P(NARR['res_long'][2])
        dpL = json.load(open('results/dp_summary.json'))['recsys_long']; sg = sorted([k for k in dpL if k != 'eps'], key=float)
        rows = [['Method', 'No DP acc.'] + [f'σ = {float(s):g} (ε ≈ {dpL["eps"][s]:.1f}) acc.' for s in sg] + [f'σ = {float(s):g} worst-10%' for s in sg]]
        for m in ['fedavg', 'fedavg_ft', 'perfedavg', 'pfedme', 'ditto', 'fedrep', 'fedala', 'camp']:
            rows.append([NAMES[m], f(L[m]['acc'])] + [f"{f(dpL[s][m]['acc'])} ± {f(dpL[s][m]['sd'])}" for s in sg] + [f(dpL[s][m]['worst10']) for s in sg])
        TAB('**Table 10.** Long-horizon recommender under user-level differential privacy (clip norm 1; ε at δ = 1/1,772). Mean per-user accuracy (%) over five seeds.', rows,
            widths=[0.18, 0.12, 0.19, 0.19, 0.16, 0.16], fs=15)
# ---------------- 7 Discussion / 8 Conclusion
H1('7 Discussion')
for h, ps in NARR['discussion'].items():
    H2(h); [P(t) for t in ps]
H1('8 Conclusion')
for t in NARR['conclusion']: P(t)
# ---------------- declarations
H1('Declarations')
for t in NARR['declarations']: P(t)
H1('References')
for i, k in enumerate(order): spec.append({'t': 'ref', 'text': f'[{i + 1}] ' + T.REFS[k]})
unused = [k for k in T.REFS if k not in order]
print('refs cited', len(order), 'unused', unused)
json.dump(spec, open('paper/paper_spec.json', 'w'), ensure_ascii=False)
