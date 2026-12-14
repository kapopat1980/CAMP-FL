import json, numpy as np
from analyze import out, NAMES, M, DS
gains = json.load(open('results/gains_by_size.json'))
f = lambda x, d=2: f'{x * 100:.{d}f}'
TN = {'keyboard': 'keyboard', 'health': 'health', 'recsys': 'recommender'}
best = {ds: max([m for m in M if m != 'camp'], key=lambda m: out[ds][m]['acc']) for ds in DS}
ranks = {m: [] for m in M}
for ds in DS:
    for i, m in enumerate(sorted(M, key=lambda m: -out[ds][m]['acc'])): ranks[m].append(i + 1)
avg_rank = {m: np.mean(ranks[m]) for m in M}
second = sorted([m for m in M if m != 'camp'], key=lambda m: avg_rank[m])[0]
camp = {ds: out[ds]['camp'] for ds in DS}
gap = {ds: (camp[ds]['acc'] - out[ds][best[ds]]['acc']) * 100 for ds in DS}
def mean_over(m): return np.mean([out[ds][m]['acc'] for ds in DS])
mo = {m: mean_over(m) for m in M}
best_mean_base = max([m for m in M if m != 'camp'], key=lambda m: mo[m])
w10best = {ds: max([m for m in M if m != 'camp'], key=lambda m: out[ds][m]['worst10']) for ds in DS}
w10gap = {ds: (camp[ds]['worst10'] - out[ds][w10best[ds]]['worst10']) * 100 for ds in DS}
camp_top_w10 = [ds for ds in DS if w10gap[ds] > 0]
camp_top_acc = [ds for ds in DS if gap[ds] > 0]

def rel(ds):
    g = gap[ds]
    return (f"{abs(g):.2f} percentage points (pp) above" if g > 0 else f"{abs(g):.2f} pp below") + f" the strongest baseline on that workload, {NAMES[best[ds]]}"

N = {}
N['authors'] = 'Kalpesh Popat*, Divyakant Meva'
N['affil'] = 'Faculty of Computer Applications, Marwadi University, Rajkot, Gujarat, India'
N['corr'] = '*Corresponding author: Kalpesh Popat, kapopat@gmail.com (ORCID 0000-0002-3818-3717); Divyakant Meva (ORCID 0000-0001-8804-7337)'
ties = [NAMES[m] for m in M if m != 'camp' and abs(avg_rank[m] - avg_rank[second]) < 1e-9]
N['abstract_results'] = (
 f"No baseline was best everywhere: the strongest method was {NAMES[best['keyboard']]} on the keyboard, {NAMES[best['health']]} on health and {NAMES[best['recsys']]} on recommendation. "
 f"CAMP-FL was within {abs(gap['health']):.2f} and {abs(gap['recsys']):.2f} percentage points of the winner on health and recommendation and {abs(gap['keyboard']):.2f} points below it on the keyboard, and it significantly outperformed the remaining baselines on most comparisons. "
 f"As a result it obtained the best average rank across workloads ({avg_rank['camp']:.2f} versus {avg_rank[second]:.2f} for {' and '.join(ties)}), the highest accuracy averaged over workloads ({f(mo['camp'])}% versus {f(mo[best_mean_base])}% for {NAMES[best_mean_base]}) and the best worst-10%-user accuracy on the recommender workload (+{w10gap['recsys']:.2f} points), using one untuned configuration while every baseline was tuned per workload. ")
N['data_details'] = [
 "**Keyboard.** The Tiny Shakespeare corpus contains the lines of many speaking roles. Following the convention of federated keyboard benchmarks, each role with at least 2,000 characters becomes a user (99 users), and every position in the role’s text yields a 20-character context and the next character as the label (65 classes). At most 1,500/400/600 positions per user are sampled for training/validation/test from the respective chronological segments. Personalisation captures each role’s vocabulary, verbal habits and characteristic phrases, analogous to a typist’s style.",
 "**Health.** WISDM v1.1 contains tri-axial smartphone accelerometer readings at 20 Hz from 36 users performing six activities (walking, jogging, upstairs, downstairs, sitting and standing). Each contiguous recording segment is cut into 4-second windows with 50% overlap, and 55 features are extracted per window (mean, standard deviation, minimum, maximum, median, interquartile range, mean absolute derivative and energy of each axis and of the magnitude, the three inter-axis correlations and 20 log-magnitude spectral coefficients). Chronological splitting is applied within each activity of each user, and one window is dropped at every split boundary so that overlapping windows never straddle training and test data. Users differ in gait, phone placement and in which activities they perform, giving both feature and label skew.",
 "**Recommender.** The MovieTweetings 200K snapshot contains IMDb ratings (0–10) that users posted on Twitter, with timestamps and movie genres. Users with at least 50 ratings are retained (691 users). The task is to predict whether a user will rate a movie 8 or higher (41.9% positive on training data). Inputs are a hashed item identifier, 26 genre indicators, release year, movie age at rating time, and sine/cosine encodings of the hour of day and day of week of the interaction, which constitute the application context. Personalisation must capture each user’s taste and rating generosity, which drift over time.",
]
o = out
N['res_overall'] = [
 f"Sections 6.1\u20136.7 analyse the three short-horizon workloads; the long-horizon recommender is analysed separately in Section 6.9 and the effect of differential privacy in Section 6.8. Table 4 and Fig. 2 summarise the main results. Three observations stand out. First, personalisation is essential for two of the three workloads: on health and recommendation, FedAvg trails the best personalised methods by {f(o['health'][best['health']]['acc'] - o['health']['fedavg']['acc'], 1)} and {f(o['recsys'][best['recsys']]['acc'] - o['recsys']['fedavg']['acc'], 1)} pp respectively, whereas on the keyboard workload the global FedAvg model is the strongest baseline ({f(o['keyboard']['fedavg']['acc'])}%), and aggressive personalisation (FedRep, pFedMe, FedALA, local training) is harmful because each role has only a few thousand characters and shares most of its language with other roles.",
 f"Second, and central to the motivation of this work, **no baseline is consistently the best**: {NAMES[best['keyboard']]} wins on the keyboard, {NAMES[best['health']]} on health and {NAMES[best['recsys']]} on recommendation, and each of these winners ranks poorly elsewhere (average ranks {avg_rank[best['keyboard']]:.2f}, {avg_rank[best['health']]:.2f} and {avg_rank[best['recsys']]:.2f}). This is consistent with the argument of Section 1 that each PFL family hard-codes a single answer to how far a user’s model should depart from the population model.",
 f"Third, CAMP-FL is the only method that stays at or near the top of every workload. Its mean per-user accuracy is {f(camp['keyboard']['acc'])}% on the keyboard ({rel('keyboard')}), {f(camp['health']['acc'])}% on health ({rel('health')}) and {f(camp['recsys']['acc'])}% on recommendation ({rel('recsys')}). Consequently CAMP-FL has the best average rank ({avg_rank['camp']:.2f}; next best {' and '.join(ties)} with {avg_rank[second]:.2f}) and the highest accuracy averaged over the three workloads ({f(mo['camp'])}% versus {f(mo[best_mean_base])}% for {NAMES[best_mean_base]}). Importantly, this robustness is obtained with a single configuration that was not tuned per workload, whereas every baseline’s main hyper-parameter was tuned on validation data for each workload. On the keyboard, CAMP-FL’s top-3 accuracy is {f(camp['keyboard']['top3'])}%, i.e. the correct next character appears in a three-slot suggestion strip for roughly {camp['keyboard']['top3'] * 100:.0f}% of keystrokes.",
]
N['res_fair'] = [
 f"Average accuracy can hide users who are served badly, which matters for consumer applications. Table 5 reports the mean accuracy of the worst 10% of users. CAMP-FL attains {f(camp['keyboard']['worst10'])}%, {f(camp['health']['worst10'])}% and {f(camp['recsys']['worst10'])}% on the keyboard, health and recommender workloads; compared with the best baseline on this metric for each workload ({NAMES[w10best['keyboard']]}, {NAMES[w10best['health']]} and {NAMES[w10best['recsys']]}), the differences are {w10gap['keyboard']:+.2f}, {w10gap['health']:+.2f} and {w10gap['recsys']:+.2f} pp. "
 + (f"CAMP-FL therefore gives the best worst-user accuracy on {len(camp_top_w10)} of the three workloads. " if camp_top_w10 else "")
 + "The mechanism is visible in Fig. 3: because the gate falls back to the population expert when personal evidence is weak or unreliable, CAMP-FL avoids the long lower tail that strongly personalised methods (FedRep, FedALA) exhibit on the keyboard workload, while keeping the high median of personalised methods on health and recommendation.",
]
def sigsum(ds):
    sig = [NAMES[m] for m in M[:-1] if o[ds][m]['p_holm'] < 0.05]
    ns = [NAMES[m] for m in M[:-1] if o[ds][m]['p_holm'] >= 0.05]
    return sig, ns
s_lines = []
for ds in DS:
    sig, ns = sigsum(ds)
    s_lines.append(f"on the {TN[ds]} workload CAMP-FL is significantly better (Holm-corrected p < 0.05) than {len(sig)} of the eight baselines" + (f" ({', '.join(sig)})" if sig else "") + (f", and not significantly better than {', '.join(ns)}" if ns else ""))
N['res_stats'] = [
 "Table 6 reports one-sided Wilcoxon signed-rank tests on per-user accuracies. " + '; '.join(s_lines)[0].upper() + '; '.join(s_lines)[1:] + ". "
 f"The per-workload winners retain an edge on their own workload: CAMP-FL is more accurate than FedAvg for only {o['keyboard']['fedavg']['win_frac'] * 100:.0f}% of keyboard users and more accurate than Ditto for {o['health']['ditto']['win_frac'] * 100:.0f}% of health users, although the mean differences are only {abs(gap['keyboard']):.2f} and {abs(gap['health']):.2f} pp; on the recommender CAMP-FL and FedRep are statistically indistinguishable. The tests therefore support the claim that CAMP-FL comes close to the best specialised mechanism on each workload and significantly outperforms most of the others, not a claim of uniform superiority.",
]
ab = {ds: o[ds]['ablation'] for ds in DS}
def ad(ds, k): return (camp[ds]['acc'] - ab[ds][k]['acc']) * 100 if k in ab[ds] else float('nan')
N['res_abl'] = [
 "Fig. 4 isolates the contribution of each component; differences are reported as the accuracy of the full method minus that of the variant (positive values mean that the component helps).",
 f"**Experts.** Single experts are generally weaker than the fused model: using only the deep-adaptation expert A costs {ad('keyboard','expert_A'):+.2f}, {ad('health','expert_A'):+.2f} and {ad('recsys','expert_A'):+.2f} pp on keyboard, health and recommendation, and using only the personal-head expert B costs {ad('keyboard','expert_B'):+.2f}, {ad('health','expert_B'):+.2f} and {ad('recsys','expert_B'):+.2f} pp. The best single expert differs by workload, mirroring the baseline results; the exception is the recommender, where the personal-head expert alone is marginally better than the fused model, indicating that the gate pays a small price for hedging on that workload. Removing the population expert G changes accuracy by {ad('keyboard','no_global'):+.2f}, {ad('health','no_global'):+.2f} and {ad('recsys','no_global'):+.2f} pp, and removing the personal-head expert by {ad('keyboard','no_personal_head'):+.2f}, {ad('health','no_personal_head'):+.2f} and {ad('recsys','no_personal_head'):+.2f} pp.",
 f"**Gate.** Uniform fusion of the four experts is clearly worse than learned fusion ({ad('keyboard','no_gate'):+.2f}, {ad('health','no_gate'):+.2f}, {ad('recsys','no_gate'):+.2f} pp), which shows that the gains are not a generic ensembling effect. A purely local gate fitted on each device in isolation changes accuracy by {ad('keyboard','local_gate'):+.2f}, {ad('health','local_gate'):+.2f} and {ad('recsys','local_gate'):+.2f} pp relative to the hierarchical gate, and a purely federated gate by {ad('keyboard','federated_gate'):+.2f}, {ad('health','federated_gate'):+.2f} and {ad('recsys','federated_gate'):+.2f} pp; a context-free gate (per-user constant weights) changes accuracy by {ad('keyboard','scalar_gate'):+.2f}, {ad('health','scalar_gate'):+.2f} and {ad('recsys','scalar_gate'):+.2f} pp. The federated stage is most valuable on the recommender workload, whose validation slices are smallest, which is exactly where a local gate overfits.",
 f"**Temporal meta-objective and meta-update.** Recency weighting of the query batches did not deliver the benefit we anticipated. Setting \u03ba = 0 (uniform query batches, i.e. first-order Per-FedAvg-style meta-learning inside CAMP-FL) changes accuracy by {-ad('keyboard','no_temporal'):+.2f}, {-ad('health','no_temporal'):+.2f} and {-ad('recsys','no_temporal'):+.2f} pp on keyboard, health and recommendation (positive values favour \u03ba = 0). Recency weighting therefore slightly hurts the keyboard workload, where the population expert dominates and down-weighting older text reduces the effective training data, and is neutral elsewhere. The \u03ba = 0 variant of CAMP-FL reaches {f(np.mean([ab[d]['no_temporal']['acc'] for d in DS]))}% accuracy averaged over workloads, slightly above the main configuration. Because \u03ba = 1 was fixed before the final runs, we report it as the main configuration and recommend treating \u03ba as a deployment parameter that should be set to 0 unless strong habit drift is expected. "
 + (f"Replacing the first-order meta-update with plain Reptile/FedAvg local SGD changes accuracy by {-ad('health','reptile_meta'):+.2f} (health) and {-ad('recsys','reptile_meta'):+.2f} pp (recommender), so the meta-learning objective provides a small benefit on these workloads, consistent with its role of producing an initialisation that adapts well (expert A is the dominant expert on health)." if 'reptile_meta' in ab['health'] else ''),
]
g = {ds: o[ds]['gate'] for ds in DS}
N['res_gate'] = [
 f"Fig. 5 shows how the gate distributes weight among the experts. On the keyboard workload, where population knowledge dominates, expert G receives {g['keyboard'][0]:.2f} of the weight on average and the deep-adaptation expert only {g['keyboard'][1]:.2f}. On health, where gait and phone placement are highly individual, the gate shifts weight towards the adapted experts (A: {g['health'][1]:.2f}, A₀: {g['health'][3]:.2f}) and away from G ({g['health'][0]:.2f}). On the recommender workload, weight is spread across experts (G {g['recsys'][0]:.2f}, A {g['recsys'][1]:.2f}, B {g['recsys'][2]:.2f}, A₀ {g['recsys'][3]:.2f}). The gate thus recovers, without any per-workload tuning, the qualitative choice that the per-workload winning baselines embody (largest weight on the population model for the keyboard, on strong adaptation for health and on head personalisation for recommendation), and it does so per user and per prediction.",
]
N['res_size'] = [
 "Fig. 6 splits users into terciles of training-set size and reports the accuracy difference between CAMP-FL and the strongest baseline of each workload. "
 + ' '.join(f"On the {TN[ds]} workload (versus {NAMES[gains[ds]['base']]}), the mean difference is {gains[ds]['mean'][0]:+.2f}, {gains[ds]['mean'][1]:+.2f} and {gains[ds]['mean'][2]:+.2f} pp (standard errors {gains[ds]['se'][0]:.2f}, {gains[ds]['se'][1]:.2f}, {gains[ds]['se'][2]:.2f}) for users with the least, intermediate and most data." for ds in DS)
 + " No consistent pattern emerges across workloads: on health CAMP-FL gains most for data-rich users, on the recommender it gains for data-poor users, and on the keyboard the small deficit relative to FedAvg is spread across all terciles. The parity of CAMP-FL with the per-workload winner is therefore not driven by one group of users, but the analysis also does not support a specific cold-start advantage.",
]
N['res_cost'] = [
 "Table 7 compares the communication and computation costs. CAMP-FL uploads exactly as many parameters per round as FedAvg, Per-FedAvg, pFedMe, Ditto and FedALA, and more than FedRep, which uploads only the representation. Its local computation per round is about 2.5 times that of FedAvg (two passes per first-order meta-step plus the head refresh), comparable to Per-FedAvg and Ditto and well below pFedMe. Deployment requires one-off adaptation (62 steps with the default *F* = 50) and the gate phases, all of which take seconds on a laptop CPU for the model sizes used here. Inference evaluates four forward passes of a small network; when the gate assigns negligible weight to an expert for a given user, that expert can be dropped to reduce inference cost.",
]
N['discussion'] = {
 '7.1 Why fusion of personalisation mechanisms works': [
  "The experiments confirm a premise that is easy to overlook when PFL methods are evaluated on a single benchmark family: the appropriate personalisation mechanism depends on the application. Language-like data (the keyboard) are dominated by shared structure, so the population model is best; sensor data (health) are dominated by individual physiology and device placement, so strong adaptation wins; preference data (recommendation) combine shared item semantics with individual taste and generosity, which a personal head captures. A practitioner who deploys one personalisation algorithm across keyboard, health and media apps must accept a poor choice on at least one of them. CAMP-FL turns this choice into a learned, local, per-prediction decision, so it is robust across application types without per-application algorithm selection.",
  "The hierarchical gate matters because the quantity being learned, *when to trust personal evidence*, is itself largely universal: a confident personal expert that disagrees with an uncertain population model should usually be trusted, whatever the user. Learning this rule across users and only refining it locally is designed to give data-poor users a reasonable fusion rule from the first day; the ablations confirm that a purely local gate is worse than the federated one on the recommender workload, where validation data per user are scarcest, although on that workload the federated gate alone was slightly better than the hierarchical version, suggesting that the personal refinement stage should be used conservatively.",
 ],
 '7.2 Practical implications for mobile applications': [
  "For **keyboards**, CAMP-FL can be layered on an existing federated language-model pipeline: the shared update and its uplink are unchanged, so existing secure-aggregation and differential-privacy machinery applies {cite:gboard,wei_dp}, while the personal head and gate add a few kilobytes of on-device state. For **health applications**, the gate’s strong preference for adapted experts suggests that per-user calibration is worth its cost, and the population expert provides a safe default for new users before enough labelled activity has been collected. For **recommenders**, time-of-day and day-of-week context entered the gate directly; richer contexts (location category, device state, session length) can be added without changing the federated protocol because the gate is local.",
 ],
 '7.3 Limitations and threats to validity': [
  "Several limitations should be acknowledged. (i) CAMP-FL did not achieve the highest mean accuracy on every workload: it matched the per-workload winners within a fraction of a percentage point rather than significantly exceeding them, and its advantage is in robustness across workloads, average rank and worst-user accuracy. (ii) The design of CAMP-FL was developed using a development seed on the same datasets; although that seed is excluded and all reported results use five fresh seeds, design choices may be mildly favourable to these workloads. Baselines, in contrast, had their main hyper-parameter tuned per workload, which partly offsets this effect. (iii) The models are deliberately small and the experiments are simulations on a CPU; on-device latency and energy were not measured on physical phones. (iv) The keyboard workload uses theatrical roles as proxies for typists and character-level rather than word-level prediction; the recommender uses rating thresholds as proxies for engagement. (v) The recency-weighted (temporal) meta-objective did not improve accuracy on these datasets and slightly reduced it on the keyboard workload; chronological drift in these datasets is modest, and datasets spanning months of real usage are needed to establish whether recency weighting helps under strong drift. (vi) Formal differential-privacy guarantees were not evaluated; although CAMP-FL’s uplink is identical to FedAvg’s during training, the additional gate-gradient phase would need to be included in a privacy accounting.",
 ],
}
N['conclusion'] = [
 "This paper introduced CAMP-FL, a personalised federated learning algorithm for context-aware mobile applications that combines a temporal first-order meta-learning objective, a persistent on-device personal head and a hierarchical, federated context-aware gate over four complementary experts. Raw data, personal heads and personal gates never leave the device, and the training-phase uplink is identical to FedAvg’s. On three public, naturally partitioned and chronologically split workloads representing mobile keyboards, smartphone health monitoring and recommendation, evaluated over five seeds against eight tuned baselines, CAMP-FL achieved the best average rank and the highest accuracy averaged over workloads, matched the best specialised method on each workload within a fraction of a percentage point, and gave strong worst-user accuracy. The key finding is that the best personalisation mechanism is application-dependent and that learning to fuse mechanisms per user and per prediction is a more robust strategy than choosing one.",
 "Future work will evaluate CAMP-FL with word-level keyboard models and long-term deployment data with stronger habit drift, integrate differentially private aggregation of both model and gate updates, measure latency and energy on physical devices, and extend the expert pool with mechanisms such as clustered models and hypernetwork-generated models {cite:cfl,pfedhn}.",
]
N['declarations'] = [
 "**Data availability.** All datasets are publicly available: Tiny Shakespeare (https://github.com/karpathy/char-rnn, data/tinyshakespeare/input.txt), WISDM v1.1 (Wireless Sensor Data Mining Lab, Fordham University; the copy used here was obtained from a public GitHub mirror, SHA-256 b3997f93\u2026fe1) and MovieTweetings (https://github.com/sidooms/MovieTweetings, snapshots/200K and latest). A download script with checksums and the preprocessing code reproduce every split exactly.",
 "**Code availability.** The implementation of CAMP-FL and all baselines, preprocessing and analysis scripts, and all per-seed result files are available at [GITHUB URL] and archived at Zenodo [ZENODO DOI].",
 "**Funding.** The authors did not receive support from any organisation for the submitted work.",
 "**Competing interests.** The authors have no competing interests to declare that are relevant to the content of this article.",
 "**Author contributions.** Kalpesh Popat: conceptualisation, methodology, software, investigation, formal analysis, writing \u2013 original draft. Divyakant Meva: validation, supervision, writing \u2013 review and editing. Both authors read and approved the final manuscript.",
]
json.dump(N, open('paper/narrative.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in N.items() if k in ('abstract_results',)}, ensure_ascii=False, indent=1))
print('best', best, 'avg_rank', {NAMES[m]: round(v, 2) for m, v in avg_rank.items()}, 'gap', gap, 'w10gap', w10gap)

# ---------------- differential-privacy study (recommender workload)
import os
if os.path.exists('results/dp_summary.json'):
    dp = json.load(open('results/dp_summary.json'))['recsys']
    sigs = sorted([k for k in dp if k != 'eps'], key=float)
    DPN = {'fedavg': 'FedAvg', 'fedavg_ft': 'FedAvg-FT', 'perfedavg': 'Per-FedAvg', 'pfedme': 'pFedMe', 'ditto': 'Ditto', 'fedrep': 'FedRep', 'fedala': 'FedALA', 'camp': 'CAMP-FL'}
    txt = []
    for sg in sigs:
        d = dp[sg]; ms = [m for m in DPN if m in d]
        rk = sorted(ms, key=lambda m: -d[m]['acc']); rw = sorted(ms, key=lambda m: -d[m]['worst10'])
        drop = {m: (d[m]['nodp'] - d[m]['acc']) * 100 for m in ms}
        txt.append(f"At noise multiplier σ = {float(sg):g} (ε ≈ {dp['eps'][sg]:.1f} at δ = 1/691), the most accurate methods are {DPN[rk[0]]} ({d[rk[0]]['acc']*100:.2f}%), {DPN[rk[1]]} ({d[rk[1]]['acc']*100:.2f}%) and {DPN[rk[2]]} ({d[rk[2]]['acc']*100:.2f}%); CAMP-FL reaches {d['camp']['acc']*100:.2f}% (rank {rk.index('camp') + 1} of {len(ms)}) and loses {drop['camp']:.2f} pp relative to its non-private accuracy, compared with {drop['fedavg']:.2f} pp for FedAvg and {drop['fedrep']:.2f} pp for FedRep. Its worst-10% accuracy is {d['camp']['worst10']*100:.2f}% (rank {rw.index('camp') + 1} of {len(ms)}).")
    N['res_dp'] = [
     "To quantify the cost of formal privacy protection, all methods were re-run on the recommender workload with user-level differential privacy in the style of DP-FedAvg {cite:wei_dp,gboard}: every uploaded update is clipped to L2 norm 1 and Gaussian noise with standard deviation σ/m is added to the average of the m sampled updates. CAMP-FL uses its purely local gate in this setting, so that every message it sends is covered by the noise. Privacy loss was computed with a Rényi-DP accountant for Poisson subsampling with rate m/N over all rounds; because clients are sampled without replacement at a fixed rate, these ε values are an approximation. The health workload, with only 36 users and 10 per round, could not be trained usefully under user-level DP at any noise level that gives a meaningful ε, so it is omitted. Table 8 reports the results.",
     ' '.join(txt),
     "Two conclusions follow. First, DP hurts the global model most: FedAvg becomes both less accurate and much less stable across seeds, whereas every method that keeps personal components on the device stays several points above it, because the noise affects only the shared part of the model. Second, CAMP-FL remains within half a percentage point of the most accurate method at both privacy levels and gives the best worst-10%-user accuracy at both, but it does not dominate on mean accuracy: at the strongest privacy level simpler personal-model methods (Ditto, FedALA, FedAvg-FT) are slightly more accurate. This boundary of the method is reported explicitly.",
    ]
    d1 = dp[sigs[-1]]; rk1 = sorted([m for m in DPN if m in d1], key=lambda m: -d1[m]['acc'])
    best_gap = max((max(dp[s][m]['acc'] for m in DPN if m in dp[s]) - dp[s]['camp']['acc']) * 100 for s in sigs)
    w10best = all(dp[s]['camp']['worst10'] >= max(dp[s][m]['worst10'] for m in DPN if m in dp[s]) for s in sigs)
    N['dp_abstract'] = (f"Under user-level differential privacy on the recommender (\u03b5 \u2248 {min(dp['eps'].values()):.1f}\u2013{max(dp['eps'].values()):.1f}), CAMP-FL stayed within {best_gap:.2f} points of the most accurate method" + (" and gave the best worst-10%-user accuracy at both privacy levels. " if w10best else ". "))
    json.dump(N, open('paper/narrative.json', 'w'), ensure_ascii=False, indent=1)

# ---------------- long-horizon extension (recsys_long, run on Kaggle GPUs)
if 'recsys_long' in out:
    L = out['recsys_long']; base_ms = [m for m in M if m != 'camp']
    bL = max(base_ms, key=lambda m: L[m]['acc']); bW = max(base_ms, key=lambda m: L[m]['worst10'])
    sigL = [NAMES[m] for m in base_ms if L[m]['p_holm'] < 0.05]
    aL = L['ablation']; adL = lambda k: (L['camp']['acc'] - aL[k]['acc']) * 100
    gL = L['gate']
    N['long_data'] = ("**Long-horizon recommender (extension).** To test the methods under genuine long-term habit drift, a fourth workload was built from the *latest* MovieTweetings release, which spans February 2013 to November 2021. Users with at least 100 ratings are retained (1,772 users); for each user the most recent 1,000 interactions are kept, and the median user history covers 4.1 years (interquartile range 2.4–5.9 years). Features, task (rating ≥ 8; 41.5% positive) and the chronological 60/15/25 split are as for the recommender workload, so the test period of each user lies years after the start of their training data. The federated configuration is 200 rounds with 100 clients per round; all other settings, the baseline tuning protocol (development seed 0) and the fixed CAMP-FL configuration are unchanged. These runs were executed on two NVIDIA T4 GPUs (Kaggle) with the same code.")
    N['res_long'] = [
     f"Table 9 reports the long-horizon benchmark. Here CAMP-FL is the most accurate method outright: {f(L['camp']['acc'])}% ± {f(L['camp']['acc_sd'])} mean per-user accuracy, versus {f(L[bL]['acc'])}% ± {f(L[bL]['acc_sd'])} for the strongest baseline, {NAMES[bL]} (+{(L['camp']['acc'] - L[bL]['acc']) * 100:.2f} pp), and {f(L['fedavg']['acc'])}% for FedAvg. CAMP-FL has the higher mean accuracy than every baseline in all five seeds, and the one-sided Wilcoxon signed-rank tests are significant after Holm correction against {len(sigL)} of the eight baselines (largest corrected p = {max(L[m]['p_holm'] for m in base_ms):.1e}). The advantage is larger for the worst-off users: the worst-10% accuracy of CAMP-FL is {f(L['camp']['worst10'])}%, {(L['camp']['worst10'] - L[bW]['worst10']) * 100:.2f} pp above the best baseline on this metric ({NAMES[bW]}).",
     f"The ablations explain the gain. No single expert reaches the fused model (expert B alone: {f(aL['expert_B']['acc'])}%, expert A₀ alone: {f(aL['expert_A0']['acc'])}%, expert A alone: {f(aL['expert_A']['acc'])}%), uniform fusion loses {adL('no_gate'):.2f} pp, and removing the personal-head expert loses {adL('no_personal_head'):.2f} pp. Unlike the short-horizon workloads, the gate spreads its weight across three experts (A {gL[1]:.2f}, B {gL[2]:.2f}, A₀ {gL[3]:.2f}, G {gL[0]:.2f}): when a user’s history spans several years, no single degree of personalisation is right for all of their future interactions, which is precisely the situation that per-prediction fusion is designed for. Recency weighting of the meta-objective remains essentially neutral even under multi-year drift (κ = 0: {f(aL['no_temporal']['acc'])}%, a difference of {adL('no_temporal'):+.2f} pp), so the benefit on this workload comes from the gate and the expert pool rather than from the temporal meta-objective.",
    ]
    dpa = json.load(open('results/dp_summary.json'))
    if 'recsys_long' in dpa:
        dL = dpa['recsys_long']; sgs = sorted([k for k in dL if k != 'eps'], key=float); txt = []
        for sg in sgs:
            d = dL[sg]; ms = [m for m in DPN if m in d]
            rk = sorted(ms, key=lambda m: -d[m]['acc']); rw = sorted(ms, key=lambda m: -d[m]['worst10'])
            txt.append(f"at σ = {float(sg):g} (ε ≈ {dL['eps'][sg]:.1f}) CAMP-FL reaches {f(d['camp']['acc'])}% (rank {rk.index('camp') + 1} of {len(ms)}; best baseline {DPN[[m for m in rk if m != 'camp'][0]]} {f(d[[m for m in rk if m != 'camp'][0]]['acc'])}%) and the best worst-10% accuracy is {'CAMP-FL' if rw[0] == 'camp' else DPN[rw[0]]}’s ({f(d[rw[0]]['worst10'])}%)")
        dS = dpa['recsys']
        lossL = [(dL[s]['camp']['nodp'] - dL[s]['camp']['acc']) * 100 for s in sgs]; lossS = [(dS[s]['camp']['nodp'] - dS[s]['camp']['acc']) * 100 for s in sgs]
        N['res_long'].append("Under user-level differential privacy on the long-horizon workload (Table 10), " + '; '.join(txt) + f". The larger population roughly halves the accuracy cost of DP relative to the short-horizon recommender: CAMP-FL loses {lossL[0]:.2f} and {lossL[1]:.2f} pp at \u03c3 = 1 and 2, compared with {lossS[0]:.2f} and {lossS[1]:.2f} pp on the short-horizon recommender.")
    kb = dpa.get('keyboard')
    if kb:
        N['res_dp'].append(f"The same DP protocol was also applied to the keyboard workload (ε ≈ {kb['eps']['2.0']:.1f}–{kb['eps']['1.0']:.1f}). With 99 users, 10 per round and a 124,497-parameter model, the per-coordinate noise overwhelmed the clipped updates and training diverged for every method at both noise levels (test accuracy 0% for all eight methods and all five seeds); a control run with σ = 0.1 trained normally, confirming that this is a property of user-level DP at this population size rather than an implementation fault. As for the health workload, meaningful user-level DP for the keyboard requires far larger client populations, as in production keyboard deployments {{cite:gboard}}.")
    # abstract / conclusion / limitation updates
    N['abstract_long'] = (f"On the long-horizon recommender, CAMP-FL was the most accurate method ({f(L['camp']['acc'])}% versus {f(L[bL]['acc'])}% for {NAMES[bL]}; significant against all baselines) with a {(L['camp']['worst10'] - L[bW]['worst10']) * 100:.1f}-point higher worst-10%-user accuracy. ")
    N['conclusion'][0] = N['conclusion'][0].replace("The key finding is", f"On a fourth, long-horizon recommender workload with multi-year user histories, CAMP-FL was the most accurate of all nine methods in every seed (+{(L['camp']['acc'] - L[bL]['acc']) * 100:.2f} pp over {NAMES[bL]}) and improved worst-user accuracy by {(L['camp']['worst10'] - L[bW]['worst10']) * 100:.2f} pp. The key finding is")
    lim = N['discussion']['7.3 Limitations and threats to validity']
    lim[0] = lim[0].replace("(i) CAMP-FL did not achieve the highest mean accuracy on every workload: it matched the per-workload winners within a fraction of a percentage point rather than significantly exceeding them, and its advantage is in robustness across workloads, average rank and worst-user accuracy.",
        "(i) On the three short-horizon workloads CAMP-FL did not achieve the highest mean accuracy: it matched the per-workload winners within a fraction of a percentage point, and its advantage there is robustness, average rank and worst-user accuracy; a clear accuracy advantage was observed only on the long-horizon recommender.")
    lim[0] = lim[0].replace("(v) The recency-weighted (temporal) meta-objective did not improve accuracy on these datasets and slightly reduced it on the keyboard workload; chronological drift in these datasets is modest, and datasets spanning months of real usage are needed to establish whether recency weighting helps under strong drift.",
        "(v) The recency-weighted (temporal) meta-objective did not improve accuracy on any workload, including the long-horizon recommender with multi-year drift, and slightly reduced it on the keyboard workload; the drift-related gains came from the gate and expert pool instead.")
    lim[0] = lim[0].replace("(vi) The differential-privacy study covers only the recommender workload and uses CAMP-FL’s local gate; the federated gate phase would need to be included in a privacy accounting before it is used under DP, and the keyboard and long-horizon recommender DP experiments are left to future work.",
        "(vi) User-level DP could be evaluated meaningfully only on the two recommender workloads; with 36 (health) and 99 (keyboard) users training diverged for all methods. The DP runs use CAMP-FL’s local gate; the federated gate phase would need to be included in the privacy accounting before it is used under DP.")
    json.dump(N, open('paper/narrative.json', 'w'), ensure_ascii=False, indent=1)

if 'recsys_long' in out:
    dpa = json.load(open('results/dp_summary.json')); gaps = []; wb = True
    for ds_ in ('recsys', 'recsys_long'):
        for s in [k for k in dpa[ds_] if k != 'eps']:
            d = dpa[ds_][s]; ms = [m for m in d]
            gaps.append((max(d[m]['acc'] for m in ms) - d['camp']['acc']) * 100)
            wb = wb and d['camp']['worst10'] >= max(d[m]['worst10'] for m in ms)
    eps_all = [v for ds_ in ('recsys', 'recsys_long') for v in dpa[ds_]['eps'].values()]
    N['dp_abstract'] = (f"Under user-level differential privacy on both recommenders (\u03b5 \u2248 {min(eps_all):.1f}\u2013{max(eps_all):.1f}), CAMP-FL stayed within {max(gaps):.2f} points of the most accurate method" + (" and gave the best worst-10%-user accuracy in all four settings. " if wb else ". "))
    json.dump(N, open('paper/narrative.json', 'w'), ensure_ascii=False, indent=1)
