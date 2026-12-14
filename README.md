# CAMP-FL — Context-Aware Meta-Personalised Federated Learning

Code, data pipeline and raw results for the paper

> K. Popat and D. Meva, *Context-Aware Meta-Personalised Federated Learning with Gated Expert Fusion for Privacy-Preserving Mobile Keyboards, Health Monitoring and Recommendation* (under review).

CAMP-FL personalises on-device models for mobile keyboards, health apps and recommenders without raw data leaving the device. It combines
1. a first-order meta-learned shared initialisation (recency-weighted query batches, parameter `kappa`),
2. a persistent personal output head that is never uploaded, and
3. a hierarchical context-aware gate that fuses four experts (population model, shallow and deep fast-adapted models, personal-head model). The gate is learned federatedly and refined on each device with cross-validated shrinkage.

During training CAMP-FL uploads exactly the same parameters as FedAvg.

## Repository layout

| File | Purpose |
|---|---|
| `prep.py` | Builds the federated datasets (natural user partitions, chronological 60/15/25 train/validation/test splits) |
| `fl.py` | JAX implementation of CAMP-FL and the eight baselines (Local-only, FedAvg, FedAvg-FT, Per-FedAvg, pFedMe, Ditto, FedRep, FedALA), plus optional user-level DP (`dp_clip`, `dp_sigma`) |
| `run_benchmark.py` | End-to-end runner: baseline tuning on development seed 0, final seeds 1–5, ablation, DP study (resumable) |
| `jobs_tune.py`, `launch_final.py` | The job lists used for the paper's runs |
| `analyze.py` | Tables, Wilcoxon signed-rank tests with Holm correction → `results/summary.json` |
| `figs.py`, `fig_arch.py` | Figures 1–6 |
| `dp_eps.py`, `dp_analysis.py` | Privacy accounting (RDP) and DP results |
| `paper/` | Scripts that generate the manuscript tables/text from the result files |
| `results/` | `all_results.zip`: one JSON per run (per-user test accuracy, top-3, macro-F1, ablations, gate weights) and Kaggle logs; unzip before analysis |
| `figures/` | Figures used in the paper |
| `kaggle/` | Kaggle GPU notebook used for the long-horizon recommender and keyboard DP runs (logs in `results/log_*.txt`) |
| `scripts/download_data.sh` | Downloads the public datasets (checksums in `data/SHA256SUMS.txt`) |

## Datasets (all public)

| Workload | Source | Users |
|---|---|---|
| Keyboard (next character) | Tiny Shakespeare, one user per speaking role | 99 |
| Health (activity recognition) | WISDM v1.1 smartphone accelerometer | 36 |
| Recommender (like prediction) | MovieTweetings, 200K snapshot | 691 |
| Recommender, long horizon (extension) | MovieTweetings, latest (2013–2021), users with ≥ 100 ratings | 1,772 |

## Quick start

```bash
pip install -r requirements.txt            # use "jax[cpu]" or "jax[cuda12]"
bash scripts/download_data.sh
python prep.py keyboard health recsys       # add recsys_long for the long-horizon benchmark
python fl.py health camp 1                  # one run: dataset, method, seed [key=value ...]
python fl.py health fedavg 1 dp_clip=1.0 dp_sigma=1.0   # same with user-level DP
bash scripts/run_all.sh                     # everything in the paper
```

Additional ablation used in the paper: `python fl.py <dataset> camp <seed> meta=reptile kappa=0.0 ablate=0`.

## Running the extension experiments on Kaggle (GPU)

1. Create a Kaggle notebook. Under Settings, turn **Internet on** and choose a **GPU** accelerator.
2. Run the following cells:
```bash
!git clone https://github.com/<user>/<repo>.git camp-fl
%cd camp-fl
!pip install -q -U "jax[cuda12]" scipy matplotlib dp-accounting
!bash scripts/download_data.sh
!python prep.py keyboard health recsys recsys_long
!python run_benchmark.py --datasets recsys_long --sigmas 1.0 2.0
!python run_benchmark.py --datasets keyboard --dp-only --sigmas 1.0 2.0
!zip -qr results_kaggle.zip results
```
3. Download `results_kaggle.zip` from the notebook's output panel.

The runner skips runs whose result file already exists, so an interrupted session can be resumed by running the same cell again.

## Reproducibility notes
- Every run is seeded. Seed 0 was used for hyper-parameter tuning and method development and is excluded from all reported numbers; seeds 1–5 are reported.
- CPU results were produced with JAX 0.12.1 on two CPU cores. GPU runs can differ in the last decimal places because of floating-point non-determinism.

## License
MIT — see `LICENSE`. If you use this code, please cite the paper (see `CITATION.cff`).
