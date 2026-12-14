#!/usr/bin/env bash
# Full reproduction of the paper's experiments (CPU is sufficient; ~6-8 h on 2 cores, much faster on a GPU).
set -e
bash scripts/download_data.sh
python prep.py keyboard health recsys
python run_benchmark.py --datasets health recsys keyboard          # tuning on seed 0 + seeds 1-5, all methods
python run_benchmark.py --datasets recsys --dp-only --sigmas 1.0 2.0  # differential-privacy study
python analyze.py && python figs.py && python dp_analysis.py
