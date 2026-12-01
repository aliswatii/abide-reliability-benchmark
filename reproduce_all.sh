#!/usr/bin/env bash
# Reproduces every result of the paper on the real ABIDE I data (Linux/macOS).
# Finished runs are skipped, so it is safe to stop and start again.
set -euo pipefail
cd "$(dirname "$0")"

echo "=== [0] Data ==="
python setup_phenotypes.py
python prepare_data.py
echo "=== [1] Baselines: 5 classifiers x 3 inputs x ComBat x phenotypes x 2 protocols (seed 0) ==="
python benchmark/loso_benchmark.py
echo "=== [2] Leakage conditions (full sample) ==="
python benchmark/loso_benchmark.py --methods svm mlp gcn --modalities fmri --combat on --phe without --leaks sel fs combat tune all
echo "=== [3] Uncertainty quantification on fused inputs (seed 0) ==="
python benchmark/loso_benchmark.py --methods tmc uaf mlp_ts ens --modalities fusion --combat on off --phe without
echo "=== [4] Sample size x leakage, and single site (NYU) ==="
python benchmark/loso_benchmark.py --methods svm mlp --modalities fmri --combat on --phe without --leaks none fs combat tune all --subsample 100 200 400 871 --reps 5 --no-probe
python benchmark/loso_benchmark.py --methods svm mlp --modalities fmri --combat on --phe without --leaks none fs combat tune all --sites NYU --reps 5 --no-probe
echo "=== [5] Seeds 1 and 2 ==="
python benchmark/loso_benchmark.py --methods svm mlp ae_fcn gcn ev_gcn --modalities fmri smri fusion --combat off on --phe without --seeds 1 2
python benchmark/loso_benchmark.py --methods tmc uaf mlp_ts ens --modalities fusion --combat on off --phe without --seeds 1 2
echo "=== [6] AAL atlas replication ==="
python benchmark/loso_benchmark.py --atlas AAL --methods svm mlp ae_fcn gcn ev_gcn --modalities fmri fusion --combat on --phe without
python benchmark/loso_benchmark.py --atlas AAL --methods ens mlp_ts --modalities fusion --combat on --phe without
echo "=== [7] Tables and figures ==="
python benchmark/analyze_results.py
python benchmark/fig_theory.py
python paper/supplementary/make_supplementary.py --analysis benchmark/results/analysis

echo "Done. Tables and figures: benchmark/results/analysis"
