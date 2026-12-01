@echo off
rem Reproduces every result of the paper on the real ABIDE I data (Windows).
rem Finished runs are skipped, so it is safe to stop and start again.
rem Several days on a single consumer GPU (GTX 1050); the SVM runs need no GPU.
cd /d "%~dp0"

echo === [0] Data ===
python setup_phenotypes.py || goto :fail
python prepare_data.py || goto :fail

echo === [1] Baselines: 5 classifiers x 3 inputs x ComBat x phenotypes x 2 protocols (seed 0) ===
python benchmark\loso_benchmark.py || goto :fail

echo === [2] Leakage conditions (full sample) ===
python benchmark\loso_benchmark.py --methods svm mlp gcn --modalities fmri --combat on --phe without --leaks sel fs combat tune all || goto :fail

echo === [3] Uncertainty quantification on fused inputs (seed 0) ===
python benchmark\loso_benchmark.py --methods tmc uaf mlp_ts ens --modalities fusion --combat on off --phe without || goto :fail

echo === [4] Sample size x leakage, and single site (NYU) ===
python benchmark\loso_benchmark.py --methods svm mlp --modalities fmri --combat on --phe without --leaks none fs combat tune all --subsample 100 200 400 871 --reps 5 --no-probe || goto :fail
python benchmark\loso_benchmark.py --methods svm mlp --modalities fmri --combat on --phe without --leaks none fs combat tune all --sites NYU --reps 5 --no-probe || goto :fail

echo === [5] Seeds 1 and 2 ===
python benchmark\loso_benchmark.py --methods svm mlp ae_fcn gcn ev_gcn --modalities fmri smri fusion --combat off on --phe without --seeds 1 2 || goto :fail
python benchmark\loso_benchmark.py --methods tmc uaf mlp_ts ens --modalities fusion --combat on off --phe without --seeds 1 2 || goto :fail

echo === [6] AAL atlas replication ===
python benchmark\loso_benchmark.py --atlas AAL --methods svm mlp ae_fcn gcn ev_gcn --modalities fmri fusion --combat on --phe without || goto :fail
python benchmark\loso_benchmark.py --atlas AAL --methods ens mlp_ts --modalities fusion --combat on --phe without || goto :fail

echo === [7] Tables and figures ===
python benchmark\analyze_results.py || goto :fail
python benchmark\fig_theory.py || goto :fail
python paper\supplementary\make_supplementary.py --analysis benchmark\results\analysis || goto :fail

echo.
echo Done. Tables and figures: benchmark\results\analysis
goto :eof

:fail
echo.
echo A step failed; see the error above.
exit /b 1
