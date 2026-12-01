# Accuracy Without Reliability

Code for the paper **"Accuracy Without Reliability: Uncertainty Quantification and Data Leakage in Multimodal Autism MRI Classification"** ([Author Name], submitted).

The repository is a leakage-free benchmark for autism classification on ABIDE I (871 participants, 20 sites) using resting-state functional connectivity (fMRI) and FreeSurfer morphometry (sMRI). It contains:

- five classifiers (linear SVM, MLP, AE-FCN, population GCN, EV-GCN), evaluated with 10-fold and leave-one-site-out (LOSO) validation;
- controlled data-leakage experiments (feature selection, ComBat with diagnosis, tuning on the test fold), including a sample-size and a single-site analysis;
- a site-dependence audit, which decodes the acquisition site from model representations;
- four uncertainty-quantification methods on fused inputs (temperature scaling, deep ensemble, trusted multi-view classification, uncertainty-aware fusion);
- calibration, selective-prediction and site-robustness metrics, plus the empirical checks of the paper's theoretical results.

All experiments use the real ABIDE I data; nothing is simulated.

## Leakage rules applied in every fold

- Imputation, scaling, feature selection and ComBat are fitted on the training participants only.
- ComBat protects age and sex, but **not** diagnosis. For a held-out site, the site parameters are estimated from that site's own images, without labels.
- Early stopping and all calibration parameters use data from the training sites only (inner leave-sites-out splits for calibration).
- Leakage is introduced only in the explicitly labelled leakage conditions (`--leaks`).

## Installation

```bash
git clone https://github.com/<user>/abide-reliability-benchmark.git
cd abide-reliability-benchmark
pip install -r requirements.txt   # install PyTorch for your CUDA version from pytorch.org
```

## Data

The ABIDE data are **not** included. The scripts download them from the public ABIDE Preprocessed Connectomes Project (PCP) bucket; no login is needed. Please follow the [ABIDE data usage terms](http://fcon_1000.projects.nitrc.org/indi/abide/) and cite ABIDE and the PCP.

```bash
python setup_phenotypes.py   # phenotypic file + labels for the 871 subjects
python prepare_data.py       # CC200/AAL connectivity (CPAC, no filtering, no GSR) + FreeSurfer 5.1 features
```

The subject list (`phenotypic/phenotypic_image_quality/subject_IDs.txt`) is the commonly used set of 871 quality-checked ABIDE I participants.

## Reproducing the paper

Everything in one go (resumable; finished runs are skipped):

```bash
reproduce_all.bat        # Windows
bash reproduce_all.sh    # Linux / macOS
```

Or step by step:

```bash
python benchmark/loso_benchmark.py --smoke    # 2-minute test of the whole pipeline
python benchmark/loso_benchmark.py            # main grid (seed 0)
# leakage, uncertainty, sample-size, seed and atlas runs: see reproduce_all.sh
python benchmark/analyze_results.py           # tables + figures
python benchmark/fig_theory.py                # theory-vs-observed figure
python paper/supplementary/make_supplementary.py --analysis benchmark/results/analysis
```

Each run writes `benchmark/results/<run>/predictions.csv` (per-subject probabilities) and one row of `benchmark/results/summary.csv`. The analysis writes to `benchmark/results/analysis/`.

| Paper | Output file |
|---|---|
| Fig. 2 (theory vs. observed) | `fig10_theory_vs_observed.pdf`, `table_theory.csv` |
| Fig. 3 (10-fold vs. LOSO) | `fig1_kfold_vs_loso.pdf` |
| Fig. 4 (accuracy per held-out site) | `fig3_per_site_accuracy.pdf` |
| Fig. 5 (leakage vs. sample size) | `fig9_sample_size.pdf` |
| Fig. 6 (site probe) | `fig2_site_probe.pdf` |
| Fig. 7 (uncertainty quantification) | `fig8_stage3.pdf` |
| Fig. 8 (confidence vs. accuracy across sites) | `fig6_site_confidence.pdf` |
| Table 1 (baselines) | `table_main.csv`, `table_main_seeds.csv` |
| Table 2 (leakage conditions) | `table_leakage.csv` |
| Table 3 (sample size × leakage) | `table_sample_size.csv` |
| Table 4 (uncertainty quantification) | `table_stage3.csv` |
| Table 5 (CC200 vs. AAL) | `table_atlas_compare.csv` |
| Supplementary Figs. S1–S3 | `fig4_reliability.pdf`, `fig5_risk_coverage.pdf`, `fig7_leakage.pdf` |

## Repository layout

```
setup_phenotypes.py          step 1: phenotypes and labels
prepare_data.py              step 2: download and build fMRI / sMRI features
benchmark/
  loso_benchmark.py          all models, protocols, leakage conditions and UQ methods
  analyze_results.py         tables and figures
  fig_theory.py              empirical check of the theoretical results
paper/supplementary/
  make_supplementary.py      builds the supplementary tables from the analysis output
  supplementary_template.tex
reproduce_all.bat / .sh      full pipeline
```

## Compute

The paper used one NVIDIA GeForce GTX 1050 (4 GB). The full set of 592 runs takes several days on that GPU. The SVM runs work on the CPU, and PyTorch is not needed for them.

## Citation

```bibtex
@article{author2026accuracy,
  title   = {Accuracy Without Reliability: Uncertainty Quantification and Data Leakage in Multimodal Autism MRI Classification},
  author  = {[Author Name]},
  journal = {[Journal]},
  year    = {2026}
}
```

## License

MIT (see `LICENSE`). The ABIDE data are subject to their own terms of use.
