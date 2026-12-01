"""
Step 2: download and build the ABIDE I features for the 871 quality-checked subjects.

Downloads from the public ABIDE Preprocessed (PCP) S3 bucket, no login needed:
  fMRI : ROI time series (CPAC pipeline, no filtering, no global signal regression)
         for the AAL (116 ROIs) and CC200 (200 ROIs) atlases, then computes
         Pearson connectivity matrices (one .mat file per subject).
  sMRI : FreeSurfer 5.1 stats (aseg + left/right aparc) and builds one feature table.

Run from the repository root:
    python prepare_data.py              (everything)
    python prepare_data.py --fmri-only
    python prepare_data.py --smri-only

Safe to stop and re-run: files already downloaded are skipped.
Needs only numpy, scipy, pandas (no nilearn).
"""
import argparse
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parent
S3 = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs"
PIPELINE, STRATEGY = "cpac", "nofilt_noglobal"
ATLASES = {"AAL": ("rois_aal", 116), "CC200": ("rois_cc200", 200)}
FS_FILES = ["aseg.stats", "lh.aparc.stats", "rh.aparc.stats"]
WORKERS = 8


# ----------------------------------------------------------------- helpers
def download(url: str, dest: Path, retries: int = 3) -> str:
    """Return 'ok', 'cached' or an error message."""
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.replace(dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return f"not on server ({e.code})"
            err = str(e)
        except Exception as e:  # network hiccup
            err = str(e)
        time.sleep(2 * (attempt + 1))
    if tmp.exists():
        tmp.unlink()
    return f"failed: {err}"


def load_subjects():
    ids_file = ROOT / "phenotypic/phenotypic_image_quality/subject_IDs.txt"
    csv_file = ROOT / "phenotypic/Phenotypic_V1_0b_preprocessed1.csv"
    if not ids_file.exists() or not csv_file.exists():
        sys.exit("phenotypic/ files not found: run  python setup_phenotypes.py  first.")
    ids = [int(x) for x in ids_file.read_text().split()]
    pheno = pd.read_csv(csv_file)
    file_id = dict(zip(pheno.SUB_ID.astype(int), pheno.FILE_ID.astype(str)))
    missing = [i for i in ids if file_id.get(i, "no_filename") == "no_filename"]
    if missing:
        print(f"WARNING: {len(missing)} subjects have no FILE_ID in the CSV: {missing[:10]}")
    return [(i, file_id[i]) for i in ids if i not in missing]


def run_parallel(jobs, label):
    """jobs: list of (url, dest). Prints a progress line and returns failures."""
    fails, done = [], 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(download, u, d): (u, d) for u, d in jobs}
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res not in ("ok", "cached"):
                fails.append((futs[fut][1].name, res))
            if done % 50 == 0 or done == len(jobs):
                print(f"  {label}: {done}/{len(jobs)} ({len(fails)} problems)", flush=True)
    return fails


# -------------------------------------------------------------------- fMRI
def connectivity(ts: np.ndarray) -> np.ndarray:
    """Pearson correlation between ROI time series (time x ROI).
    ROIs with zero variance (outside the field of view) get 0 connectivity."""
    sd = ts.std(axis=0)
    bad = sd < 1e-8
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(ts, rowvar=False)
    c[bad, :] = 0.0
    c[:, bad] = 0.0
    c = np.nan_to_num(c)
    np.fill_diagonal(c, 1.0)
    return c, int(bad.sum())


def prepare_fmri(subjects):
    report = []
    for atlas, (deriv, n_roi) in ATLASES.items():
        print(f"\n[fMRI] {atlas}: downloading ROI time series")
        ts_dir = ROOT / f"fMRI/data/{atlas}/timeseries"
        jobs = [(f"{S3}/{PIPELINE}/{STRATEGY}/{deriv}/{fid}_{deriv}.1D",
                 ts_dir / f"{fid}_{deriv}.1D") for _, fid in subjects]
        fails = run_parallel(jobs, atlas)

        print(f"[fMRI] {atlas}: computing connectivity matrices")
        out_dir = ROOT / f"fMRI/data/{atlas}/original"
        out_dir.mkdir(parents=True, exist_ok=True)
        n_ok, empty_roi = 0, []
        for sid, fid in subjects:
            f = ts_dir / f"{fid}_{deriv}.1D"
            if not f.exists():
                continue
            ts = np.loadtxt(f, comments="#")
            if ts.ndim != 2 or ts.shape[1] != n_roi:
                fails.append((f.name, f"unexpected shape {ts.shape}"))
                continue
            c, n_bad = connectivity(ts)
            if n_bad:
                empty_roi.append((sid, n_bad))
            sio.savemat(out_dir / f"{sid}.mat", {"connectivity": c})
            n_ok += 1
        report.append(f"{atlas}: {n_ok}/{len(subjects)} subjects, "
                      f"{len(empty_roi)} with empty ROIs, {len(fails)} problems")
        if fails:
            pd.DataFrame(fails, columns=["file", "problem"]).to_csv(
                ROOT / f"fMRI/data/{atlas}/download_problems.csv", index=False)
    return report


# -------------------------------------------------------------------- sMRI
def parse_stats(path: Path, prefix: str) -> dict:
    """Parse a FreeSurfer .stats file into {feature_name: value}."""
    feats, cols = {}, None
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("# Measure"):
            # "# Measure EstimatedTotalIntraCranialVol, eTIV, Estimated..., 1.5e6, mm^3"
            parts = [p.strip() for p in line[len("# Measure"):].split(",")]
            if len(parts) >= 4:
                try:
                    feats[f"{prefix}measure_{parts[1]}"] = float(parts[3])
                except ValueError:
                    pass
        elif line.startswith("# ColHeaders"):
            cols = line.split()[2:]
        elif not line.startswith("#") and line.strip() and cols:
            vals = line.split()
            row = dict(zip(cols, vals))
            name = row.get("StructName")
            if name is None:
                continue
            for col, v in row.items():
                if col in ("StructName", "Index", "SegId"):
                    continue
                try:
                    feats[f"{prefix}{name}_{col}"] = float(v)
                except ValueError:
                    pass
    return feats


def prepare_smri(subjects):
    print("\n[sMRI] downloading FreeSurfer stats")
    fs_dir = ROOT / "sMRI/data/freesurfer_stats"
    jobs = [(f"{S3}/freesurfer/5.1/{fid}/stats/{fn}", fs_dir / fid / "stats" / fn)
            for _, fid in subjects for fn in FS_FILES]
    fails = run_parallel(jobs, "FreeSurfer")

    print("[sMRI] building feature table")
    rows = []
    for sid, fid in subjects:
        d = fs_dir / fid / "stats"
        if not all((d / fn).exists() for fn in FS_FILES):
            continue
        feats = {"SUB_ID": sid, "FILE_ID": fid}
        feats.update(parse_stats(d / "aseg.stats", "aseg_"))
        feats.update(parse_stats(d / "lh.aparc.stats", "lh_"))
        feats.update(parse_stats(d / "rh.aparc.stats", "rh_"))
        rows.append(feats)
    if not rows:
        return ["sMRI: no subjects parsed"]
    df = pd.DataFrame(rows).set_index("SUB_ID")
    # keep only features present for >= 95% of subjects
    keep = df.columns[df.notna().mean() >= 0.95]
    df = df[keep]
    out = ROOT / "sMRI/data/sMRI_features.csv"
    df.to_csv(out)
    if fails:
        pd.DataFrame(fails, columns=["file", "problem"]).to_csv(
            ROOT / "sMRI/data/download_problems.csv", index=False)
    return [f"sMRI: {len(df)}/{len(subjects)} subjects, {df.shape[1]-1} features "
            f"-> {out.relative_to(ROOT)}"]


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmri-only", action="store_true")
    ap.add_argument("--smri-only", action="store_true")
    a = ap.parse_args()

    subjects = load_subjects()
    print(f"{len(subjects)} subjects to prepare")
    report = []
    if not a.smri_only:
        report += prepare_fmri(subjects)
    if not a.fmri_only:
        report += prepare_smri(subjects)
    print("\n================ SUMMARY ================")
    for r in report:
        print(" ", r)
    print("Problems (if any) are listed in download_problems.csv next to each dataset.")
