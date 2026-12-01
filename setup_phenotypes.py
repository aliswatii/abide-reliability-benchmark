"""
Step 1: get the ABIDE I phenotypic file and build the label file for the 871 subjects.

Downloads Phenotypic_V1_0b_preprocessed1.csv from the public ABIDE Preprocessed (PCP)
bucket (no login needed) and writes, for the subject list in
phenotypic/phenotypic_image_quality/subject_IDs.txt:

  phenotypic/Phenotypic_V1_0b_preprocessed1.csv
  phenotypic/phenotypic_image_quality/ABIDE_label_871.mat
      'label' is a 2 x 871 one-hot matrix: row 0 = ASD (DX_GROUP 1), row 1 = control.

Run from the repository root:
    python setup_phenotypes.py
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parent
URL = ("https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/"
       "Phenotypic_V1_0b_preprocessed1.csv")
PHE = ROOT / "phenotypic/Phenotypic_V1_0b_preprocessed1.csv"
QC = ROOT / "phenotypic/phenotypic_image_quality"


def main():
    ids_file = QC / "subject_IDs.txt"
    if not ids_file.exists():
        sys.exit(f"Subject list not found: {ids_file}")
    ids = [int(x) for x in ids_file.read_text().split()]

    if not PHE.exists():
        print(f"Downloading {URL}")
        PHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            PHE.write_bytes(r.read())

    ph = pd.read_csv(PHE).set_index("SUB_ID")
    missing = [i for i in ids if i not in ph.index]
    if missing:
        sys.exit(f"{len(missing)} subject IDs are not in the phenotypic file, e.g. {missing[:5]}")
    asd = (ph.loc[ids, "DX_GROUP"].values == 1).astype(float)
    label = np.vstack([asd, 1 - asd])
    sio.savemat(QC / "ABIDE_label_871.mat", {"label": label})
    print(f"{len(ids)} subjects: {int(asd.sum())} ASD, {int(len(ids) - asd.sum())} controls, "
          f"{ph.loc[ids, 'SITE_ID'].nunique()} sites")
    print("wrote", QC / "ABIDE_label_871.mat")


if __name__ == "__main__":
    main()
