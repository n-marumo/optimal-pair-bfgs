"""Download the LIBSVM data sets into data/."""

import subprocess

from problems.logistic import DATA_DIR, DATASETS

URL = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/"
VEHICLE_FILES = ("acoustic_scale.bz2", "seismic_scale.bz2", "combined_scale.bz2")

if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    for name in DATASETS.values():
        if not (DATA_DIR / name).exists():
            print("download", name)
            subprocess.run(["curl", "-fsS", "-o", DATA_DIR / name,
                            URL + ("vehicle/" if name in VEHICLE_FILES else "") + name], check=True)
