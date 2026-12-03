import os, sys, glob, subprocess
import pandas as pd

RAW_DIR = "sepsis_raw"
OUT_FILE = "sepsis_2019.csv.gz"

if not glob.glob(f"{RAW_DIR}/**/*.psv", recursive=True):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "awscli"], check=True)
    subprocess.run(["aws", "s3", "sync", "--no-sign-request", "--only-show-errors",
                    "s3://physionet-open/challenge-2019/1.0.0/training/", RAW_DIR], check=True)

files = sorted(glob.glob(f"{RAW_DIR}/**/*.psv", recursive=True))
print("PSV files found:", len(files))
frames = [pd.read_csv(f, sep="|").assign(Patient_ID=os.path.basename(f)[:-4],
                                         Hospital="A" if "training_setA" in f else "B") for f in files]
df = pd.concat(frames, ignore_index=True)
df.to_csv(OUT_FILE, index=False, compression="gzip")
print("Saved", OUT_FILE, "| rows:", df.shape[0], "| patients:", df["Patient_ID"].nunique())
