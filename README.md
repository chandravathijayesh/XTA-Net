# XTA-Net: Explainable Multi-Task Temporal Attention Network for Cross-Hospital Early Warning of Sepsis and Acute Respiratory Failure

This repository contains the code for the paper:

> Saravanan K, Chandravathi C. *XTA-Net: An Explainable Multi-Task Temporal Attention Network for Cross-Hospital Early Warning of Sepsis and Acute Respiratory Failure.* Submitted to the Journal of Healthcare Informatics Research.

XTA-Net predicts sepsis and acute respiratory failure (ARF) hourly from ICU data using a learned feature gate, a GRU encoder and multi-head temporal attention. It is trained on Hospital A of the PhysioNet/Computing in Cardiology Challenge 2019 data and evaluated on Hospital B without using any Hospital B data in training. The code also trains seven baseline models, an optional stacked model (XTA-Stack), ablations, and a sensitivity analysis of the ARF definition, and produces all tables and figures of the paper.

## Data

The data are the public training set of the PhysioNet/Computing in Cardiology Challenge 2019:
https://physionet.org/content/challenge-2019/1.0.0/

The data are not included in this repository. `data_preparation.py` downloads them from PhysioNet's open-access storage and combines all patient files into one file, `sepsis_2019.csv.gz`. Please follow the licence and citation terms on the PhysioNet page.

## How to run (Google Colab, recommended)

1. Open a new Colab notebook and choose **Runtime → Change runtime type → T4 GPU**.
2. Upload `data_preparation.py` and `xta_net_analysis.py` (folder icon on the left).
3. Run the data preparation (about 5–10 minutes):
   ```
   !python data_preparation.py
   ```
4. In `xta_net_analysis.py`, set the data path near the top:
   ```
   DATA = "sepsis_2019.csv.gz"
   ```
   (If you keep the file on Google Drive, use `DATA = "/content/drive/MyDrive/sepsis_2019.csv.gz"`.)
5. Run the analysis (about 90–110 minutes on a T4 GPU):
   ```
   %run xta_net_analysis.py
   ```

All tables (CSV) and figures (PNG, 300 dpi) are written to the folder `XTA_Net_Results_v3` and packed into `XTA_Net_Results_v3.zip`.

## Running locally

```
pip install -r requirements.txt
python data_preparation.py
python xta_net_analysis.py
```
A CUDA GPU is strongly recommended. The analysis script uses `IPython.display`, so it is easiest to run inside Jupyter or Colab.

## Software used for the paper

Python 3.13.16, PyTorch 2.14.1, scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.6.0, NumPy 2.4.6, pandas 2.2.3; NVIDIA Tesla T4 GPU (Google Colab).

## Contact

Corresponding author: Chandravathi C (chandravathi.jayesh@gmail.com)
