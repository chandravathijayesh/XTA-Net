import os, time, copy, random, shutil, zipfile, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch, torch.nn as nn, torch.nn.functional as F
import xgboost as xgb, lightgbm as lgb
from IPython.display import display
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")

DATA = "/content/drive/MyDrive/sepsis_2019.csv.gz"
OUT = "XTA_Net_Results_v3"
SEED, L, EPOCHS, PATIENCE, BS, N_EPOCH, N_BASE, N_BOOT = 42, 12, 15, 4, 1024, 240000, 300000, 200
SEEDS = [42, 7, 2026, 123, 999]
POS_FRAC, LR_MAX, WD, DROP = 0.2, 1e-3, 1e-3, 0.3
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)
sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10})
TITLE = "XTA-Net: An Explainable Temporal Attention Network for Cross-Hospital Early Warning of Sepsis and Acute Respiratory Failure"
print(TITLE, "| device:", DEV)

def save_table(t, name):
    t.to_csv(f"{OUT}/{name}.csv", index=False)
    print("\n" + name)
    display(t)

def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    plt.show()

if DATA.startswith("/content/drive") and not os.path.exists(DATA):
    from google.colab import drive
    drive.mount("/content/drive", force_remount=True)
df = pd.read_csv(DATA).sort_values(["Patient_ID", "ICULOS"]).reset_index(drop=True)

VIT = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LAB = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
CLIN = VIT + LAB
DEMO = ["Age", "Gender", "HospAdmTime"]

grp = df.groupby("Patient_ID", sort=False)
df["t"] = grp.cumcount()
low_o2 = (df["O2Sat"] < 90) & (grp["O2Sat"].shift(1) < 90)
hypercap = (df["PaCO2"] > 50) & (df["pH"] < 7.35)
high_fio2 = df["FiO2"] >= 0.5
df["RF_now"] = (low_o2 | hypercap | high_fio2).astype(np.int8)
df["rf_onset"] = df["Patient_ID"].map(df[df["RF_now"] == 1].groupby("Patient_ID")["t"].min())
on = df["rf_onset"]
df["RF_label"] = (on.notna() & (df["t"] >= on - 6) & (df["t"] <= on - 1)).astype(np.int8)
df["RF_mask"] = (on.isna() | (df["t"] <= on - 1)).astype(np.int8)

pid = df["Patient_ID"].values
hosp = df["Hospital"].values
t_arr = df["t"].values
ys = df["SepsisLabel"].values.astype(np.float32)
yr = df["RF_label"].values.astype(np.float32)
mr = df["RF_mask"].values.astype(np.int8)
rfon = df["rf_onset"].values

sep_first = df["Patient_ID"].map(df[df["SepsisLabel"] == 1].groupby("Patient_ID")["t"].min()).values
is_sep = ~np.isnan(sep_first)
dts = t_arr - (sep_first + 6)
U1 = np.full(len(df), -0.05)
U0 = np.zeros(len(df))
d_ = dts[is_sep]
U1[is_sep] = np.where(d_ <= -12, np.maximum(d_ / 6 + 2, -0.05), np.where(d_ <= -6, d_ / 6 + 2, np.where(d_ <= 3, -d_ / 9 + 1 / 3, 0.0)))
U0[is_sep] = np.where(d_ <= -6, 0.0, np.where(d_ <= 3, -2 * d_ / 9 - 4 / 3, 0.0))
UBEST = np.zeros(len(df), bool)
UBEST[is_sep] = (d_ >= -12) & (d_ <= 3)

def utility(I, p, thr):
    yh = p >= thr
    obs = np.where(yh, U1[I], U0[I]).sum()
    best = np.where(UBEST[I], U1[I], U0[I]).sum()
    ina = U0[I].sum()
    return (obs - ina) / (best - ina)

pa = df.loc[df["Hospital"] == "A", "Patient_ID"].unique()
pb = df.loc[df["Hospital"] == "B", "Patient_ID"].unique()
rng.shuffle(pa); rng.shuffle(pb)
na, nb = len(pa), len(pb)
role = pd.Series("", index=np.concatenate([pa, pb]))
role[pa[:int(0.7 * na)]] = "Train (A)"
role[pa[int(0.7 * na):int(0.8 * na)]] = "Validation (A)"
role[pa[int(0.8 * na):]] = "Internal test (A)"
role[pb[:int(0.3 * nb)]] = "Unlabelled adaptation (B)"
role[pb[int(0.3 * nb):]] = "External test (B)"
split = df["Patient_ID"].map(role).values
I_tr, I_va, I_teA = [np.where(split == s)[0] for s in ["Train (A)", "Validation (A)", "Internal test (A)"]]
I_Ba, I_Bt = [np.where(split == s)[0] for s in ["Unlabelled adaptation (B)", "External test (B)"]]
SETS = {"val": I_va, "A": I_teA, "B": I_Bt}

obs = df[LAB].notna().values.astype(np.float32)
ff = df.groupby("Patient_ID", sort=False)[CLIN].ffill()
ff = ff.fillna(ff.iloc[I_tr].median()).fillna(0)
mu, sd = ff.iloc[I_tr].mean(), ff.iloc[I_tr].std().replace(0, 1).fillna(1)
Zc = np.nan_to_num(((ff - mu) / sd).clip(-6, 6).values.astype(np.float32))
dem = pd.DataFrame({"Age": df["Age"], "Gender": df["Gender"], "HospAdmTime": df["HospAdmTime"].fillna(df["HospAdmTime"].iloc[I_tr].median()).clip(-500, 50)})
dem = ((dem - dem.iloc[I_tr].mean()) / dem.iloc[I_tr].std().replace(0, 1)).values.astype(np.float32)
icu = np.log1p(df["ICULOS"].values)
icu = ((icu - icu[I_tr].mean()) / icu[I_tr].std()).astype(np.float32)[:, None]
XF = np.hstack([Zc, obs, dem, icu]).astype(np.float32)
X = np.ascontiguousarray(XF[:, :-1])
FNAMES = CLIN + ["Measured_" + c for c in LAB] + DEMO
NC = len(CLIN)
del ff, Zc
OFF = np.arange(L - 1, -1, -1)

def gather(idx, A=None):
    A = X if A is None else A
    st = idx - t_arr[idx]
    return A[np.maximum(idx[:, None] - OFF[None, :], st[:, None])]

def tab(idx, bs=150000):
    out = []
    for i in range(0, len(idx), bs):
        w = gather(idx[i:i + bs])
        z = w[:, :, :NC]
        out.append(np.concatenate([z[:, -1], z.mean(1), z.min(1), z.max(1), z[:, -1] - z[:, 0], w[:, -1, NC:]], 1))
    return np.vstack(out).astype(np.float32)

def task_keep(task, I):
    return np.ones(len(I), bool) if task == "Sepsis" else mr[I] == 1

YLAB = {"Sepsis": ys, "ARF": yr}

pt = df.groupby("Patient_ID", sort=False).agg(H=("Hospital", "first"), LOS=("ICULOS", "max"), Age=("Age", "first"), Male=("Gender", "first"), Sep=("SepsisLabel", "max"), On=("rf_onset", "first"))
rows = []
for h in ["A", "B"]:
    q, r = pt[pt["H"] == h], df[df["Hospital"] == h]
    rows.append({"Hospital": h, "Patients": len(q), "Patient-hours": len(r), "Median ICU stay (h)": q["LOS"].median(), "Age, mean (SD)": f"{q['Age'].mean():.1f} ({q['Age'].std():.1f})", "Male (%)": round(100 * q["Male"].mean(), 1), "Sepsis patients, n (%)": f"{int(q['Sep'].sum())} ({100 * q['Sep'].mean():.1f})", "ARF patients (onset ≥ 1 h), n (%)": f"{int((q['On'] >= 1).sum())} ({100 * (q['On'] >= 1).mean():.1f})", "ARF at admission (excluded from ARF task), n": int((q["On"] == 0).sum()), "Sepsis-positive hours (%)": round(100 * r["SepsisLabel"].mean(), 2)})
save_table(pd.DataFrame(rows), "Table_01_Dataset_Characteristics")

miss = pd.DataFrame({"Feature": CLIN, "Missing in A (%)": (100 * df.loc[df["Hospital"] == "A", CLIN].isna().mean()).round(1).values, "Missing in B (%)": (100 * df.loc[df["Hospital"] == "B", CLIN].isna().mean()).round(1).values})
miss["Difference B − A (pp)"] = (miss["Missing in B (%)"] - miss["Missing in A (%)"]).round(1)
miss = miss.sort_values("Missing in A (%)").reset_index(drop=True)
save_table(miss, "Table_02_Missingness_by_Hospital")

shift = []
for c in CLIN + ["Age"]:
    a, b = df.loc[df["Hospital"] == "A", c].dropna(), df.loc[df["Hospital"] == "B", c].dropna()
    psd = np.sqrt((a.var() + b.var()) / 2) if len(a) > 1 and len(b) > 1 else np.nan
    shift.append({"Feature": c, "Mean A": round(a.mean(), 2), "SD A": round(a.std(), 2), "Mean B": round(b.mean(), 2), "SD B": round(b.std(), 2), "SMD (B − A)": round((b.mean() - a.mean()) / psd, 3) if psd and psd > 0 else np.nan})
shift = pd.DataFrame(shift).sort_values("SMD (B − A)", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
save_table(shift, "Table_03_Covariate_Shift_A_vs_B")

lab_rows = []
for h in ["A", "B"]:
    r = df[df["Hospital"] == h]
    lab_rows.append({"Hospital": h, "Hours meeting SpO2 < 90% for 2 h": int((low_o2 & (df["Hospital"] == h)).sum()), "Hours meeting PaCO2 > 50 & pH < 7.35": int((hypercap & (df["Hospital"] == h)).sum()), "Hours meeting FiO2 ≥ 0.5": int((high_fio2 & (df["Hospital"] == h)).sum()), "ARF-eligible hours (pre-onset)": int(r["RF_mask"].sum()), "ARF-positive hours (6 h window)": int(r["RF_label"].sum()), "ARF-positive rate among eligible (%)": round(100 * r.loc[r["RF_mask"] == 1, "RF_label"].mean(), 2), "Sepsis-positive hours": int(r["SepsisLabel"].sum())})
save_table(pd.DataFrame(lab_rows), "Table_04_Label_Construction")

sp_rows = []
for s in ["Train (A)", "Validation (A)", "Internal test (A)", "Unlabelled adaptation (B)", "External test (B)"]:
    I = np.where(split == s)[0]
    k = mr[I] == 1
    sp_rows.append({"Partition": s, "Patients": len(np.unique(pid[I])), "Patient-hours": len(I), "Sepsis-positive hours": int(ys[I].sum()), "Sepsis prevalence (%)": round(100 * ys[I].mean(), 2), "ARF-eligible hours": int(k.sum()), "ARF-positive hours": int(yr[I][k].sum()), "ARF prevalence (%)": round(100 * yr[I][k].mean(), 2), "Labels used": "Training" if s == "Train (A)" else ("Model selection, stacking, thresholds" if s == "Validation (A)" else ("None (features only; used only by the domain-alignment ablation)" if s == "Unlabelled adaptation (B)" else "Evaluation only"))})
save_table(pd.DataFrame(sp_rows), "Table_05_Data_Partitions")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
pp = pd.DataFrame({"Hospital": ["A", "B"], "Sepsis patients (%)": [100 * pt.loc[pt["H"] == h, "Sep"].mean() for h in "AB"], "ARF patients (%)": [100 * (pt.loc[pt["H"] == h, "On"] >= 1).mean() for h in "AB"]}).melt("Hospital", var_name="Outcome", value_name="Percent")
sns.barplot(data=pp, x="Outcome", y="Percent", hue="Hospital", ax=ax[0], palette="Set2")
ax[0].set_title("(a) Patient-level outcome prevalence")
for c in ax[0].containers: ax[0].bar_label(c, fmt="%.1f", fontsize=8)
hh = pd.DataFrame({"Hospital": ["A", "B"], "Sepsis-positive hours (%)": [100 * df.loc[df["Hospital"] == h, "SepsisLabel"].mean() for h in "AB"], "ARF-positive eligible hours (%)": [100 * df.loc[(df["Hospital"] == h) & (df["RF_mask"] == 1), "RF_label"].mean() for h in "AB"]}).melt("Hospital", var_name="Outcome", value_name="Percent")
sns.barplot(data=hh, x="Outcome", y="Percent", hue="Hospital", ax=ax[1], palette="Set2")
ax[1].set_title("(b) Hour-level label prevalence")
for c in ax[1].containers: ax[1].bar_label(c, fmt="%.2f", fontsize=8)
save_fig("Figure_01_Outcome_Prevalence")

m2 = miss.melt("Feature", value_vars=["Missing in A (%)", "Missing in B (%)"], var_name="Hospital", value_name="Missing (%)")
plt.figure(figsize=(12, 4.5))
sns.barplot(data=m2, x="Feature", y="Missing (%)", hue="Hospital", palette="Set2")
plt.xticks(rotation=75); plt.title("Hourly missingness of clinical variables by hospital")
save_fig("Figure_02_Missingness_by_Hospital")

s3 = shift.dropna().head(20)
plt.figure(figsize=(8, 6))
sns.barplot(data=s3, y="Feature", x="SMD (B − A)", color="#4C72B0")
plt.axvline(0.1, ls="--", c="r"); plt.axvline(-0.1, ls="--", c="r")
plt.title("Covariate shift between hospitals (top-20 |SMD|; dashed = ±0.1)")
save_fig("Figure_03_Covariate_Shift")

def sample_rows(I, n, pos_frac, y):
    p, q = I[y[I] == 1], I[y[I] == 0]
    k = min(int(n * pos_frac), max(len(p) * 20, 1))
    return np.concatenate([rng.choice(p, k, replace=len(p) < k), rng.choice(q, min(n - k, len(q)), replace=False)])

BASE_CFG = {
    "Logistic Regression": ("L2, C = 0.5, lbfgs, max_iter = 300, standardised inputs", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.5))),
    "Gaussian Naive Bayes": ("default var_smoothing = 1e-9", lambda: GaussianNB()),
    "Decision Tree": ("max_depth = 10, min_samples_leaf = 50", lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, random_state=SEED)),
    "Random Forest": ("100 trees, max_depth = 16, min_samples_leaf = 5, max_features = sqrt", lambda: RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
    "Extra Trees": ("200 trees, max_depth = 18, min_samples_leaf = 5", lambda: ExtraTreesClassifier(n_estimators=200, max_depth=18, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
    "XGBoost": ("400 rounds, depth 7, lr 0.05, subsample 0.8, colsample 0.7, hist", lambda: xgb.XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, tree_method="hist", device=DEV, eval_metric="logloss", random_state=SEED, verbosity=0)),
    "LightGBM": ("500 rounds, 63 leaves, lr 0.05, bagging 0.8, feature_fraction 0.7", lambda: lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=SEED, verbose=-1)),
}

print("Building window features for baselines ...")
TAB = {s: tab(I) for s, I in SETS.items()}
preds = {"Sepsis": {}, "ARF": {}}
cost = []
for task in ["Sepsis", "ARF"]:
    y = YLAB[task]
    pool = I_tr if task == "Sepsis" else I_tr[mr[I_tr] == 1]
    Itrain = sample_rows(pool, N_BASE, 0.2, y)
    Xt, yt = tab(Itrain), y[Itrain]
    for name, (_, make) in BASE_CFG.items():
        mdl = make()
        t0 = time.time(); mdl.fit(Xt, yt); tf = time.time() - t0
        preds[task][name] = {}
        t0 = time.time()
        for s, I in SETS.items():
            preds[task][name][s] = mdl.predict_proba(TAB[s][task_keep(task, I)])[:, 1]
        ti = time.time() - t0
        cost.append({"Task": task, "Model": name, "Training time (s)": round(tf, 1), "Inference time per 1,000 patient-hours (ms)": round(1000 * ti / sum(task_keep(task, I).sum() for I in SETS.values()) * 1000, 2)})
        print(f"{task:7s} {name:22s} validation AUROC = {roc_auc_score(y[SETS['val']][task_keep(task, SETS['val'])], preds[task][name]['val']):.4f}")
    del Xt

class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None

class XTANet(nn.Module):
    def __init__(s, f, d=96, heads=4, use_att=True, use_gate=True):
        super().__init__()
        s.gate = nn.Sequential(nn.Linear(f, f), nn.Sigmoid()) if use_gate else None
        s.inp = nn.Linear(f, d)
        s.pos = nn.Parameter(torch.zeros(1, L, d))
        s.gru = nn.GRU(d, d, batch_first=True)
        s.norm = nn.LayerNorm(d)
        s.att = nn.MultiheadAttention(d, heads, batch_first=True, dropout=0.1) if use_att else None
        s.shared = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(DROP))
        s.head_s, s.head_r = nn.Linear(d, 1), nn.Linear(d, 1)
        s.dom = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
        s.logv = nn.Parameter(torch.zeros(2))
    def forward(s, x, lam=0.0):
        g = s.gate(x) if s.gate is not None else torch.ones_like(x)
        h, _ = s.gru(s.inp(x * g) + s.pos)
        h = s.norm(h)
        if s.att is not None:
            c, w = s.att(h[:, -1:], h, h, need_weights=True, average_attn_weights=True)
            c, w = c[:, 0], w[:, 0]
        else:
            c, w = h.mean(1), torch.full(h.shape[:2], 1.0 / h.shape[1], device=h.device)
        z = s.shared(torch.cat([h[:, -1], c], 1))
        return s.head_s(z)[:, 0], s.head_r(z)[:, 0], s.dom(GRL.apply(z, lam))[:, 0], w, z

pos_tr = (ys[I_tr] == 1) | ((yr[I_tr] == 1) & (mr[I_tr] == 1))
p0 = pos_tr.mean()
W_TR = np.where(pos_tr, POS_FRAC * (1 - p0) / ((1 - POS_FRAC) * p0), 1.0)
W_TR = W_TR / W_TR.sum()

@torch.no_grad()
def predict(m, I, bs=4096, extra=False):
    m.eval()
    ps, pr, ws, zs = [], [], [], []
    for i in range(0, len(I), bs):
        s, r, _, w, z = m(torch.from_numpy(gather(I[i:i + bs], m.A)).to(DEV))
        ps.append(torch.sigmoid(s).cpu().numpy()); pr.append(torch.sigmoid(r).cpu().numpy())
        if extra:
            ws.append(w.cpu().numpy()); zs.append(z.cpu().numpy())
    out = (np.concatenate(ps), np.concatenate(pr))
    return out + (np.concatenate(ws), np.concatenate(zs)) if extra else out

def train_xta(label, seed=SEED, use_att=True, use_gate=True, lam_max=0.0, tasks=(1, 1), with_icu=False, yr_=None, mr_=None, w_=None):
    yr_ = yr if yr_ is None else yr_
    mr_ = mr if mr_ is None else mr_
    w_ = W_TR if w_ is None else w_
    torch.manual_seed(seed); np.random.seed(seed)
    r_ = np.random.default_rng(seed)
    A = XF if with_icu else X
    m = XTANet(A.shape[1], use_att=use_att, use_gate=use_gate).to(DEV)
    m.A = A
    opt = torch.optim.AdamW(m.parameters(), lr=LR_MAX / 2, weight_decay=WD)
    nb = N_EPOCH // BS
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR_MAX, total_steps=EPOCHS * nb)
    hist, best, best_state, best_ep, step, wait = [], -1, None, 0, 0, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        m.train()
        idx = r_.choice(I_tr, N_EPOCH, p=w_)
        tl = 0.0
        for b in range(nb):
            bi = idx[b * BS:(b + 1) * BS]
            xb = torch.from_numpy(gather(bi, A)).to(DEV)
            sy, ry = torch.from_numpy(ys[bi]).to(DEV), torch.from_numpy(yr_[bi]).to(DEV)
            rm = torch.from_numpy(mr_[bi].astype(np.float32)).to(DEV)
            lam = lam_max * (2 / (1 + np.exp(-10 * step / (EPOCHS * nb))) - 1)
            ls, lr_, ld, _, _ = m(xb, lam)
            lv = m.logv.clamp(-2, 2)
            loss = 0.0
            if tasks[0]:
                loss = loss + torch.exp(-lv[0]) * F.binary_cross_entropy_with_logits(ls, sy) + lv[0]
            if tasks[1]:
                lrr = (F.binary_cross_entropy_with_logits(lr_, ry, reduction="none") * rm).sum() / rm.sum().clamp(min=1)
                loss = loss + torch.exp(-lv[1]) * lrr + lv[1]
            if lam_max > 0:
                _, _, ldb, _, _ = m(torch.from_numpy(gather(r_.choice(I_Ba, BS), A)).to(DEV), lam)
                loss = loss + F.binary_cross_entropy_with_logits(torch.cat([ld, ldb]), torch.cat([torch.zeros_like(ld), torch.ones_like(ldb)]))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            step += 1; tl += loss.item()
        ps, pr = predict(m, I_va)
        k = mr_[I_va] == 1
        a_s, a_r = roc_auc_score(ys[I_va], ps), roc_auc_score(yr_[I_va][k], pr[k])
        score = (tasks[0] * a_s + tasks[1] * a_r) / sum(tasks)
        hist.append({"Epoch": ep + 1, "Training loss": tl / nb, "Validation AUROC (Sepsis)": a_s, "Validation AUROC (ARF)": a_r})
        print(f"{label:34s} seed {seed:4d} epoch {ep + 1:2d}: loss {tl / nb:.4f} | val AUROC sepsis {a_s:.4f} ARF {a_r:.4f}")
        if score > best:
            best, best_state, best_ep, wait = score, copy.deepcopy(m.state_dict()), ep + 1, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    m.load_state_dict(best_state)
    return m, pd.DataFrame(hist), time.time() - t0, best_ep

VARIANTS = {"XTA-Net (proposed)": {}, "w/o temporal attention": {"use_att": False}, "w/o feature gate": {"use_gate": False}, "+ domain-adversarial alignment": {"lam_max": 0.3}, "Single-task (sepsis only)": {"tasks": (1, 0)}, "Single-task (ARF only)": {"tasks": (0, 1)}, "+ ICU length-of-stay input": {"with_icu": True}}
abl_raw, models, ENS, TTS = [], {}, {"Sepsis": [], "ARF": []}, []
for vname, kw in VARIANTS.items():
    for seed in SEEDS:
        m, hist, ttime, bep = train_xta(vname, seed=seed, **kw)
        out = {s: predict(m, I) for s, I in SETS.items()}
        tasks = kw.get("tasks", (1, 1))
        row = {"Variant": vname, "Seed": seed, "Best epoch": bep}
        for ti, task in enumerate(["Sepsis", "ARF"]):
            keepB = task_keep(task, SETS["B"])
            if tasks[ti]:
                yB, pB = YLAB[task][SETS["B"]][keepB], out["B"][ti][keepB]
                row[f"{task} AUROC (B)"], row[f"{task} AUPRC (B)"] = roc_auc_score(yB, pB), average_precision_score(yB, pB)
            else:
                row[f"{task} AUROC (B)"], row[f"{task} AUPRC (B)"] = np.nan, np.nan
        abl_raw.append(row)
        if vname == "XTA-Net (proposed)":
            TTS.append(ttime)
            for ti, task in enumerate(["Sepsis", "ARF"]):
                ENS[task].append({s: out[s][ti][task_keep(task, I)] for s, I in SETS.items()})
            if seed == SEED:
                HIST, BEST_EP = hist, bep
        if seed == SEED:
            models[vname] = m
        else:
            del m
for task in ["Sepsis", "ARF"]:
    preds[task]["XTA-Net"] = {s: np.mean([e[s] for e in ENS[task]], axis=0) for s in SETS}
    for k_, e in enumerate(ENS[task]):
        print(f"{task} seed {SEEDS[k_]} external AUROC = {roc_auc_score(YLAB[task][SETS['B']][task_keep(task, SETS['B'])], e['B']):.4f}")
    print(f"{task} {len(SEEDS)}-seed ensemble external AUROC = {roc_auc_score(YLAB[task][SETS['B']][task_keep(task, SETS['B'])], preds[task]['XTA-Net']['B']):.4f}")
TT_FULL = float(np.sum(TTS))
t0 = time.time(); predict(models["XTA-Net (proposed)"], I_Bt); ti_full = (time.time() - t0) * len(SEEDS)
abl_raw = pd.DataFrame(abl_raw)

def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

TREES = ["Random Forest", "Extra Trees", "XGBoost", "LightGBM"]
coef_rows = []
for task in ["Sepsis", "ARF"]:
    yv = YLAB[task][SETS["val"]][task_keep(task, SETS["val"])]
    Zs = {s: np.column_stack([lg(preds[task]["XTA-Net"][s])] + [lg(preds[task][t][s]) for t in TREES]) for s in SETS}
    st = LogisticRegression(C=1.0, max_iter=1000).fit(Zs["val"], yv)
    preds[task]["XTA-Stack"] = {s: st.predict_proba(Zs[s])[:, 1] for s in SETS}
    coef_rows.append({"Task": task, "Intercept": round(float(st.intercept_[0]), 4), **{f"β ({n})": round(float(c), 4) for n, c in zip(["XTA-Net"] + TREES, st.coef_[0])}})
    print(f"{task}: XTA-Stack coefficients", coef_rows[-1])
pd.DataFrame(coef_rows).to_csv(f"{OUT}/XTA_Stack_Coefficients.csv", index=False)
display(pd.DataFrame(coef_rows))

for task in ["Sepsis", "ARF"]:
    cost.append({"Task": task, "Model": f"XTA-Net ({len(SEEDS)}-seed ensemble)", "Training time (s)": round(TT_FULL, 1), "Inference time per 1,000 patient-hours (ms)": round(1000 * ti_full / len(I_Bt) * 1000, 2)})
    tb = [c for c in cost if c["Task"] == task and c["Model"] in TREES]
    cost.append({"Task": task, "Model": "XTA-Stack (XTA-Net + 4 tree ensembles)", "Training time (s)": round(TT_FULL + sum(c["Training time (s)"] for c in tb), 1), "Inference time per 1,000 patient-hours (ms)": round(1000 * ti_full / len(I_Bt) * 1000 + sum(c["Inference time per 1,000 patient-hours (ms)"] for c in tb), 2)})

NPAR = sum(p.numel() for p in models["XTA-Net (proposed)"].parameters())
arch = pd.DataFrame([
    ("Input", f"12-h window × {X.shape[1]} features (34 standardised variables, 26 measurement indicators, 3 demographics); ICU length of stay excluded"),
    ("Feature gate", f"Linear({X.shape[1]}→{X.shape[1]}) + sigmoid, applied element-wise per hour"),
    ("Temporal encoder", "Linear projection to 96-d + learned positional embedding + GRU(96) + LayerNorm"),
    ("Temporal attention", "4-head attention; query = current hour, keys/values = 12-h history"),
    ("Shared representation", f"Concat(current state, attention context) → Linear(192→96) + GELU + Dropout {DROP}"),
    ("Task heads", "Sepsis head and ARF head, Linear(96→1) each; ARF loss masked after ARF onset"),
    ("Multi-task weighting", "Learned homoscedastic-uncertainty weights (log-variance per task, clamped to [−2, 2])"),
    ("Cross-hospital alignment", "Not used in the proposed model (no Hospital-B data in training); tested only as an ablation (gradient reversal, λ ramped 0 → 0.3)"),
    ("Optimisation", f"AdamW (wd {WD}), OneCycle max lr {LR_MAX}, batch {BS}, ≤ {EPOCHS} epochs × {N_EPOCH:,} sampled hours, {int(POS_FRAC * 100)}% positive sampling, gradient clip 1.0"),
    ("Model selection", f"Best mean validation AUROC (Hospital A), early stopping patience {PATIENCE}; selected epoch {BEST_EP} (seed {SEED})"),
    ("Seeds and ensembling", f"{len(SEEDS)} random seeds per configuration ({', '.join(map(str, SEEDS))}); reported XTA-Net = mean probability of the {len(SEEDS)} seed models"),
    ("XTA-Stack", "Logistic-regression stacking of the logits of XTA-Net and four tree ensembles (Random Forest, Extra Trees, XGBoost, LightGBM), fitted on Hospital-A validation patients"),
    ("Trainable parameters", f"{NPAR:,}"),
], columns=["Component", "Specification"])
save_table(arch, "Table_06_XTA_Net_Architecture")
save_table(pd.DataFrame([{"Model": k, "Input": f"12-h window summary (last, mean, min, max, change) of 34 variables + measurement indicators + demographics = {TAB['val'].shape[1]} features", "Hyperparameters": v[0], "Training rows per task": f"{N_BASE:,} (20% positive)"} for k, v in BASE_CFG.items()]), "Table_07_Baseline_Configurations")

def best_thr(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / (pr + rc + 1e-12)
    return th[np.nanargmax(f[:-1])]

def spec_thr(y, p, spec=0.95):
    return np.quantile(p[y == 0], spec)

def util_thr(p):
    I = SETS["val"]
    cands = np.unique(np.quantile(p, np.linspace(0.70, 0.9995, 150)))
    return cands[np.argmax([utility(I, p, c) for c in cands])]

def sens_at_spec(y, p, spec=0.95):
    f_, t_, _ = roc_curve(y, p)
    return t_[f_ <= 1 - spec].max()

def metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p), "Sens@95%Spec": sens_at_spec(y, p), "Accuracy": accuracy_score(y, yh), "Precision": precision_score(y, yh, zero_division=0), "Recall": recall_score(y, yh), "Specificity": tn / (tn + fp), "F1-score": f1_score(y, yh), "MCC": matthews_corrcoef(y, yh), "Brier": brier_score_loss(y, p)}

MODELS = ["XTA-Stack", "XTA-Net"] + list(BASE_CFG)
THR, THR95, THRU, YT = {}, {}, {}, {}
for task in ["Sepsis", "ARF"]:
    YT[task] = {s: YLAB[task][I][task_keep(task, I)] for s, I in SETS.items()}
    THR[task] = {mn: best_thr(YT[task]["val"], preds[task][mn]["val"]) for mn in MODELS}
    THR95[task] = {mn: spec_thr(YT[task]["val"], preds[task][mn]["val"]) for mn in MODELS}
THRU = {mn: util_thr(preds["Sepsis"][mn]["val"]) for mn in MODELS}

def result_table(task, s):
    r = []
    for mn in MODELS:
        row = {"Model": mn, **{k: round(v, 4) for k, v in metrics(YT[task][s], preds[task][mn][s], THR[task][mn]).items()}}
        if task == "Sepsis":
            row["Utility"] = round(utility(SETS[s], preds[task][mn][s], THRU[mn]), 4)
        r.append(row)
    return pd.DataFrame(r).sort_values("AUROC", ascending=False).reset_index(drop=True)

R = {(task, s): result_table(task, s) for task in ["Sepsis", "ARF"] for s in ["A", "B"]}
save_table(R[("Sepsis", "B")], "Table_08_Sepsis_External_Test_Hospital_B")
save_table(R[("ARF", "B")], "Table_09_ARF_External_Test_Hospital_B")
save_table(R[("Sepsis", "A")], "Table_10_Sepsis_Internal_Test_Hospital_A")
save_table(R[("ARF", "A")], "Table_11_ARF_Internal_Test_Hospital_A")

gap = []
for task in ["Sepsis", "ARF"]:
    for mn in MODELS:
        a = R[(task, "A")].set_index("Model").loc[mn, "AUROC"]; b = R[(task, "B")].set_index("Model").loc[mn, "AUROC"]
        gap.append({"Task": task, "Model": mn, "Internal AUROC (A)": a, "External AUROC (B)": b, "Generalisation gap (A − B)": round(a - b, 4), "Relative drop (%)": round(100 * (a - b) / a, 2)})
gap = pd.DataFrame(gap)
save_table(gap, "Table_12_Internal_vs_External_Generalisation")

cols = ["Sepsis AUROC (B)", "Sepsis AUPRC (B)", "ARF AUROC (B)", "ARF AUPRC (B)"]
ag = abl_raw.groupby("Variant", sort=False)
abl = ag["Best epoch"].agg(lambda s: ", ".join(map(str, s))).to_frame("Selected epochs (per seed)").reset_index()
for c in cols:
    mu_, sd_ = ag[c].mean().values, ag[c].std().values
    abl[c + " mean ± SD"] = [("–" if np.isnan(a) else f"{a:.4f} ± {b:.4f}") for a, b in zip(mu_, sd_)]
save_table(abl, "Table_13_Ablation_Study")

boot = []
for task in ["Sepsis", "ARF"]:
    I = SETS["B"][task_keep(task, SETS["B"])]
    codes, uniq = pd.factorize(pid[I])
    G, y = len(uniq), YT[task]["B"]
    W = [np.bincount(rng.integers(0, G, G), minlength=G)[codes] for _ in range(N_BOOT)]
    def bm(p):
        return np.array([[roc_auc_score(y[w > 0], p[w > 0], sample_weight=w[w > 0]), average_precision_score(y[w > 0], p[w > 0], sample_weight=w[w > 0])] for w in W])
    BS_ = {mn: bm(preds[task][mn]["B"]) for mn in MODELS}
    for prop in ["XTA-Stack", "XTA-Net"]:
        for mn in [x for x in MODELS if x not in ("XTA-Stack", "XTA-Net")] + (["XTA-Net"] if prop == "XTA-Stack" else []):
            d = BS_[prop] - BS_[mn]
            pv = [min(1.0, 2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean())) for j in range(2)]
            boot.append({"Task": task, "Comparison": f"{prop} vs {mn}", "ΔAUROC (95% CI)": f"{d[:, 0].mean():.4f} ({np.percentile(d[:, 0], 2.5):.4f} to {np.percentile(d[:, 0], 97.5):.4f})", "p (AUROC)": "<0.005" if pv[0] < 0.005 else round(pv[0], 3), "ΔAUPRC (95% CI)": f"{d[:, 1].mean():.4f} ({np.percentile(d[:, 1], 2.5):.4f} to {np.percentile(d[:, 1], 97.5):.4f})", "p (AUPRC)": "<0.005" if pv[1] < 0.005 else round(pv[1], 3)})
    for mn in MODELS:
        boot.append({"Task": task, "Comparison": f"{mn} (point estimate, 95% CI)", "ΔAUROC (95% CI)": f"AUROC {roc_auc_score(y, preds[task][mn]['B']):.4f} ({np.percentile(BS_[mn][:, 0], 2.5):.4f}–{np.percentile(BS_[mn][:, 0], 97.5):.4f})", "p (AUROC)": "", "ΔAUPRC (95% CI)": f"AUPRC {average_precision_score(y, preds[task][mn]['B']):.4f} ({np.percentile(BS_[mn][:, 1], 2.5):.4f}–{np.percentile(BS_[mn][:, 1], 97.5):.4f})", "p (AUPRC)": ""})
save_table(pd.DataFrame(boot), "Table_14_Bootstrap_Significance")

def early_warning(task, prob, thr):
    I = SETS["B"][task_keep(task, SETS["B"])]
    d = pd.DataFrame({"pid": pid[I], "t": t_arr[I], "p": prob})
    if task == "Sepsis":
        onset = d[ys[I] == 1].groupby("pid")["t"].min() + 6
    else:
        onset = pd.Series(rfon[I], index=pid[I]).groupby(level=0).first().dropna()
        onset = onset[onset >= 1]
    d["on"] = d["pid"].map(onset)
    alarm = d[(d["p"] >= thr) & (d["on"].isna() | (d["t"] <= d["on"]))].groupby("pid")["t"].min()
    lead = (onset - alarm.reindex(onset.index)).dropna()
    neg = np.setdiff1d(d["pid"].unique(), onset.index)
    alarms_pd = 24 * (d["p"] >= thr).sum() / len(d)
    return lead, len(onset), np.isin(neg, alarm.index).mean(), d, onset, alarms_pd

BEST = {task: max(BASE_CFG, key=lambda mn: roc_auc_score(YT[task]["val"], preds[task][mn]["val"])) for task in ["Sepsis", "ARF"]}
EW_MODELS = {task: ["XTA-Stack", "XTA-Net", BEST[task]] for task in ["Sepsis", "ARF"]}
ew, LEADS = [], {}
for task in ["Sepsis", "ARF"]:
    for mn in EW_MODELS[task]:
        lead, n_ev, fa, _, _, apd = early_warning(task, preds[task][mn]["B"], THR95[task][mn])
        LEADS[(task, mn)] = lead
        ew.append({"Task": task, "Model": mn, "Operating point": "95% hourly specificity (validation)", "Event patients": n_ev, "Detected before onset (%)": round(100 * len(lead) / max(n_ev, 1), 1), "Detected ≥ 6 h before onset (%)": round(100 * (lead >= 6).sum() / max(n_ev, 1), 1), "Median lead time, h (IQR)": f"{lead.median():.0f} ({lead.quantile(0.25):.0f}–{lead.quantile(0.75):.0f})" if len(lead) else "–", "Patients without event alarmed (%)": round(100 * fa, 1), "Alarms per patient-day": round(apd, 2)})
save_table(pd.DataFrame(ew), "Table_15_Early_Warning_Performance")

def attribution(m, I, head):
    acc = np.zeros(m.A.shape[1])
    m.eval()
    with torch.backends.cudnn.flags(enabled=False):
        for i in range(0, len(I), 2048):
            xb = torch.from_numpy(gather(I[i:i + 2048], m.A)).to(DEV).requires_grad_(True)
            m(xb)[head].sum().backward()
            acc += (xb.grad * xb).abs().sum((0, 1)).detach().cpu().numpy()
    m.zero_grad()
    return acc / acc.sum()

mx = models["XTA-Net (proposed)"]
smp = rng.choice(I_Bt, min(30000, len(I_Bt)), replace=False)
ATT = {"Sepsis": attribution(mx, smp, 0), "ARF": attribution(mx, smp[mr[smp] == 1], 1)}
fi = []
for task in ["Sepsis", "ARF"]:
    o = np.argsort(-ATT[task])[:15]
    for r_, j in enumerate(o):
        fi.append({"Task": task, "Rank": r_ + 1, "Feature": FNAMES[j], "Normalised |gradient × input|": round(ATT[task][j], 4)})
fi = pd.DataFrame(fi)
save_table(fi.pivot(index="Rank", columns="Task", values=["Feature", "Normalised |gradient × input|"]).reset_index().set_axis(["Rank", "ARF feature", "Sepsis feature", "ARF importance", "Sepsis importance"], axis=1)[["Rank", "Sepsis feature", "Sepsis importance", "ARF feature", "ARF importance"]], "Table_16_Top_Feature_Attributions")

sub = []
pmeta = pt.reindex(pid)
for task in ["Sepsis", "ARF"]:
    I = SETS["B"][task_keep(task, SETS["B"])]
    y = YT[task]["B"]
    age, gen, los = df["Age"].values[I], df["Gender"].values[I], pmeta["LOS"].values[I]
    for mn in ["XTA-Stack", "XTA-Net"]:
        p = preds[task][mn]["B"]
        for gname, mask in [("Age < 65", age < 65), ("Age ≥ 65", age >= 65), ("Female", gen == 0), ("Male", gen == 1), ("ICU stay ≤ 48 h", los <= 48), ("ICU stay > 48 h", los > 48)]:
            if mask.sum() > 0 and len(np.unique(y[mask])) == 2:
                mt = metrics(y[mask], p[mask], THR95[task][mn])
                sub.append({"Task": task, "Model": mn, "Subgroup": gname, "Patient-hours": int(mask.sum()), "Positive hours": int(y[mask].sum()), "AUROC": round(mt["AUROC"], 4), "AUPRC": round(mt["AUPRC"], 4), "Sens@95%Spec": round(mt["Sens@95%Spec"], 4)})
save_table(pd.DataFrame(sub), "Table_17_Subgroup_Analysis_External")
cost_df = pd.DataFrame(cost)
cost_df["Trainable parameters"] = np.where(cost_df["Model"].str.startswith("XTA"), f"{NPAR:,}" , "–")
save_table(cost_df, "Table_18_Computational_Cost")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(HIST["Epoch"], HIST["Training loss"], "o-"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Total multi-task loss"); ax[0].set_title("(a) Training loss")
ax[1].plot(HIST["Epoch"], HIST["Validation AUROC (Sepsis)"], "o-", label="Sepsis"); ax[1].plot(HIST["Epoch"], HIST["Validation AUROC (ARF)"], "s--", label="ARF")
ax[1].axvline(BEST_EP, c="grey", ls=":", lw=1, label=f"Selected epoch ({BEST_EP})")
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("AUROC"); ax[1].set_title("(b) Validation AUROC (Hospital A)"); ax[1].legend()
save_fig("Figure_04_XTA_Net_Training_Curves")

COL = dict(zip(MODELS, sns.color_palette("tab10", len(MODELS))))
STY = {mn: ("-" if mn.startswith("XTA") else ["--", "-.", ":"][i % 3]) for i, mn in enumerate(MODELS)}
for fno, task, kind in [(5, "Sepsis", "ROC"), (6, "ARF", "ROC"), (7, "Sepsis", "PR"), (8, "ARF", "PR")]:
    plt.figure(figsize=(6, 5.5))
    y = YT[task]["B"]
    for mn in MODELS:
        p = preds[task][mn]["B"]
        lw = 2.6 if mn.startswith("XTA") else 1.2
        if kind == "ROC":
            f_, t_, _ = roc_curve(y, p); plt.plot(f_, t_, lw=lw, ls=STY[mn], c=COL[mn], label=f"{mn} ({roc_auc_score(y, p):.3f})")
        else:
            pr, rc, _ = precision_recall_curve(y, p); plt.plot(rc, pr, lw=lw, ls=STY[mn], c=COL[mn], label=f"{mn} ({average_precision_score(y, p):.3f})")
    if kind == "ROC":
        plt.plot([0, 1], [0, 1], "k--", lw=0.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    else:
        plt.axhline(y.mean(), c="k", ls="--", lw=0.8); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"{kind} curves – {task}, external test (Hospital B)"); plt.legend(fontsize=8, loc="lower right" if kind == "ROC" else "upper right")
    save_fig(f"Figure_0{fno}_{kind}_{task}_External")

bar = pd.concat([R[(t, "B")][["Model", "AUROC", "AUPRC", "Sens@95%Spec"]].assign(Task=t) for t in ["Sepsis", "ARF"]]).melt(["Model", "Task"], var_name="Metric", value_name="Score")
g = sns.catplot(data=bar, x="Model", y="Score", hue="Metric", col="Task", kind="bar", height=4.2, aspect=1.5, palette="Set2", order=MODELS)
g.set_titles("{col_name}")
g.set(ylim=(0, 1.18))
for a in g.axes.flat:
    a.tick_params(axis="x", rotation=60)
    for c in a.containers: a.bar_label(c, fmt="%.3f", fontsize=6, rotation=90, padding=2)
sns.move_legend(g, "upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, title=None)
g.fig.suptitle("External-test performance of all models (Hospital B)", y=1.14)
save_fig("Figure_09_Model_Comparison_External")

plt.figure(figsize=(10, 4.5))
gg = gap.melt(["Task", "Model"], value_vars=["Internal AUROC (A)", "External AUROC (B)"], var_name="Test set", value_name="AUROC")
gg["Model / Task"] = gg["Model"] + " | " + gg["Task"]
sns.pointplot(data=gg, x="Model / Task", y="AUROC", hue="Test set", linestyles="none", markers=["o", "s"], dodge=0.3, palette="Set1")
plt.xticks(rotation=75, fontsize=8); plt.title("Internal (A) versus external (B) AUROC – generalisation gap")
save_fig("Figure_10_Generalisation_Gap")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i, task in enumerate(["Sepsis", "ARF"]):
    cm = confusion_matrix(YT[task]["B"], (preds[task]["XTA-Stack"]["B"] >= THR95[task]["XTA-Stack"]).astype(int), labels=[0, 1])
    cmn = cm / cm.sum(1, keepdims=True)
    sns.heatmap(cmn, annot=np.array([[f"{cmn[r, c]:.3f}\n(n={cm[r, c]:,})" for c in range(2)] for r in range(2)]), fmt="", cmap="Blues", cbar=False, ax=ax[i], xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
    ax[i].set_title(f"XTA-Stack – {task} (Hospital B, 95% val. specificity)")
save_fig("Figure_11_Confusion_Matrices_XTA_Stack")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for i, task in enumerate(["Sepsis", "ARF"]):
    for mn, mk in zip(["XTA-Stack", "XTA-Net", BEST[task], "Logistic Regression"], ["o", "s", "^", "D"]):
        fp_, mp_ = calibration_curve(YT[task]["B"], preds[task][mn]["B"], n_bins=10, strategy="quantile")
        ax[i].plot(mp_, fp_, marker=mk, ls=STY[mn], label=mn, c=COL[mn])
    lim = max(ax[i].get_xlim()[1], ax[i].get_ylim()[1])
    ax[i].plot([0, lim], [0, lim], "k--", lw=0.8); ax[i].set_xlabel("Mean predicted risk"); ax[i].set_ylabel("Observed frequency"); ax[i].set_title(f"Calibration – {task} (Hospital B)"); ax[i].legend(fontsize=8)
save_fig("Figure_12_Calibration_Curves")

fig, ax = plt.subplots(1, 2, figsize=(12, 6))
for i, task in enumerate(["Sepsis", "ARF"]):
    o = np.argsort(-ATT[task])[:20][::-1]
    ax[i].barh([FNAMES[j] for j in o], ATT[task][o], color="#DD8452" if task == "ARF" else "#4C72B0")
    ax[i].set_title(f"Top-20 attributions – {task}"); ax[i].set_xlabel("Normalised |gradient × input|")
save_fig("Figure_13_Feature_Attributions")

_, _, WS, ZS = predict(mx, smp, extra=True)
lags = [f"t−{k}" for k in range(L - 1, 0, -1)] + ["t"]
plt.figure(figsize=(9, 4))
for task, yv, ls_, mk in [("Sepsis", ys[smp], "-", "o"), ("ARF", yr[smp] * (mr[smp] == 1), "--", "^")]:
    plt.plot(lags, WS[yv == 1].mean(0), marker=mk, ls=ls_, label=f"{task}-positive hours")
plt.plot(lags, WS[(ys[smp] == 0) & (yr[smp] == 0)].mean(0), "k:", marker="s", label="Event-free hours")
plt.ylabel("Mean attention weight"); plt.xlabel("Hour in 12-h window"); plt.title("Temporal attention profile of XTA-Net (Hospital B)"); plt.legend()
save_fig("Figure_14_Temporal_Attention")

plt.figure(figsize=(8, 4.5))
for mn in EW_MODELS["Sepsis"]:
    _, _, _, d, onset, _ = early_warning("Sepsis", preds["Sepsis"][mn]["B"], THR95["Sepsis"][mn])
    dd = d[d["on"].notna()].assign(rel=lambda q: q["t"] - q["on"])
    traj = dd[(dd["rel"] >= -24) & (dd["rel"] <= 0)].groupby("rel")["p"].agg(["mean", "sem"])
    plt.plot(traj.index, traj["mean"], lw=2, ls=STY[mn], c=COL[mn], label=f"{mn} (septic patients)")
    plt.fill_between(traj.index, (traj["mean"] - 1.96 * traj["sem"]).clip(lower=0), (traj["mean"] + 1.96 * traj["sem"]).clip(upper=1), color=COL[mn], alpha=0.2)
    plt.axhline(d.loc[d["on"].isna(), "p"].mean(), c=COL[mn], ls=":", lw=1, label=f"{mn} (non-septic mean)")
plt.axvline(-6, c="r", ls="--", lw=0.8); plt.xlabel("Hours relative to sepsis onset"); plt.ylabel("Predicted sepsis risk"); plt.title("Risk trajectory before sepsis onset (Hospital B)"); plt.legend(fontsize=8)
save_fig("Figure_15_Sepsis_Risk_Trajectory")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, task in enumerate(["Sepsis", "ARF"]):
    for mn, ht in zip(EW_MODELS[task], ["//", "", "\\\\"]):
        lead = LEADS[(task, mn)]
        if len(lead):
            ax[i].hist(lead.clip(upper=48), bins=np.arange(0, 50, 2), alpha=0.45, color=COL[mn], hatch=ht, label=f"{mn} (median {lead.median():.0f} h)")
    ax[i].set_xlabel("Lead time before onset (h, capped at 48)"); ax[i].set_ylabel("Patients"); ax[i].set_title(f"Alarm lead time – {task} (95% val. specificity)"); ax[i].legend(fontsize=8)
save_fig("Figure_16_Lead_Time_Distribution")

ab = abl_raw.melt(["Variant", "Seed"], value_vars=["Sepsis AUROC (B)", "ARF AUROC (B)"], var_name="Task", value_name="AUROC").dropna()
plt.figure(figsize=(11, 4.5))
ax_ = sns.barplot(data=ab, x="Variant", y="AUROC", hue="Task", palette="Set2", errorbar="sd", capsize=0.1)
for c in ax_.containers: ax_.bar_label(c, fmt="%.3f", fontsize=7, padding=6)
plt.ylim(max(0.5, ab["AUROC"].min() - 0.05), min(1.0, ab["AUROC"].max() + 0.04)); plt.xticks(rotation=25, ha="right"); plt.title(f"Ablation study – external AUROC (Hospital B), mean ± SD over {len(SEEDS)} seeds")
save_fig("Figure_17_Ablation_Study")

emb_idx = np.concatenate([rng.choice(I_teA, min(3000, len(I_teA)), replace=False), rng.choice(I_Bt, min(3000, len(I_Bt)), replace=False)])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for i, vname in enumerate(["XTA-Net (proposed)", "+ domain-adversarial alignment"]):
    _, _, _, Z = predict(models[vname], emb_idx, extra=True)
    P2 = PCA(2, random_state=SEED).fit_transform(Z)
    for h, c, mk in [("A", "#4C72B0", "o"), ("B", "#DD8452", "^")]:
        k = hosp[emb_idx] == h
        ax[i].scatter(P2[k, 0], P2[k, 1], s=4, alpha=0.35, c=c, marker=mk, label=f"Hospital {h}")
    ax[i].set_title(f"Shared embedding (PCA) – {vname}"); ax[i].legend(markerscale=4)
save_fig("Figure_18_Embedding_Alignment_PCA")

print("ARF sensitivity analysis: definition without the FiO2 >= 0.5 criterion")
rf2 = (low_o2 | hypercap).values
on2 = df["Patient_ID"].map(pd.Series(t_arr[rf2], index=pid[rf2]).groupby(level=0).min()).values
yr2 = (~np.isnan(on2) & (t_arr >= on2 - 6) & (t_arr <= on2 - 1)).astype(np.float32)
mr2 = (np.isnan(on2) | (t_arr <= on2 - 1)).astype(np.int8)
pos2 = (ys[I_tr] == 1) | ((yr2[I_tr] == 1) & (mr2[I_tr] == 1))
q0 = pos2.mean()
W2 = np.where(pos2, POS_FRAC * (1 - q0) / ((1 - POS_FRAC) * q0), 1.0); W2 = W2 / W2.sum()
K2 = {s: mr2[I] == 1 for s, I in SETS.items()}
Y2 = {s: yr2[I][K2[s]] for s, I in SETS.items()}
P2_ = {}
Itr2 = sample_rows(I_tr[mr2[I_tr] == 1], N_BASE, 0.2, yr2)
Xt2, yt2 = tab(Itr2), yr2[Itr2]
for name in ["Logistic Regression"] + TREES:
    mdl = BASE_CFG[name][1](); mdl.fit(Xt2, yt2)
    P2_[name] = {s: mdl.predict_proba(TAB[s][K2[s]])[:, 1] for s in SETS}
del Xt2
ens2 = []
for seed in SEEDS[:3]:
    m2, _, _, _ = train_xta("XTA-Net (ARF without FiO2)", seed=seed, yr_=yr2, mr_=mr2, w_=W2)
    ens2.append({s: predict(m2, I)[1][K2[s]] for s, I in SETS.items()})
    del m2
P2_["XTA-Net"] = {s: np.mean([e[s] for e in ens2], axis=0) for s in SETS}
Zs2 = {s: np.column_stack([lg(P2_["XTA-Net"][s])] + [lg(P2_[t][s]) for t in TREES]) for s in SETS}
st2 = LogisticRegression(C=1.0, max_iter=1000).fit(Zs2["val"], Y2["val"])
P2_["XTA-Stack"] = {s: st2.predict_proba(Zs2[s])[:, 1] for s in SETS}
rows2 = []
for mn in ["XTA-Stack", "XTA-Net", "Logistic Regression"] + TREES:
    rows2.append({"Model": mn, "External AUROC (B)": round(roc_auc_score(Y2["B"], P2_[mn]["B"]), 4), "External AUPRC (B)": round(average_precision_score(Y2["B"], P2_[mn]["B"]), 4), "External Sens@95%Spec (B)": round(sens_at_spec(Y2["B"], P2_[mn]["B"]), 4), "Internal AUROC (A)": round(roc_auc_score(Y2["A"], P2_[mn]["A"]), 4), "Internal AUPRC (A)": round(average_precision_score(Y2["A"], P2_[mn]["A"]), 4)})
t19 = pd.DataFrame(rows2).sort_values("External AUROC (B)", ascending=False).reset_index(drop=True)
save_table(t19, "Table_19_ARF_Without_FiO2_Criterion")
pt2 = pd.Series(on2, index=pid).groupby(level=0).first()
info2 = []
for h in ["A", "B"]:
    ph = pt2[pt.reindex(pt2.index)["H"].values == h]
    r = hosp == h
    info2.append({"Hospital": h, "ARF patients (onset ≥ 1 h), n (%)": f"{int((ph >= 1).sum())} ({100 * (ph >= 1).mean():.1f})", "ARF at admission (excluded), n": int((ph == 0).sum()), "ARF-eligible hours": int(mr2[r].sum()), "ARF-positive hours": int(yr2[r & (mr2 == 1)].sum()), "ARF prevalence among eligible hours (%)": round(100 * yr2[r & (mr2 == 1)].mean(), 2)})
save_table(pd.DataFrame(info2), "Table_20_ARF_Without_FiO2_Label_Summary")

import sklearn
save_table(pd.DataFrame([{"Package": k, "Version": v} for k, v in [("Python", __import__("sys").version.split()[0]), ("PyTorch", torch.__version__), ("scikit-learn", sklearn.__version__), ("XGBoost", xgb.__version__), ("LightGBM", lgb.__version__), ("NumPy", np.__version__), ("pandas", pd.__version__), ("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")]]), "Software_Versions")

pd.DataFrame(HIST).to_csv(f"{OUT}/XTA_Net_Training_History.csv", index=False)
abl_raw.to_csv(f"{OUT}/XTA_Net_Ablation_All_Seeds.csv", index=False)
zp = "XTA_Net_Results_v3.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT)):
        z.write(f"{OUT}/{f}", f)
print(f"\nSaved {len([f for f in os.listdir(OUT) if f.startswith('Table')])} tables and {len([f for f in os.listdir(OUT) if f.startswith('Figure')])} figures to {zp}")
if DATA.startswith("/content/drive"):
    shutil.copy(zp, "/content/drive/MyDrive/" + zp)
    from google.colab import files
    files.download(zp)
