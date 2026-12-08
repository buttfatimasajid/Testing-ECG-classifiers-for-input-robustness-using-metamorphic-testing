
import os
import zlib
import json
import copy
import time
import itertools
from dataclasses import dataclass, field
from typing import Callable, List, Optional

# ---------------- data ----------------
DATA_DIR     = os.environ.get("MT_ECG_DATA_DIR", "data")      # folder with the two PTB beat files (see README)
NORMAL_CSV   = os.path.join(DATA_DIR, "ptbdb_normal.csv")
ABNORMAL_CSV = os.path.join(DATA_DIR, "ptbdb_abnormal.csv")
FS           = 125.0          # Hz, sampling rate of the Kachuee et al. PTB beats (187 samples ~ 1.5 s)
CLASS_NAMES  = ["Normal", "MI"]   # label 0 = normal, 1 = abnormal (myocardial infarction)
SPLIT_SEED   = 42             # fixed train/val/test split shared by both models
OUT_DIR      = os.environ.get("MT_ECG_OUT_DIR", "results_mt_ecg")

# ---------------- models ----------------
MODELS        = ["model01_raw", "model02_wavelet"]
TRAIN_SEEDS   = [42]          
TRAIN_IF_MISSING = True      
FIX_MODEL02_BATCH_FIRST = True  
EPOCHS   = {"model01_raw": 200, "model02_wavelet": 500}      
LR       = {"model01_raw": 5e-4, "model02_wavelet": 3e-4}
BATCH    = {"model01_raw": 256, "model02_wavelet": 32}
PATIENCE = 50                 
QUICK    = os.environ.get("MT_ECG_QUICK", "0") == "1"   
if QUICK:
    EPOCHS = {m: 2 for m in EPOCHS}

# ---------------- metamorphic testing ----------------
TRANSFORM_DOMAIN = "raw"      
N_REPEATS   = 5               
TAU1        = 0.05            
TAU2        = 0.05            
CONFIDENT   = 0.90            
ALPHA       = 0.05            
MILD_LEVELS = 2               
CALIBRATE_TAU_FROM_SEEDS = False   
N_CASE_STUDIES = 3           

# ---------------- closing the loop ----------------
RUN_AUGMENTATION = False     
AUG_PROB         = 0.5       
DEVICE = None                
SETTINGS = {k: v for k, v in dict(globals()).items()
            if k.isupper() and not k.startswith("_") and isinstance(v, (int, float, str, list, dict, bool, type(None)))}


import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import pywt
from scipy.signal import butter, filtfilt, resample
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier, export_text
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

device = torch.device(DEVICE or ("cuda" if torch.cuda.is_available() else "cpu"))
for sub in ["", "models", "figures", "tables", "case_studies"]:
    os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)
with open(os.path.join(OUT_DIR, "settings.json"), "w") as f:
    json.dump(SETTINGS, f, indent=2, default=str)
print("Device:", device, "| output:", os.path.abspath(OUT_DIR))


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_seed(*parts):
      return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def savefig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, "figures", name), bbox_inches="tight", dpi=150)


parts = [pd.read_csv(p, header=None) for p in (ABNORMAL_CSV, NORMAL_CSV)]  
ptbdb = pd.concat(parts, axis=0, ignore_index=True)
X_all = np.absolute(ptbdb.iloc[:, :-1].values.astype(np.float32))   
y_all = ptbdb.iloc[:, -1].values.astype(int)                        
N_ALL, T = X_all.shape
sample_id_all = np.arange(N_ALL)
print(f"Data: {X_all.shape}, class counts {np.bincount(y_all).tolist()} ({CLASS_NAMES})")

idx_train, idx_rem = train_test_split(sample_id_all, train_size=0.8, random_state=SPLIT_SEED, stratify=y_all)
idx_val, idx_test = train_test_split(idx_rem, train_size=0.5, random_state=SPLIT_SEED, stratify=y_all[idx_rem])
idx_train, idx_val, idx_test = np.sort(idx_train), np.sort(idx_val), np.sort(idx_test)
np.savez(os.path.join(OUT_DIR, "split_indices.npz"), train=idx_train, val=idx_val, test=idx_test)
print(f"Train {len(idx_train)} | Val {len(idx_val)} | Test {len(idx_test)}")

NORM_MU, NORM_SD = float(X_all[idx_train].mean()), float(X_all[idx_train].std())

X_test, y_test, sid_test = X_all[idx_test], y_all[idx_test], sample_id_all[idx_test]


def to_model_input(x_raw):
    """raw ECG (n, T) -> normalised model input (n, 1, T) as float tensor."""
    return torch.as_tensor((np.asarray(x_raw, dtype=np.float32) - NORM_MU) / NORM_SD)[:, None, :]


def from_norm(x_norm):
    return np.asarray(x_norm) * NORM_SD + NORM_MU


def describe(x):
 
    nz = x > 1e-6
    eff_len = np.where(nz.any(1), T - np.argmax(nz[:, ::-1], axis=1), 0)         
    return pd.DataFrame({
        "r_peak_ms": np.argmax(x, 1) / FS * 1000,
        "beat_len_ms": eff_len / FS * 1000,
        "amplitude": x.max(1) - x.min(1),
        "mean_level": x.mean(1),
        "energy": (x ** 2).mean(1),
        "dominant_freq_hz": np.argmax(np.abs(np.fft.rfft(x - x.mean(1, keepdims=True), axis=1))[:, 1:], 1) * FS / T
                            + FS / T,
    })


desc_test = describe(X_test)
desc_test.insert(0, "sample_id", sid_test)
desc_test["y_true"] = y_test

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, seq_len, frequency=10000.0):
        super().__init__()
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(frequency) / d_model))
        pe = torch.zeros(seq_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)[:, : pe[:, 0, 1::2].shape[1]]
        self.register_buffer("pe", pe)

    def forward(self, x):                      # x: (seq, batch, d)
        return x + self.pe[: x.size(0)]


class Model01(nn.Module):
    """Raw-signal Transformer of transformer_cnn_ptb_new.ipynb (forward kept identical)."""
    def __init__(self, seq_len=187, dmodel=1, nhead=1, d_hid=250, nlayers=4, num_classes=2):
        super().__init__()
        self.seq_len, self.dmodel = seq_len, dmodel
        self.pos_encoder = PositionalEncoding(dmodel, seq_len)
        self.transformer_encoder = TransformerEncoder(TransformerEncoderLayer(dmodel, nhead, d_hid), nlayers)
        self.fc = nn.Linear(seq_len * dmodel, num_classes)

    def forward(self, x):                      # x: (B, 1, T)
        x = x.permute(2, 0, 1)                 # (T, B, 1)
        x = x + self.pos_encoder(x)            # as in the original: x + (x + pe)
        x = x + self.transformer_encoder(x)
        x = x.permute(1, 2, 0).reshape(-1, self.seq_len * self.dmodel)
        return self.fc(x)


def dwt_embedding(x, chunk=11, wavelet="db5", level=1):
   
    B, C, Tn = x.shape
    assert Tn % chunk == 0, "the original torch.split pipeline needs T to be a multiple of the chunk size"
    arr = x[:, 0, :].detach().cpu().numpy().reshape(B, Tn // chunk, chunk)
    cA, cD = pywt.wavedec(arr, wavelet, level=level, axis=-1)
    return torch.as_tensor(np.concatenate([cA, cD], -1), dtype=torch.float32, device=x.device)


class Model02(nn.Module):
    def __init__(self, seq_len=17, dmodel=20, nhead=4, d_hid=150, nlayers=4, num_classes=2, batch_first=True):
        super().__init__()
        self.seq_len, self.dmodel, self.batch_first = seq_len, dmodel, batch_first
        layer = TransformerEncoderLayer(dmodel, nhead, d_hid, batch_first=batch_first)
        self.transformer_encoder = TransformerEncoder(layer, nlayers)
        self.fc = nn.Linear(seq_len * dmodel, num_classes)

    def forward(self, x):                     
        x = dwt_embedding(x)                   
        x = x + self.transformer_encoder(x)    
        return self.fc(x.reshape(-1, self.seq_len * self.dmodel))


def build_model(name):
    if name.startswith("model01"):
        return Model01(seq_len=T)
    if name.startswith("model02"):
        return Model02(seq_len=T // 11, batch_first=FIX_MODEL02_BATCH_FIRST)
    raise ValueError(name)


@torch.no_grad()
def predict_proba(model, x_raw, batch=256):
    """Class probabilities for raw ECGs (n, T); order is preserved."""
    model.eval()
    out = []
    for i in range(0, len(x_raw), batch):
        xb = to_model_input(x_raw[i:i + batch]).to(device)
        out.append(torch.softmax(model(xb), 1).cpu().numpy())
    return np.concatenate(out)


def train_model(name, seed, augment_fn=None, tag=""):
   
    set_seed(seed)
    model = build_model(name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR[name])
    loss_fn = nn.CrossEntropyLoss()
    g = np.random.default_rng(seed)
    Xtr, ytr = X_all[idx_train], y_all[idx_train]
    Xva, yva = X_all[idx_val], y_all[idx_val]
    best = dict(acc=-1, loss=np.inf, state=None, epoch=0)
    hist, wait, t0 = [], 0, time.time()
    for epoch in range(1, EPOCHS[name] + 1):
        model.train()
        perm = g.permutation(len(Xtr))
        tl = 0.0
        for i in range(0, len(perm), BATCH[name]):
            b = perm[i:i + BATCH[name]]
            xb = Xtr[b]
            if augment_fn is not None and g.random() < AUG_PROB:
                xb = augment_fn(xb, g)
            xb, yb = to_model_input(xb).to(device), torch.as_tensor(ytr[b]).to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(b)
        p = predict_proba(model, Xva, BATCH[name])
        va_acc = float((p.argmax(1) == yva).mean())
        va_loss = float(F.nll_loss(torch.log(torch.as_tensor(p) + 1e-12), torch.as_tensor(yva)).item())
        hist.append(dict(epoch=epoch, train_loss=tl / len(Xtr), val_loss=va_loss, val_acc=va_acc))
        if va_acc > best["acc"] or (va_acc == best["acc"] and va_loss < best["loss"]):
            best = dict(acc=va_acc, loss=va_loss, state=copy.deepcopy(model.state_dict()), epoch=epoch); wait = 0
        else:
            wait += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"[{name}{tag} seed {seed}] epoch {epoch:4d} | train loss {tl/len(Xtr):.4f} | val acc {va_acc:.4f}")
        if PATIENCE and wait >= PATIENCE:
            print(f"early stopping at epoch {epoch} (best {best['epoch']})"); break
    model.load_state_dict(best["state"])
    pd.DataFrame(hist).to_csv(os.path.join(OUT_DIR, "models", f"{name}{tag}_seed{seed}_history.csv"), index=False)
    print(f"[{name}{tag} seed {seed}] best epoch {best['epoch']} | val acc {best['acc']:.4f} | {time.time()-t0:.0f}s")
    return model


def get_model(name, seed):
    path = os.path.join(OUT_DIR, "models", f"{name}_seed{seed}.pt")
    if os.path.exists(path):
        model = build_model(name).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        print("loaded", path)
        return model
    if not TRAIN_IF_MISSING:
        raise FileNotFoundError(path)
    model = train_model(name, seed)
    torch.save(model.state_dict(), path)
    return model


trained = {(m, s): get_model(m, s) for m in MODELS for s in TRAIN_SEEDS}


perf_rows = []
for (m, s), model in trained.items():
    p = predict_proba(model, X_test, BATCH[m])
    yhat = p.argmax(1)
    cm = confusion_matrix(y_test, yhat, labels=[0, 1])
    perf_rows.append(dict(model=m, seed=s, accuracy=accuracy_score(y_test, yhat),
                          balanced_accuracy=balanced_accuracy_score(y_test, yhat),
                          f1_macro=f1_score(y_test, yhat, average="macro"),
                          sens_MI=cm[1, 1] / cm[1].sum(), spec=cm[0, 0] / cm[0].sum(),
                          tn=cm[0, 0], fp=cm[0, 1], fn=cm[1, 0], tp=cm[1, 1]))
perf = pd.DataFrame(perf_rows)
perf.to_csv(os.path.join(OUT_DIR, "tables", "test_performance.csv"), index=False)
print(perf.round(4).to_string(index=False))


def _rng_noise(rng, shape):
    return rng.standard_normal(shape).astype(np.float32)


def masked_shift(x, s, rng=None):
    s = int(s)
    y = np.zeros_like(x)
    if s > 0:
        y[:, s:] = x[:, :-s]
    elif s < 0:
        y[:, :s] = x[:, -s:]
    else:
        y[:] = x
    return y


def circular_shift(x, s, rng=None):
    return np.roll(x, int(s), axis=-1)     


def time_stretch(x, r, rng=None):
    """Change of heart rate / sampling rate by factor r: resample to round(T*r), then crop or zero-pad to T."""
    n = int(round(x.shape[1] * r))
    y = resample(x, n, axis=-1).astype(np.float32)
    out = np.zeros_like(x)
    out[:, : min(n, x.shape[1])] = y[:, : x.shape[1]]
    return out


def resample_roundtrip(x, r, rng=None):
    
    return resample(resample(x, int(round(x.shape[1] * r)), axis=-1), x.shape[1], axis=-1).astype(np.float32)


def add_bias(x, b, rng=None):
    return x + b


def scale(x, a, rng=None):
    return x * a


def znorm(x, _=None, rng=None):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def gaussian(x, sigma, rng):
    return x + sigma * _rng_noise(rng, x.shape)


def salt_pepper(x, p, rng):
    y = x.copy()
    n = int(round(p * x.shape[1]))
    for i in range(len(x)):
        idx = rng.choice(x.shape[1], n, replace=False)
        salt = rng.random(n) < 0.5
        y[i, idx[salt]], y[i, idx[~salt]] = x[i].max(), x[i].min()
    return y


def _butter(x, fc, btype):
    b, a = butter(4, fc / (FS / 2), btype=btype)
    return filtfilt(b, a, x, axis=-1).astype(np.float32)


def lowpass(x, fc, rng=None):
    return _butter(x, fc, "low")


def highpass(x, fc, rng=None):
    return _butter(x, fc, "high")


def phase_randomize(x, strength, rng):
    
    Xf = np.fft.rfft(x, axis=-1)
    ph = rng.uniform(-np.pi, np.pi, Xf.shape) * strength
    ph[:, 0] = 0
    if x.shape[1] % 2 == 0:
        ph[:, -1] = 0
    return np.fft.irfft(Xf * np.exp(1j * ph), n=x.shape[1], axis=-1).astype(np.float32)


_t = np.arange(T) / FS


def baseline_wander(x, amp, rng):
    f = rng.uniform(0.15, 0.5, (len(x), 1)); phi = rng.uniform(0, 2 * np.pi, (len(x), 1))
    return x + amp * np.sin(2 * np.pi * f * _t + phi).astype(np.float32)


def powerline(x, amp, rng):
    phi = rng.uniform(0, 2 * np.pi, (len(x), 1))
    return x + amp * np.sin(2 * np.pi * 50.0 * _t + phi).astype(np.float32)


def emg_noise(x, snr_db, rng):
    
    n = _butter(_rng_noise(rng, x.shape), 20.0, "high")
    p_sig = (x - x.mean(1, keepdims=True)).var(1, keepdims=True)
    p_n = n.var(1, keepdims=True) + 1e-12
    return x + n * np.sqrt(p_sig / p_n / 10 ** (snr_db / 10))


def acquisition(x, level, rng):
    
    y = scale(x, 1 + 0.1 * level)
    y = baseline_wander(y, 0.05 * level, rng)
    return gaussian(y, 0.01 * level, rng)


def shuffle_partial(x, strength, rng):
    y = x.copy()
    k = int(round(strength * x.shape[1]))
    for i in range(len(x)):
        idx = rng.choice(x.shape[1], k, replace=False)
        y[i, idx] = x[i, rng.permutation(idx)]
    return y


def time_reverse(x, _=None, rng=None):
    return x[:, ::-1].copy()


@dataclass
class MR:
    name: str
    family: str
    fn: Callable
    params: list
    unit: str
    expect: str = "invariant"
    stochastic: bool = False
    tau1: float = TAU1
    tau2: float = TAU2
    note: str = ""


MRS: List[MR] = [
    # time domain
    MR("masked_shift_right", "time", masked_shift, [1, 2, 3, 5, 6, 8, 10, 15, 20], "samples (8 ms)",
       note="zero-padded shift to the right; lost samples at the end"),
    MR("masked_shift_left", "time", masked_shift, [-1, -2, -3, -5, -6, -8, -10, -15, -20], "samples (8 ms)"),
    MR("circular_shift", "time", circular_shift, [1, 2, 5, 10, 20], "samples (8 ms)",
       note="the original test was a no-op because of the axis bug"),
    MR("time_stretch_slower", "time", time_stretch, [1.02, 1.05, 1.1, 1.2, 1.4], "factor",
       note="lower heart rate / higher sampling rate"),
    MR("time_stretch_faster", "time", time_stretch, [0.98, 0.95, 0.9, 0.8, 0.6], "factor"),
    # amplitude
    MR("bias_up", "amplitude", add_bias, [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0], "signal units (beat range 0-1)"),
    MR("bias_down", "amplitude", add_bias, [-0.02, -0.05, -0.1, -0.25, -0.5], "signal units"),
    MR("scale_up", "amplitude", scale, [1.05, 1.1, 1.25, 1.5, 2.0, 3.0], "gain"),
    MR("scale_down", "amplitude", scale, [0.95, 0.9, 0.75, 0.5], "gain"),
    MR("znorm", "amplitude", znorm, [1], "-", note="per-beat z-normalisation (= a specific bias + gain)"),
    # noise
    MR("gaussian_noise", "noise", gaussian, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2], "sigma (signal units)", stochastic=True),
    MR("salt_pepper", "noise", salt_pepper, [0.005, 0.01, 0.02, 0.05, 0.1], "fraction of samples", stochastic=True),
    MR("baseline_wander", "noise", baseline_wander, [0.02, 0.05, 0.1, 0.2, 0.4], "amplitude, 0.15-0.5 Hz", stochastic=True),
    MR("powerline_50hz", "noise", powerline, [0.01, 0.02, 0.05, 0.1], "amplitude", stochastic=True),
    MR("emg_noise", "noise", emg_noise, [30, 25, 20, 15, 10, 5], "SNR dB", stochastic=True),
    # frequency
    MR("lowpass", "frequency", lowpass, [50, 40, 30, 20, 15, 10, 8, 6, 4, 2], "cut-off Hz (fs 125 Hz)"),
    MR("highpass", "frequency", highpass, [0.5, 1, 2, 4, 8, 12, 16, 20], "cut-off Hz (fs 125 Hz)"),
    MR("phase_randomize", "frequency", phase_randomize, [0.05, 0.1, 0.25, 0.5, 1.0], "fraction of pi", stochastic=True),
    # composite / round-trip
    MR("resample_roundtrip", "composite", resample_roundtrip, [0.9, 0.8, 0.7, 0.6, 0.5], "factor"),
    MR("acquisition_composite", "composite", acquisition, [0.5, 1, 2, 3, 4], "joint level", stochastic=True,
       note="gain 1+0.1L, wander 0.05L, noise 0.01L"),
    # controls: the label SHOULD change / the model should lose confidence
    MR("shuffle", "control", shuffle_partial, [0.25, 0.5, 0.75, 1.0], "fraction shuffled", expect="sensitive",
       stochastic=True),
    MR("time_reverse", "control", time_reverse, [1], "-", expect="sensitive"),
]
MR_BY_NAME = {m.name: m for m in MRS}
print(f"{len(MRS)} MRs:", ", ".join(m.name for m in MRS))


def apply_mr(mr, x_raw, param, repeat):
    rng = np.random.default_rng(stable_seed(mr.name, param, repeat))   # independent of the model -> paired inputs
    if TRANSFORM_DOMAIN == "raw":
        return mr.fn(x_raw.copy(), param, rng).astype(np.float32)
    x_norm = (x_raw - NORM_MU) / NORM_SD
    return from_norm(mr.fn(x_norm.astype(np.float32), param, rng)).astype(np.float32)


def js_divergence(p, q, eps=1e-12):
    """Per-sample Jensen-Shannon divergence (base 2, in [0, 1]) between probability rows. 0 = identical."""
    p, q = np.clip(p, eps, 1), np.clip(q, eps, 1)
    m = 0.5 * (p + q)
    return 0.5 * (np.sum(p * np.log2(p / m), 1) + np.sum(q * np.log2(q / m), 1))


def clopper_pearson(k, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan
    ci = binomtest(k, n).proportion_ci(confidence_level=1 - alpha, method="exact")
    return ci.low, ci.high


def exact_mcnemar(b, c):
	return mcnemar([[0, b], [c, 0]], exact=True).pvalue if b + c > 0 else 1.0


def run_mt(models: dict, x_raw, y_true, sids, tag=""):
    rows = []
    for (mname, seed), model in models.items():
        t0 = time.time()
        P_src = predict_proba(model, x_raw, BATCH[mname.split("+")[0]])
        pred_src, conf_src = P_src.argmax(1), P_src.max(1)
        for mr in MRS:
            for pi, param in enumerate(mr.params):
                for rep in range(N_REPEATS if mr.stochastic else 1):
                    x_fu = apply_mr(mr, x_raw, param, rep)
                    P_fu = predict_proba(model, x_fu, BATCH[mname.split("+")[0]])
                    pred_fu = P_fu.argmax(1)
                    rows.append(pd.DataFrame({
                        "model": mname, "seed": seed, "mr": mr.name, "family": mr.family, "expect": mr.expect,
                        "param": param, "param_idx": pi, "repeat": rep, "sample_id": sids, "y_true": y_true,
                        "pred_src": pred_src, "pred_fu": pred_fu, "p_mi_src": P_src[:, 1], "p_mi_fu": P_fu[:, 1],
                        "conf_src": conf_src, "conf_fu": P_fu.max(1), "cut": js_divergence(P_src, P_fu),
                    }))
        print(f"MT done for {mname} seed {seed} in {time.time()-t0:.0f}s")
    log = pd.concat(rows, ignore_index=True)
    log["flip"] = log.pred_src != log.pred_fu
    log["correct_src"] = log.pred_src == log.y_true
    log["correct_fu"] = log.pred_fu == log.y_true
    log["flip_type"] = np.select([~log.flip, log.correct_src], ["none", "harmful"], "beneficial")
    log["direction"] = np.select([~log.flip, log.pred_src == 1], ["none", "MI->Normal"], "Normal->MI")
    log["confident_flip"] = log.flip & (log.conf_src >= CONFIDENT)
    tau2 = log.mr.map({m.name: m.tau2 for m in MRS})
    inv = log.expect == "invariant"

    log["violation"] = np.where(inv, log.flip | (log.cut > tau2), (~log.flip) & (log.conf_fu >= CONFIDENT))
    log.to_csv(os.path.join(OUT_DIR, f"instance_log{tag}.csv.gz"), index=False)
    print("instance log:", log.shape)
    return log


log = run_mt(trained, X_test, y_test, sid_test)


def summarize(log, tau1_override=None):
    out = []
    for (m, s, mrn, param), g in log.groupby(["model", "seed", "mr", "param"], sort=False):
        mr = MR_BY_NAME[mrn]
        tau1 = tau1_override.get(m, mr.tau1) if tau1_override else mr.tau1
        g0 = g[g.repeat == 0]                                     # independent samples for the tests
        n, k_flip, k_viol = len(g0), int(g0.flip.sum()), int(g0.violation.sum())
        lo, hi = clopper_pearson(k_viol, n)
        p_bin = binomtest(k_viol, n, tau1, alternative="greater").pvalue if n else np.nan
        b = int((g0.correct_src & ~g0.correct_fu).sum()); c = int((~g0.correct_src & g0.correct_fu).sum())
        lcr_rep = g.groupby("repeat").flip.mean()
        out.append(dict(
            model=m, seed=s, mr=mrn, family=mr.family, expect=mr.expect, param=param, param_idx=int(g.param_idx.iloc[0]),
            unit=mr.unit, n=n, LCR=k_flip / n, LCR_rep_mean=lcr_rep.mean(), LCR_rep_std=lcr_rep.std(ddof=0),
            violation_rate=k_viol / n, viol_ci_low=lo, viol_ci_high=hi,
            CUT_mean=g0.cut.mean(), CUT_p95=g0.cut.quantile(0.95), MAPD=(g0.p_mi_src - g0.p_mi_fu).abs().mean(),
            acc_src=g0.correct_src.mean(), acc_fu=g0.correct_fu.mean(),
            harmful=int((g0.flip_type == "harmful").sum()), beneficial=int((g0.flip_type == "beneficial").sum()),
            MI_to_Normal=int((g0.direction == "MI->Normal").sum()), Normal_to_MI=int((g0.direction == "Normal->MI").sum()),
            confident_flips=int(g0.confident_flip.sum()),
            p_violation_gt_tau1=p_bin,                               # H0: violation rate <= tau1
            p_accuracy_change=exact_mcnemar(b, c),                    # McNemar on correctness before/after
            p_flip_symmetry_legacy=exact_mcnemar(int(((g0.pred_src == 1) & (g0.pred_fu == 0)).sum()),
                                                 int(((g0.pred_src == 0) & (g0.pred_fu == 1)).sum())),
            tau1=tau1, tau2=mr.tau2,
            example_ids=",".join(map(str, g0[g0.violation].sort_values("conf_src", ascending=False).sample_id.head(5))),
        ))
    res = pd.DataFrame(out)
    res["p_holm"] = np.nan
    for (m, s), idx in res.groupby(["model", "seed"]).groups.items():
        res.loc[idx, "p_holm"] = multipletests(res.loc[idx, "p_violation_gt_tau1"].fillna(1), method="holm")[1]
    inv = res.expect == "invariant"
    res["MR_holds"] = np.where(inv, (res.LCR <= res.tau1) & (res.CUT_mean <= res.tau2), res.violation_rate <= res.tau1)
    res["significant_violation"] = res.p_holm < ALPHA
    return res


summary = summarize(log)
summary.to_csv(os.path.join(OUT_DIR, "tables", "mr_summary.csv"), index=False)
show = ["model", "seed", "mr", "param", "LCR", "violation_rate", "viol_ci_low", "viol_ci_high", "CUT_mean",
        "harmful", "MI_to_Normal", "confident_flips", "p_holm", "MR_holds", "example_ids"]
print(summary[show].round(4).to_string(index=False))


agg = (summary.groupby(["model", "mr"], sort=False)
       .agg(LCR_mean=("LCR", "mean"), LCR_std=("LCR", "std"), LCR_max=("LCR", "max"),
            CUT_mean=("CUT_mean", "mean"), CUT_std=("CUT_mean", "std"), CUT_max=("CUT_mean", "max"),
            n_params=("param", "nunique"), n_params_failed=("MR_holds", lambda v: int((~v).sum())))
       .reset_index())
agg.to_csv(os.path.join(OUT_DIR, "tables", "mr_aggregate.csv"), index=False)
print(agg.round(4).to_string(index=False))


if len(TRAIN_SEEDS) > 1:
    over_seeds = (summary.groupby(["model", "mr", "param"], sort=False)
                  .agg(LCR_mean=("LCR", "mean"), LCR_std=("LCR", "std"),
                       CUT_mean=("CUT_mean", "mean"), CUT_std=("CUT_mean", "std")).reset_index())
    over_seeds.to_csv(os.path.join(OUT_DIR, "tables", "mr_over_seeds.csv"), index=False)


fams = [m for m in MRS if len(m.params) > 1]
ncol = 4
fig, axes = plt.subplots(int(np.ceil(len(fams) / ncol)), ncol, figsize=(4.2 * ncol, 3.0 * np.ceil(len(fams) / ncol)))
for ax, mr in zip(axes.flat, fams):
    for m in MODELS:
        d = summary[(summary.model == m) & (summary.mr == mr.name)].groupby("param_idx").LCR.agg(["mean", "std"])
        ax.errorbar(range(len(d)), d["mean"], yerr=d["std"].fillna(0), marker="o", label=m, capsize=2)
    ax.axhline(mr.tau1, color="grey", ls=":", lw=1)
    ax.set_xticks(range(len(mr.params)), [str(p) for p in mr.params], rotation=45, fontsize=7)
    ax.set_title(mr.name, fontsize=9); ax.set_xlabel(mr.unit, fontsize=7); ax.set_ylabel("LCR")
for ax in list(axes.flat)[len(fams):]:
    ax.axis("off")
axes.flat[0].legend(fontsize=7)
fig.tight_layout(); savefig(fig, "lcr_curves.png"); plt.show()


def breaking_points(log):
    """For every model/seed/invariant MR and ECG: first severity level whose (repeat-0) prediction flips."""
    d = log[(log.expect == "invariant") & (log.repeat == 0)]
    first = (d[d.flip].groupby(["model", "seed", "mr", "sample_id"]).param_idx.min().rename("break_idx"))
    base = d[d.param_idx == 0][["model", "seed", "mr", "sample_id", "y_true", "pred_src", "conf_src"]]
    bp = base.merge(first.reset_index(), how="left", on=["model", "seed", "mr", "sample_id"])
    bp["broken"] = bp.break_idx.notna()
    bp["break_param"] = [MR_BY_NAME[r].params[int(i)] if not np.isnan(i) else np.nan for r, i in zip(bp.mr, bp.break_idx)]
    return bp


bp = breaking_points(log)
bp.to_csv(os.path.join(OUT_DIR, "tables", "breaking_points.csv.gz"), index=False)

bp_summary = (bp.groupby(["model", "seed", "mr"], sort=False)
              .agg(n=("sample_id", "size"), broken=("broken", "mean"),
                   median_break_param=("break_param", "median"),
                   broken_at_mildest=("break_idx", lambda v: float((v == 0).mean())))
              .reset_index())
print(bp_summary.round(4).to_string(index=False))
bp_summary.to_csv(os.path.join(OUT_DIR, "tables", "breaking_point_summary.csv"), index=False)

# most fragile ECGs: break at the mildest level, ranked by original confidence (confident failures first)
fragile = (bp[bp.broken].sort_values(["break_idx", "conf_src"], ascending=[True, False])
           .groupby(["model", "seed", "mr"]).head(10))
fragile.to_csv(os.path.join(OUT_DIR, "tables", "most_fragile_ecgs.csv"), index=False)
print(fragile.head(30).to_string(index=False))

# survival curve: fraction of ECGs still unbroken vs severity level
fig, axes = plt.subplots(int(np.ceil(len(fams) / ncol)), ncol, figsize=(4.2 * ncol, 3.0 * np.ceil(len(fams) / ncol)))
for ax, mr in zip(axes.flat, [m for m in fams if m.expect == "invariant"]):
    for m in MODELS:
        d = bp[(bp.model == m) & (bp.mr == mr.name)]
        surv = [1 - ((d.break_idx <= i) & d.broken).mean() for i in range(len(mr.params))]
        ax.step(range(len(mr.params)), surv, where="post", label=m)
    ax.set_xticks(range(len(mr.params)), [str(p) for p in mr.params], rotation=45, fontsize=7)
    ax.set_ylim(0, 1.02); ax.set_title(mr.name, fontsize=9); ax.set_ylabel("unbroken fraction")
for ax in list(axes.flat)[len([m for m in fams if m.expect == 'invariant']):]:
    ax.axis("off")
axes.flat[0].legend(fontsize=7)
fig.tight_layout(); savefig(fig, "breaking_point_survival.png"); plt.show()

# %% [markdown]
# ## 9. Where do failures happen?
# ### 9a. Boundary cases vs confident failures

# %%
d = log[(log.expect == "invariant") & (log.repeat == 0)].copy()
d["conf_bin"] = pd.cut(d.conf_src, [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0], include_lowest=True)
conf_tab = d.groupby(["model", "conf_bin"], observed=True).agg(flip_rate=("flip", "mean"), n=("flip", "size")).reset_index()
conf_tab.to_csv(os.path.join(OUT_DIR, "tables", "flip_rate_vs_confidence.csv"), index=False)
fig, ax = plt.subplots(figsize=(7, 3.5))
for m in MODELS:
    t_ = conf_tab[conf_tab.model == m]
    ax.plot(t_.conf_bin.astype(str), t_.flip_rate, marker="o", label=m)
ax.set_xlabel("confidence of the original prediction"); ax.set_ylabel("flip rate (all invariant MRs)")
ax.legend(); ax.tick_params(axis="x", rotation=30)
fig.tight_layout(); savefig(fig, "flip_rate_vs_confidence.png"); plt.show()
print(conf_tab.to_string(index=False))

# %% [markdown]
# ### 9b. ECGs that fail several MRs (co-failure at mild severity)

# %%
mild = bp.assign(mild_fail=bp.broken & (bp.break_idx < MILD_LEVELS))
for (m, s), g in mild.groupby(["model", "seed"]):
    M = g.pivot_table(index="sample_id", columns="mr", values="mild_fail", aggfunc="max").fillna(False).astype(bool)
    counts = M.sum(1)
    print(f"\n{m} seed {s}: ECGs failing >= 1 MR mildly: {(counts >= 1).mean():.3f}, >= 3 MRs: {(counts >= 3).mean():.3f}")
    print("most-failing ECGs (sample_id: #MRs):", counts.sort_values(ascending=False).head(10).to_dict())
    combos = M.apply(lambda r: " + ".join(M.columns[r.values]) or "(none)", axis=1).value_counts().head(10)
    print("most frequent failure combinations:\n", combos.to_string())
    inter = (M.T.astype(int) @ M.astype(int)).values
    union = M.sum(0).values[:, None] + M.sum(0).values[None, :] - inter
    jac = np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(jac, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(M.columns)), M.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(M.columns)), M.columns, fontsize=7)
    fig.colorbar(im, ax=ax, label="Jaccard overlap of failing ECGs")
    ax.set_title(f"Co-failure at mild severity: {m} (seed {s})", fontsize=9)
    fig.tight_layout(); savefig(fig, f"cofailure_{m}_seed{s}.png"); plt.show()
    out = desc_test.merge(counts.rename("n_mild_failures").reset_index(), on="sample_id", how="left")
    out.to_csv(os.path.join(OUT_DIR, "tables", f"per_ecg_failures_{m}_seed{s}.csv"), index=False)


feat_cols = ["r_peak_ms", "beat_len_ms", "amplitude", "mean_level", "energy", "dominant_freq_hz", "y_true"]
rules_txt = []
for (m, s, mrn), g in mild.groupby(["model", "seed", "mr"]):
    z = g.merge(desc_test, on=["sample_id", "y_true"])
    pos = int(z.mild_fail.sum())
    if pos < 20 or pos > len(z) - 20:
        continue
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced", random_state=0)
    tree.fit(z[feat_cols], z.mild_fail)
    bal = balanced_accuracy_score(z.mild_fail, tree.predict(z[feat_cols]))
    txt = (f"\n=== {m} seed {s} | {mrn} | {pos}/{len(z)} ECGs fail at mild severity | "
           f"tree balanced acc {bal:.2f} ===\n" + export_text(tree, feature_names=feat_cols, show_weights=True))
    rules_txt.append(txt)
    print(txt)
with open(os.path.join(OUT_DIR, "tables", "failure_rules.txt"), "w") as f:
    f.write("\n".join(rules_txt))


pair_rows = []
if len(MODELS) == 2:
    m1, m2 = MODELS
    d0 = log[log.repeat == 0]
    for s in TRAIN_SEEDS:
        a = d0[(d0.model == m1) & (d0.seed == s)].set_index(["mr", "param", "sample_id"]).violation
        b = d0[(d0.model == m2) & (d0.seed == s)].set_index(["mr", "param", "sample_id"]).violation
        j = pd.concat([a.rename("v1"), b.rename("v2")], axis=1).dropna()
        for (mrn, param), g in j.groupby(level=[0, 1], sort=False):
            only1, only2 = int((g.v1 & ~g.v2).sum()), int((~g.v1 & g.v2).sum())
            pair_rows.append(dict(seed=s, mr=mrn, param=param, n=len(g), viol_m1=g.v1.mean(), viol_m2=g.v2.mean(),
                                  only_m1_violates=only1, only_m2_violates=only2, p_mcnemar=exact_mcnemar(only1, only2)))
pairs = pd.DataFrame(pair_rows)
if len(pairs):
    pairs["p_holm"] = multipletests(pairs.p_mcnemar, method="holm")[1]
    pairs["more_robust"] = np.where(pairs.p_holm >= ALPHA, "no significant difference",
                                    np.where(pairs.only_m1_violates < pairs.only_m2_violates, MODELS[0], MODELS[1]))
    pairs.to_csv(os.path.join(OUT_DIR, "tables", "model_comparison_paired.csv"), index=False)
    print(pairs.round(4).to_string(index=False))


tau_from_seeds = {}
if len(TRAIN_SEEDS) > 1:
    for m in MODELS:
        preds = {s: predict_proba(trained[(m, s)], X_test, BATCH[m]).argmax(1) for s in TRAIN_SEEDS}
        lcrs = [float((preds[a] != preds[b]).mean()) for a, b in itertools.combinations(TRAIN_SEEDS, 2)]
        tau_from_seeds[m] = max(lcrs)
        print(f"{m}: label disagreement between seeds (no transformation): mean {np.mean(lcrs):.4f}, "
              f"max {max(lcrs):.4f} -> suggested tau1 = {max(lcrs):.4f}")
    if CALIBRATE_TAU_FROM_SEEDS:
        summary = summarize(log, tau1_override=tau_from_seeds)
        summary.to_csv(os.path.join(OUT_DIR, "tables", "mr_summary_calibrated_tau.csv"), index=False)
        print(summary.groupby(["model", "mr"]).MR_holds.mean().unstack(0).round(2).to_string())
else:
    print("Train with >= 2 seeds (TRAIN_SEEDS) to calibrate tau1 from seed-to-seed variability.")


@torch.no_grad()
def occlusion_map(model, x, cls, batch, win=10, stride=2):
    """Drop in P(cls) when a window of the beat is set to 0 (the padding value): where the model looks."""
    base = predict_proba(model, x[None], batch)[0, cls]
    starts = list(range(0, T - win + 1, stride))
    occ = np.repeat(x[None], len(starts), 0)
    for k, s0 in enumerate(starts):
        occ[k, s0:s0 + win] = 0
    drop = base - predict_proba(model, occ, batch)[:, cls]
    heat = np.zeros(T); cnt = np.zeros(T)
    for k, s0 in enumerate(starts):
        heat[s0:s0 + win] += drop[k]; cnt[s0:s0 + win] += 1
    return heat / np.maximum(cnt, 1)


cand = log[(log.expect == "invariant") & (log.repeat == 0) & log.confident_flip]
seed0 = TRAIN_SEEDS[0]
tt = np.arange(T) / FS * 1000
for m in MODELS:
    c = (cand[(cand.model == m) & (cand.seed == seed0)]
         .assign(is_missed_mi=lambda z: z.direction == "MI->Normal")
         .sort_values(["param_idx", "is_missed_mi", "conf_src"], ascending=[True, False, False])
         .drop_duplicates("mr").head(N_CASE_STUDIES))
    model = trained[(m, seed0)]
    for _, r in c.iterrows():
        mr = MR_BY_NAME[r.mr]
        i = int(np.where(sid_test == r.sample_id)[0][0])
        x0 = X_test[i]
        param = mr.params[int(r.param_idx)]          # original object: same random draw as in the MT run
        x1 = apply_mr(mr, X_test[i:i + 1], param, 0)[0]
        heat = occlusion_map(model, x0, int(r.pred_src), BATCH[m])
        fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
        ax[0].plot(tt, x0, label=f"original: {CLASS_NAMES[int(r.pred_src)]} (p={r.conf_src:.2f})", lw=1.5)
        ax[0].plot(tt, x1, label=f"{r.mr}={r.param}: {CLASS_NAMES[int(r.pred_fu)]} (p={r.conf_fu:.2f})", lw=1.2, alpha=0.8)
        ax[0].set_title(f"{m} | ECG {r.sample_id} (true {CLASS_NAMES[int(r.y_true)]}) | {r.direction}, {r.flip_type} flip",
                        fontsize=10)
        ax[0].legend(fontsize=8); ax[0].set_ylabel("amplitude")
        ax[1].fill_between(tt, heat, color="tab:red", alpha=0.5)
        ax[1].set_ylabel("occlusion\nΔp"); ax[1].set_xlabel("time (ms)")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "case_studies", f"{m}_ecg{r.sample_id}_{r.mr}.png"), dpi=150)
        plt.show()


if RUN_AUGMENTATION:
    aug_trained, aug_failing = {}, {}
    for m in MODELS:
        s_m = summary[(summary.model == m) & (summary.expect == "invariant") & (summary.param_idx < MILD_LEVELS)]
        failing = sorted(s_m[~s_m.MR_holds].mr.unique())
        aug_failing[m] = failing
        print(f"{m}: augmenting for {failing}")
        if not failing:
            continue

        def augment(xb, g, failing=failing):
            mr = MR_BY_NAME[failing[g.integers(len(failing))]]
            param = mr.params[g.integers(min(MILD_LEVELS, len(mr.params)))]
            return mr.fn(xb.copy(), param, np.random.default_rng(int(g.integers(2**31)))).astype(np.float32)

        for s in TRAIN_SEEDS:
            path = os.path.join(OUT_DIR, "models", f"{m}+aug_seed{s}.pt")
            if os.path.exists(path):
                mdl = build_model(m).to(device); mdl.load_state_dict(torch.load(path, map_location=device))
            else:
                mdl = train_model(m, s, augment_fn=augment, tag="+aug"); torch.save(mdl.state_dict(), path)
            aug_trained[(m + "+aug", s)] = mdl
    if aug_trained:
        log_aug = run_mt(aug_trained, X_test, y_test, sid_test, tag="_aug")
        summary_aug = summarize(log_aug)
        before = summary.assign(model=summary.model)
        after = summary_aug.assign(model=summary_aug.model.str.replace("+aug", "", regex=False))
        cmp_ = before.merge(after, on=["model", "seed", "mr", "param"], suffixes=("_before", "_after"))
        cmp_ = cmp_[["model", "seed", "mr", "param", "LCR_before", "LCR_after", "CUT_mean_before", "CUT_mean_after",
                     "acc_src_before", "acc_src_after", "MR_holds_before", "MR_holds_after"]]
        cmp_["augmented_for"] = [r.mr in aug_failing.get(r.model, []) for r in cmp_.itertuples()]
        cmp_.to_csv(os.path.join(OUT_DIR, "tables", "augmentation_before_after.csv"), index=False)
        print(cmp_.groupby(["model", "augmented_for"])[["LCR_before", "LCR_after", "acc_src_before", "acc_src_after"]]
              .mean().round(4).to_string())

H2H_BOOT = 2000
h2h_rows = []
if len(MODELS) == 2:
    m1, m2 = MODELS
    rng_b = np.random.default_rng(0)

    def paired_boot(a, b):
        """Mean of (a - b) over ECGs, 95% percentile CI and two-sided bootstrap p-value (paired resampling)."""
        d = np.asarray(a, float) - np.asarray(b, float)
        bs = d[rng_b.integers(0, len(d), (H2H_BOOT, len(d)))].mean(1)
        p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())) if d.std() > 0 else (1.0 if d.mean() == 0 else 0.0)
        return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), max(p, 1 / H2H_BOOT) if d.std() > 0 else p

    perf["n_params"] = [sum(p.numel() for p in trained[(r.model, r.seed)].parameters()) for r in perf.itertuples()]
    perf.to_csv(os.path.join(OUT_DIR, "tables", "test_performance.csv"), index=False)

    d0 = log[log.repeat == 0]
    for s in TRAIN_SEEDS:
        ds = d0[d0.seed == s]
        # 1) clean accuracy (one row per ECG)
        src = ds.drop_duplicates(["model", "sample_id"]).pivot(index="sample_id", columns="model", values="correct_src")
        ca, cb = src[m1].values.astype(bool), src[m2].values.astype(bool)
        est, lo, hi, _ = paired_boot(ca, cb)
        h2h_rows.append(dict(seed=s, criterion="clean accuracy", family="-", mr="(all)", better="higher",
                             m1=ca.mean(), m2=cb.mean(), diff=est, ci_low=lo, ci_high=hi,
                             p=exact_mcnemar(int((ca & ~cb).sum()), int((~ca & cb).sum()))))
        # 2-4) per MR, averaged over severity levels per ECG
        for mrn, g in ds.groupby("mr", sort=False):
            mr = MR_BY_NAME[mrn]
            per_ecg = g.groupby(["model", "sample_id"]).agg(
                robust_acc=("correct_fu", "mean"), viol=("violation", "mean"),
                missed_mi=("direction", lambda v: (v == "MI->Normal").mean())).unstack(0)
            crits = [("violation rate", "viol", "lower")]
            if mr.expect == "invariant":
                crits = [("robust accuracy", "robust_acc", "higher")] + crits + [("missed MI (MI->Normal)", "missed_mi", "lower")]
            for cname, col, better in crits:
                a_, b_ = per_ecg[(col, m1)].values, per_ecg[(col, m2)].values
                est, lo, hi, p = paired_boot(a_, b_)
                h2h_rows.append(dict(seed=s, criterion=cname, family=mr.family, mr=mrn, better=better,
                                     m1=a_.mean(), m2=b_.mean(), diff=est, ci_low=lo, ci_high=hi, p=p))

h2h = pd.DataFrame(h2h_rows)
if len(h2h):
    h2h["p_holm"] = np.nan
    for s, idx in h2h.groupby("seed").groups.items():
        h2h.loc[idx, "p_holm"] = multipletests(h2h.loc[idx, "p"], method="holm")[1]
    m1_better = np.where(h2h.better == "higher", h2h["diff"] > 0, h2h["diff"] < 0)
    h2h["winner"] = np.where(h2h.p_holm >= ALPHA, "tie", np.where(m1_better, MODELS[0], MODELS[1]))
    h2h.to_csv(os.path.join(OUT_DIR, "tables", "head_to_head.csv"), index=False)

    
    score = (h2h.groupby(["seed", "criterion", "family"]).winner.value_counts().unstack(fill_value=0)
             .reindex(columns=[MODELS[0], MODELS[1], "tie"], fill_value=0).reset_index())
    score.to_csv(os.path.join(OUT_DIR, "tables", "head_to_head_scorecard.csv"), index=False)
    print(score.to_string(index=False))

    
    if len(TRAIN_SEEDS) > 1:
        cons = (h2h.groupby(["criterion", "mr"]).winner.value_counts().unstack(fill_value=0)
                .reindex(columns=[MODELS[0], MODELS[1], "tie"], fill_value=0))
        cons.to_csv(os.path.join(OUT_DIR, "tables", "head_to_head_over_seeds.csv"))
        print(cons.to_string())

    
    fp = h2h[(h2h.seed == TRAIN_SEEDS[0]) & (h2h.criterion == "robust accuracy")].sort_values("diff")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(fp) + 1.5))
    yy = np.arange(len(fp))
    col = ["tab:blue" if w == MODELS[0] else "tab:orange" if w == MODELS[1] else "grey" for w in fp.winner]
    for yi, (d_, lo_, hi_, c_) in enumerate(zip(fp["diff"], fp.ci_low, fp.ci_high, col)):
        ax.plot([lo_, hi_], [yi, yi], color=c_, lw=1.5)
        ax.scatter([d_], [yi], color=c_, zorder=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(yy, fp.mr, fontsize=8)
    ax.set_xlabel(f"robust accuracy: {MODELS[0]} − {MODELS[1]}  (> 0: {MODELS[0]} better)")
    ax.set_title("Head-to-head robust accuracy per MR (95% paired bootstrap CI; colour = Holm-significant winner)",
                 fontsize=9)
    fig.tight_layout(); savefig(fig, "head_to_head_forest.png"); plt.show()

   
    for s in TRAIN_SEEDS:
        hs = h2h[h2h.seed == s]
        clean = hs[hs.criterion == "clean accuracy"].iloc[0]
        print(f"\n===== Verdict, seed {s} =====")
        print(f"Clean accuracy: {MODELS[0]} {clean.m1:.4f} vs {MODELS[1]} {clean.m2:.4f} "
              f"(diff {clean['diff']:+.4f} [{clean.ci_low:+.4f}, {clean.ci_high:+.4f}], McNemar p = {clean.p:.3g}) "
              f"-> {clean.winner}")
        for cname in ["robust accuracy", "violation rate", "missed MI (MI->Normal)"]:
            w = hs[hs.criterion == cname].winner.value_counts()
            n_ = int(w.sum())
            print(f"{cname:24s}: {MODELS[0]} better in {w.get(MODELS[0], 0)}/{n_} MRs, "
                  f"{MODELS[1]} better in {w.get(MODELS[1], 0)}/{n_}, no significant difference in {w.get('tie', 0)}/{n_}")
        fam = (hs[hs.criterion == "robust accuracy"].groupby("family").winner.value_counts().unstack(fill_value=0))
        print("robust accuracy wins by family:\n" + fam.to_string())
    print("\nParameters:", perf.groupby("model").n_params.first().to_dict(),
          "(the models differ in size: mention this when interpreting the comparison)")


def fmt_ci(r):
    return f"{r.violation_rate:.3f} [{r.viol_ci_low:.3f}, {r.viol_ci_high:.3f}]"


bp_med = bp.groupby(["model", "seed", "mr"]).break_param.median()
for m in MODELS:
    s0 = summary[(summary.model == m) & (summary.seed == TRAIN_SEEDS[0])].copy()
    s0["Violation rate [95% CI]"] = s0.apply(fmt_ci, axis=1)
    s0["Median break"] = [bp_med.get((m, TRAIN_SEEDS[0], r), np.nan) for r in s0.mr]
    s0["mr"] = s0.mr.str.replace("_", " ")
    tab = s0.rename(columns={"mr": "MR", "param": "Param", "harmful": "Correct$\\to$wrong", "MI_to_Normal": "MI$\\to$Normal",
                             "confident_flips": "Confident flips", "example_ids": "Example IDs", "MR_holds": "Holds"})
    cols = ["MR", "Param", "Violation rate [95% CI]", "Correct$\\to$wrong", "MI$\\to$Normal", "Median break",
            "Confident flips", "Holds", "Example IDs"]
    tab[cols].to_latex(os.path.join(OUT_DIR, "tables", f"table_{m}.tex"), index=False, float_format="%.3f", escape=False,
                       caption=f"Metamorphic test results for {m.replace('_', ' ')} (N = {len(X_test)} test ECGs, "
                               f"seed {TRAIN_SEEDS[0]}).",
                       label=f"tab:mt_{m.replace('_', '-')}", longtable=True)
agg.assign(mr=agg.mr.str.replace("_", " ")).to_latex(os.path.join(OUT_DIR, "tables", "table_aggregate.tex"), index=False, float_format="%.4f",
             caption="LCR and CUT (Jensen--Shannon, base 2) aggregated over the parameters of each MR.",
             label="tab:mt_aggregate")
perf.assign(model=perf.model.str.replace("_", " ")).to_latex(os.path.join(OUT_DIR, "tables", "table_performance.tex"), index=False, float_format="%.4f",
              caption="Test performance of both models on the shared test set.", label="tab:perf")
if len(h2h):
    h2h_tex = h2h[h2h.seed == TRAIN_SEEDS[0]].copy()
    h2h_tex["95% CI"] = [f"[{l:+.3f}, {h:+.3f}]" for l, h in zip(h2h_tex.ci_low, h2h_tex.ci_high)]
    h2h_tex = h2h_tex.assign(mr=h2h_tex.mr.str.replace("_", " "), winner=h2h_tex.winner.str.replace("_", " "),
                             criterion=h2h_tex.criterion.str.replace("->", "$\\to$", regex=False))
    h2h_tex[["criterion", "mr", "m1", "m2", "diff", "95% CI", "p_holm", "winner"]].rename(
        columns={"m1": MODELS[0].replace("_", " "), "m2": MODELS[1].replace("_", " "), "diff": "difference",
                 "p_holm": "p (Holm)"}).to_latex(
        os.path.join(OUT_DIR, "tables", "table_head_to_head.tex"), index=False, float_format="%.3f", escape=False,
        longtable=True, label="tab:head-to-head",
        caption="Head-to-head comparison on the same test ECGs (difference = Model 01 $-$ Model 02, "
                "95\\% paired bootstrap CI).")
print("Tables written to", os.path.join(OUT_DIR, "tables"))
for f_ in sorted(os.listdir(os.path.join(OUT_DIR, "tables"))):
    print("  ", f_)
