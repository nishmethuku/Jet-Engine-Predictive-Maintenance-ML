"""Export LSTM weights, real FD001 windows and PyTorch outputs for the C++ port.

Run from the repo root: python cpp/export.py
"""
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
from lstm_model import LSTMRegressor, make_windows

blob = torch.load("lstm_rul_model.pt", map_location="cpu", weights_only=True)
model = LSTMRegressor(n_features=blob["n_features"])
model.load_state_dict(blob["state_dict"])
model.eval()

df = pd.read_csv("nasa_cmapss_FD001_scaled.csv")
X, y, _, _ = make_windows(df, np.sort(df["unit_number"].unique()))

s = blob["state_dict"]
with open("cpp/weights.bin", "wb") as f:
    for layer in (0, 1):
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            f.write(s[f"lstm.{name}_l{layer}"].numpy().astype("<f4").tobytes())
    for name in ("head.weight", "head.bias"):
        f.write(s[name].numpy().astype("<f4").tobytes())

torch.set_num_threads(1)
with torch.no_grad():
    ref = np.concatenate([model(torch.from_numpy(X[i:i + 1024])).numpy() for i in range(0, len(X), 1024)])
with open("cpp/data.bin", "wb") as f:
    f.write(np.array([len(X)], dtype="<i4").tobytes())
    for a in (X, y, ref):
        f.write(a.astype("<f4").tobytes())

import time
times = []
for _ in range(5):
    t = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            model(torch.from_numpy(X[i:i + 1024]))
    times.append(time.perf_counter() - t)
print(f"windows={len(X)}  PyTorch 1-thread, batch 1024: {len(X) / np.median(times):,.0f} windows/s")
