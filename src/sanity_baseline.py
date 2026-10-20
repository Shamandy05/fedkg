"""Quick no-GPU sanity check (sklearn): local-only vs centralized, incl. held-out FD004.
Not the project model - it just proves the pipeline produces learnable targets."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from data import build_all
from metrics import rmse, nasa_score

def feats(X):  # last value + window mean + slope per sensor
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    slope = (X * t[None, :, None]).sum(1) / (t ** 2).sum()
    return np.hstack([X[:, -1], X.mean(1), slope])

F = build_all()
TRAIN = ["FD001", "FD002", "FD003"]
def fit(names):
    X = np.vstack([feats(F[n].X_train) for n in names]); y = np.concatenate([F[n].y_train for n in names])
    return HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X, y)
def ev(m, n):
    p = np.clip(m.predict(feats(F[n].X_test)), 0, None); return rmse(F[n].y_test, p), nasa_score(F[n].y_test, p)

print("setup            | own-test RMSE | FD004 (held-out) RMSE / score")
for n in TRAIN:
    m = fit([n]); r, _ = ev(m, n); r4, s4 = ev(m, "FD004")
    print(f"local {n}      | {r:6.2f}        | {r4:6.2f} / {s4:,.0f}")
m = fit(TRAIN)
print("centralized 1-3  | " + "  ".join(f"{n}:{ev(m,n)[0]:.2f}" for n in TRAIN) + f" | {ev(m,'FD004')[0]:6.2f} / {ev(m,'FD004')[1]:,.0f}")
