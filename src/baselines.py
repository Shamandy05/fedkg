"""Stage 2 - reference setups: local-only (one model per factory) and centralized (pooled).
Usage:  python baselines.py --seeds 0 1 2 3 4 --epochs 30
Writes results/baselines.csv (one row per seed x setup x eval-factory)."""
import argparse, copy
from pathlib import Path
import numpy as np, pandas as pd, torch
from data import build_all
from metrics import rmse, nasa_score
from models import LSTMRUL, train_epochs, predict

TRAIN, HELD = ["FD001", "FD002", "FD003"], "FD004"
OUT = Path(__file__).resolve().parents[1] / "results"


def fit_early_stop(Xtr, ytr, Xva, yva, epochs, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    m, best, best_state = LSTMRUL(), 1e9, None
    for _ in range(epochs):
        train_epochs(m, Xtr, ytr, 1, device=device)
        v = rmse(yva, predict(m, Xva, device))
        if v < best: best, best_state = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for seed in a.seeds:
        F = build_all(seed=seed)
        evals = lambda m, setup: [rows.append(dict(seed=seed, setup=setup, eval=n,
                    rmse=rmse(F[n].y_test, p := predict(m, F[n].X_test, dev)), score=nasa_score(F[n].y_test, p)))
                    for n in TRAIN + [HELD]]
        for n in TRAIN:
            f = F[n]; evals(fit_early_stop(f.X_train, f.y_train, f.X_val, f.y_val, a.epochs, seed, dev), f"local_{n}")
        cat = lambda k: np.concatenate([getattr(F[n], k) for n in TRAIN])
        evals(fit_early_stop(cat("X_train"), cat("y_train"), cat("X_val"), cat("y_val"), a.epochs, seed, dev), "centralized")
        print(pd.DataFrame(rows).query("seed==@seed").pivot(index="setup", columns="eval", values="rmse").round(2))
    OUT.mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(OUT / "baselines.csv", index=False)


if __name__ == "__main__":
    main()
