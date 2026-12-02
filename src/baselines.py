"""Stage 4 reference setups: local-only (one model per factory) and centralized (pooled data).
Centralized training is the "upper bound" FL tries to reach WITHOUT pooling raw data.

Usage:  python baselines.py --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 20
Writes results/baselines.csv (one row per seed x setup x evaluated factory)."""
import argparse, time
import numpy as np, pandas as pd
from common import OUT, TRAIN, HELD, setup_torch, append_rows, done_keys
from data import build_all
from models import fit_early_stop
from federated import eval_rows, mia_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    dev = setup_torch()
    out = OUT / "baselines.csv"
    done = done_keys(out, ["seed"])
    for seed in a.seeds:
        if (str(seed),) in done:
            print(f"seed {seed} already done, skipping"); continue
        t0 = time.time()
        F = build_all(seed=seed)
        rows = []
        for n in TRAIN:
            m, be = fit_early_stop(F[n].X_train, F[n].y_train, F[n].X_val, F[n].y_val, a.epochs, seed, dev)
            rows += eval_rows(m, F, f"local_{n}", seed, dev, TRAIN + [HELD], best_epoch=be)
        cat = lambda k: np.concatenate([getattr(F[n], k) for n in TRAIN])
        m, be = fit_early_stop(cat("X_train"), cat("y_train"), cat("X_val"), cat("y_val"), a.epochs, seed, dev)
        rows += eval_rows(m, F, "centralized", seed, dev, TRAIN + [HELD], best_epoch=be)
        append_rows(out, rows)
        append_rows(OUT / "mia_centralized.csv", mia_rows(m, F, "centralized", seed, dev))
        print(f"seed {seed} ({time.time() - t0:.0f}s)\n",
              pd.DataFrame(rows).pivot(index="setup", columns="eval", values="rmse").round(2), flush=True)


if __name__ == "__main__":
    main()
