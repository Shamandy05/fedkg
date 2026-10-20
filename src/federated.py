"""Stage 3 - Federated learning: FedAvg vs FedProx (simulated, in one process).
Only model weights move between server and factories; raw windows never leave a client.
Clients also send one scalar (local validation RMSE) so the server can pick the best round.

Usage:  python federated.py --seeds 0 1 2 3 4 --rounds 30 --local-epochs 1 --mu 0.01
Writes results/federated.csv
"""
import argparse, copy
from pathlib import Path
import numpy as np, pandas as pd, torch
from data import build_all
from metrics import rmse, nasa_score
from models import LSTMRUL, train_epochs, predict

TRAIN, HELD = ["FD001", "FD002", "FD003"], "FD004"
OUT = Path(__file__).resolve().parents[1] / "results"


def n_bytes(model):
    return sum(p.numel() for p in model.parameters()) * 4  # float32


def fedavg_aggregate(states, weights):
    w = np.asarray(weights, float) / np.sum(weights)
    return {k: sum(wi * s[k].float() for wi, s in zip(w, states)) for k in states[0]}


def run_fl(F, strategy, rounds, local_epochs, mu, seed, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    gmodel = LSTMRUL().to(dev)
    sizes = [len(F[n].y_train) for n in TRAIN]
    best, best_state, log = 1e9, None, []
    comm = 0
    for r in range(1, rounds + 1):
        states, val_rmse = [], []
        gparams = [p.detach().clone() for p in gmodel.parameters()]
        for n in TRAIN:
            local = copy.deepcopy(gmodel)
            train_epochs(local, F[n].X_train, F[n].y_train, local_epochs, device=dev,
                         prox_mu=mu if strategy == "fedprox" else 0.0, global_params=gparams)
            states.append({k: v.detach() for k, v in local.state_dict().items()})
        comm += 2 * len(TRAIN) * n_bytes(gmodel)  # download + upload per client
        gmodel.load_state_dict(fedavg_aggregate(states, sizes))
        # clients evaluate the NEW global model on their own val set, report one number each
        v = np.average([rmse(F[n].y_val, predict(gmodel, F[n].X_val, dev)) for n in TRAIN], weights=sizes)
        log.append(dict(round=r, val_rmse=v, comm_MB=comm / 1e6))
        if v < best: best, best_state, best_round = v, copy.deepcopy(gmodel.state_dict()), r
    gmodel.load_state_dict(best_state)
    return gmodel, best_round, comm, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--ft-epochs", type=int, default=3)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows, curves = [], []
    for seed in a.seeds:
        F = build_all(seed=seed)
        for strat in ["fedavg", "fedprox"]:
            m, br, comm, log = run_fl(F, strat, a.rounds, a.local_epochs, a.mu, seed, dev)
            for n in TRAIN + [HELD]:
                p = predict(m, F[n].X_test, dev)
                rows.append(dict(seed=seed, setup=strat, eval=n, rmse=rmse(F[n].y_test, p),
                                 score=nasa_score(F[n].y_test, p), best_round=br, comm_MB=comm / 1e6))
            curves += [dict(seed=seed, setup=strat, **l) for l in log]
            # Personalization: each factory fine-tunes the global model on its own data (no extra
            # communication). Held-out FD004 has no training data, so it keeps the global model.
            for n in TRAIN:
                ft = copy.deepcopy(m)
                train_epochs(ft, F[n].X_train, F[n].y_train, a.ft_epochs, lr=3e-4, device=dev)
                p = predict(ft, F[n].X_test, dev)
                rows.append(dict(seed=seed, setup=f"{strat}_ft", eval=n, rmse=rmse(F[n].y_test, p),
                                 score=nasa_score(F[n].y_test, p), best_round=br, comm_MB=comm / 1e6))
        print(pd.DataFrame(rows).query("seed==@seed").pivot(index="setup", columns="eval", values="rmse").round(2))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "federated.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "federated_curves.csv", index=False)


if __name__ == "__main__":
    main()
