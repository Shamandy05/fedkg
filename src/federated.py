"""Stage 4 - Federated learning (simulated in one process): FedAvg, FedProx, personalization.

Only model weights move between server and factories; raw windows never leave a client.
Each round every client also reports ONE scalar (validation RMSE of the new global model on its
own validation engines) so the server can keep the best round (a documented, minor leak).

Usage:  python federated.py --seeds 0 1 2 3 4 5 6 7 8 9 --rounds 20
Writes results/federated.csv, results/federated_curves.csv, results/mia.csv
"""
from __future__ import annotations
import argparse, copy, time
import numpy as np, pandas as pd, torch
from common import OUT, TRAIN, HELD, setup_torch, seed_all, append_rows, done_keys
from data import build_all, Factory
from metrics import rmse, nasa_score, mia_auc
from models import LSTMRUL, train_epochs, predict, per_sample_loss, n_params
from secagg import secure_fedavg


def n_bytes(model, bytes_per_param=4):
    return n_params(model) * bytes_per_param


def fedavg_aggregate(states, weights):
    w = np.asarray(weights, float) / np.sum(weights)
    return {k: sum(wi * s[k].float() for wi, s in zip(w, states)) for k in states[0]}


def run_fl(clients: list[Factory], strategy="fedavg", rounds=20, local_epochs=1, mu=0.01, seed=0,
           dev="cpu", secure=False, model_fn=LSTMRUL):
    """Generic FL loop over any list of clients. Returns (best global model, best round,
    total communication in bytes, per-round log)."""
    seed_all(seed)
    gen = torch.Generator().manual_seed(seed)
    gmodel = model_fn().to(dev)
    sizes = [c.n for c in clients]
    best, best_state, best_round, log, comm = np.inf, None, 0, [], 0
    down, up = n_bytes(gmodel), n_bytes(gmodel, 8 if secure else 4)  # SecAgg uploads int64
    for r in range(1, rounds + 1):
        gparams = [p.detach().clone() for p in gmodel.parameters()]
        states = []
        for c in clients:
            local = copy.deepcopy(gmodel)
            train_epochs(local, c.X_train, c.y_train, local_epochs, device=dev, gen=gen,
                         prox_mu=mu if strategy == "fedprox" else 0.0, global_params=gparams)
            states.append({k: v.detach().cpu() for k, v in local.state_dict().items()})
        comm += len(clients) * (down + up)
        new = secure_fedavg(states, sizes, round_seed=seed * 10_000 + r)[0] if secure else fedavg_aggregate(states, sizes)
        gmodel.load_state_dict(new)
        v = float(np.average([rmse(c.y_val, predict(gmodel, c.X_val, dev)) for c in clients], weights=sizes))
        log.append(dict(round=r, val_rmse=v, comm_MB=comm / 1e6))
        if v < best:
            best, best_state, best_round = v, copy.deepcopy(gmodel.state_dict()), r
    gmodel.load_state_dict(best_state)
    return gmodel, best_round, comm, log


def finetune(model, c: Factory, max_epochs=5, lr=3e-4, dev="cpu", seed=0):
    """Personalization: fine-tune the global model on the client's own data, keep the epoch with
    the best LOCAL validation RMSE (epoch 0 = no fine-tuning). Zero extra communication."""
    gen = torch.Generator().manual_seed(seed)
    m = copy.deepcopy(model)
    best, best_state = rmse(c.y_val, predict(m, c.X_val, dev)), copy.deepcopy(m.state_dict())
    for _ in range(max_epochs):
        train_epochs(m, c.X_train, c.y_train, 1, lr=lr, device=dev, gen=gen)
        v = rmse(c.y_val, predict(m, c.X_val, dev))
        if v < best:
            best, best_state = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state)
    return m


def mia_rows(model, F, setup, seed, dev, max_n=5000):
    """Membership inference against the released global model: members = a client's training
    windows, non-members = its validation windows (other engines, same site). Window-level and
    engine-level (mean loss per engine) attack AUC; 0.5 = no measurable leakage."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in TRAIN:
        c = F[n]
        li = rng.choice(len(c.y_train), min(max_n, len(c.y_train)), replace=False)
        lm, ln = per_sample_loss(model, c.X_train[li], c.y_train[li], dev), per_sample_loss(model, c.X_val, c.y_val, dev)
        em = pd.Series(lm).groupby(c.u_train[li]).mean().values
        en = pd.Series(ln).groupby(c.u_val).mean().values
        rows.append(dict(seed=seed, setup=setup, client=n, mia_auc_window=mia_auc(lm, ln),
                         mia_auc_engine=mia_auc(em, en), gen_gap=float(ln.mean() / max(lm.mean(), 1e-9))))
    return rows


def eval_rows(model, F, setup, seed, dev, names, **extra):
    rows = []
    for n in names:
        p = predict(model, F[n].X_test, dev)
        rows.append(dict(seed=seed, setup=setup, eval=n, rmse=rmse(F[n].y_test, p),
                         score=nasa_score(F[n].y_test, p), **extra))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--strategies", nargs="+", default=["fedavg", "fedprox"])
    ap.add_argument("--secure", action="store_true", help="use secure aggregation (pairwise masking)")
    ap.add_argument("--no-cond-norm", action="store_true", help="ablation: no per-condition normalization")
    ap.add_argument("--tag", default="", help="suffix for setup names and output files")
    a = ap.parse_args()
    dev = setup_torch()
    suffix = a.tag + ("_secagg" if a.secure else "")
    out, curves_out = OUT / f"federated{suffix}.csv", OUT / f"federated{suffix}_curves.csv"
    done = done_keys(out, ["seed"])
    for seed in a.seeds:
        if (str(seed),) in done:
            print(f"seed {seed} already in {out.name}, skipping"); continue
        t0 = time.time()
        F = build_all(seed=seed, cond_norm=not a.no_cond_norm)
        rows, curves, mias = [], [], []
        for strat in a.strategies:
            name = strat + ("_secagg" if a.secure else "") + a.tag
            m, br, comm, log = run_fl([F[n] for n in TRAIN], strat, a.rounds, a.local_epochs, a.mu, seed, dev, a.secure)
            rows += eval_rows(m, F, name, seed, dev, TRAIN + [HELD], best_round=br, comm_MB=comm / 1e6)
            curves += [dict(seed=seed, setup=name, **l) for l in log]
            mias += mia_rows(m, F, name, seed, dev)
            if not a.secure and not a.tag:  # personalization (held-out FD004 has no data -> keeps global)
                for n in TRAIN:
                    rows += eval_rows(finetune(m, F[n], dev=dev, seed=seed), F, f"{strat}_ft", seed, dev, [n],
                                      best_round=br, comm_MB=comm / 1e6)
        append_rows(out, rows); append_rows(curves_out, curves); append_rows(OUT / f"mia{suffix}.csv", mias)
        print(f"seed {seed} ({time.time() - t0:.0f}s)\n",
              pd.DataFrame(rows).pivot(index="setup", columns="eval", values="rmse").round(2), flush=True)


if __name__ == "__main__":
    main()
