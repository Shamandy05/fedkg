"""Stage 5 - FedAvg + local DP-SGD (Opacus) inside every factory, swept over epsilon.

Guarantee: (epsilon, delta)-DP per training WINDOW of each factory, over ALL rounds, against
anyone who sees that factory's model updates (server, other factories, eavesdroppers).
Caveat: one engine contributes ~150-300 overlapping windows, so the ENGINE-level guarantee is much
weaker (group privacy, roughly k*epsilon for k windows). This is stated in the report.

eps = inf is the CLIP-ONLY control: same DP pipeline (Poisson sampling, per-sample clipping)
with zero noise -> separates the utility cost of clipping from the cost of noise.

Usage:  python privacy.py --seeds 0 1 2 3 4 --eps 1 3 10 inf --rounds 10
Writes results/privacy.csv and results/mia_dp.csv (resumes per (seed, eps) after a crash).
"""
import argparse, copy, time
import numpy as np, pandas as pd, torch
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from common import OUT, TRAIN, HELD, setup_torch, seed_all, append_rows, done_keys
from data import build_all
from metrics import rmse
from models import LSTMRUL, loader, predict, BS, LR
from federated import fedavg_aggregate, n_bytes, eval_rows, mia_rows

CLIP, DELTA = 1.0, 1e-5


def dp_local_train(model, X, y, epochs, noise, dev):
    model.to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    pmodel, popt, dl = PrivacyEngine(accountant="rdp").make_private(
        module=model, optimizer=opt, data_loader=loader(X, y, BS), noise_multiplier=noise, max_grad_norm=CLIP)
    for _ in range(epochs):
        for xb, yb in dl:
            if len(xb) == 0:  # Poisson sampling can yield an empty batch
                continue
            xb, yb = xb.to(dev), yb.to(dev)
            loss = torch.nn.functional.mse_loss(pmodel(xb), yb)
            popt.zero_grad(); loss.backward(); popt.step()
    return pmodel._module


def spent_epsilon(noise, n, steps):
    """Independent check: epsilon actually spent by one client after all its DP-SGD steps."""
    if noise == 0:
        return float("inf")
    acc = RDPAccountant()
    acc.history = [(noise, BS / n, steps)]
    return float(acc.get_epsilon(DELTA))


def run_dp_fl(F, eps, rounds, local_epochs, seed, dev):
    seed_all(seed)
    g = LSTMRUL(dp=True).to(dev)
    sizes = [F[n].n for n in TRAIN]
    # per factory: the noise that makes ALL its rounds together spend exactly `eps`
    noise = {n: 0.0 if np.isinf(eps) else get_noise_multiplier(
        target_epsilon=eps, target_delta=DELTA, sample_rate=BS / F[n].n, epochs=rounds * local_epochs,
        accountant="rdp") for n in TRAIN}
    best, best_state, best_round = np.inf, None, 0
    for r in range(1, rounds + 1):
        states = [{k: v.detach() for k, v in dp_local_train(copy.deepcopy(g), F[n].X_train, F[n].y_train,
                                                              local_epochs, noise[n], dev).state_dict().items()}
                  for n in TRAIN]
        g.load_state_dict(fedavg_aggregate(states, sizes))
        # The validation RMSE is a released statistic on VALIDATION engines (not on the protected
        # training windows); one scalar per round per factory - documented minor leak.
        v = np.average([rmse(F[n].y_val, predict(g, F[n].X_val, dev)) for n in TRAIN], weights=sizes)
        if v < best:
            best, best_state, best_round = v, copy.deepcopy(g.state_dict()), r
    g.load_state_dict(best_state)
    spent = {n: spent_epsilon(noise[n], F[n].n, rounds * local_epochs * int(np.ceil(F[n].n / BS))) for n in TRAIN}
    return g, noise, spent, best_round, 2 * len(TRAIN) * n_bytes(g) * rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eps", type=float, nargs="+", default=[1, 3, 10, float("inf")])
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=1)
    a = ap.parse_args()
    dev = setup_torch()
    out = OUT / "privacy.csv"
    done = done_keys(out, ["seed", "epsilon"])
    for seed in a.seeds:
        F = None
        for eps in a.eps:
            if (str(seed), str(float(eps))) in done:
                print(f"seed {seed} eps {eps:g} already done, skipping"); continue
            F = F or build_all(seed=seed)
            t0 = time.time()
            name = "fedavg_cliponly" if np.isinf(eps) else f"fedavg_dp_eps{eps:g}"
            m, noise, spent, br, comm = run_dp_fl(F, eps, a.rounds, a.local_epochs, seed, dev)
            rows = eval_rows(m, F, name, seed, dev, TRAIN + [HELD], epsilon=eps, best_round=br,
                             noise_mult=round(float(np.mean(list(noise.values()))), 3),
                             eps_spent=round(max(spent.values()), 3), comm_MB=comm / 1e6)
            append_rows(out, rows)
            append_rows(OUT / "mia_dp.csv", [dict(r, epsilon=eps) for r in mia_rows(m, F, name, seed, dev)])
            print(f"seed {seed} eps {eps:g}: noise~{rows[-1]['noise_mult']} spent~{rows[-1]['eps_spent']} "
                  f"FD004 RMSE {rows[-1]['rmse']:.2f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
