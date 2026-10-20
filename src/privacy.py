"""Stage 4 - FedAvg + local DP-SGD (Opacus) inside every factory, swept over epsilon.

Guarantee: (epsilon, delta)-DP per training WINDOW of each factory, over all rounds,
against anyone who sees that factory's model updates (server, other factories, eavesdroppers).
Caveat for the report: one engine contributes ~150 overlapping windows, so the engine-level
guarantee is much weaker (group privacy: roughly k*epsilon for k windows). Say this explicitly.

Usage:  pip install opacus
        python privacy.py --seeds 0 1 2 --eps 1 3 10 --rounds 30
Writes results/privacy.csv  (epsilon = inf row = plain FedAvg from federated.csv)
"""
import argparse, copy
from pathlib import Path
import numpy as np, pandas as pd, torch
from opacus import PrivacyEngine
from opacus.accountants.utils import get_noise_multiplier
from data import build_all
from metrics import rmse, nasa_score
from models import LSTMRUL, loader, predict
from federated import fedavg_aggregate, n_bytes, TRAIN, HELD, OUT

BS, LR, CLIP, DELTA = 256, 1e-3, 1.0, 1e-5


def dp_local_train(model, X, y, epochs, noise, dev):
    model.to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    pe = PrivacyEngine(accountant="rdp")
    pmodel, popt, dl = pe.make_private(module=model, optimizer=opt, data_loader=loader(X, y, BS),
                                       noise_multiplier=noise, max_grad_norm=CLIP)
    for _ in range(epochs):
        for xb, yb in dl:
            if len(xb) == 0:  # Poisson sampling can yield an empty batch
                continue
            xb, yb = xb.to(dev), yb.to(dev)
            loss = torch.nn.functional.mse_loss(pmodel(xb), yb)
            popt.zero_grad(); loss.backward(); popt.step()
    return pmodel._module


def run_dp_fl(F, eps, rounds, local_epochs, seed, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    g = LSTMRUL(dp=True).to(dev)
    sizes = [len(F[n].y_train) for n in TRAIN]
    # noise per factory so that ALL its rounds together spend exactly `eps`
    # eps = inf -> CLIP-ONLY control (noise 0): isolates the cost of clipping from the cost of noise
    noise = {n: 0.0 if np.isinf(eps) else get_noise_multiplier(target_epsilon=eps, target_delta=DELTA,
                 sample_rate=BS / len(F[n].y_train), epochs=rounds * local_epochs, accountant="rdp") for n in TRAIN}
    best, best_state = 1e9, None
    for r in range(rounds):
        states = []
        for n in TRAIN:
            local = dp_local_train(copy.deepcopy(g), F[n].X_train, F[n].y_train, local_epochs, noise[n], dev)
            states.append({k: v.detach() for k, v in local.state_dict().items()})
        g.load_state_dict(fedavg_aggregate(states, sizes))
        # Validation RMSE is a released statistic too; for a strict guarantee it would also need
        # noise. We treat it as a minor, documented leak (one scalar per round per factory).
        v = np.average([rmse(F[n].y_val, predict(g, F[n].X_val, dev)) for n in TRAIN], weights=sizes)
        if v < best: best, best_state = v, copy.deepcopy(g.state_dict())
    g.load_state_dict(best_state)
    return g, noise, 2 * len(TRAIN) * n_bytes(g) * rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eps", type=float, nargs="+", default=[1, 3, 10])  # pass inf for clip-only
    ap.add_argument("--out", default="privacy.csv")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=1)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # RESUME: keep seeds already saved (e.g. after a Colab disconnect) and skip them
    prev = OUT / a.out
    rows = pd.read_csv(prev).to_dict("records") if prev.exists() else []
    done = {r["seed"] for r in rows}
    if done: print("resuming; already done seeds:", sorted(done))
    for seed in a.seeds:
        if seed in done: continue
        F = build_all(seed=seed)
        for eps in a.eps:
            m, noise, comm = run_dp_fl(F, eps, a.rounds, a.local_epochs, seed, dev)
            for n in TRAIN + [HELD]:
                p = predict(m, F[n].X_test, dev)
                rows.append(dict(seed=seed, setup=f"fedavg_dp_eps{eps:g}", epsilon=eps, eval=n,
                                 rmse=rmse(F[n].y_test, p), score=nasa_score(F[n].y_test, p),
                                 noise_mult=round(float(np.mean(list(noise.values()))), 3), comm_MB=comm / 1e6))
            print(f"seed {seed} eps {eps:g}: noise≈{rows[-1]['noise_mult']}  FD004 RMSE {rows[-1]['rmse']:.2f}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / a.out, index=False)  # save after every seed
    df = pd.DataFrame(rows)
    print(df.groupby(["epsilon", "eval"])["rmse"].agg(["mean", "std"]).round(2).unstack())


if __name__ == "__main__":
    main()
