"""Azure PdM: failure prediction (component fails within 24 h) across factories = machine models.

Setups (same protocol as C-MAPSS): local-only (model1/2/3), centralized (pooled), FedAvg, FedProx,
FedAvg + local fine-tuning, FedAvg + DP-SGD (epsilon sweep). model4 = held-out factory.
Model: MLP 26 -> 64 -> 64 -> 4 sigmoid outputs (one per component); "any failure" probability
= 1 - prod_c (1 - p_c). Loss: BCE with a LOCAL positive-class weight per component.
Model selection: epoch/round with the best validation PR-AUC. Decision threshold: maximises F1 on
validation (FL: each client reports its local best-F1 threshold, the server takes the weighted
mean -> one scalar per client, same documented leak as the validation RMSE on C-MAPSS).
Metrics on the test period: F1, precision, recall, PR-AUC (any failure), macro PR-AUC over components.

Usage:  python azure.py --seeds 0 1 2 3 4 5 6 7 8 9
Writes results/azure.csv (resumable per seed)
"""
import argparse, copy, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score
from common import OUT, setup_torch, seed_all, append_rows, done_keys
from azure_data import build_azure, AZ_TRAIN, AZ_HELD, MODELS, FEATURES, COMPS
from metrics import classification, best_f1_threshold
from federated import fedavg_aggregate

BS, LR = 512, 1e-3


class MLP(nn.Module):
    def __init__(self, d=len(FEATURES), h=64, k=len(COMPS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, k))

    def forward(self, x):
        return self.net(x)


def pos_weight(Y):
    pos = Y.sum(0)
    return torch.tensor(np.where(pos > 0, np.clip((len(Y) - pos) / np.maximum(pos, 1), 1, 100), 1.0), dtype=torch.float32)


def train_local(m, X, Y, epochs, gen, mu=0.0, gparams=None, noise=None, lr=LR):
    m.train()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight(Y))
    X, Y = torch.from_numpy(X), torch.from_numpy(Y)
    if noise is not None:  # DP-SGD (Opacus) with Poisson sampling
        from opacus import PrivacyEngine
        from torch.utils.data import DataLoader, TensorDataset
        m, opt, dl = PrivacyEngine(accountant="rdp").make_private(
            module=m, optimizer=opt, data_loader=DataLoader(TensorDataset(X, Y), batch_size=BS),
            noise_multiplier=noise, max_grad_norm=1.0)
        it = lambda: dl
    else:
        def it():
            perm = torch.randperm(len(X), generator=gen)
            for i in range(0, len(X), BS):
                yield X[perm[i:i + BS]], Y[perm[i:i + BS]]
    for _ in range(epochs):
        for xb, yb in it():
            if len(xb) == 0:
                continue
            loss = lossf(m(xb), yb)
            if mu > 0:
                loss = loss + mu / 2 * sum(((p - g) ** 2).sum() for p, g in zip(m.parameters(), gparams))
            opt.zero_grad(); loss.backward(); opt.step()
    return m._module if noise is not None else m


@torch.no_grad()
def proba(m, X):
    m.eval()
    return torch.sigmoid(m(torch.from_numpy(X))).numpy()


def any_prob(P):
    return 1 - np.prod(1 - P, axis=1)


def val_score(m, clients):
    """Sample-weighted mean validation PR-AUC (any failure) over the given clients."""
    s = [average_precision_score(c.y_val.max(1), any_prob(proba(m, c.X_val))) for c in clients]
    return float(np.average(s, weights=[len(c.y_val) for c in clients]))


def threshold(m, clients):
    t = [best_f1_threshold(c.y_val.max(1), any_prob(proba(m, c.X_val))) for c in clients]
    return float(np.average(t, weights=[c.n for c in clients]))


def fit_central(clients, epochs, seed):
    seed_all(seed); gen = torch.Generator().manual_seed(seed)
    X = np.concatenate([c.X_train for c in clients]); Y = np.concatenate([c.y_train for c in clients])
    m, best, bs = MLP(), -1, None
    for _ in range(epochs):
        train_local(m, X, Y, 1, gen)
        v = val_score(m, clients)
        if v > best:
            best, bs = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(bs)
    return m


def fit_fl(clients, rounds, seed, strategy="fedavg", mu=0.01, eps=None, delta=1e-5):
    seed_all(seed); gen = torch.Generator().manual_seed(seed)
    g, sizes = MLP(), [c.n for c in clients]
    noise = None
    if eps is not None:
        from opacus.accountants.utils import get_noise_multiplier
        noise = {c.name: 0.0 if np.isinf(eps) else get_noise_multiplier(
            target_epsilon=eps, target_delta=delta, sample_rate=BS / c.n, epochs=rounds, accountant="rdp") for c in clients}
    best, bs, br = -1, None, 0
    for r in range(1, rounds + 1):
        gp = [p.detach().clone() for p in g.parameters()]
        states = []
        for c in clients:
            loc = train_local(copy.deepcopy(g), c.X_train, c.y_train, 1, gen, mu=mu if strategy == "fedprox" else 0.0,
                              gparams=gp, noise=None if noise is None else noise[c.name])
            states.append({k: v.detach() for k, v in loc.state_dict().items()})
        g.load_state_dict(fedavg_aggregate(states, sizes))
        v = val_score(g, clients)
        if v > best:
            best, bs, br = v, copy.deepcopy(g.state_dict()), r
    g.load_state_dict(bs)
    return g, br, (np.mean(list(noise.values())) if noise else 0.0)


def finetune(m, c, seed, epochs=5):
    gen = torch.Generator().manual_seed(seed)
    m = copy.deepcopy(m)
    best, bs = val_score(m, [c]), copy.deepcopy(m.state_dict())
    for _ in range(epochs):
        train_local(m, c.X_train, c.y_train, 1, gen, lr=3e-4)
        v = val_score(m, [c])
        if v > best:
            best, bs = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(bs)
    return m


def evaluate(m, thr, A, setup, seed, names, **extra):
    rows = []
    for n in names:
        c = A[n]
        P = proba(m, c.X_test)
        comp_ap = [average_precision_score(c.y_test[:, j], P[:, j]) for j in range(len(COMPS)) if c.y_test[:, j].sum() > 0]
        rows.append(dict(seed=seed, setup=setup, eval=n, threshold=thr, pr_auc_comp_macro=float(np.mean(comp_ap)),
                         **classification(c.y_test.max(1), any_prob(P), thr), **extra))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--eps", type=float, nargs="+", default=[1, 3, 10])
    a = ap.parse_args()
    setup_torch()
    out = OUT / "azure.csv"
    done = done_keys(out, ["seed"])
    A = build_azure()
    tr = [A[n] for n in AZ_TRAIN]
    for seed in a.seeds:
        if (str(seed),) in done:
            continue
        t0, rows = time.time(), []
        for c in tr:
            m = fit_central([c], a.epochs, seed)
            rows += evaluate(m, threshold(m, [c]), A, f"local_{c.name}", seed, MODELS)
        m = fit_central(tr, a.epochs, seed)
        rows += evaluate(m, threshold(m, tr), A, "centralized", seed, MODELS)
        for strat in ["fedavg", "fedprox"]:
            m, br, _ = fit_fl(tr, a.epochs, seed, strat)
            rows += evaluate(m, threshold(m, tr), A, strat, seed, MODELS, best_round=br)
            for c in tr:
                ft = finetune(m, c, seed)
                rows += evaluate(ft, threshold(ft, [c]), A, f"{strat}_ft", seed, [c.name])
        for eps in a.eps:
            m, br, noise = fit_fl(tr, a.epochs, seed, "fedavg", eps=eps)
            rows += evaluate(m, threshold(m, tr), A, f"fedavg_dp_eps{eps:g}", seed, MODELS, best_round=br,
                             epsilon=eps, noise_mult=noise)
        append_rows(out, rows)
        df = pd.DataFrame(rows)
        print(f"seed {seed} ({time.time() - t0:.0f}s)\n", df.pivot(index="setup", columns="eval", values="pr_auc").round(3), flush=True)


if __name__ == "__main__":
    main()
