"""RUL model (LSTM) and the local training loop shared by all setups."""
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BS, LR = 256, 1e-3


class LSTMRUL(nn.Module):
    """1-layer LSTM (64 units) + 2-layer MLP head on the last hidden state.
    1 layer instead of 2: same accuracy in our pilot (FD004 17.2 vs 16.3, FD001-3 better) at
    ~4x lower CPU cost and ~2x lower DP-SGD cost, which is what made 10-seed runs possible."""

    def __init__(self, n_feat=14, hidden=64, layers=1, dropout=0.0, dp=False):
        super().__init__()
        if dp:  # Opacus' DPLSTM: same maths as nn.LSTM, but supports per-sample gradients
            from opacus.layers import DPLSTM
            self.lstm = DPLSTM(n_feat, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        else:
            self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def loader(X, y, bs=BS, shuffle=True):
    """DataLoader version, only needed by Opacus (which replaces it with Poisson sampling)."""
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=bs, shuffle=shuffle)


def batches(X, y, bs=BS, gen=None):
    """Shuffled mini-batches by tensor indexing (~2x faster than DataLoader(TensorDataset))."""
    X, y = torch.as_tensor(X), torch.as_tensor(y)
    perm = torch.randperm(len(X), generator=gen)
    for i in range(0, len(X), bs):
        idx = perm[i:i + bs]
        yield X[idx], y[idx]


def train_epochs(model, X, y, epochs, lr=LR, device="cpu", prox_mu=0.0, global_params=None, gen=None):
    """Local training with Adam + MSE. prox_mu > 0 adds the FedProx term mu/2 * ||w - w_global||^2."""
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for xb, yb in batches(X, y, gen=gen):
            xb, yb = xb.to(device), yb.to(device)
            loss = nn.functional.mse_loss(model(xb), yb)
            if prox_mu > 0:
                loss = loss + prox_mu / 2 * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
            opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def predict(model, X, device="cpu", bs=4096):
    model.to(device).eval()
    if len(X) == 0:
        return np.zeros(0, np.float32)
    X = torch.as_tensor(X)
    out = [model(X[i:i + bs].to(device)).cpu() for i in range(0, len(X), bs)]
    return np.clip(torch.cat(out).numpy(), 0, None)


@torch.no_grad()
def per_sample_loss(model, X, y, device="cpu"):
    """Squared error per window (used by the membership-inference attack)."""
    return (predict(model, X, device) - np.asarray(y)) ** 2


def fit_early_stop(Xtr, ytr, Xva, yva, epochs, seed, device="cpu"):
    """Centralized / local-only reference training: keep the epoch with the best val RMSE."""
    from metrics import rmse
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m, best, best_state, best_ep = LSTMRUL(), np.inf, None, 0
    for ep in range(1, epochs + 1):
        train_epochs(m, Xtr, ytr, 1, device=device, gen=gen)
        v = rmse(yva, predict(m, Xva, device))
        if v < best:
            best, best_state, best_ep = v, copy.deepcopy(m.state_dict()), ep
    m.load_state_dict(best_state)
    return m, best_ep
