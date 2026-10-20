import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class LSTMRUL(nn.Module):
    def __init__(self, n_feat=14, hidden=64, layers=2, dropout=0.2, dp=False):
        super().__init__()
        if dp:  # Opacus' DPLSTM: same maths as nn.LSTM, but supports per-sample gradients
            from opacus.layers import DPLSTM
            self.lstm = DPLSTM(n_feat, hidden, layers, batch_first=True, dropout=dropout)
        else:
            self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def loader(X, y, bs=256, shuffle=True):
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=bs, shuffle=shuffle)


def train_epochs(model, X, y, epochs, lr=1e-3, device="cpu", prox_mu=0.0, global_params=None):
    """Local training. prox_mu>0 adds FedProx term mu/2*||w - w_global||^2."""
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for xb, yb in loader(X, y):
            xb, yb = xb.to(device), yb.to(device)
            loss = nn.functional.mse_loss(model(xb), yb)
            if prox_mu > 0:
                loss = loss + prox_mu / 2 * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
            opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def predict(model, X, device="cpu"):
    model.to(device).eval()
    return np.clip(model(torch.from_numpy(X).to(device)).cpu().numpy(), 0, None)
