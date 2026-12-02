"""Secure aggregation by pairwise additive masking (simplified Bonawitz et al., CCS 2017).

Every pair of clients (i, j) shares a random seed s_ij (in a real deployment via Diffie-Hellman
key agreement; simulated here). Client i uploads

    y_i = enc(w_i * theta_i) + sum_{j>i} PRG(s_ij) - sum_{j<i} PRG(s_ij)    (mod 2^64)

where w_i = n_i / N is its aggregation weight (N = total number of training windows, a public
number agreed before training). Each y_i alone is uniformly random, so the server learns nothing
about an individual update; in the sum all masks cancel, giving exactly the FedAvg average.

Encoding: fixed point with 32 fractional bits in int64 with wrap-around (mod 2^64) arithmetic,
so the cancellation is EXACT (no floating-point error); quantisation error <= 2^-32 per weight.
Upload cost doubles vs float32 (8 bytes/parameter), which we report as communication overhead.
Not implemented: dropout recovery via Shamir secret sharing (all clients are assumed online).
"""
from __future__ import annotations
import numpy as np
import torch

FRAC_BITS = 32
SCALE = float(2 ** FRAC_BITS)


def _flatten(state):
    return np.concatenate([v.detach().cpu().double().numpy().ravel() for v in state.values()])


def _unflatten(vec, like):
    out, i = {}, 0
    for k, v in like.items():
        n = v.numel()
        out[k] = torch.from_numpy(vec[i:i + n].reshape(tuple(v.shape))).to(v.dtype)
        i += n
    return out


def _prg(seed, n):
    return np.random.default_rng(seed).integers(np.iinfo(np.int64).min, np.iinfo(np.int64).max,
                                                size=n, dtype=np.int64, endpoint=True)


class SecureAggregator:
    def __init__(self, n_clients: int, round_seed: int):
        rng = np.random.default_rng(round_seed)
        # pairwise shared seeds (stand-in for DH key agreement); fresh every round
        self.pair_seed = {(i, j): int(rng.integers(2 ** 62)) for i in range(n_clients) for j in range(i + 1, n_clients)}
        self.n = n_clients

    def mask(self, i: int, state: dict, weight: float) -> np.ndarray:
        """Client side: encode weight*theta_i and add the pairwise masks."""
        vec = _flatten(state) * weight
        y = np.round(vec * SCALE).astype(np.int64)
        with np.errstate(over="ignore"):
            for j in range(self.n):
                if j == i:
                    continue
                m = _prg(self.pair_seed[(min(i, j), max(i, j))], len(y))
                y = y + m if i < j else y - m           # int64 wraps mod 2^64
        return y

    @staticmethod
    def aggregate(masked: list[np.ndarray], like: dict) -> dict:
        """Server side: sum of masked vectors = sum of weighted updates (masks cancel)."""
        with np.errstate(over="ignore"):
            tot = np.zeros_like(masked[0])
            for y in masked:
                tot = tot + y
        return _unflatten(tot.astype(np.float64) / SCALE, like)


def secure_fedavg(states: list[dict], weights, round_seed: int):
    w = np.asarray(weights, float) / np.sum(weights)
    agg = SecureAggregator(len(states), round_seed)
    masked = [agg.mask(i, s, w[i]) for i, s in enumerate(states)]
    return agg.aggregate(masked, states[0]), masked


if __name__ == "__main__":  # self-test: exactness + masked uploads look random
    torch.manual_seed(0)
    states = [{"a": torch.randn(200, 50).double(), "b": torch.randn(500).double()} for _ in range(4)]
    w = [10, 20, 30, 40]
    plain = {k: sum(wi / 100 * s[k] for wi, s in zip(w, states)) for k in states[0]}
    sec, masked = secure_fedavg(states, w, round_seed=1)
    err = max(float((plain[k] - sec[k]).abs().max()) for k in plain)
    print(f"max |secure - plain| = {err:.2e}  (fixed-point quantisation bound {2 ** -FRAC_BITS * len(w):.1e})")
    print("corr(masked upload, true update) =",
          round(float(np.corrcoef(masked[0].astype(float), np.tile(_flatten(states[0]), 1))[0, 1]), 4))
