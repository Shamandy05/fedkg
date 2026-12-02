"""Stages 1-2: C-MAPSS loading, factory split, LOCAL normalization, windowing.

Design:
  * Each sub-dataset FD00x is one "factory" (client). FD001-FD003 train, FD004 is held out.
  * Every statistic (number of operating conditions, constant sensors, scaler) is computed
    INSIDE a factory from its own training data only, so nothing raw leaves the site.
  * Multi-condition factories (FD002/FD004) are normalized per operating condition
    (KMeans on the 3 settings), the standard fix for C-MAPSS regime shifts. The number of
    conditions is detected locally (distinct altitude levels), not hard-coded.
  * Target: piecewise-linear RUL capped at 125 (Heimes 2008 convention).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

COLS = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]
SETTINGS = ["os1", "os2", "os3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
# The 14 informative sensors. Each factory verifies locally which sensors are constant; the
# SHARED feature list is part of the agreed ontology so the global model has one input size.
FEATURES = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
RUL_CAP = 125
WINDOW = 30
FDS = ["FD001", "FD002", "FD003", "FD004"]
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cmapss"


@lru_cache(maxsize=None)
def _read(name: str, fd: str):
    return pd.read_csv(DATA_DIR / f"{name}_{fd}.txt", sep=r"\s+", header=None, names=COLS)


def load_raw(fd: str):
    """Returns (train, test, true test RUL). Missing values are interpolated per engine."""
    train, test = _read("train", fd).copy(), _read("test", fd).copy()
    rul = pd.read_csv(DATA_DIR / f"RUL_{fd}.txt", header=None, names=["rul"])["rul"].values
    for df in (train, test):
        if df.isna().any().any():  # C-MAPSS has none, but the pipeline handles them (spec, step 2)
            df[SENSORS + SETTINGS] = df.groupby("unit")[SENSORS + SETTINGS].transform(
                lambda s: s.interpolate(limit_direction="both"))
    return train, test, rul


def add_train_rul(df: pd.DataFrame) -> pd.DataFrame:
    max_c = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["rul"] = np.minimum(max_c - df["cycle"], RUL_CAP)
    return df


def detect_conditions(df: pd.DataFrame) -> int:
    """Number of operating regimes, detected locally from the settings (distinct altitudes).
    FD001/FD003 -> 1, FD002/FD004 -> 6."""
    return int(min(6, max(1, df["os1"].round(0).nunique())))


class LocalNormalizer:
    """Fitted on ONE factory's training data only. Per-condition z-score."""

    def __init__(self, n_conditions: int | None = None):
        self.k = n_conditions

    def fit(self, df):
        if self.k is None:
            self.k = detect_conditions(df)
        self.km = KMeans(self.k, n_init=10, random_state=0).fit(df[SETTINGS].round(1).values) if self.k > 1 else None
        c = self._cond(df)
        self.mu = {i: df.loc[c == i, FEATURES].mean() for i in range(self.k)}
        self.sd = {i: df.loc[c == i, FEATURES].std().replace(0, 1).fillna(1) for i in range(self.k)}
        # local data-quality report: sensors that are (near-)constant within this factory
        self.constant = [s for s in SENSORS if df[s].std() < 1e-4]
        return self

    def _cond(self, df):
        return self.km.predict(df[SETTINGS].round(1).values) if self.km is not None else np.zeros(len(df), int)

    def transform(self, df):
        out = df.copy()
        out[FEATURES] = out[FEATURES].astype(float)
        c = self._cond(df)
        for i in range(self.k):
            m = c == i
            out.loc[m, FEATURES] = (df.loc[m, FEATURES] - self.mu[i]) / self.sd[i]
        out["cond"] = c
        return out


def _pad(a, w):
    """Left-pad a short series with its first row (some test engines have < w cycles)."""
    return np.vstack([np.repeat(a[:1], w - len(a), 0), a]) if len(a) < w else a


def make_windows(df, w=WINDOW):
    """All sliding windows of length w; target = RUL at the window's last cycle."""
    X, y, units = [], [], []
    for u, g in df.groupby("unit", sort=True):
        a, r = g[FEATURES].values.astype(np.float32), g["rul"].values.astype(np.float32)
        if len(a) < w:
            a, r = _pad(a, w), np.concatenate([np.full(w - len(r), r[0], np.float32), r])
        for end in range(w, len(a) + 1):
            X.append(a[end - w:end]); y.append(r[end - 1]); units.append(u)
    return np.stack(X), np.array(y, np.float32), np.array(units)


def last_windows(df, w=WINDOW):
    """One window per engine: its last w cycles (the C-MAPSS test protocol)."""
    X, units = [], []
    for u, g in df.groupby("unit", sort=True):
        X.append(_pad(g[FEATURES].values.astype(np.float32), w)[-w:]); units.append(u)
    return np.stack(X), np.array(units)


@dataclass
class Factory:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray       # last window per test engine
    y_test: np.ndarray       # true RUL, capped at RUL_CAP like the training target
    normalizer: LocalNormalizer
    u_train: np.ndarray = field(default=None, repr=False)   # engine id of every training window
    u_val: np.ndarray = field(default=None, repr=False)

    @property
    def n(self):
        return len(self.y_train)


def build_client(name, train_df, test_df=None, test_rul=None, window=WINDOW, val_frac=0.2,
                 seed=0, cond_norm=True) -> Factory:
    """Turn one site's raw run-to-failure table into a federated client.
    Validation split is by ENGINE (windows of one engine never land in both sets)."""
    rng = np.random.default_rng(seed)
    units = np.sort(train_df["unit"].unique())
    val_units = rng.choice(units, max(1, int(round(len(units) * val_frac))), replace=False)
    tr, va = train_df[~train_df.unit.isin(val_units)], train_df[train_df.unit.isin(val_units)]
    norm = LocalNormalizer(None if cond_norm else 1).fit(tr)   # local stats, train part only
    Xtr, ytr, utr = make_windows(norm.transform(tr), window)
    Xva, yva, uva = make_windows(norm.transform(va), window)
    if test_df is not None:
        Xte, _ = last_windows(norm.transform(test_df), window)
        yte = np.minimum(test_rul, RUL_CAP).astype(np.float32)
    else:
        Xte, yte = np.zeros((0, window, len(FEATURES)), np.float32), np.zeros(0, np.float32)
    return Factory(name, Xtr, ytr, Xva, yva, Xte, yte, norm, utr, uva)


def build_factory(fd, window=WINDOW, val_frac=0.2, seed=0, cond_norm=True) -> Factory:
    train, test, rul = load_raw(fd)
    return build_client(fd, add_train_rul(train), test, rul, window, val_frac, seed, cond_norm)


def build_all(window=WINDOW, seed=0, cond_norm=True) -> dict[str, Factory]:
    return {fd: build_factory(fd, window, seed=seed, cond_norm=cond_norm) for fd in FDS}


def pooled_engines(fds=("FD001", "FD002", "FD003")) -> pd.DataFrame:
    """Training engines of several sub-datasets with globally unique unit ids and a `source`
    column. ONLY used to *simulate* alternative factory layouts (heterogeneity / number of
    factories experiments): every simulated factory still normalizes its own data locally."""
    parts = []
    for i, fd in enumerate(fds):
        df = add_train_rul(load_raw(fd)[0])
        df["unit"] = df["unit"] + 1000 * (i + 1)
        df["source"] = fd
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    for fd, f in build_all().items():
        print(f"{fd}: train {f.X_train.shape} val {f.X_val.shape} test {f.X_test.shape} | "
              f"conditions {f.normalizer.k} | mean train RUL {f.y_train.mean():.1f} | "
              f"constant sensors {f.normalizer.constant}")
