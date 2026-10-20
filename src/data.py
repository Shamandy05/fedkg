"""Stage 1 - C-MAPSS loading, factory split, LOCAL normalization, windowing.

Design:
  * Each sub-dataset FD00x is one "factory" (client). FD001-FD003 train, FD004 held out.
  * Every statistic (sensor selection, scaler) is computed INSIDE a factory from its
    own training data only -> nothing raw leaves the site.
  * Multi-condition factories (FD002/FD004) are normalized per operating condition
    (KMeans on the 3 settings, k=6), the standard fix for C-MAPSS regime shifts.
  * Target: piecewise-linear RUL capped at 125 (Heimes 2008 convention).
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

COLS = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]
SETTINGS = ["os1", "os2", "os3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
# Sensors to use: the 14 informative ones in the literature. Each factory also verifies
# locally that they are non-constant; a SHARED feature list is required so the
# federated model has the same input dimension everywhere (part of the agreed ontology).
FEATURES = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
RUL_CAP = 125
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cmapss"


def load_raw(fd: str, data_dir: Path = DATA_DIR):
    rd = lambda n: pd.read_csv(data_dir / f"{n}_{fd}.txt", sep=r"\s+", header=None, names=COLS)
    train, test = rd("train"), rd("test")
    rul = pd.read_csv(data_dir / f"RUL_{fd}.txt", header=None, names=["rul"])["rul"].values
    for df in (train, test):
        if df.isna().any().any():  # C-MAPSS has none, but handle per spec
            df.interpolate(limit_direction="both", inplace=True)
    return train, test, rul


def add_train_rul(df: pd.DataFrame) -> pd.DataFrame:
    max_c = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["rul"] = np.minimum(max_c - df["cycle"], RUL_CAP)
    return df


class LocalNormalizer:
    """Fitted on ONE factory's training data. Per-condition z-score."""

    def __init__(self, n_conditions: int):
        self.k = n_conditions

    def fit(self, df):
        self.km = KMeans(self.k, n_init=10, random_state=0).fit(df[SETTINGS].round(1)) if self.k > 1 else None
        c = self._cond(df)
        self.mu = {i: df.loc[c == i, FEATURES].mean() for i in range(self.k)}
        self.sd = {i: df.loc[c == i, FEATURES].std().replace(0, 1) for i in range(self.k)}
        # local sanity check: report near-constant sensors within this factory
        self.constant = [s for s in SENSORS if df[s].std() < 1e-4]
        return self

    def _cond(self, df):
        return self.km.predict(df[SETTINGS].round(1)) if self.km is not None else np.zeros(len(df), int)

    def transform(self, df):
        out = df.copy()
        out[FEATURES] = out[FEATURES].astype(float)
        c = self._cond(df)
        for i in range(self.k):
            m = c == i
            out.loc[m, FEATURES] = (df.loc[m, FEATURES] - self.mu[i]) / self.sd[i]
        out["cond"] = c
        return out


def make_windows(df, w, with_target=True):
    X, y, units = [], [], []
    for u, g in df.groupby("unit"):
        a = g[FEATURES].values.astype(np.float32)
        if len(a) < w:  # left-pad short series with first row
            a = np.vstack([np.repeat(a[:1], w - len(a), 0), a])
        for end in range(w, len(a) + 1):
            X.append(a[end - w:end]); units.append(u)
            if with_target:
                y.append(g["rul"].values[min(end - 1, len(g) - 1)] if len(g) >= w else g["rul"].values[-1])
    return np.stack(X), (np.array(y, np.float32) if with_target else None), np.array(units)


def last_windows(df, w):
    X, units = [], []
    for u, g in df.groupby("unit"):
        a = g[FEATURES].values.astype(np.float32)
        if len(a) < w:
            a = np.vstack([np.repeat(a[:1], w - len(a), 0), a])
        X.append(a[-w:]); units.append(u)
    return np.stack(X), np.array(units)


@dataclass
class Factory:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray       # last window per test engine
    y_test: np.ndarray       # true RUL (capped for RMSE comparability)
    normalizer: LocalNormalizer


N_COND = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


def build_factory(fd, window=30, val_frac=0.2, seed=0) -> Factory:
    train, test, rul = load_raw(fd)
    train = add_train_rul(train)
    # validation split by ENGINE (not by row) to avoid leakage between windows
    rng = np.random.default_rng(seed)
    units = train["unit"].unique()
    val_units = rng.choice(units, int(len(units) * val_frac), replace=False)
    tr, va = train[~train.unit.isin(val_units)], train[train.unit.isin(val_units)]
    norm = LocalNormalizer(N_COND[fd]).fit(tr)  # local stats, train part only
    Xtr, ytr, _ = make_windows(norm.transform(tr), window)
    Xva, yva, _ = make_windows(norm.transform(va), window)
    Xte, _ = last_windows(norm.transform(test), window)
    return Factory(fd, Xtr, ytr, Xva, yva, Xte, np.minimum(rul, RUL_CAP).astype(np.float32), norm)


def build_all(window=30, seed=0):
    return {fd: build_factory(fd, window, seed=seed) for fd in ["FD001", "FD002", "FD003", "FD004"]}


if __name__ == "__main__":
    for fd, f in build_all().items():
        print(f"{fd}: train {f.X_train.shape} val {f.X_val.shape} test {f.X_test.shape} "
              f"mean RUL {f.y_train.mean():.1f} constant-sensors {f.normalizer.constant}")
