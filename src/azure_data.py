"""Microsoft Azure Predictive Maintenance: factories, features, labels, LOCAL normalization.

Data (data/azure/, 100 machines, hourly, 2015): telemetry (volt, rotate, pressure, vibration),
error logs (error1-5), maintenance records (component replaced), failures (comp1-4), machines
(model, age).

Factories: machines grouped by MODEL (model1-4). model1-3 train; model4 (32 machines) is the
held-out factory, never trained on. The sites are non-IID: model3/model4 never have comp3 failures.

Samples: one per machine every 3 h. Target (multi-label): component c fails within the next 24 h.
Features (26): telemetry 3 h / 24 h rolling mean + std (16), error counts per type in the last
24 h (5), hours since the last replacement of each component (4, capped), machine age (1).
Time split (no shuffling across time; a 24 h gap before each boundary so labels never peek
into the next period): train Jan-Aug, validation Sep-mid Oct, test mid Oct-Dec 2015.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd

DIR = Path(__file__).resolve().parents[1] / "data" / "azure"
TELE = ["volt", "rotate", "pressure", "vibration"]
ERRORS = [f"error{i}" for i in range(1, 6)]
COMPS = [f"comp{i}" for i in range(1, 5)]
MODELS = ["model1", "model2", "model3", "model4"]
AZ_TRAIN, AZ_HELD = ["model1", "model2", "model3"], "model4"
HORIZON_H, STEP_H, SINCE_CAP_H = 24, 3, 24 * 365
VAL_START, TEST_START, END = pd.Timestamp("2015-09-01"), pd.Timestamp("2015-10-16"), pd.Timestamp("2016-01-01")
FEATURES = ([f"{s}_mean{w}" for w in (3, 24) for s in TELE] + [f"{s}_sd{w}" for w in (3, 24) for s in TELE]
            + [f"{e}_24h" for e in ERRORS] + [f"since_{c}" for c in COMPS] + ["age"])


def read(name):
    return pd.read_csv(DIR / f"PdM_{name}.csv", parse_dates=["datetime"] if name != "machines" else None)


@lru_cache(maxsize=1)
def feature_table() -> pd.DataFrame:
    """Per-machine feature/label table (each row uses only that machine's own history).
    Computed per machine, so it is equally valid when every factory computes it locally."""
    tele = read("telemetry").sort_values(["machineID", "datetime"])
    if tele[TELE].isna().any().any():  # none in this dataset; handled per spec
        tele[TELE] = tele.groupby("machineID")[TELE].transform(lambda s: s.interpolate(limit_direction="both"))
    err, maint, fail, mach = read("errors"), read("maint"), read("failures"), read("machines")
    out = []
    for mid, t in tele.groupby("machineID"):
        t = t.set_index("datetime")[TELE]
        f = pd.DataFrame(index=t.index)
        for w in (3, 24):
            r = t.rolling(f"{w}h", min_periods=w)
            f[[f"{s}_mean{w}" for s in TELE]] = r.mean().values
            f[[f"{s}_sd{w}" for s in TELE]] = r.std().values
        e = err[err.machineID == mid].assign(v=1).pivot_table(index="datetime", columns="errorID", values="v", aggfunc="sum")
        e = e.reindex(columns=ERRORS, fill_value=0).reindex(t.index, fill_value=0).fillna(0)
        f[[f"{x}_24h" for x in ERRORS]] = e.rolling("24h").sum().values
        m = maint[maint.machineID == mid]
        for c in COMPS:   # hours since component c was last replaced (scheduled or after a failure)
            last = m[m.comp == c].set_index("datetime").assign(last=lambda d: d.index)["last"]
            last = last[~last.index.duplicated()].reindex(t.index.union(last.index)).ffill().reindex(t.index)
            f[f"since_{c}"] = ((t.index - last).dt.total_seconds() / 3600).fillna(SINCE_CAP_H).clip(upper=SINCE_CAP_H).values
        fl = fail[fail.machineID == mid]
        for c in COMPS:   # label: failure of c in (t, t + 24 h]
            ft = np.sort(fl.loc[fl.failure == c, "datetime"].values)
            if len(ft) == 0:
                f[f"y_{c}"] = np.float32(0); continue
            idx = np.searchsorted(ft, t.index.values, side="right")      # first failure strictly after t
            nxt = pd.to_datetime(np.where(idx < len(ft), ft[np.minimum(idx, len(ft) - 1)], np.datetime64("NaT")))
            hrs = np.asarray((nxt - t.index).total_seconds() / 3600)
            f[f"y_{c}"] = ((hrs > 0) & (hrs <= HORIZON_H)).astype(np.float32)
        f["machineID"] = mid
        out.append(f.iloc[24::STEP_H])  # skip the first day (incomplete 24 h windows), one sample / 3 h
    df = pd.concat(out).reset_index().rename(columns={"index": "datetime"})
    df = df.merge(mach, on="machineID")
    return df.dropna(subset=FEATURES).reset_index(drop=True)


def split_period(df):
    """train / val / test by time, dropping the last 24 h before each boundary (label look-ahead)."""
    gap = pd.Timedelta(hours=HORIZON_H)
    tr = df[df.datetime < VAL_START - gap]
    va = df[(df.datetime >= VAL_START) & (df.datetime < TEST_START - gap)]
    te = df[(df.datetime >= TEST_START) & (df.datetime < END - gap)]
    return tr, va, te


@dataclass
class AzureClient:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    meta_test: pd.DataFrame

    @property
    def n(self):
        return len(self.y_train)


def build_azure_client(model_name) -> AzureClient:
    df = feature_table()
    df = df[df.model == model_name]
    tr, va, te = split_period(df)
    mu, sd = tr[FEATURES].mean().values, tr[FEATURES].std().replace(0, 1).values  # LOCAL stats, train only
    X = lambda d: ((d[FEATURES].values - mu) / sd).astype(np.float32)
    Y = lambda d: d[[f"y_{c}" for c in COMPS]].values.astype(np.float32)
    return AzureClient(model_name, X(tr), Y(tr), X(va), Y(va), X(te), Y(te), mu, sd,
                       te[["machineID", "datetime"] + FEATURES].reset_index(drop=True))


def build_azure() -> dict[str, AzureClient]:
    return {m: build_azure_client(m) for m in MODELS}


if __name__ == "__main__":
    import time
    t0 = time.time()
    A = build_azure()
    print(f"features built in {time.time() - t0:.0f}s, {len(FEATURES)} features")
    for m, c in A.items():
        print(f"{m}: train {c.X_train.shape} val {c.X_val.shape} test {c.X_test.shape} | "
              f"positive rate (any comp) train {c.y_train.max(1).mean():.3f} test {c.y_test.max(1).mean():.3f} | "
              f"per comp test {c.y_test.sum(0).astype(int).tolist()}")
