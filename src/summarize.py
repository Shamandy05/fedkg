"""Combine baselines + federated results: mean ± std over seeds, and Wilcoxon tests vs centralized."""
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1] / "results"
df = pd.concat([pd.read_csv(f) for f in [R / "baselines.csv", R / "federated.csv", R / "privacy.csv", R / "privacy_cliponly.csv"] if f.exists()])
g = df.groupby(["setup", "eval"])["rmse"]
table = (g.mean().round(2).astype(str) + " ± " + g.std().round(2).astype(str)).unstack()
print("RMSE mean ± std over seeds\n", table, "\n")
if "comm_MB" in df:
    print("Communication (MB per training run):\n", df.dropna(subset=["comm_MB"]).groupby("setup")["comm_MB"].mean().round(1), "\n")

# paired test on held-out FD004 (paired by seed). NOTE: n=5 -> min possible p = 0.0625 (two-sided).
h = df[df["eval"] == "FD004"].pivot(index="seed", columns="setup", values="rmse")
for s in [c for c in h.columns if c != "centralized"]:
    d = h[[s, "centralized"]].dropna()
    if len(d) >= 5:
        print(f"{s:12s} vs centralized on FD004: p = {wilcoxon(d[s], d['centralized']).pvalue:.4f}")
table.to_csv(R / "summary_rmse.csv")
