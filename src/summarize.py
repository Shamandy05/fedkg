"""Stage 7 - all result tables + statistical tests, written to results/tables/*.md and results/SUMMARY.md.

Statistics: every comparison is PAIRED by seed (same data split + same initialization).
For each we report the mean difference with a 95% t-confidence interval, the effect size
Cohen's d_z, the exact two-sided Wilcoxon signed-rank p and the paired t-test p, and Holm-
corrected p-values over the whole family of tests (one family per dataset).
NOTE: with n paired seeds the smallest possible exact Wilcoxon p is 2/2^n
(n=5 -> 0.0625, n=10 -> 0.002), so with 5 seeds no Wilcoxon test can reach 0.05.
"""
from __future__ import annotations
import glob
import numpy as np, pandas as pd
from scipy import stats
from common import OUT, TRAIN, HELD

TAB = OUT / "tables"
SITES = TRAIN + [HELD]
ORDER = ["local_FD001", "local_FD002", "local_FD003", "centralized", "fedavg", "fedprox", "fedavg_ft", "fedprox_ft",
         "fedavg_secagg", "fedavg_nocond", "fedavg_cliponly", "fedavg_dp_eps10", "fedavg_dp_eps3", "fedavg_dp_eps1"]


def read(*names):
    fs = [OUT / n for n in names if (OUT / n).exists()]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def mean_sd(df, index, columns, value, fmt="{:.2f}"):
    g = df.groupby([index, columns])[value]
    m, s, n = g.mean().unstack(), g.std().unstack(), g.count().unstack()
    t = m.copy().astype(object)
    for i in m.index:
        for j in m.columns:
            t.loc[i, j] = "—" if pd.isna(m.loc[i, j]) else (fmt.format(m.loc[i, j]) + " ± " + fmt.format(s.loc[i, j] if not pd.isna(s.loc[i, j]) else 0))
    t["n seeds"] = n.max(axis=1).astype(int)
    return t


def ordered(t):
    idx = [o for o in ORDER if o in t.index] + [o for o in t.index if o not in ORDER]
    return t.loc[idx]


def paired(a: pd.Series, b: pd.Series, label: str, metric: str, lower_better=True):
    """a, b indexed by seed. Difference = a - b."""
    d = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    diff = (d.a - d.b).values
    n = len(diff)
    if n < 2:
        return None
    m, sd = diff.mean(), diff.std(ddof=1)
    ci = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if sd > 0 else 0.0
    try:
        pw = stats.wilcoxon(diff, method="exact").pvalue if np.any(diff != 0) else 1.0
    except ValueError:
        pw = np.nan
    pt = stats.ttest_rel(d.a, d.b).pvalue if sd > 0 else 1.0
    better = (m < 0) if lower_better else (m > 0)
    return dict(comparison=label, metric=metric, n=n, mean_a=d.a.mean(), mean_b=d.b.mean(), diff=m,
                ci95=f"[{m - ci:.3f}, {m + ci:.3f}]", d_z=m / sd if sd > 0 else np.nan,
                p_wilcoxon=pw, p_ttest=pt, a_better=bool(better))


def holm(df, col="p_ttest"):
    p = df[col].fillna(1).values
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1, (len(p) - rank) * p[i]))
        adj[i] = running
    df[col + "_holm"] = adj
    return df


def md(df, floatfmt=".3f"):
    return df.to_markdown(floatfmt=floatfmt) if len(df) else "_no data yet_"


def cmapss_tests(df):
    piv = lambda setup, site, metric="rmse": df[(df.setup == setup) & (df["eval"] == site)].set_index("seed")[metric]
    T = []
    add = lambda *a, **k: T.append(paired(*a, **k))
    # RQ1: does FL close the gap to centralized on the unseen factory?
    add(piv("fedavg", HELD), piv("centralized", HELD), "FedAvg vs Centralized (FD004 held-out)", "RMSE")
    add(piv("fedprox", HELD), piv("centralized", HELD), "FedProx vs Centralized (FD004)", "RMSE")
    add(piv("fedprox", HELD), piv("fedavg", HELD), "FedProx vs FedAvg (FD004)", "RMSE")
    for n in TRAIN:
        add(piv("fedavg", HELD), piv(f"local_{n}", HELD), f"FedAvg vs Local-{n} (FD004)", "RMSE")
    # ablation: without personalization
    for n in TRAIN:
        add(piv("fedavg_ft", n), piv("fedavg", n), f"FedAvg+FT vs FedAvg ({n}, own site)", "RMSE")
        add(piv("fedavg_ft", n), piv(f"local_{n}", n), f"FedAvg+FT vs Local-only ({n}, own site)", "RMSE")
    # ablation: without per-condition local normalization
    for n in ["FD002", HELD]:
        add(piv("fedavg", n), piv("fedavg_nocond", n), f"FedAvg vs FedAvg w/o per-condition norm ({n})", "RMSE")
    # secure aggregation must not change accuracy
    add(piv("fedavg_secagg", HELD), piv("fedavg", HELD), "FedAvg+SecAgg vs FedAvg (FD004)", "RMSE")
    # ablation: without privacy (DP); clipping vs noise
    add(piv("fedavg_dp_eps3", HELD), piv("fedavg_cliponly", HELD), "DP eps=3 vs clip-only (FD004)", "RMSE")
    add(piv("fedavg_cliponly", HELD), piv("fedavg", HELD), "Clip-only DP pipeline vs FedAvg (FD004)", "RMSE")
    add(piv("fedavg_dp_eps3", HELD), piv("fedavg", HELD), "DP eps=3 vs FedAvg = 'without privacy' (FD004)", "RMSE")
    add(piv("fedavg_dp_eps3", HELD), piv("local_FD001", HELD), "DP eps=3 vs Local-FD001 (FD004)", "RMSE")
    # NASA score on the held-out site
    add(piv("fedavg", HELD, "score"), piv("centralized", HELD, "score"), "FedAvg vs Centralized (FD004)", "NASA score")
    t = pd.DataFrame([x for x in T if x])
    return holm(t) if len(t) else t


def azure_tests(az):
    piv = lambda setup, site, metric: az[(az.setup == setup) & (az["eval"] == site)].set_index("seed")[metric]
    T = []
    add = lambda *a, **k: T.append(paired(*a, **k))
    for metric in ["pr_auc", "f1"]:
        add(piv("fedavg", "model4", metric), piv("centralized", "model4", metric), "FedAvg vs Centralized (model4 held-out)", metric, lower_better=False)
        add(piv("fedprox", "model4", metric), piv("fedavg", "model4", metric), "FedProx vs FedAvg (model4)", metric, lower_better=False)
        add(piv("fedavg", "model4", metric), piv("local_model3", "model4", metric), "FedAvg vs Local-model3 (model4)", metric, lower_better=False)
        for n in ["model1", "model2"]:
            add(piv("fedavg", n, metric), piv("centralized", n, metric), f"FedAvg vs Centralized ({n})", metric, lower_better=False)
            add(piv("fedavg_ft", n, metric), piv("fedavg", n, metric), f"FedAvg+FT vs FedAvg ({n})", metric, lower_better=False)
        add(piv("fedavg_dp_eps3", "model4", metric), piv("fedavg", "model4", metric), "DP eps=3 vs FedAvg (model4)", metric, lower_better=False)
    t = pd.DataFrame([x for x in T if x])
    return holm(t) if len(t) else t


def explain_tests(ex):
    T = []
    for ds in ex.dataset.unique():
        e = ex[ex.dataset == ds]
        for metric, lower in [("unsupported_claims", True), ("unfaithful", True)]:
            p = e.pivot_table(index=["factory", "unit"], columns="condition", values=metric)
            for a, b in [("grounded", "ungrounded"), ("template", "grounded")]:
                if a in p and b in p:
                    r = paired(p[a].reset_index(drop=True), p[b].reset_index(drop=True), f"{a} vs {b} ({ds})", metric, lower)
                    if r: T.append(r)
    t = pd.DataFrame(T)
    return holm(t, "p_wilcoxon") if len(t) else t


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    S = ["# FedKG-Maint — results summary (auto-generated by `src/summarize.py`)\n"]
    main_df = read("baselines.csv", "federated.csv", "federated_secagg.csv", "federated_nocond.csv")
    priv = read("privacy.csv")
    cm = pd.concat([main_df, priv], ignore_index=True) if len(priv) else main_df
    if len(cm):
        for metric, name, fmt in [("rmse", "RMSE (cycles)", "{:.2f}"), ("score", "NASA score", "{:.0f}")]:
            t = ordered(mean_sd(cm, "setup", "eval", metric, fmt))
            t.to_csv(TAB / f"cmapss_{metric}.csv")
            S += [f"## C-MAPSS test {name}, mean ± std over seeds (FD004 = held-out factory)\n", md(t), "\n"]
        comm = cm.dropna(subset=["comm_MB"]).groupby("setup")[["comm_MB"]].mean()
        if "best_round" in cm:
            comm["mean_best_round"] = cm.dropna(subset=["comm_MB"]).groupby("setup")["best_round"].mean()
        S += ["## Communication per training run (MB)\n", md(ordered(comm), ".1f"), "\n"]
        tests = cmapss_tests(cm)
        tests.to_csv(TAB / "cmapss_tests.csv", index=False)
        S += ["## C-MAPSS paired tests (diff = A − B; RMSE/score: negative = A better; Holm over the family)\n", md(tests), "\n"]
    curves = read("federated_curves.csv")
    if len(curves):
        c = curves.groupby(["setup", "round"])["val_rmse"].mean().unstack(0)
        pick = c.loc[[r for r in [1, 3, 5, 10, 15, 20] if r in c.index]]
        S += ["## FL convergence: validation RMSE by round (mean over seeds)\n", md(pick.T, ".2f"), "\n"]
        within = {s: int((c[s] <= c[s].min() + 0.5).idxmax()) for s in c}
        S += ["Round at which validation RMSE is first within 0.5 of its best: " + str(within) + "\n"]
    if len(priv):
        p = priv[priv["eval"] == HELD].groupby("setup").agg(epsilon=("epsilon", "first"), noise=("noise_mult", "mean"),
                                                          eps_spent=("eps_spent", "max"), FD004_rmse=("rmse", "mean"),
                                                          FD004_sd=("rmse", "std"), seeds=("seed", "nunique"))
        S += ["## Differential privacy (DP-SGD per window, delta = 1e-5, 10 rounds)\n", md(p.sort_values("epsilon", ascending=False)), "\n"]
    mf = glob.glob(str(OUT / "mia*.csv"))
    mia = pd.concat([pd.read_csv(f) for f in mf], ignore_index=True) if mf else pd.DataFrame()
    if len(mia):
        m = mia.groupby("setup")[["mia_auc_window", "mia_auc_engine", "gen_gap"]].agg(["mean", "std"]).round(3)
        m.columns = [f"{a}_{b}" for a, b in m.columns]
        m.to_csv(TAB / "mia.csv")
        S += ["## Membership-inference attack (loss threshold; AUC 0.5 = no leakage)\n", md(ordered(m)), "\n"]
    het = read("heterogeneity.csv")
    if len(het):
        from heterogeneity import with_references
        het = with_references(het)
        h = het.groupby(["exp", "config", "setup"]).agg(FD004_rmse=("rmse", "mean"), sd=("rmse", "std"), n=("seed", "nunique"),
                                                         clients=("n_clients", "first"), comm_MB=("comm_MB", "mean"),
                                                         het_index=("het_index", "mean") if "het_index" in het else ("rmse", "size"))
        h.to_csv(TAB / "heterogeneity.csv")
        S += ["## Heterogeneity / number of factories (FD004 held-out RMSE)\n", md(h), "\n"]
        hh = het[het.exp == "hetero"]
        if len(hh):
            pv = hh.pivot_table(index=["config", "seed"], columns="setup", values="rmse").dropna()
            rows = [paired(g["fedprox"], g["fedavg"], f"FedProx vs FedAvg (alpha={cfg})", "RMSE")
                    for cfg, g in pv.groupby(level=0)]
            rho = stats.spearmanr(hh[hh.setup == "fedavg"].het_index, hh[hh.setup == "fedavg"].rmse)
            S += [md(pd.DataFrame([r for r in rows if r])), "\n",
                  f"Spearman(heterogeneity index, FedAvg FD004 RMSE) = {rho.statistic:.2f} (p = {rho.pvalue:.3f}, n = {len(hh) // 2})\n"]
    az = read("azure.csv")
    if len(az):
        for metric in ["pr_auc", "f1", "precision", "recall"]:
            t = ordered(mean_sd(az, "setup", "eval", metric, "{:.3f}"))
            t.to_csv(TAB / f"azure_{metric}.csv")
            S += [f"## Azure PdM test {metric} (failure within 24 h; model4 = held-out factory)\n", md(t), "\n"]
        at = azure_tests(az)
        at.to_csv(TAB / "azure_tests.csv", index=False)
        S += ["## Azure paired tests (diff = A − B; higher is better)\n", md(at), "\n"]
    ex = read("explain_metrics.csv")
    if len(ex):
        g = ex.groupby(["dataset", "condition"])
        e = g.agg(cases=("unit", "size"), parse_ok=("parse_ok", "mean"), pred_faithful=("pred_faithful", "mean"),
                  evidence_faithful=("evidence_faithful", "mean"), direction_err=("direction_err", "sum"),
                  component_err=("component_err", "sum"), fm_halluc=("fm_halluc", "sum"), action_unsupp=("action_unsupp", "sum"),
                  unsupported=("unsupported_claims", "sum"), claims=("n_claims", "sum"))
        e["unsupported_rate"] = e.unsupported / e.claims.clip(lower=1)
        e.to_csv(TAB / "explanations.csv")
        S += ["## LLM explanations: faithfulness and KG-correctness\n", md(e), "\n"]
        et = explain_tests(ex)
        et.to_csv(TAB / "explain_tests.csv", index=False)
        S += ["Paired per-case tests (Holm on Wilcoxon p):\n", md(et), "\n"]
    fa = read("attribution_faithfulness.csv")
    if len(fa):
        f = fa.groupby("dataset").apply(lambda d: pd.Series(dict(
            cases=len(d), top3_beats_random=(d.delta_top3 > d.delta_random3).mean(),
            mean_delta_top3=d.delta_top3.mean(), mean_delta_random3=d.delta_random3.mean(),
            p_wilcoxon=stats.wilcoxon(d.delta_top3, d.delta_random3).pvalue)), include_groups=False)
        S += ["## Attribution faithfulness (deletion test)\n", md(f), "\n"]
    kg = read("kg_domain_consistency.csv")
    if len(kg):
        S += ["## Knowledge graph: domain claims checked against each factory's data\n",
              md(kg.pivot(index=["sensor", "symbol", "domain_claim"], columns="factory", values="observed")), "\n"]
    (OUT / "SUMMARY.md").write_text("\n".join(S), encoding="utf-8")
    print("\n".join(S))


if __name__ == "__main__":
    main()
