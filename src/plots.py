"""Report figures -> figures/*.png. Colour follows the entity (same colour for a setup everywhere)."""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT, FIG, TRAIN, HELD

# categorical slots in fixed order (validated reference palette); neutral grey for "reference" marks
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac", grey="#8a8a8a")
SETUP_COLOR = {"centralized": C["blue"], "fedavg": C["orange"], "fedprox": C["aqua"],
               "fedavg_ft": C["orange"], "fedprox_ft": C["aqua"], "local": C["grey"]}
LABEL = {"centralized": "Centralized (pooled)", "fedavg": "FedAvg", "fedprox": "FedProx", "fedavg_ft": "FedAvg + fine-tune",
         "fedprox_ft": "FedProx + fine-tune", "local_FD001": "Local FD001", "local_FD002": "Local FD002",
         "local_FD003": "Local FD003", "local_model1": "Local model1", "local_model2": "Local model2",
         "local_model3": "Local model3"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlecolor": TEXT, "figure.dpi": 150})


def read(name):
    p = OUT / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def color_of(setup):
    return SETUP_COLOR.get(setup, C["grey"] if setup.startswith("local") else C["magenta"])


def grouped_bars(ax, df, setups, sites, metric, ylabel):
    w = 0.8 / len(setups)
    for i, s in enumerate(setups):
        d = df[df.setup == s].groupby("eval")[metric]
        m, sd = d.mean().reindex(sites), d.std().reindex(sites)
        x = np.arange(len(sites)) + (i - (len(setups) - 1) / 2) * w
        ax.bar(x, m.values, w * 0.92, yerr=sd.values, color=color_of(s), edgecolor="white", linewidth=1,
               hatch="////" if s.endswith("_ft") or (s.startswith("local") and s != "local_FD001" and s != "local_model1") else None,
               alpha=0.55 if s.startswith("local") else 1, error_kw=dict(lw=0.8, ecolor=TEXT2, capsize=2),
               label=LABEL.get(s, s))
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels([f"{s}\n(held-out)" if s in (HELD, "model4") else s for s in sites])
    ax.set_ylabel(ylabel)


def fig_cmapss():
    df = pd.concat([read("baselines.csv"), read("federated.csv")], ignore_index=True)
    if df.empty:
        return
    setups = [s for s in ["local_FD001", "local_FD002", "local_FD003", "centralized", "fedavg", "fedprox", "fedavg_ft"] if s in set(df.setup)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    grouped_bars(ax, df, setups, TRAIN + [HELD], "rmse", "Test RMSE (cycles, lower is better)")
    ax.set_title("C-MAPSS: local-only vs centralized vs federated (mean ± sd over seeds)", loc="left")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    ax.set_ylim(0, df.rmse.max() * 1.25)
    fig.tight_layout(); fig.savefig(FIG / "cmapss_rmse.png"); plt.close(fig)


def fig_convergence():
    c = read("federated_curves.csv")
    if c.empty:
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for s in ["fedavg", "fedprox"]:
        g = c[c.setup == s].groupby("comm_MB")["val_rmse"]
        m, sd = g.mean(), g.std()
        ax.plot(m.index, m.values, color=color_of(s), lw=2, label=LABEL[s])
        ax.fill_between(m.index, m - sd, m + sd, color=color_of(s), alpha=0.15, lw=0)
    ax.set_ylim(10, 40)
    ax.set_xlabel("Cumulative communication (MB, all clients, up + down)")
    ax.set_ylabel("Validation RMSE (cycles)")
    ax.set_title("FL convergence vs communication cost", loc="left")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "fl_convergence.png"); plt.close(fig)


def fig_privacy():
    p, f = read("privacy.csv"), read("federated.csv")
    if p.empty:
        return
    h = p[p["eval"] == HELD]
    dp = h[np.isfinite(h.epsilon)].groupby("epsilon")["rmse"].agg(["mean", "std"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    ax = axes[0]
    ax.errorbar(dp.index, dp["mean"], yerr=dp["std"], color=C["orange"], lw=2, marker="o", ms=6, capsize=3,
                label="FedAvg + DP-SGD")
    refs = [("fedavg_cliponly", h[~np.isfinite(h.epsilon)].rmse, C["aqua"], "clip-only (no noise)"),
            ("fedavg", f[(f.setup == "fedavg") & (f["eval"] == HELD)].rmse if len(f) else pd.Series(dtype=float), C["blue"], "FedAvg (no DP)")]
    b = read("baselines.csv")
    if len(b):
        loc = b[b.setup.str.startswith("local") & (b["eval"] == HELD)].rmse
        refs.append(("local", loc, C["grey"], "local-only (avg of 3 sites)"))
    for _, v, col, lab in refs:
        if len(v):
            ax.axhline(v.mean(), color=col, lw=1.5, ls="--")
            ax.text(dp.index.max() * 1.05, v.mean(), lab, color=TEXT2, va="center", fontsize=8)
    ax.set_xscale("log"); ax.set_xticks(dp.index); ax.set_xticklabels([f"{e:g}" for e in dp.index])
    ax.set_xlabel("privacy budget ε per window (δ = 1e-5)  ← stronger privacy")
    ax.set_ylabel("FD004 held-out RMSE")
    ax.set_title("Privacy–utility trade-off", loc="left")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(dp.index.min() / 1.5, dp.index.max() * 6)
    mia = pd.concat([read("mia.csv"), read("mia_dp.csv"), read("mia_centralized.csv")], ignore_index=True)
    ax = axes[1]
    if len(mia):
        order = [s for s in ["centralized", "fedavg", "fedprox", "fedavg_cliponly", "fedavg_dp_eps10", "fedavg_dp_eps3", "fedavg_dp_eps1"] if s in set(mia.setup)]
        g = mia.groupby("setup")["mia_auc_engine"].agg(["mean", "std"]).reindex(order)
        ax.barh(range(len(order)), g["mean"] - 0.5, left=0.5, xerr=g["std"], color=[color_of(s) if not s.startswith("fedavg_") else C["orange"] for s in order],
                alpha=1, height=0.6, error_kw=dict(lw=0.8, ecolor=TEXT2, capsize=2))
        ax.set_yticks(range(len(order))); ax.set_yticklabels([s.replace("fedavg_", "FedAvg ").replace("dp_eps", "DP ε=") for s in order])
        ax.axvline(0.5, color=TEXT2, lw=1)
        ax.set_xlabel("membership-inference AUC (engine level; 0.5 = no leakage)")
        ax.set_title("What leaks through the released model", loc="left")
        ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(FIG / "privacy.png"); plt.close(fig)


def fig_heterogeneity():
    h = read("heterogeneity.csv")
    if h.empty:
        return
    from heterogeneity import with_references
    h = with_references(h)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    ax = axes[0]
    hh = h[h.exp == "hetero"]
    for s in ["fedavg", "fedprox"]:
        d = hh[hh.setup == s]
        ax.scatter(d.het_index, d.rmse, s=28, color=color_of(s), edgecolor="white", linewidth=1, label=LABEL[s])
    ax.set_xlabel("heterogeneity index (mean TV distance of client mix)\n0 = IID   →   0.67 = one source per factory")
    ax.set_ylabel("FD004 held-out RMSE"); ax.set_title("Data heterogeneity", loc="left"); ax.legend(fontsize=8)
    ax = axes[1]
    sp = h[h.exp == "split"].groupby("n_clients").agg(r=("rmse", "mean"), sd=("rmse", "std"), mb=("comm_MB", "mean"))
    if len(sp):
        ax.errorbar(sp.index, sp.r, yerr=sp.sd, color=C["orange"], marker="o", lw=2, capsize=3)
        for n, row in sp.iterrows():
            ax.annotate(f"{row.mb:.0f} MB", (n, row.r), textcoords="offset points", xytext=(6, 6), fontsize=8, color=TEXT2)
        ax.set_xticks(sp.index)
    ax.set_xlabel("number of factories (same total data)"); ax.set_ylabel("FD004 held-out RMSE")
    ax.set_title("Fragmenting the data across more factories", loc="left")
    ax = axes[2]
    ss = h[h.exp == "subset"].groupby(["n_sites", "config"])["rmse"].mean().reset_index()
    if len(ss):
        ax.scatter(ss.n_sites, ss.rmse, color=C["orange"], s=30, edgecolor="white", zorder=3)
        m = ss.groupby("n_sites").rmse.mean()
        ax.plot(m.index, m.values, color=C["orange"], lw=2)
        for _, r in ss.iterrows():
            ax.annotate(r.config.replace("FD00", "").replace("+", "+"), (r.n_sites, r.rmse), textcoords="offset points",
                        xytext=(6, -3), fontsize=7, color=TEXT2)
        ax.set_xticks([1, 2, 3])
    ax.set_xlabel("participating factories (more data)"); ax.set_ylabel("FD004 held-out RMSE")
    ax.set_title("Adding factories to the federation", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "heterogeneity.png"); plt.close(fig)


def fig_azure():
    az = read("azure.csv")
    if az.empty:
        return
    setups = [s for s in ["local_model1", "local_model3", "centralized", "fedavg", "fedprox", "fedavg_ft"] if s in set(az.setup)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, metric, lab in [(axes[0], "pr_auc", "PR-AUC"), (axes[1], "f1", "F1 (threshold tuned on validation)")]:
        grouped_bars(ax, az, setups, ["model1", "model2", "model3", "model4"], metric, lab)
        lo = az[az.setup.isin(setups)].groupby(["setup", "eval"])[metric].mean().min()
        ax.set_ylim(max(0, lo - 0.1), 1.02)
    axes[0].set_title("Azure PdM: failure within 24 h (mean ± sd over seeds)", loc="left")
    axes[1].legend(ncol=2, fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "azure.png"); plt.close(fig)


def fig_explain():
    ex = read("explain_metrics.csv")
    if ex.empty:
        return
    conds = ["grounded", "ungrounded", "template"]
    col = {"grounded": C["blue"], "ungrounded": C["orange"], "template": C["aqua"]}
    lab = {"grounded": "LLM + KG facts", "ungrounded": "LLM without KG", "template": "KG template (no LLM)"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, (metric, title) in zip(axes, [("unsupported_rate", "Claims not supported by the KG (lower is better)"),
                                         ("unfaithful", "Explanations unfaithful to the model output")]):
        for i, c in enumerate(conds):
            vals = []
            for ds in ["cmapss", "azure"]:
                d = ex[(ex.dataset == ds) & (ex.condition == c)]
                vals.append(d.unsupported_claims.sum() / max(1, d.n_claims.sum()) if metric == "unsupported_rate" else d.unfaithful.mean())
            ax.bar(np.arange(2) + (i - 1) * 0.27, vals, 0.25, color=col[c], edgecolor="white", label=lab[c])
            for j, v in enumerate(vals):
                ax.text(j + (i - 1) * 0.27, v + 0.01, f"{v:.0%}", ha="center", fontsize=7.5, color=TEXT)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["C-MAPSS", "Azure PdM"]); ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "explanations.png"); plt.close(fig)


def fig_kg():
    """Small rendering of the FD003 graph around the fan/HPC fault modes (shared + local layers)."""
    import networkx as nx
    from kg import local_graph
    G = local_graph("FD003")
    keep = {"FD003", "HPC_degradation", "Fan_degradation", "HPC", "Fan", "s11", "s4", "s15", "s13", "s8", "s3",
            "rising_HPC_static_pressure", "rising_EGT", "fan_speed_shift", "bypass_ratio_change", "rising_HPC_outlet_temperature",
            "Borescope inspection of HPC blades", "Fan blade re-profiling or replacement"}
    H = nx.DiGraph()
    for h, t, d in G.edges(data=True):
        if h in keep and t in keep:
            H.add_edge(h, t, relation=d["relation"], source=d["source"])
    typ = {n: G.nodes[n].get("type", "") for n in H}
    col = {"Factory": C["orange"], "FailureMode": "#ec4647", "Component": C["blue"], "Sensor": C["aqua"],
           "Symptom": C["yellow"], "MaintenanceAction": "#6a4ce2"}
    layers = {"Factory": 0, "FailureMode": 1, "Component": 2, "Symptom": 2, "MaintenanceAction": 2, "Sensor": 3}
    pos = {}
    for L in set(layers.values()):
        ns = sorted([n for n in H if layers.get(typ[n], 3) == L], key=lambda n: (typ[n], n))
        for i, n in enumerate(ns):
            pos[n] = (L * 3.2, -(i - (len(ns) - 1) / 2) * 1.0)
    fig, ax = plt.subplots(figsize=(11, 6))
    for h, t, d in H.edges(data=True):
        ax.annotate("", xy=pos[t], xytext=pos[h], arrowprops=dict(arrowstyle="-|>", lw=0.8,
                    color=C["orange"] if d["source"] == "local" else "#b0b0b0", ls="--" if d["source"] == "local" else "-",
                    shrinkA=14, shrinkB=14, connectionstyle="arc3,rad=0.05"))
    for n, (x, y) in pos.items():
        ax.scatter(x, y, s=180, color=col.get(typ[n], C["grey"]), edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(x, y - 0.33, n.replace("_", " "), ha="center", va="top", fontsize=7, color=TEXT)
    for t, c in col.items():
        ax.scatter([], [], color=c, s=60, label=t)
    ax.plot([], [], color="#b0b0b0", label="shared domain edge"); ax.plot([], [], color=C["orange"], ls="--", label="private local edge")
    ax.legend(loc="lower left", fontsize=7.5, ncol=4)
    ax.set_title("Knowledge graph of factory FD003 (excerpt): shared ontology/domain layer + private local layer", loc="left")
    ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "kg_fd003.png"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for f in [fig_cmapss, fig_convergence, fig_privacy, fig_heterogeneity, fig_azure, fig_explain, fig_kg]:
        try:
            f(); print("ok", f.__name__)
        except Exception as e:  # keep going: a missing result file should not block the other figures
            print("skip", f.__name__, type(e).__name__, e)
