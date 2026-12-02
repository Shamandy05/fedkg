"""Stage 3 - Maintenance knowledge graph (C-MAPSS and Azure PdM).

Three layers, kept separate so every fact carries its provenance tag:
  1. ONTOLOGY (shared, agreed by all factories): node and edge types only, no data.
  2. DOMAIN knowledge (shared, public). C-MAPSS: engine structure and sensor meanings from
     Saxena et al. 2008 (docs/Damage_Propagation_Modeling.pdf), fault mode -> component and
     fault mode -> symptom links, textbook maintenance actions. Azure: the component / sensor /
     error-code vocabulary and "replace component" actions (the maintenance-log schema).
     C-MAPSS has NO maintenance logs, so its actions are textbook knowledge tagged [domain] and
     never presented as learned from data.
  3. LOCAL facts (private, built inside each factory from its own TRAINING data):
     C-MAPSS: fault modes / operating conditions at the site, sensors that trend with degradation
     (Spearman rho with RUL). Azure: failures per component, error codes that precede failures
     (lift), telemetry that shifts before failures (effect size), replacement intervals.
     Local facts are never sent to the server: they summarize raw data (leakage discussion).

Usage: python kg.py  -> builds all factory graphs, checks domain knowledge against data,
       writes results/kg_<factory>.json and results/kg_domain_consistency.csv
"""
from __future__ import annotations
import json
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parents[1] / "results"

# ======================= 1. ontology (shared schema) =======================
ONTOLOGY = {
    "node_types": ["Factory", "Machine", "Component", "Sensor", "ErrorCode", "FailureMode", "Symptom",
                   "OperatingCondition", "MaintenanceAction"],
    "edge_types": {  # relation: (head type, tail type)
        "has_component": ("Machine", "Component"),
        "measures": ("Sensor", "Component"),
        "affects": ("FailureMode", "Component"),
        "manifests_as": ("FailureMode", "Symptom"),
        "observed_by": ("Symptom", "Sensor"),
        "mitigated_by": ("FailureMode", "MaintenanceAction"),
        "operates": ("Factory", "Machine"),
        "experiences": ("Factory", "FailureMode"),           # local
        "runs_under": ("Factory", "OperatingCondition"),     # local
        "degradation_indicator": ("Sensor", "Factory"),      # local, weighted (rho)
        "precedes": ("ErrorCode", "FailureMode"),            # local, weighted (lift)
        "shifts_before": ("Sensor", "FailureMode"),          # local, weighted (effect size)
    },
}

# ======================= 2a. C-MAPSS domain knowledge (Saxena et al. 2008, Table 2) =======================
SENSORS = {  # id: (symbol, description, component)
    "s2": ("T24", "Total temperature at LPC outlet", "LPC"),
    "s3": ("T30", "Total temperature at HPC outlet", "HPC"),
    "s4": ("T50", "Total temperature at LPT outlet", "LPT"),
    "s7": ("P30", "Total pressure at HPC outlet", "HPC"),
    "s8": ("Nf", "Physical fan speed", "Fan"),
    "s9": ("Nc", "Physical core speed", "HPC"),
    "s11": ("Ps30", "Static pressure at HPC outlet", "HPC"),
    "s12": ("phi", "Ratio of fuel flow to Ps30", "Combustor"),
    "s13": ("NRf", "Corrected fan speed", "Fan"),
    "s14": ("NRc", "Corrected core speed", "HPC"),
    "s15": ("BPR", "Bypass ratio", "Fan"),
    "s17": ("htBleed", "Bleed enthalpy", "HPC"),
    "s20": ("W31", "HPT coolant bleed", "HPT"),
    "s21": ("W32", "LPT coolant bleed", "LPT"),
}
COMPONENTS = ["Fan", "LPC", "HPC", "Combustor", "HPT", "LPT"]
FAILURE_MODES = {
    "HPC_degradation": dict(component="HPC", desc="Loss of HPC efficiency and flow capacity",
                            symptoms=["rising_HPC_outlet_temperature", "rising_HPC_static_pressure",
                                      "falling_HPC_total_pressure", "rising_EGT", "core_speed_shift"]),
    "Fan_degradation": dict(component="Fan", desc="Loss of fan efficiency and flow capacity",
                            symptoms=["fan_speed_shift", "bypass_ratio_change", "rising_EGT"]),
}
SYMPTOM_SENSORS = {
    "rising_HPC_outlet_temperature": ["s3"], "rising_HPC_static_pressure": ["s11"],
    "falling_HPC_total_pressure": ["s7"], "rising_EGT": ["s4"], "core_speed_shift": ["s9", "s14"],
    "fan_speed_shift": ["s8", "s13"], "bypass_ratio_change": ["s15"],
}
ACTIONS = {  # generic turbofan practice -- source="domain"
    "HPC_degradation": ["Borescope inspection of HPC blades", "On-wing compressor water wash",
                        "Schedule HPC module overhaul if EGT margin is exhausted"],
    "Fan_degradation": ["Visual/borescope inspection of fan blades for erosion or FOD",
                        "Fan blade re-profiling or replacement", "Check fan trim balance"],
}
# site metadata from the C-MAPSS readme (dataset documentation)
SITE_META = {"FD001": (["HPC_degradation"], 1), "FD002": (["HPC_degradation"], 6),
             "FD003": (["HPC_degradation", "Fan_degradation"], 1),
             "FD004": (["HPC_degradation", "Fan_degradation"], 6)}

# ======================= 2b. Azure domain vocabulary =======================
AZ_SENSORS = {"volt": "Supply voltage", "rotate": "Rotation speed", "pressure": "Pressure", "vibration": "Vibration"}
AZ_COMPS = ["comp1", "comp2", "comp3", "comp4"]
AZ_ERRORS = [f"error{i}" for i in range(1, 6)]
AZ_ACTIONS = {f"{c}_failure": [f"Replace {c}", f"Inspect {c} at the next maintenance stop"] for c in AZ_COMPS}


def _graph():
    G = nx.MultiDiGraph()
    add = lambda n, t, src="domain", **kw: G.add_node(n, type=t, source=src, **kw)
    edge = lambda h, r, t, src="domain", **kw: G.add_edge(h, t, key=r, relation=r, source=src, **kw)
    return G, add, edge


def shared_graph() -> nx.MultiDiGraph:
    """C-MAPSS ontology instance + domain layer (identical at every C-MAPSS factory)."""
    G, add, edge = _graph()
    add("Turbofan", "Machine", desc="Large commercial turbofan (C-MAPSS 90k lbf class)")
    for c in COMPONENTS:
        add(c, "Component"); edge("Turbofan", "has_component", c)
    for s, (sym, d, comp) in SENSORS.items():
        add(s, "Sensor", symbol=sym, desc=d); edge(s, "measures", comp)
    for fm, info in FAILURE_MODES.items():
        add(fm, "FailureMode", desc=info["desc"]); edge(fm, "affects", info["component"])
        for sy in info["symptoms"]:
            add(sy, "Symptom", desc=sy.replace("_", " ")); edge(fm, "manifests_as", sy)
            for s in SYMPTOM_SENSORS[sy]:
                edge(sy, "observed_by", s)
        for a in ACTIONS[fm]:
            add(a, "MaintenanceAction"); edge(fm, "mitigated_by", a)
    return G


def sensor_rul_correlations(fd: str) -> dict[str, float]:
    """Spearman rho between each (locally, per-condition normalized) sensor and RUL, using only
    the last 125 cycles of every training engine (the degrading phase)."""
    from data import load_raw, add_train_rul, FEATURES, LocalNormalizer
    train = add_train_rul(load_raw(fd)[0])
    train = LocalNormalizer().fit(train).transform(train)
    deg = train[train.rul < 125]
    out = {}
    for s in FEATURES:
        rho = spearmanr(deg[s], deg["rul"]).statistic
        out[s] = 0.0 if np.isnan(rho) else float(rho)
    return out


def local_graph(fd: str, top_k: int = 6) -> nx.MultiDiGraph:
    """C-MAPSS factory graph = shared layers + this factory's private local layer."""
    from data import load_raw
    G = shared_graph()
    fms, n_cond = SITE_META[fd]
    G.add_node(fd, type="Factory", source="local", n_engines=int(load_raw(fd)[0].unit.nunique()))
    G.add_edge(fd, "Turbofan", key="operates", relation="operates", source="local")
    for fm in fms:
        G.add_edge(fd, fm, key="experiences", relation="experiences", source="local")
    for i in range(n_cond):
        c = f"{fd}_cond{i}"; G.add_node(c, type="OperatingCondition", source="local")
        G.add_edge(fd, c, key="runs_under", relation="runs_under", source="local")
    for s, rho in sorted(sensor_rul_correlations(fd).items(), key=lambda kv: -abs(kv[1]))[:top_k]:
        G.add_edge(s, fd, key="degradation_indicator", relation="degradation_indicator", source="local",
                   rho=round(rho, 3), direction="rises" if rho < 0 else "falls")  # rho<0: value up as RUL down
    return G


DOMAIN_DIRECTION = {"s3": "rises", "s11": "rises", "s7": "falls", "s4": "rises"}  # from the symptom names


def domain_consistency() -> pd.DataFrame:
    """Check every directional domain claim (symptom) against the data of every factory."""
    rows = []
    for fd in SITE_META:
        rho = sensor_rul_correlations(fd)
        for s, claim in DOMAIN_DIRECTION.items():
            obs = "rises" if rho[s] < 0 else "falls"
            rows.append(dict(factory=fd, sensor=s, symbol=SENSORS[s][0], domain_claim=claim, observed=obs,
                             rho=round(rho[s], 3), consistent=claim == obs))
    return pd.DataFrame(rows)


def retrieve_facts(G: nx.MultiDiGraph, factory: str, top_sensors: list[str]) -> list[str]:
    """C-MAPSS: human-readable facts relevant to one prediction, each tagged with provenance.
    top_sensors: the sensors the attribution says drove this prediction."""
    facts = []
    fmt = lambda h, r, t, d: f"[{d.get('source')}] {h} --{r}--> {t}" + (
        f" (rho={d['rho']}, value {d['direction']} as failure approaches)" if "rho" in d else "")
    for _, t, d in G.out_edges(factory, data=True):
        if d["relation"] in ("experiences", "runs_under"):
            facts.append(fmt(factory, d["relation"], t, d))
    for s in top_sensors:
        sym, desc, comp = SENSORS[s]
        facts.append(f"[domain] {s} ({sym}) = {desc}; measures {comp}")
        for _, t, d in G.out_edges(s, data=True):
            if d["relation"] == "degradation_indicator" and t == factory:
                facts.append(fmt(s, d["relation"], t, d))
        for sy, _, d in G.in_edges(s, data=True):
            if d["relation"] == "observed_by":
                for fm, _, d2 in G.in_edges(sy, data=True):
                    if d2["relation"] == "manifests_as" and G.has_edge(factory, fm):
                        facts.append(f"[domain] {fm} --manifests_as--> {sy} --observed_by--> {s}")
    for _, fm, d in G.out_edges(factory, data=True):
        if d["relation"] == "experiences":
            facts += [f"[domain] {fm} --mitigated_by--> {a}" for _, a, d2 in G.out_edges(fm, data=True)
                      if d2["relation"] == "mitigated_by"]
    return list(dict.fromkeys(facts))  # dedupe, keep order


# ======================= Azure knowledge graph =======================
def azure_shared_graph() -> nx.MultiDiGraph:
    G, add, edge = _graph()
    add("IndustrialMachine", "Machine", desc="Azure PdM machine with 4 replaceable components")
    for c in AZ_COMPS:
        add(c, "Component"); edge("IndustrialMachine", "has_component", c)
        fm = f"{c}_failure"
        add(fm, "FailureMode", desc=f"Failure of {c}"); edge(fm, "affects", c)
        for a in AZ_ACTIONS[fm]:
            add(a, "MaintenanceAction"); edge(fm, "mitigated_by", a)
    for s, d in AZ_SENSORS.items():
        add(s, "Sensor", desc=d)
    for e in AZ_ERRORS:
        add(e, "ErrorCode")
    return G


def azure_local_graph(model: str, min_lift=2.0, min_effect=0.5) -> nx.MultiDiGraph:
    """Built inside one factory (machine model) from its TRAINING period only."""
    from azure_data import feature_table, split_period, read
    G = azure_shared_graph()
    df = feature_table()
    tr = split_period(df[df.model == model])[0]
    G.add_node(model, type="Factory", source="local", n_machines=int(tr.machineID.nunique()))
    G.add_edge(model, "IndustrialMachine", key="operates", relation="operates", source="local")
    fails = read("failures").merge(read("machines"), on="machineID")
    fails = fails[(fails.model == model) & (fails.datetime < tr.datetime.max())]
    maint = read("maint").merge(read("machines"), on="machineID")
    maint = maint[(maint.model == model) & (maint.datetime < tr.datetime.max())]
    for c in AZ_COMPS:
        fm, y = f"{c}_failure", tr[f"y_{c}"].values
        n_fail = int((fails.failure == c).sum())
        if n_fail == 0:
            continue                                     # this site never saw this failure mode
        G.add_edge(model, fm, key="experiences", relation="experiences", source="local", n_failures=n_fail)
        base = y.mean()
        for e in AZ_ERRORS:                              # P(fail within 24h | error in last 24h) / P(fail)
            has = tr[f"{e}_24h"].values > 0
            if has.sum() >= 10 and base > 0:
                lift = y[has].mean() / base
                if lift >= min_lift:
                    G.add_edge(e, fm, key="precedes", relation="precedes", source="local", lift=round(float(lift), 1))
        for s in AZ_SENSORS:                             # standardized shift of the 24h mean before failure
            v = tr[f"{s}_mean24"].values
            d = (v[y == 1].mean() - v[y == 0].mean()) / v[y == 0].std()
            if abs(d) >= min_effect:
                G.add_edge(s, fm, key="shifts_before", relation="shifts_before", source="local",
                           effect=round(float(d), 2), direction="high" if d > 0 else "low")
        m = maint[maint.comp == c].sort_values("datetime")
        gaps = m.groupby("machineID")["datetime"].diff().dt.total_seconds().dropna() / 86400
        if len(gaps):
            G.nodes[c]["median_replacement_days_" + model] = round(float(gaps.median()), 1)
    return G


def azure_retrieve_facts(G, factory: str, top_features: list[str], likely_comps: list[str]) -> list[str]:
    facts = []
    for _, fm, d in G.out_edges(factory, data=True):
        if d["relation"] == "experiences":
            facts.append(f"[local] {factory} --experiences--> {fm} ({d['n_failures']} failures in its history)")
    seen = {fm for _, fm, d in G.out_edges(factory, data=True) if d["relation"] == "experiences"}
    for c in AZ_COMPS:
        if f"{c}_failure" not in seen:
            facts.append(f"[local] {factory} has never recorded a {c}_failure")
    for f in top_features:
        base = f.split("_")[0]
        if base in AZ_SENSORS:
            facts.append(f"[domain] {base} = {AZ_SENSORS[base]} telemetry ({f}: {'24 h' if '24' in f else '3 h'} "
                         f"{'mean' if 'mean' in f else 'std'})")
            facts += [f"[local] {base} --shifts_before--> {fm} (value {d['direction']} in the 24 h before failure, "
                      f"effect size {d['effect']})" for _, fm, d in G.out_edges(base, data=True) if d["relation"] == "shifts_before"]
        elif base in AZ_ERRORS:
            facts += [f"[local] {base} --precedes--> {fm} (failure within 24 h is {d['lift']}x more likely after this error)"
                      for _, fm, d in G.out_edges(base, data=True) if d["relation"] == "precedes"]
        elif base == "since":
            c = f.split("_")[1]
            med = G.nodes[c].get("median_replacement_days_" + factory)
            facts.append(f"[local] {c} is replaced every {med} days (median) at {factory}" if med else
                         f"[domain] {f} = hours since {c} was last replaced")
    for c in likely_comps:
        fm = f"{c}_failure"
        if fm in seen:
            facts += [f"[domain] {fm} --mitigated_by--> {a}" for _, a, d in G.out_edges(fm, data=True)
                      if d["relation"] == "mitigated_by"]
    return list(dict.fromkeys(facts))


def to_json(G):
    return {"ontology": ONTOLOGY,
            "nodes": [dict(id=n, **d) for n, d in G.nodes(data=True)],
            "edges": [dict(head=h, tail=t, **d) for h, t, d in G.edges(data=True)]}


def summary(G, factory):
    by_src = pd.Series([d["source"] for *_, d in G.edges(data=True)]).value_counts().to_dict()
    return dict(factory=factory, nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                domain_edges=by_src.get("domain", 0), local_edges=by_src.get("local", 0))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    stats = []
    for fd in SITE_META:
        G = local_graph(fd)
        json.dump(to_json(G), open(OUT / f"kg_{fd}.json", "w"), indent=1)
        ind = [(s, d["rho"]) for s, t, d in G.edges(data=True) if d["relation"] == "degradation_indicator"]
        stats.append(summary(G, fd))
        print(f"{fd}: top degradation indicators {ind}")
    cons = domain_consistency()
    cons.to_csv(OUT / "kg_domain_consistency.csv", index=False)
    print("\nDomain knowledge vs data:\n", cons.pivot(index=["sensor", "symbol", "domain_claim"], columns="factory", values="observed"))
    for m in ["model1", "model2", "model3", "model4"]:
        G = azure_local_graph(m)
        json.dump(to_json(G), open(OUT / f"kg_azure_{m}.json", "w"), indent=1, default=str)
        stats.append(summary(G, m))
        print(f"\n{m}:", [(h, t, d.get("lift", d.get("effect"))) for h, t, d in G.edges(data=True)
                           if d["relation"] in ("precedes", "shifts_before")])
    pd.DataFrame(stats).to_csv(OUT / "kg_stats.csv", index=False)
    print("\n", pd.DataFrame(stats))
    print("\nExample retrieval (FD003, attribution s11, s4, s15):")
    for f in retrieve_facts(local_graph("FD003"), "FD003", ["s11", "s4", "s15"]):
        print("  ", f)
