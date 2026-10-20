"""Stage 5 - Maintenance knowledge graph.

Three layers, kept explicitly separate so every fact has a provenance:
  1. ONTOLOGY (shared, agreed by all factories): node/edge types only, no data.
  2. DOMAIN knowledge (shared, public): C-MAPSS engine structure and sensor meanings
     from Saxena et al. 2008 (the provided PDF), fault-mode -> component links, and generic
     maintenance actions. C-MAPSS has NO maintenance logs, so actions are textbook
     knowledge, labelled source="domain", never presented as learned from data.
  3. LOCAL facts (private, built inside each factory from its own data): which fault modes
     and operating conditions occur there, and which sensors trend with degradation
     (Spearman correlation with RUL). These are never sent to the server - they summarize
     raw data and would leak site information (see report: leakage discussion).

Usage: python kg.py   -> builds all factory graphs, prints stats, writes results/kg_<FD>.json
"""
from __future__ import annotations
import json
from pathlib import Path
import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from data import load_raw, add_train_rul, FEATURES, LocalNormalizer, N_COND

OUT = Path(__file__).resolve().parents[1] / "results"

# ---------------- 1. ontology (shared schema) ----------------
ONTOLOGY = {
    "node_types": ["Factory", "Engine", "Component", "Sensor", "FailureMode", "OperatingCondition",
                   "MaintenanceAction", "Symptom"],
    "edge_types": {  # relation: (head type, tail type)
        "has_component": ("Engine", "Component"),
        "measures": ("Sensor", "Component"),
        "affects": ("FailureMode", "Component"),
        "manifests_as": ("FailureMode", "Symptom"),
        "observed_by": ("Symptom", "Sensor"),
        "mitigated_by": ("FailureMode", "MaintenanceAction"),
        "operates_engine_type": ("Factory", "Engine"),
        "experiences": ("Factory", "FailureMode"),
        "runs_under": ("Factory", "OperatingCondition"),
        "degradation_indicator": ("Sensor", "Factory"),  # local, data-derived, weighted
    },
}

# ---------------- 2. shared domain knowledge (Saxena et al. 2008, Table 2) ----------------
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
                            symptoms=["rising_HPC_outlet_temperature", "rising_HPC_static_pressure", "falling_HPC_total_pressure",
                                      "rising_EGT", "core_speed_shift"]),
    "Fan_degradation": dict(component="Fan", desc="Loss of fan efficiency and flow capacity",
                            symptoms=["fan_speed_shift", "bypass_ratio_change", "rising_EGT"]),
}
SYMPTOM_SENSORS = {
    "rising_HPC_outlet_temperature": ["s3"], "rising_HPC_static_pressure": ["s11"],
    "falling_HPC_total_pressure": ["s7"],
    "rising_EGT": ["s4"], "core_speed_shift": ["s9", "s14"],
    "fan_speed_shift": ["s8", "s13"], "bypass_ratio_change": ["s15"],
}
ACTIONS = {  # generic turbofan practice -- source="domain"
    "HPC_degradation": ["Borescope inspection of HPC blades", "On-wing compressor water wash",
                        "Schedule HPC module overhaul if EGT margin is exhausted"],
    "Fan_degradation": ["Visual/borescope inspection of fan blades for erosion or FOD",
                        "Fan blade re-profiling or replacement", "Check fan trim balance"],
}
# known from the C-MAPSS readme (dataset documentation, i.e. site metadata)
SITE_META = {"FD001": (["HPC_degradation"], 1), "FD002": (["HPC_degradation"], 6),
             "FD003": (["HPC_degradation", "Fan_degradation"], 1),
             "FD004": (["HPC_degradation", "Fan_degradation"], 6)}


def shared_graph() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    add = lambda n, t, **kw: G.add_node(n, type=t, source="domain", **kw)
    edge = lambda h, r, t, **kw: G.add_edge(h, t, key=r, relation=r, source=kw.pop("source", "domain"), **kw)
    add("Turbofan", "Engine", desc="Large commercial turbofan (C-MAPSS 90k lbf class)")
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


# ---------------- 3. local factory graph ----------------
def local_graph(fd: str, top_k: int = 6) -> nx.MultiDiGraph:
    G = shared_graph()
    train, _, _ = load_raw(fd)
    train = add_train_rul(train)
    fms, n_cond = SITE_META[fd]
    G.add_node(fd, type="Factory", source="local", n_engines=int(train.unit.nunique()))
    G.add_edge(fd, "Turbofan", key="operates_engine_type", relation="operates_engine_type", source="local")
    for fm in fms:
        G.add_edge(fd, fm, key="experiences", relation="experiences", source="local")
    for i in range(n_cond):
        c = f"{fd}_cond{i}"; G.add_node(c, type="OperatingCondition", source="local")
        G.add_edge(fd, c, key="runs_under", relation="runs_under", source="local")
    # degradation indicators: |Spearman rho| between sensor and RUL, only in the last 125 cycles
    # normalize per operating condition first (locally), else regime shifts swamp degradation
    train = LocalNormalizer(N_COND[fd]).fit(train).transform(train)
    deg = train[train.rul < 125]
    scores = {}
    for s in FEATURES:
        rho = spearmanr(deg[s], deg["rul"]).statistic
        scores[s] = 0.0 if np.isnan(rho) else float(rho)
    for s, rho in sorted(scores.items(), key=lambda kv: -abs(kv[1]))[:top_k]:
        G.add_edge(s, fd, key="degradation_indicator", relation="degradation_indicator", source="local",
                   rho=round(rho, 3), direction="rises" if rho < 0 else "falls")  # rho<0: value up as RUL down
    return G


# ---------------- retrieval for the LLM (Stage 6) ----------------
def retrieve_facts(G: nx.MultiDiGraph, factory: str, top_sensors: list[str]) -> list[str]:
    """Return human-readable facts relevant to one prediction, each tagged with its provenance.
    top_sensors: sensors the model/attribution says drove this prediction."""
    facts = []
    fmt = lambda h, r, t, d: f"[{d.get('source')}] {h} --{r}--> {t}" + (
        f" (rho={d['rho']}, value {d['direction']} as failure approaches)" if "rho" in d else "")
    for _, fm, d in G.out_edges(factory, data=True):
        if d["relation"] in ("experiences", "runs_under"):
            facts.append(fmt(factory, d["relation"], fm, d))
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


def to_json(G):
    return {"ontology": ONTOLOGY,
            "nodes": [dict(id=n, **d) for n, d in G.nodes(data=True)],
            "edges": [dict(head=h, tail=t, **d) for h, t, d in G.edges(data=True)]}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for fd in ["FD001", "FD002", "FD003", "FD004"]:
        G = local_graph(fd)
        json.dump(to_json(G), open(OUT / f"kg_{fd}.json", "w"), indent=1)
        ind = [(s, d["rho"]) for s, t, d in G.edges(data=True) if d["relation"] == "degradation_indicator"]
        print(f"{fd}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges | top indicators {ind}")
    print("\nExample retrieval (FD003, model attributes prediction to s11, s4, s15):")
    for f in retrieve_facts(local_graph("FD003"), "FD003", ["s11", "s4", "s15"]):
        print("  ", f)
