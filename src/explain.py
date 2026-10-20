"""Stage 6 - LLM explanations, WITH vs WITHOUT knowledge-graph grounding, plus a no-LLM template.

Pipeline per test engine:
  1. FedAvg model predicts RUL (model trained here once, cached in results/fedavg_seed0.pt).
  2. Occlusion attribution: replace one sensor's window with its local mean (0 after z-scoring)
     and measure the change in predicted RUL -> top-3 driving sensors + observed trend in window.
  3. Three explainers produce the SAME JSON schema:
       grounded   : LLM gets model output + KG facts retrieved for this engine
       ungrounded : LLM gets model output only (sensor ids, numbers) -> relies on its own knowledge
       template   : no LLM, deterministic text from KG facts ("without LLM" ablation)
  4. Automatic checks against the KG (ground truth for physics/site facts) and the model output:
       rul_faithful     predicted RUL restated correctly (|diff| <= 1)
       sensors_faithful the sensors named are the attributed ones
       component_err    sensor mapped to the wrong component (KG: Sensor --measures--> Component)
       trend_err        trend contradicts the observed trend given in the input
       fm_halluc        failure mode not present at this factory (KG: Factory --experiences-->)
       action_unsupp    action with no matching KG action (token overlap < 0.3) - "unsupported",
                        not necessarily wrong; say so in the report
Writes results/explanations.jsonl, results/explain_metrics.csv, results/human_eval_sheet.csv

Usage (Colab):  set secret GROQ_API_KEY, then  python explain.py --n 15
"""
from __future__ import annotations
import argparse, json, os, re, time
from pathlib import Path
import numpy as np, pandas as pd
from kg import local_graph, retrieve_facts, SENSORS, FAILURE_MODES, ACTIONS, SITE_META
from data import FEATURES

OUT = Path(__file__).resolve().parents[1] / "results"
MODEL = "llama-3.3-70b-versatile"
SCHEMA = """Return ONLY a JSON object with keys:
 "rul": number (predicted remaining cycles, copied from the model output),
 "risk": "low" | "medium" | "high",
 "sensors": [{"id": sensor id like "s11", "component": engine component it measures, "trend": "rising"|"falling"}],
 "failure_modes": [list of likely failure modes],
 "actions": [list of recommended maintenance actions],
 "explanation": 3-5 sentence explanation for a maintenance engineer."""


# ---------------- model + attribution (needs torch) ----------------
def get_model_and_factories(dev):
    import torch
    from data import build_all
    from federated import run_fl
    from models import LSTMRUL
    F = build_all(seed=0)
    path = OUT / "fedavg_seed0.pt"
    m = LSTMRUL().to(dev)
    if path.exists():
        m.load_state_dict(torch.load(path, map_location=dev))
    else:
        m, *_ = run_fl(F, "fedavg", rounds=30, local_epochs=1, mu=0.0, seed=0, dev=dev)
        OUT.mkdir(exist_ok=True); torch.save(m.state_dict(), path)
    return m, F


def attribute(m, x, dev, k=3):
    from models import predict
    base = float(predict(m, x[None], dev)[0])
    deltas = {}
    for j, s in enumerate(FEATURES):
        xo = x.copy(); xo[:, j] = 0.0
        deltas[s] = base - float(predict(m, xo[None], dev)[0])  # >0: sensor lowers predicted RUL? sign kept
    top = sorted(deltas, key=lambda s: -abs(deltas[s]))[:k]
    t = np.arange(len(x)) - (len(x) - 1) / 2
    trend = {s: ("rising" if (x[:, FEATURES.index(s)] * t).sum() > 0 else "falling") for s in top}
    return base, top, trend, {s: round(deltas[s], 2) for s in top}


# ---------------- explainers ----------------
def model_output_text(fd, engine, rul, top, trend, delta):
    lines = [f"Factory {fd}, engine {engine}. Federated LSTM predicted remaining useful life: {rul:.0f} cycles."]
    lines += [f"Top driving sensor {s}: occlusion effect {delta[s]} cycles, observed trend over last 30 cycles: {trend[s]}."
              for s in top]
    return "\n".join(lines)


def prompt(case, grounded):
    sys = ("You are a turbofan maintenance assistant. " +
           ("Use ONLY the numbered facts provided; do not add components, failure modes or actions that are not in the facts. "
            if grounded else "Use your engineering knowledge. ") + SCHEMA)
    user = "MODEL OUTPUT:\n" + case["model_text"]
    if grounded:
        user += "\n\nKNOWLEDGE GRAPH FACTS:\n" + "\n".join(f"F{i+1}. {f}" for i, f in enumerate(case["facts"]))
    return sys, user


def call_groq(sys, user, key, retries=4):
    import requests
    for a in range(retries):
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                          headers={"Authorization": f"Bearer {key}"},
                          json=dict(model=MODEL, temperature=0, response_format={"type": "json_object"},
                                    messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}]),
                          timeout=60)
        if r.status_code == 429:  # free-tier rate limit
            time.sleep(10 * (a + 1)); continue
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])
    raise RuntimeError("Groq rate limit persisted")


def template(case):
    fd, top, trend, rul = case["factory"], case["top"], case["trend"], case["rul"]
    fms = SITE_META[fd][0]
    cand = [fm for fm in fms if any(case["top"][i] in sum(
        [__import__("kg").SYMPTOM_SENSORS[s] for s in FAILURE_MODES[fm]["symptoms"]], []) for i in range(len(top)))] or fms
    risk = "high" if rul < 30 else "medium" if rul < 75 else "low"
    sens = [{"id": s, "component": SENSORS[s][2], "trend": trend[s]} for s in top]
    acts = sum([ACTIONS[f][:2] for f in cand], [])
    txt = (f"Predicted RUL is {rul:.0f} cycles ({risk} risk). Main drivers: " +
           ", ".join(f"{s} ({SENSORS[s][0]}, {SENSORS[s][2]}) {trend[s]}" for s in top) +
           f". Consistent with {', '.join(cand)} at this site. Recommended: {'; '.join(acts)}.")
    return dict(rul=round(rul), risk=risk, sensors=sens, failure_modes=cand, actions=acts, explanation=txt)


# ---------------- checks ----------------
def norm(s): return re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
def overlap(a, b):
    A, B = set(norm(a).split()), set(norm(b).split()); return len(A & B) / max(1, len(A | B))
COMP_ALIASES = {"HPC": ["hpc", "high pressure compressor", "high-pressure compressor"],
                "LPC": ["lpc", "low pressure compressor"], "HPT": ["hpt", "high pressure turbine"],
                "LPT": ["lpt", "low pressure turbine"], "Fan": ["fan", "bypass"], "Combustor": ["combustor", "burner", "fuel"]}
FM_ALIASES = {"HPC_degradation": ["hpc", "high pressure compressor", "compressor"], "Fan_degradation": ["fan"]}


def check(case, out):
    r = dict(rul_faithful=int(abs(float(out.get("rul", -999)) - case["rul"]) <= 1))
    sens = out.get("sensors", []) or []
    ids = [str(s.get("id", "")).lower() for s in sens]
    r["sensors_faithful"] = int(set(ids) == set(case["top"]))
    comp_err = trend_err = 0
    for s in sens:
        sid = str(s.get("id", "")).lower()
        if sid in SENSORS:
            true = SENSORS[sid][2]
            if not any(a in norm(s.get("component", "")) for a in COMP_ALIASES[true]): comp_err += 1
            if sid in case["trend"] and str(s.get("trend", "")).lower() != case["trend"][sid]: trend_err += 1
    r["component_err"], r["trend_err"] = comp_err, trend_err
    allowed = SITE_META[case["factory"]][0]
    fms = out.get("failure_modes", []) or []
    r["fm_halluc"] = sum(1 for f in fms if not any(any(a in norm(f) for a in FM_ALIASES[fm]) for fm in allowed))
    kg_actions = sum([ACTIONS[f] for f in allowed], [])
    acts = out.get("actions", []) or []
    r["action_unsupp"] = sum(1 for a in acts if max(overlap(a, k) for k in kg_actions) < 0.3)
    r["n_items"] = len(sens) + len(fms) + len(acts)
    r["halluc_items"] = comp_err + r["fm_halluc"] + r["action_unsupp"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15, help="engines per factory (FD003 and held-out FD004)")
    ap.add_argument("--mock", action="store_true", help="offline test: fake LLM, no torch model")
    a = ap.parse_args()
    key = os.environ.get("GROQ_API_KEY")
    if not a.mock and not key:
        raise SystemExit("Set GROQ_API_KEY (Colab: key icon -> add secret, then os.environ from userdata)")
    cases = []
    graphs = {fd: local_graph(fd) for fd in ["FD003", "FD004"]}
    if a.mock:
        rng = np.random.default_rng(0)
        for fd in graphs:
            for e in range(a.n):
                top = list(rng.choice(FEATURES, 3, replace=False))
                cases.append(dict(factory=fd, engine=e + 1, rul=float(rng.integers(5, 125)), top=top,
                                  trend={s: rng.choice(["rising", "falling"]) for s in top}, delta={s: 1.0 for s in top}))
    else:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m, F = get_model_and_factories(dev)
        for fd in graphs:
            idx = np.argsort(F[fd].y_test)[np.linspace(0, len(F[fd].y_test) - 1, a.n).astype(int)]  # spread over RUL
            for i in idx:
                rul, top, trend, delta = attribute(m, F[fd].X_test[i], dev)
                cases.append(dict(factory=fd, engine=int(i) + 1, rul=rul, true_rul=float(F[fd].y_test[i]),
                                  top=top, trend=trend, delta=delta))
    for c in cases:
        c["facts"] = retrieve_facts(graphs[c["factory"]], c["factory"], c["top"])
        c["model_text"] = model_output_text(c["factory"], c["engine"], c["rul"], c["top"], c["trend"], c["delta"])

    rows, logs = [], []
    for c in cases:
        for cond in ["grounded", "ungrounded", "template"]:
            if cond == "template":
                out = template(c)
            elif a.mock:  # fake LLM: grounded is right, ungrounded guesses components
                out = template(c) if cond == "grounded" else {**template(c), "sensors": [
                    {"id": s, "component": "turbine", "trend": c["trend"][s]} for s in c["top"]],
                    "failure_modes": ["bearing wear"], "actions": ["replace oil filter"]}
            else:
                out = call_groq(*prompt(c, cond == "grounded"), key)
            chk = check(c, out)
            rows.append(dict(factory=c["factory"], engine=c["engine"], condition=cond, **chk))
            logs.append(dict(case={k: v for k, v in c.items() if k != "facts"}, n_facts=len(c["facts"]),
                             condition=cond, output=out, checks=chk))
        print(f"{c['factory']} engine {c['engine']}: done", flush=True)

    OUT.mkdir(exist_ok=True)
    with open(OUT / "explanations.jsonl", "w") as f:
        for l in logs: f.write(json.dumps(l, default=float) + "\n")
    df = pd.DataFrame(rows); df.to_csv(OUT / "explain_metrics.csv", index=False)
    agg = df.groupby("condition").agg(rul_faithful=("rul_faithful", "mean"), sensors_faithful=("sensors_faithful", "mean"),
                                      component_err=("component_err", "sum"), trend_err=("trend_err", "sum"),
                                      fm_halluc=("fm_halluc", "sum"), action_unsupp=("action_unsupp", "sum"),
                                      halluc_items=("halluc_items", "sum"), n_items=("n_items", "sum"))
    agg["halluc_rate"] = (agg.halluc_items / agg.n_items).round(3)
    print("\n", agg)
    # paired test: per-engine hallucinated items, grounded vs ungrounded
    from scipy.stats import wilcoxon
    p = df.pivot_table(index=["factory", "engine"], columns="condition", values="halluc_items")
    if (p["grounded"] != p["ungrounded"]).any():
        print("Wilcoxon grounded vs ungrounded (halluc items per engine): p =",
              round(wilcoxon(p["grounded"], p["ungrounded"]).pvalue, 5))
    # blinded sheet for a small human evaluation (shuffle condition order, hide labels)
    sheet = [dict(item=i, factory=l["case"]["factory"], engine=l["case"]["engine"], hidden_condition=l["condition"],
                  explanation=l["output"].get("explanation", ""), clarity_1to5="", usefulness_1to5="", correct_yes_no="")
             for i, l in enumerate(logs)]
    sh = pd.DataFrame(sheet).sample(frac=1, random_state=0)
    sh[["item", "hidden_condition"]].to_csv(OUT / "human_eval_KEY_do_not_share.csv", index=False)
    sh.drop(columns="hidden_condition").to_csv(OUT / "human_eval_sheet.csv", index=False)


if __name__ == "__main__":
    main()
