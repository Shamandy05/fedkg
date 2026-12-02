"""Stage 6 - LLM explanations WITH vs WITHOUT knowledge-graph grounding, plus a no-LLM template.

Pipeline per test case (C-MAPSS engines of FD003 and held-out FD004; Azure machines of model1 and
held-out model4):
  1. The FedAvg model (seed 0) predicts (RUL, or failure-within-24h probability).
  2. Occlusion attribution: replace one input feature with its local mean (0 after local z-scoring)
     and measure the change of the prediction -> top-3 driving features + their direction.
     Attribution faithfulness is itself tested (deletion test: occluding the top-3 together must
     move the prediction more than occluding 3 random features).
  3. Three explainers produce the SAME JSON schema:
       grounded   : LLM gets the model output + KG facts retrieved for this case
       ungrounded : LLM gets the model output only -> relies on its own knowledge
       template   : no LLM; deterministic text built from the same KG facts ("without LLM")
  4. Automatic checks:
     FAITHFULNESS to the model output
       pred_faithful     prediction restated correctly (RUL +-1 cycle / probability +-0.02)
       evidence_faithful the features named are exactly the attributed ones
       direction_err     a feature's direction contradicts the observed one given in the input
     CORRECTNESS against the knowledge graph (= hallucination checks)
       component_err     sensor mapped to the wrong component (C-MAPSS: Sensor --measures--> Component)
       fm_halluc         failure mode that does not occur at this factory (local KG: --experiences-->)
       action_unsupp     action with no matching KG action (token overlap < 0.3): "not KG-supported",
                         not necessarily wrong (reported as such)
Writes results/explanations.jsonl, explain_metrics.csv, attribution_faithfulness.csv,
       human_eval_sheet.csv (blinded) + human_eval_KEY_do_not_share.csv

Usage:  python explain.py --n 12                 (local Ollama, default model llama3.2)
        python explain.py --backend groq --model llama-3.3-70b-versatile   (needs GROQ_API_KEY)
        python explain.py --mock                 (offline test, fake LLM)
"""
from __future__ import annotations
import argparse, json, os, re, time
import numpy as np, pandas as pd
from common import OUT, setup_torch
import kg as K

AZ_COMP_RE = re.compile(r"comp\s*_?\s*([1-4])", re.I)


# ============================ LLM backends ============================
def call_llm(system, user, backend, model, retries=4):
    import requests
    for a in range(retries):
        try:
            if backend == "ollama":
                r = requests.post(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat", timeout=900,
                                  json=dict(model=model, stream=False, format="json",
                                            options=dict(temperature=0, seed=0, num_predict=600, num_ctx=4096),
                                            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]))
                r.raise_for_status()
                txt = r.json()["message"]["content"]
            elif backend == "groq":
                r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=120,
                                  headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                                  json=dict(model=model, temperature=0, response_format={"type": "json_object"},
                                            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]))
                if r.status_code == 429:  # free-tier rate limit
                    time.sleep(10 * (a + 1)); continue
                r.raise_for_status()
                txt = r.json()["choices"][0]["message"]["content"]
            else:
                raise ValueError(backend)
            return parse_json(txt)
        except (requests.RequestException, KeyError) as e:
            print("  LLM call failed:", e); time.sleep(5 * (a + 1))
    return {"_error": "llm_failed"}


def parse_json(txt):
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            return json.loads(m.group(0)) if m else {"_error": "no_json", "_raw": txt}
        except json.JSONDecodeError:
            return {"_error": "bad_json", "_raw": txt}


# ============================ schemas & prompts ============================
SCHEMA = {
    "cmapss": """Return ONLY a JSON object with keys:
 "prediction": number (predicted remaining useful life in cycles, copied from the model output),
 "risk": "low" | "medium" | "high",
 "evidence": [{"id": sensor id like "s11", "component": engine component the sensor measures, "direction": "rising" | "falling"}],
 "failure_modes": [list of likely failure modes],
 "actions": [list of recommended maintenance actions],
 "explanation": 3-5 sentence explanation for a maintenance engineer.""",
    "azure": """Return ONLY a JSON object with keys:
 "prediction": number (probability 0-1 that a component fails within 24 hours, copied from the model output),
 "risk": "low" | "medium" | "high",
 "evidence": [{"id": feature id like "error1_24h" or "volt_mean24", "direction": "high" | "low"}],
 "failure_modes": [list of likely component failures, e.g. "compX_failure"],
 "actions": [list of recommended maintenance actions],
 "explanation": 3-5 sentence explanation for a maintenance engineer.""",
}
ROLE = {"cmapss": "You are a turbofan engine maintenance assistant. ",
        "azure": "You are a maintenance assistant for industrial machines with four components (comp1-comp4). "}


def prompt(case, grounded):
    ds = case["dataset"]
    system = ROLE[ds] + ("Use ONLY the numbered facts provided; do not add components, failure modes or actions "
                         "that are not in the facts. " if grounded else "Use your engineering knowledge. ") + SCHEMA[ds]
    user = "MODEL OUTPUT:\n" + case["model_text"]
    if grounded:
        user += "\n\nKNOWLEDGE GRAPH FACTS:\n" + "\n".join(f"F{i + 1}. {f}" for i, f in enumerate(case["facts"]))
    return system, user


# ============================ template explainer (no LLM) ============================
def template(case):
    ds, fd, top, dirn, pred = case["dataset"], case["factory"], case["top"], case["direction"], case["pred"]
    if ds == "cmapss":
        fms = K.SITE_META[fd][0]
        cand = [fm for fm in fms if any(s in sum([K.SYMPTOM_SENSORS[x] for x in K.FAILURE_MODES[fm]["symptoms"]], [])
                                         for s in top)] or fms
        risk = "high" if pred < 30 else "medium" if pred < 75 else "low"
        ev = [{"id": s, "component": K.SENSORS[s][2], "direction": dirn[s]} for s in top]
        acts = sum([K.ACTIONS[f][:2] for f in cand], [])
        txt = (f"Predicted RUL is {pred:.0f} cycles ({risk} risk). Main drivers: " +
               ", ".join(f"{s} ({K.SENSORS[s][0]}, {K.SENSORS[s][2]}) {dirn[s]}" for s in top) +
               f". Consistent with {', '.join(cand)} at this site. Recommended: {'; '.join(acts)}.")
        return dict(prediction=round(pred), risk=risk, evidence=ev, failure_modes=cand, actions=acts, explanation=txt)
    cand = [f"{c}_failure" for c in case["likely_comps"] if f"{c}_failure" in case["allowed_fm"]] or ["none"]
    risk = "high" if pred >= 0.5 else "medium" if pred >= 0.1 else "low"
    acts = sum([K.AZ_ACTIONS[f][:1] for f in cand if f in K.AZ_ACTIONS], []) if risk != "low" else []
    txt = (f"Failure probability within 24 h is {pred:.2f} ({risk} risk). Main drivers: " +
           ", ".join(f"{f} {dirn[f]}" for f in top) + f". Most likely: {', '.join(cand)}." +
           (f" Recommended: {'; '.join(acts)}." if acts else " No action needed now."))
    return dict(prediction=round(pred, 3), risk=risk, evidence=[{"id": f, "direction": dirn[f]} for f in top],
                failure_modes=cand if risk != "low" else [], actions=acts, explanation=txt)


# ============================ checks ============================
def norm(s): return re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
def overlap(a, b):
    A, B = set(norm(a).split()), set(norm(b).split()); return len(A & B) / max(1, len(A | B))
COMP_ALIASES = {"HPC": ["hpc", "high pressure compressor", "high-pressure compressor"],
                "LPC": ["lpc", "low pressure compressor"], "HPT": ["hpt", "high pressure turbine"],
                "LPT": ["lpt", "low pressure turbine"], "Fan": ["fan", "bypass"], "Combustor": ["combustor", "burner", "fuel"]}
FM_ALIASES = {"HPC_degradation": ["hpc", "high pressure compressor", "high-pressure compressor"],
              "Fan_degradation": ["fan"]}


def _num(x):
    try:
        return float(re.findall(r"-?\d+\.?\d*", str(x))[0])
    except (IndexError, ValueError):
        return np.nan


def _as_list(x):
    return x if isinstance(x, list) else ([] if x in (None, "") else [x])


def check(case, out):
    ds = case["dataset"]
    p = _num(out.get("prediction"))
    if ds == "azure" and p > 1:
        p /= 100  # "87%" -> 0.87
    tol = 1.0 if ds == "cmapss" else 0.02
    r = dict(parse_ok=int("_error" not in out), pred_faithful=int(abs(p - case["pred"]) <= tol) if not np.isnan(p) else 0)
    ev = [e for e in _as_list(out.get("evidence")) if isinstance(e, dict)]
    ids = [str(e.get("id", "")).lower().strip() for e in ev]
    r["evidence_faithful"] = int(set(ids) == {t.lower() for t in case["top"]})
    comp_err = dir_err = 0
    for e, i in zip(ev, ids):
        if ds == "cmapss" and i in K.SENSORS:
            if not any(a in norm(e.get("component", "")) for a in COMP_ALIASES[K.SENSORS[i][2]]):
                comp_err += 1
        if i in case["direction"] and str(e.get("direction", "")).lower().strip() != case["direction"][i]:
            dir_err += 1
    r["component_err"], r["direction_err"] = comp_err, dir_err
    fms = [str(f) for f in _as_list(out.get("failure_modes"))]
    if ds == "cmapss":
        allowed = K.SITE_META[case["factory"]][0]
        r["fm_halluc"] = sum(1 for f in fms if not any(any(a in norm(f) for a in FM_ALIASES[fm]) for fm in allowed))
        kg_actions = sum([K.ACTIONS[f] for f in allowed], [])
    else:
        allowed = case["allowed_fm"]
        bad = 0
        for f in fms:
            comps = {f"comp{m}_failure" for m in AZ_COMP_RE.findall(f)}
            if norm(f).strip() in ("none", "no failure", ""):
                continue
            bad += int(not comps or not comps <= set(allowed))
        r["fm_halluc"] = bad
        kg_actions = sum([K.AZ_ACTIONS[f] for f in allowed], [])
    acts = [str(a) for a in _as_list(out.get("actions"))]
    r["action_unsupp"] = sum(1 for a in acts if not kg_actions or max(overlap(a, k) for k in kg_actions) < 0.3)
    r["n_claims"] = len(ev) + len(fms) + len(acts)
    r["unsupported_claims"] = comp_err + r["fm_halluc"] + r["action_unsupp"]
    r["unfaithful"] = int(not (r["pred_faithful"] and r["evidence_faithful"] and dir_err == 0))
    return r


# ============================ cases ============================
def occlusion(predict_fn, x, names, k=3, rng=None):
    """Top-k features by |prediction change| when the feature is replaced by its local mean (0).
    Also runs the deletion test (top-k jointly vs k random features jointly)."""
    base = float(predict_fn(x[None])[0])
    batch = np.repeat(x[None], len(names), 0)
    for j in range(len(names)):
        if batch.ndim == 3: batch[j, :, j] = 0.0
        else: batch[j, j] = 0.0
    deltas = base - predict_fn(batch)
    order = np.argsort(-np.abs(deltas))[:k]
    def joint(idx):
        xo = x.copy()
        if xo.ndim == 2: xo[:, idx] = 0.0
        else: xo[idx] = 0.0
        return abs(base - float(predict_fn(xo[None])[0]))
    rnd = [joint(rng.choice(len(names), k, replace=False)) for _ in range(20)]
    return base, [names[j] for j in order], {names[j]: round(float(deltas[j]), 3) for j in order}, joint(order), float(np.mean(rnd))


def cmapss_cases(n, dev, rng):
    import torch
    from common import TRAIN
    from data import build_all, FEATURES
    from federated import run_fl
    from models import LSTMRUL, predict
    F = build_all(seed=0)
    path = OUT / "fedavg_seed0.pt"
    m = LSTMRUL()
    if path.exists():
        m.load_state_dict(torch.load(path, map_location=dev))
    else:
        m = run_fl([F[x] for x in TRAIN], "fedavg", rounds=20, local_epochs=1, mu=0.0, seed=0, dev=dev)[0]
        torch.save(m.state_dict(), path)
    graphs = {fd: K.local_graph(fd) for fd in ["FD003", "FD004"]}
    cases, faith = [], []
    t = np.arange(30) - 14.5
    for fd, G in graphs.items():
        f = F[fd]
        idx = np.argsort(f.y_test)[np.linspace(0, len(f.y_test) - 1, n).astype(int)]   # spread over true RUL
        for i in idx:
            x = f.X_test[i]
            pred, top, delta, d_top, d_rnd = occlusion(lambda b: predict(m, b, dev), x, FEATURES, rng=rng)
            dirn = {s: "rising" if (x[:, FEATURES.index(s)] * t).sum() > 0 else "falling" for s in top}
            faith.append(dict(dataset="cmapss", factory=fd, unit=int(i) + 1, delta_top3=d_top, delta_random3=d_rnd))
            text = [f"Factory {fd}, engine {int(i) + 1}. Federated LSTM predicted remaining useful life: {pred:.0f} cycles."]
            text += [f"Top driving sensor {s}: occlusion effect {delta[s]} cycles, observed trend over the last 30 cycles: {dirn[s]}."
                     for s in top]
            cases.append(dict(dataset="cmapss", factory=fd, unit=int(i) + 1, pred=round(pred, 1), true=float(f.y_test[i]),
                              top=top, direction=dirn, delta=delta, model_text="\n".join(text),
                              facts=K.retrieve_facts(G, fd, top)))
    return cases, faith


def azure_cases(n, rng):
    import torch
    from azure_data import build_azure, AZ_TRAIN, FEATURES, COMPS
    from azure import fit_fl, proba, any_prob
    A = build_azure()
    path = OUT / "azure_fedavg_seed0.pt"
    from azure import MLP
    m = MLP()
    if path.exists():
        m.load_state_dict(torch.load(path))
    else:
        m = fit_fl([A[x] for x in AZ_TRAIN], 20, 0, "fedavg")[0]
        torch.save(m.state_dict(), path)
    pf = lambda b: any_prob(proba(m, b.astype(np.float32)))
    cases, faith = [], []
    for site in ["model1", "model4"]:
        c = A[site]
        G = K.azure_local_graph(site)
        allowed = [fm for _, fm, d in G.out_edges(site, data=True) if d["relation"] == "experiences"]
        p = pf(c.X_test)
        pos = rng.choice(np.where(c.y_test.max(1) == 1)[0], n // 2, replace=False)      # half: real pre-failure
        neg = rng.choice(np.where(c.y_test.max(1) == 0)[0], n - n // 2, replace=False)  # half: healthy
        for i in np.concatenate([pos, neg]):
            x = c.X_test[i]
            pred, top, delta, d_top, d_rnd = occlusion(pf, x, FEATURES, rng=rng)
            dirn = {f: "high" if x[FEATURES.index(f)] > 0 else "low" for f in top}
            comp_p = proba(m, x[None])[0]
            likely = [COMPS[j] for j in np.argsort(-comp_p) if comp_p[j] >= 0.1][:2] or [COMPS[int(np.argmax(comp_p))]]
            mid = int(c.meta_test.machineID[i]); ts = str(c.meta_test.datetime[i])
            faith.append(dict(dataset="azure", factory=site, unit=mid, delta_top3=d_top, delta_random3=d_rnd))
            text = [f"Factory {site}, machine {mid}, time {ts}. Federated model predicted probability of a component "
                    f"failure within 24 hours: {pred:.3f}. Per component: " +
                    ", ".join(f"{COMPS[j]} {comp_p[j]:.3f}" for j in range(4)) + "."]
            text += [f"Top driving feature {f}: occlusion effect {delta[f]:+.3f} on the probability, value is {dirn[f]} "
                     f"relative to this factory's normal." for f in top]
            cases.append(dict(dataset="azure", factory=site, unit=mid, pred=round(float(pred), 3),
                              true=float(c.y_test[i].max()), top=top, direction=dirn, delta=delta,
                              likely_comps=likely, allowed_fm=allowed, model_text="\n".join(text),
                              facts=K.azure_retrieve_facts(G, site, top, likely)))
    return cases, faith


# ============================ main ============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="cases per factory (2 factories per dataset)")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "groq"])
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--mock", action="store_true", help="offline test: fake LLM")
    a = ap.parse_args()
    dev = setup_torch()
    rng = np.random.default_rng(0)
    c1, f1 = cmapss_cases(a.n, dev, rng)
    c2, f2 = azure_cases(a.n, rng)
    cases = c1 + c2
    fa = pd.DataFrame(f1 + f2)
    fa.to_csv(OUT / "attribution_faithfulness.csv", index=False)
    print("attribution deletion test: top-3 occlusion moves the prediction more than 3 random features in "
          f"{(fa.delta_top3 > fa.delta_random3).mean():.0%} of {len(fa)} cases", flush=True)

    rows, logs = [], []
    done_path = OUT / "explanations.jsonl"
    for k, c in enumerate(cases):
        for cond in ["grounded", "ungrounded", "template"]:
            t0 = time.time()
            if cond == "template":
                out = template(c)
            elif a.mock:  # fake LLM: grounded = template, ungrounded invents components
                out = template(c) if cond == "grounded" else {**template(c), "failure_modes": ["bearing wear"],
                                                              "actions": ["replace oil filter"]}
            else:
                out = call_llm(*prompt(c, cond == "grounded"), a.backend, a.model)
            chk = check(c, out)
            rows.append(dict(dataset=c["dataset"], factory=c["factory"], unit=c["unit"], condition=cond,
                             llm=("mock" if a.mock else f"{a.backend}:{a.model}") if cond != "template" else "none",
                             seconds=round(time.time() - t0, 1), **chk))
            logs.append(dict(case={k2: v for k2, v in c.items() if k2 != "facts"}, facts=c["facts"],
                             condition=cond, output=out, checks=chk))
        print(f"[{k + 1}/{len(cases)}] {c['dataset']} {c['factory']} unit {c['unit']}: "
              + " | ".join(f"{r['condition']} unsupported={r['unsupported_claims']} unfaithful={r['unfaithful']}"
                           for r in rows[-3:]), flush=True)

    OUT.mkdir(exist_ok=True)
    with open(done_path, "w", encoding="utf-8") as f:
        for l in logs:
            f.write(json.dumps(l, default=float) + "\n")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "explain_metrics.csv", index=False)
    agg = df.groupby(["dataset", "condition"]).agg(
        parse_ok=("parse_ok", "mean"), pred_faithful=("pred_faithful", "mean"), evidence_faithful=("evidence_faithful", "mean"),
        direction_err=("direction_err", "sum"), component_err=("component_err", "sum"), fm_halluc=("fm_halluc", "sum"),
        action_unsupp=("action_unsupp", "sum"), unsupported=("unsupported_claims", "sum"), n_claims=("n_claims", "sum"))
    agg["unsupported_rate"] = (agg.unsupported / agg.n_claims.clip(lower=1)).round(3)
    print("\n", agg.round(3).to_string())

    # blinded sheet for a small human evaluation (shuffled, condition hidden)
    sheet = [dict(item=i, dataset=l["case"]["dataset"], factory=l["case"]["factory"], unit=l["case"]["unit"],
                  model_output=l["case"]["model_text"], hidden_condition=l["condition"],
                  explanation=str(l["output"].get("explanation", "")),
                  actions="; ".join(map(str, _as_list(l["output"].get("actions")))),
                  clarity_1to5="", usefulness_1to5="", correct_yes_no="") for i, l in enumerate(logs)]
    sh = pd.DataFrame(sheet).sample(frac=1, random_state=0)
    sh[["item", "hidden_condition"]].to_csv(OUT / "human_eval_KEY_do_not_share.csv", index=False)
    sh.drop(columns="hidden_condition").to_csv(OUT / "human_eval_sheet.csv", index=False)


if __name__ == "__main__":
    main()
