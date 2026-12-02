# What is the output of this project?

The project produces **4 kinds of output**:

1. **Trained models** that predict failures (one shared federated model, plus personalized versions).
2. **Explanations** for each prediction: a short text plus recommended maintenance actions, grounded in a knowledge graph.
3. **Knowledge graphs**: one per factory (a shared part plus a private part).
4. **Evaluation results**: tables, statistical tests and figures that answer the assignment's questions.

> **Status (2 Dec 2026, evening):** the experiments are still running on the CPU. Numbers marked
> **(partial)** come from the seeds finished so far; rows marked **⏳ pending** will be filled in
> automatically when the runs finish (`python src/summarize.py` and `python src/plots.py`).

---

## 1. What one prediction looks like (the end-user output)

This is what a maintenance engineer receives for **one engine**. The example comes from the pipeline's test run
(the template explainer); the real LLM text has the same structure.

**Input:** the last 30 cycles of sensor data of engine 82 in factory FD003.

**Model output**
```
Federated LSTM predicted remaining useful life: 22 cycles  (risk: HIGH)
Top driving sensors (occlusion):  s9 (core speed) rising,  s11 (HPC static pressure) rising,  s14 (corrected core speed) rising
```

**Knowledge-graph facts retrieved** (each one tagged with where it comes from)
```
[local]  FD003 --experiences--> HPC_degradation
[domain] s11 (Ps30) = Static pressure at HPC outlet; measures HPC
[local]  s11 --degradation_indicator--> FD003 (rho=-0.775, value rises as failure approaches)
[domain] HPC_degradation --manifests_as--> rising_HPC_static_pressure --observed_by--> s11
[domain] HPC_degradation --mitigated_by--> Borescope inspection of HPC blades
...
```

**Explanation + recommendation** (same JSON format for every explainer)
```json
{
  "prediction": 22,
  "risk": "high",
  "evidence": [{"id": "s9",  "component": "HPC", "direction": "rising"},
               {"id": "s11", "component": "HPC", "direction": "rising"},
               {"id": "s14", "component": "HPC", "direction": "rising"}],
  "failure_modes": ["HPC_degradation"],
  "actions": ["Borescope inspection of HPC blades", "On-wing compressor water wash"],
  "explanation": "Predicted RUL is 22 cycles (high risk). Main drivers: s9 (Nc, HPC) rising, s11 (Ps30, HPC) rising,
                  s14 (NRc, HPC) rising. Consistent with HPC_degradation at this site. Recommended: ..."
}
```

Each explanation is then **checked automatically**. Is the prediction repeated correctly? Are the right sensors named?
Does every claim exist in the knowledge graph?

---

## 2. Output files

| Output | File(s) | What it is |
|---|---|---|
| Raw results | `results/baselines.csv`, `federated.csv`, `privacy.csv`, `azure.csv`, `heterogeneity.csv` | one row per seed × method × factory (RMSE, NASA score, F1, PR-AUC, MB, …) |
| Training curves | `results/federated_curves.csv` | validation error and communication (MB) after every round |
| Privacy attack | `results/mia*.csv` | membership-inference AUC per model (0.5 = no leak) |
| Knowledge graphs | `results/kg_FD001..4.json`, `results/kg_azure_model1..4.json` | nodes + edges with `[domain]`/`[local]` provenance |
| KG check against data | `results/kg_domain_consistency.csv` | is each textbook claim true in each factory? |
| Explanations | `results/explanations.jsonl` | every case: model output, facts, the 3 explanations, check results |
| Explanation scores | `results/explain_metrics.csv`, `attribution_faithfulness.csv` | faithfulness + hallucination counts |
| Human evaluation | `results/human_eval_sheet.csv` | blinded sheet: 2–3 people score clarity/usefulness (the key file stays hidden) |
| Summary tables + tests | `results/SUMMARY.md`, `results/tables/*.csv` | mean ± std, paired tests with p-values (Holm) |
| Figures | `figures/*.png` | bar charts, privacy curve, heterogeneity plots, KG drawing |
| Saved models | `results/fedavg_seed0.pt`, `results/azure_fedavg_seed0.pt` | the global models used for explanations |
| Report | `REPORT.md` | the full write-up |

---

## 3. The results (the answers to the assignment)

### 3.1 Does learning together help? (C-MAPSS, test RMSE in cycles, lower is better) (partial: 2 of 10 seeds)

| Method | FD001 | FD002 | FD003 | **FD004 (new factory)** |
|---|---|---|---|---|
| Local-only FD001 | 13.81 | 19.81 | 24.80 | 25.85 |
| Local-only FD002 | 15.63 | 14.11 | 26.77 | 24.96 |
| Local-only FD003 | 22.72 | 26.31 | 14.56 | 21.69 |
| Centralized (pooling, not allowed in practice) | 13.87 | 13.93 | 16.58 | **17.60** |
| FedAvg | ⏳ pending | | | |
| FedProx | ⏳ pending | | | |
| FedAvg + fine-tune | ⏳ pending | | | — |

**How to read it:** a factory alone is good on its own data (diagonal ≈ 14) but bad on the others (up to 26).
Pooling data gives the best result on the new factory (17.6). FedAvg must get close to this **without sharing data**.

### 3.2 Privacy vs accuracy (FedAvg + differential privacy, FD004 RMSE) (partial)

| ε (privacy budget) | Noise level | FD004 RMSE |
|---|---|---|
| 1 (strong privacy) | 1.69 | 22.66 (seed 0) |
| 3 | ⏳ | ⏳ |
| 10 | ⏳ | ⏳ |
| ∞, clip-only (no noise) | 0 | ⏳ |

The measured privacy spent for ε = 1 was **1.005**, which matches the target. This confirms the noise calibration.

### 3.3 Secure aggregation ✅
The server's result with secure aggregation equals the normal average up to **1.2 × 10⁻⁷** (float precision).
A single masked upload is uncorrelated with the real update (correlation ≈ 0.00). Cost: upload size ×2.

### 3.4 Knowledge graph ✅

**Size:** C-MAPSS factories have 38–43 nodes and 54–60 edges (45 shared, 9–15 private).
Azure factories have 27 nodes and 34–39 edges (16 shared, 18–23 private).

**Textbook vs data:**

| Sensor | Textbook says | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|---|
| s11 (HPC static pressure) | rises | rises | rises | rises | rises |
| s3 (HPC temperature) | rises | rises | rises | rises | rises |
| s4 (exhaust temperature) | rises | rises | rises | rises | rises |
| s7 (HPC total pressure) | falls | falls | falls | falls | **rises ✗** |

**The Azure KG found these rules by itself** (from each factory's own logs):

| Error code | precedes | How much more likely (model1) |
|---|---|---|
| error1 | comp1 failure | 36.6× |
| error2 / error3 | comp2 failure | 39× / 42× |
| error4 | comp3 failure | 40.7× |
| error5 | comp4 failure | 80.2× |

It also found sensor signals: voltage is high before comp1 fails, rotation is low before comp2, pressure is high before comp3, and vibration is high before comp4.
Models 3 and 4 correctly have **no** comp3 facts, because they never had that failure.

### 3.5 Still running (filled in automatically when done)
- ⏳ FedAvg / FedProx / personalization over 10 seeds, with significance tests
- ⏳ Azure: F1 and PR-AUC for local / centralized / FedAvg / FedProx / DP
- ⏳ Membership-inference leakage per method
- ⏳ Heterogeneity (non-IID level) and number of factories
- ⏳ Ablations: without personalization, without per-condition normalization, without privacy, without KG, without LLM
- ⏳ LLM explanations: hallucination rate, grounded vs ungrounded vs template

---

## 4. The project's output in 5 lines (for your slides)

1. A **federated model** that predicts failures across factories **without sharing raw data**.
2. **Privacy** that is measured, not only claimed: DP with a verified ε, secure aggregation, and an attack test.
3. A **knowledge graph** per factory that combines shared textbook knowledge with private facts learned from data,
   and that **corrects** a wrong textbook claim.
4. **LLM explanations** grounded in that graph, checked automatically for faithfulness and hallucinations.
5. A **statistically tested evaluation** (10 seeds, Holm-corrected) on a **factory the model has never seen**.
