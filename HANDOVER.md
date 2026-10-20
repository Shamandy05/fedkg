# FedKG-Maint — Project Handover

**Project:** FedKG-Maint: Privacy-Preserving Predictive Maintenance (Project 2 spec, `docs/Project2_Description.pdf`)
**Status date:** 20 Oct 2026
**State in one line:** Stages 1–5 built and run; Stage 6 built but not yet run against the real LLM; privacy experiments partly re-run; Stage 7, the heterogeneity/number-of-factories experiments and the whole Azure dataset are **not started**.

> Read sections 1–4 before running anything. Every design decision below can come up in a viva — make sure you can explain why it was made.

---

## 1. What the project asks for → what exists

| Spec step | Requirement | File | Status |
|---|---|---|---|
| 1 Data | C-MAPSS split into factories, non-IID, held-out factory | `src/data.py` | ✅ Done |
| 1 Data | **Microsoft Azure PdM dataset** | — | ❌ **Not started** (data never downloaded) |
| 2 Preprocessing | Clean, normalize **locally**, drop constant sensors, windows, RUL target | `src/data.py` | ✅ Done |
| 3 Knowledge graph | Shared ontology + local graph per factory + domain knowledge | `src/kg.py` | ✅ Done, run |
| 4 FL | ≥2 FL strategies vs local-only and centralized, held-out eval | `src/baselines.py`, `src/federated.py` | ✅ Done, run (5 seeds) |
| 4 FL | Personalized FL (optional) | `src/federated.py` (`*_ft` rows) | ✅ Done, run |
| 5 Privacy | DP on updates, privacy/utility trade-off, leakage discussion | `src/privacy.py` | 🟡 Built; ε sweep ran once (results in §4), **re-run interrupted** (see §6) |
| 6 LLM | KG-grounded explanations, with vs without KG, hallucination checks | `src/explain.py` | 🟡 Built and tested offline with a fake LLM; **never run with the real Groq API** |
| 7 Evaluation | RMSE + NASA score | `src/metrics.py`, `src/summarize.py` | ✅ |
| 7 Evaluation | Communication cost | `src/federated.py` | ✅ (40.2 MB per run) |
| 7 Evaluation | **Effect of number of factories and heterogeneity** | — | ❌ Not started |
| 7 Evaluation | **Ablations, multiple runs, significance tests** | partly in `summarize.py` | ❌ Stage 7 not built |
| 7 Evaluation | F1 / PR-AUC on Azure | — | ❌ Depends on Azure |
| 7 Evaluation | Small human evaluation of explanations | `explain.py` writes `human_eval_sheet.csv` | 🟡 Sheet generator ready, not done |

---

## 2. Repository layout

```
fedkg/
├── HANDOVER.md            ← this file
├── README.md              ← short run guide + design-decision table
├── docs/
│   ├── Project2_Description.pdf        ← the assignment spec
│   └── Damage_Propagation_Modeling.pdf ← Saxena et al. 2008 (C-MAPSS paper, sensor table)
├── data/cmapss/           ← train/test/RUL_FD001..FD004.txt (NASA C-MAPSS, included)
├── results/               ← CSV outputs land here (empty in the zip)
└── src/
    ├── data.py            Stage 1–2: load, split into factories, local normalization, windows
    ├── metrics.py         RMSE, NASA asymmetric score
    ├── models.py          LSTM (and DP-compatible LSTM), training loop with optional FedProx term
    ├── sanity_baseline.py quick sklearn check (no GPU, ~30 s)
    ├── baselines.py       Stage 2: local-only and centralized LSTM
    ├── federated.py       Stage 3: FedAvg, FedProx, + personalization (local fine-tune)
    ├── privacy.py         Stage 4: FedAvg + DP-SGD (Opacus), ε sweep, clip-only control, resumable
    ├── kg.py              Stage 5: ontology, domain KG, local KG, fact retrieval
    ├── explain.py         Stage 6: Groq LLM explanations, grounded vs ungrounded vs template, checks
    └── summarize.py       mean ± std tables, communication cost, Wilcoxon tests
```

---

## 3. How to run (Google Colab, free tier)

### 3.1 One-time setup
1. Colab → new notebook → **Runtime → Change runtime type → T4 GPU**.
2. Upload `fedkg.zip` into the Files panel (top level, next to `sample_data`).
3. 🔑 Secrets panel → add `GROQ_API_KEY` = **your own** key from console.groq.com → enable *Notebook access*.

### 3.2 Cell 1 — every new session
```python
from google.colab import drive
drive.mount('/content/drive')                     # tick "Select all" in the permission popup
!cd /content && unzip -q -o fedkg.zip -d /content
!mkdir -p /content/drive/MyDrive/fedkg_results
!rm -rf /content/fedkg/results && ln -s /content/drive/MyDrive/fedkg_results /content/fedkg/results
!pip install -q opacus
%cd /content/fedkg/src
!ls . ../results
```
`results/` is a link into Google Drive, so outputs survive Colab resets. **This matters:** a reset already wiped all results once.

### 3.3 Experiments (run in order, one cell each)
```python
!python baselines.py --seeds 0 1 2 3 4 --epochs 30          # ~7 min on T4
!python federated.py --seeds 0 1 2 3 4 --rounds 30          # ~8 min
!python privacy.py --seeds 0 1 2 --eps 1 3 10               # ~1.5 h, resumable
!python privacy.py --seeds 0 1 2 --eps inf --out privacy_cliponly.csv   # ~25 min
!python summarize.py
```
```python
from google.colab import userdata
import os; os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
!python kg.py
!python explain.py --n 15        # trains+caches one FedAvg model first, then 90 Groq calls
```

### 3.4 Colab pitfalls we hit (don't repeat them)
| Symptom | Cause | Fix |
|---|---|---|
| `unzip: cannot find fedkg.zip` | uploaded to `/` not `/content` | upload next to `sample_data`, or use the full path |
| New code doesn't run, old results print | Colab saved the upload as `fedkg (1).zip` | delete the old zip before uploading |
| `No module named opacus` | runtime was reset | rerun Cell 1 |
| `No objects to concatenate` | `results/` empty after a reset | rerun experiments; keep `results` on Drive |
| `credential propagation was unsuccessful` | Drive popup not completed | rerun, same Google account, tick "Select all" |
| `Cannot connect to GPU backend` | free GPU quota used up (~12–24 h) | wait, use "Connect without GPU" for `kg.py`/`explain.py`, or use Kaggle notebooks |
| Opacus warnings (`Optimal order is the largest alpha`, `Secure RNG`, `Full backward hook`) | harmless | ignore; mention the first one in the report (bound is slightly conservative) |

---

## 4. Results obtained so far

All numbers are **test RMSE (cycles)**, lower is better. FD004 is the **held-out factory**, never used in training.

> **CSV status (files in `results/` of this zip):**
> | File | Contents | Status |
> |---|---|---|
> | `federated.csv` | FedAvg / FedProx / fine-tune, 5 seeds, RMSE + NASA score | ✅ complete |
> | `federated_curves.csv` | validation RMSE + cumulative MB per round | ✅ complete |
> | `privacy.csv` | DP ε = 1/3/10, **seed 0 only** | 🟡 seeds 1–2 missing; run `privacy.py`, it resumes |
> | `baselines.csv` | local-only + centralized | ❌ **not in this zip.** Rerun `python baselines.py --seeds 0 1 2 3 4 --epochs 30` (~7 min); seeds are fixed, so the numbers below will reproduce exactly |
>
> The baseline and 3-seed privacy rows in the tables below come from the run logs.

### 4.1 Baselines and federated learning (5 seeds, mean ± std)
| Setup | FD001 | FD002 | FD003 | FD004 (held-out) |
|---|---|---|---|---|
| Local-only FD001 | 13.85 ± 1.41 | 20.69 ± 1.37 | 22.14 ± 0.91 | 25.14 ± 1.17 |
| Local-only FD002 | 15.12 ± 0.89 | 14.23 ± 0.25 | 26.56 ± 2.17 | 25.17 ± 1.19 |
| Local-only FD003 | 23.91 ± 3.88 | 31.07 ± 1.40 | 14.23 ± 0.70 | 24.90 ± 1.72 |
| **Centralized** (pooled FD001–003) | 13.09 ± 0.53 | 14.12 ± 0.20 | 16.08 ± 0.42 | **17.80 ± 0.90** |
| **FedAvg** | 14.08 ± 0.58 | 14.92 ± 0.27 | 18.07 ± 0.95 | **18.30 ± 0.52** |
| FedProx (μ = 0.01) | 14.04 ± 0.70 | 14.90 ± 0.32 | 18.09 ± 0.89 | 18.37 ± 0.39 |
| **FedAvg + local fine-tune** | **12.78 ± 0.50** | 14.32 ± 0.23 | 14.92 ± 0.82 | — (no local data) |
| FedProx + local fine-tune | 12.93 ± 1.03 | 14.23 ± 0.37 | 14.74 ± 0.32 | — |

Communication: 40.2 MB per FL training run (3 clients × 30 rounds × up + down, float32 LSTM).

**NASA score (from `federated.csv`, 5 seeds, mean ± std; lower is better, late predictions penalized harder):**
| Setup | FD001 | FD002 | FD003 | FD004 (held-out) |
|---|---|---|---|---|
| FedAvg | 418 ± 70 | 1529 ± 124 | 1413 ± 164 | 2093 ± 305 |
| FedProx | 407 ± 49 | 1461 ± 178 | 1377 ± 139 | 2193 ± 331 |
| FedAvg + fine-tune | **315 ± 30** | 1267 ± 155 | **911 ± 281** | — |
| FedProx + fine-tune | 321 ± 50 | **1198 ± 100** | 1065 ± 76 | — |

Fine-tuning cuts the NASA score on FD003 by ~35% (1413 → 911), consistent with the RMSE result. The NASA scores are sums over test engines, so compare them only within a column.

**Convergence (from `federated_curves.csv`, validation RMSE averaged over 5 seeds):**
| Round | 1 | 3 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|---|
| FedAvg | 70.98 | 21.87 | 16.98 | 16.68 | 16.51 | 17.07 |
| FedProx | 70.89 | 21.55 | 16.92 | 16.81 | 16.80 | 17.24 |

Both strategies reach within 0.5 RMSE of their best by **round 5–6 (~8 MB)**, and drift slightly upward after round 20 (mild overfitting; the best-round selection handles it). Mean selected round: FedAvg 14.8 (range 9–24), FedProx 12.2 (range 4–20). **Implication:** about 10 rounds would give the same accuracy for ~13 MB instead of 40 MB, a ~3× communication saving. That's a good point for the communication-cost section; verify it with `--rounds 10`.
Wilcoxon on FD004 vs centralized: FedAvg p = 0.125, FedProx p = 0.188, each local-only p = 0.0625.

### 4.2 Privacy: FedAvg + DP-SGD (3 seeds, first full run, from logs; `privacy.csv` holds seed 0 of the re-run, identical to the first run's seed 0)
| ε (δ = 1e-5) | noise multiplier | FD001 | FD002 | FD003 | FD004 (held-out) |
|---|---|---|---|---|---|
| 1 | ≈ 2.65 | 18.33 ± 0.08 | 16.20 ± 0.19 | 19.88 ± 0.42 | 21.29 ± 0.57 |
| 3 | ≈ 1.18 | 17.27 ± 0.80 | 15.69 ± 0.40 | 19.33 ± 0.43 | 19.85 ± 0.56 |
| 10 | ≈ 0.69 | 17.53 ± 0.60 | 15.62 ± 0.18 | 19.22 ± 0.55 | 20.35 ± 0.93 |
| ∞ (no DP, FedAvg) | 0 | 14.08 | 14.92 | 18.07 | 18.30 |
| clip-only control | 0 | *pending* | | | |

### 4.3 Sanity check (sklearn gradient boosting, seed 0)
Held-out FD004: best local 17.80, centralized **16.33**. Note: this simple model beats the LSTM on FD004 (16.3 vs 17.8). Report this honestly or tune the LSTM.

### 4.4 Knowledge graph (from `kg.py`)
Top local degradation indicators (|Spearman ρ| with RUL, after per-condition normalization):
- FD001: s11, s4, s12, s7, s15, s21
- FD002: s11, s4, s15, s17, s2, s3
- FD003: s11, s4, s8, s13, s17, s3 ← **fan sensors s8/s13 appear**
- FD004: s11, s4, s3, s17, s2, s13 ← **fan sensor s13 appears**

---

## 5. Key findings (the story for the report)

1. **Factories are genuinely non-IID.** A model trained on one factory fails on the others (e.g. local FD003 → FD002 RMSE 31). Constant sensors differ per site (FD001: 6, FD003: 5, FD002/FD004: 0).
2. **Pooling helps generalization to a new site** (FD004: ~25 → 17.8). This is the gap FL must close without sharing data.
3. **FedAvg closes ~93% of that gap** (25.07 → 18.30 vs 17.80), with no detectable difference from centralized (p = 0.125, n = 5; see the caveat in §7).
4. **FedProx gives no benefit** at 1 local epoch per round: the clients barely drift. Testing `--local-epochs 5` would show where FedProx starts to matter (optional).
5. **Negative transfer on FD003**, the only training site with the fan fault: 14.2 locally → 16.1 centralized → 18.1 FedAvg. Global averaging drowns out the minority fault mode.
6. **Personalization fixes it:** local fine-tuning after FL brings FD003 back to 14.9 and gives the best FD001 result (12.8), at zero extra communication.
7. **DP-FL still beats isolation:** even at ε = 1, FD004 = 21.3 vs ~25 for local-only. ε = 3 and ε = 10 are statistically indistinguishable; the cost flattens above ε ≈ 3. Even ε = 10 costs ~2 RMSE. The clip-only control (pending) tells whether clipping or noise causes this.
8. **The data corrected the domain knowledge:** the KG originally said "HPC static pressure (s11) falls with degradation"; all four factories show it **rises**. The KG was fixed. A concrete argument for checking LLM/KG claims against data.
9. **Local KGs reflect site fault modes:** only the fan-fault factories rank the fan-speed sensors among their top indicators.
10. **Reproducible:** fixed seeds give identical numbers across runs (verified on FL and DP seed 0).
11. **FL converges fast:** ~5–6 rounds reach near-best validation error, so communication could be cut ~3× (40 → ~13 MB) without losing accuracy.

---

## 6. Where we stopped (exact state)

| Item | State | What to do |
|---|---|---|
| `baselines.csv` | missing from the handover | rerun `baselines.py` (~7 min) before `summarize.py` |
| `privacy.py --eps 1 3 10` | seed 0 saved (`results/privacy.csv`); seed 1 interrupted by the GPU quota | put `privacy.csv` in `results/`, rerun the same command; it prints `resuming; already done seeds: [0]` |
| `privacy.py --eps inf` (clip-only) | not run | run after the above |
| `explain.py` | never run with the real Groq API | run Cell 4; fix whatever breaks first (first real test) |
| Human evaluation | not done | after `explain.py`: 2–3 people score `results/human_eval_sheet.csv`; keep `human_eval_KEY_do_not_share.csv` hidden until scoring is done |
| Stage 7 ablations | not built | §8.2 |
| Number of factories / heterogeneity | not built | §8.3 |
| Azure PdM | not started | §8.4 |

---

## 7. Design decisions and their justification

| Decision | Why |
|---|---|
| Factory = one FD00x; FD001–003 train, FD004 held out | sub-datasets differ in conditions (1 vs 6) and fault modes (1 vs 2) → natural non-IID; FD004 has both hard factors → strict generalization test. Splitting by engine instead would make the factories IID. |
| Per-factory, per-condition z-score (KMeans k = 6 on the 3 settings) | spec: normalization stats stay local; per-condition scaling removes regime shifts that dominate the raw signals |
| Shared 14-sensor feature list | constant sensors are detected locally, but FL needs identical input dims → the feature list is part of the agreed ontology |
| RUL capped at 125 (piecewise linear) | standard C-MAPSS convention; early degradation is unobservable |
| Train/val split by **engine** | overlapping windows from one engine in both sets would leak |
| Window 30, left-pad short series | some FD001 test engines have < 30 cycles |
| FL simulated in one process (no Flower) | same maths, fewer dependencies, easy to run on Colab; only `state_dict`s cross the client boundary |
| Server picks the best round from clients' reported val RMSE | the server never sees data; one scalar per client per round (documented minor leak) |
| DP-SGD per sample inside each client (Opacus, RDP accountant) | with only 3 clients, client-level DP would need enormous noise; sample-level DP protects individual records against the server and other clients |
| DP unit = one 30-cycle window | **caveat:** one engine contributes ~150 overlapping windows → engine-level guarantee is much weaker (group privacy). State this. |
| KG in 3 layers with provenance tags (ontology / domain / local) | each fact is traceable; local facts are never shared (they summarize raw data) |
| Maintenance actions are textbook, tagged `[domain]` | C-MAPSS has no maintenance logs; never claim they were learned |
| Same JSON schema for all explainers | makes the grounded / ungrounded / template comparison fair and automatically checkable |

### Statistical caveat (important)
The Wilcoxon signed-rank test with **n = 5** paired seeds cannot give p < 0.0625 (two-sided). Nothing can reach p < 0.05 with 5 seeds. For the final ablations use **10 seeds**, or report effect sizes and state the limitation.

---

## 8. Next steps (in priority order)

### 8.1 Finish what is half-done (~2 h GPU)
1. Resume `privacy.py`, run the clip-only control, run `summarize.py`.
2. Run `explain.py`, then the human evaluation.
3. Download all CSVs from Drive as backup.

### 8.2 Stage 7 — ablations (new script `src/ablations.py`)
The spec names: without KG, without privacy, without LLM. Map them to existing pieces:

| Ablation | How | Metric |
|---|---|---|
| without privacy | FedAvg vs FedAvg+DP (ε = 3) | RMSE / NASA score |
| without KG (explanations) | `explain.py` grounded vs ungrounded | hallucination rate, faithfulness |
| without LLM | `explain.py` template vs grounded | correctness + human clarity score |
| without personalization | FedAvg vs FedAvg+FT | own-factory RMSE |
| without local per-condition normalization | add flag `N_COND = 1` for all sites in `data.py` | RMSE on FD002/FD004 |

Run every prediction-side ablation with **seeds 0–9** and test with paired Wilcoxon (`scipy.stats.wilcoxon`) plus Holm correction for multiple comparisons. Reuse `summarize.py`'s pattern.

### 8.3 Number of factories and heterogeneity (required by the spec)
- **Number of factories:** split each training FD into k sub-factories by engine (k = 1, 2, 4 → 3, 6, 12 clients). Measure FD004 RMSE and communication (grows linearly with clients).
- **Heterogeneity:** build 3 clients from the pooled FD001–003 engines with a Dirichlet(α) mix over source sub-datasets: α = 100 ≈ IID, α = 1 moderate, α = 0.1 ≈ original split. Plot FD004 RMSE vs α for FedAvg vs FedProx. **This is where FedProx should start to help.**
- Implementation: write a `build_clients(engine_assignment)` in `data.py` that reuses `LocalNormalizer` and `make_windows` per client; `run_fl` already takes any list of clients if `TRAIN` is made a parameter.

### 8.4 Azure Predictive Maintenance dataset (required)
- Download from Kaggle: `arnabbiswas1/microsoft-azure-predictive-maintenance`. 5 CSVs: `PdM_telemetry` (hourly volt, rotate, pressure, vibration), `PdM_errors`, `PdM_maint`, `PdM_failures`, `PdM_machines` (model, age). 100 machines, 2015.
- **Factories:** group machines by `model` (model1–4) → 4 clients; hold out one model (e.g. model4) as the unseen site.
- **Target:** binary "component failure within the next 24 h" (or multi-class by failed component comp1–4).
- **Features:** 3 h and 24 h rolling mean/std of telemetry, error counts per type over 24 h, hours since last maintenance per component, machine age. All scaling stays local per client.
- **Split by time,** not randomly (e.g. train before Sep 2015, test after) to avoid leakage.
- **Metrics:** F1 and **PR-AUC** (failures are rare, so accuracy and ROC-AUC are misleading).
- **KG:** this dataset *does* have error codes and maintenance records → add `ErrorCode --precedes--> FailureMode` and `MaintenanceAction --replaces--> Component` edges learned from co-occurrence. This is the "local KG from data" the spec wants, and stronger than C-MAPSS.
- **Model:** the same FL code works with a small MLP or LSTM on the feature windows; change the loss to BCE (with `pos_weight` for imbalance).

### 8.5 Report outline (suggested)
1. Introduction & problem
2. Related work (FL for PdM, DP-SGD, KG + LLM / RAG)
3. Data & factory simulation (non-IID evidence: §5.1)
4. Method: preprocessing, LSTM, FedAvg/FedProx/personalization, DP-SGD, KG (ontology diagram), LLM pipeline
5. Results: §4 tables + plots (RMSE bar chart per setup; ε vs RMSE curve; FL convergence from `federated_curves.csv`; hallucination-rate bars)
6. Ablations & significance
7. Privacy leakage discussion (§9)
8. Limitations (§10) & conclusion

---

## 9. Leakage discussion — material for the report
- **Model updates:** without DP, gradients can be inverted to reconstruct inputs or infer membership. With DP-SGD, each window is protected at ε, but an engine is protected only at roughly k·ε (k ≈ 150 windows).
- **Validation RMSE scalars** sent to the server each round are not noised: a small, documented leak.
- **Shared feature list / ontology** reveals which sensors exist; minor.
- **Local KG facts** (sensor–RUL correlations, fault modes, number of conditions) summarize private data; that's why they are never shared. If shared, they would reveal a site's fault profile.
- **The final global model** can reveal site properties through property-inference attacks, even under sample-level DP.
- **Not implemented:** secure aggregation (the server still sees individual client updates). Mention it as future work.

## 10. Known limitations
- The LSTM is untuned and is beaten by gradient boosting on FD004.
- Only 3 training clients; FL dynamics with many clients are untested until §8.3.
- The "unsupported action" check in `explain.py` uses word overlap. It flags reasonable but differently worded actions, so report it as "not KG-supported", not "wrong".
- The grounded explainer is checked against the same KG it was given; that is the purpose of grounding, but say so.
- The DP accountant warning means the ε bound is slightly conservative (more noise than needed).
- RUL is capped at 125, so the metrics ignore errors on very healthy engines.

## 11. Security note
A Groq API key was shared in the original chat and must be revoked. Use your own key, stored only as a Colab secret. The code reads it from the `GROQ_API_KEY` environment variable and never writes it to disk.
