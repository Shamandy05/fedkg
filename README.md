# FedKG-Maint — Privacy-Preserving Federated Predictive Maintenance with a Knowledge Graph and an LLM

Several factories learn **one shared failure-prediction model without sharing raw data** (federated
learning + differential privacy + secure aggregation). A **maintenance knowledge graph** (shared
ontology + private per-factory facts) grounds **LLM explanations** of every prediction. Everything is
evaluated on a **held-out factory** that never takes part in training.

* Assignment: [`docs/Project2_Description.pdf`](docs/Project2_Description.pdf)
* Full write-up with all results: **[`REPORT.md`](REPORT.md)**
* Auto-generated tables + tests: [`results/SUMMARY.md`](results/SUMMARY.md); figures in [`figures/`](figures/)

## Datasets and factories

| Dataset | Factories (clients) | Held-out factory | Task | Metrics |
|---|---|---|---|---|
| NASA C-MAPSS (`data/cmapss`) | FD001, FD002, FD003 (differ in operating conditions 1/6 and fault modes HPC / HPC+fan) | **FD004** (6 conditions, 2 fault modes) | Remaining useful life (RUL, capped at 125) | RMSE, NASA score |
| Microsoft Azure PdM (`data/azure`) | machine models 1, 2, 3 (models 3/4 never have comp3 failures) | **model4** | component failure within the next 24 h | F1, PR-AUC |

## Pipeline (spec step → code)

| Spec step | What is done | File |
|---|---|---|
| 1 Data | 4 C-MAPSS sub-datasets / 4 Azure machine models = factories; non-IID by construction; held-out site | `data.py`, `azure_data.py` |
| 2 Preprocessing | missing-value interpolation, constant-sensor detection, **per-factory (per-condition) normalization fitted locally**, 30-cycle windows / 3 h–24 h rolling features, time-based split for Azure | `data.py`, `azure_data.py` |
| 3 Knowledge graph | shared ontology; shared domain layer (Saxena et al. 2008, maintenance-log schema); **private local layer per factory** mined from its own data (degradation indicators; error-code → failure lift; telemetry shifts; replacement intervals); domain claims checked against data | `kg.py` |
| 4 Federated learning | FedAvg, FedProx, personalized FL (local fine-tuning) vs local-only and centralized; held-out evaluation; LSTM (C-MAPSS) / MLP (Azure) | `federated.py`, `baselines.py`, `azure.py` |
| 5 Privacy | DP-SGD per client (Opacus, ε ∈ {1, 3, 10} + clip-only control); **secure aggregation** (pairwise masking, exact); membership-inference audit | `privacy.py`, `secagg.py` |
| 6 LLM explanations | occlusion attribution → KG fact retrieval → LLM (local Ollama `llama3.2`, or Groq) with vs without KG grounding vs no-LLM template; automatic faithfulness + hallucination checks; blinded human-evaluation sheet | `explain.py` |
| 7 Evaluation | 10 seeds, paired Wilcoxon + t-tests with Holm correction, effect sizes; communication cost; heterogeneity (Dirichlet α) and number-of-factories experiments; ablations | `summarize.py`, `heterogeneity.py`, `plots.py` |

## Run

```bash
pip install -r requirements.txt
python -m pytest -q tests          # 7 correctness tests, ~1 min
bash run_all.sh                    # everything (CPU ~10 h; every script resumes if interrupted)
```

Single stages (from `src/`): `python baselines.py --seeds 0 1 2`, `python federated.py --seeds 0 1 2`,
`python privacy.py --seeds 0 --eps 3`, `python explain.py --n 12`, `python summarize.py`, `python plots.py`.
`FEDKG_THREADS` sets the CPU threads per process (default 4); `FEDKG_OUT` redirects results (for testing).

**LLM:** `explain.py` uses a local [Ollama](https://ollama.com) model by default (`ollama pull llama3.2`), so no
API key is needed. For a larger model: `GROQ_API_KEY=... python explain.py --backend groq --model llama-3.3-70b-versatile`.
The key is read from the environment only and never written to disk.

## Repository layout

```
src/        common.py  data.py  azure_data.py  models.py  metrics.py  baselines.py  federated.py
            secagg.py  privacy.py  heterogeneity.py  azure.py  kg.py  explain.py  summarize.py  plots.py
            sanity_baseline.py (sklearn check)
tests/      test_core.py
data/       cmapss/ (NASA C-MAPSS)   azure/ (Microsoft Azure PdM, 5 CSVs)
results/    *.csv raw results (one row per seed × setup × site), SUMMARY.md, tables/, kg_*.json,
            explanations.jsonl, human_eval_sheet.csv;  archive_colab_2layer_oct2026/ = earlier Colab run
figures/    report figures
docs/       assignment + Saxena et al. 2008 (C-MAPSS paper)
```

## Key design decisions

| Decision | Why |
|---|---|
| Factory = one FD00x / one Azure machine model; one site held out | natural non-IID split (conditions, fault modes, component failure mix); held-out site = strict test of generalization to a new factory. Splitting by engine would make factories IID. |
| All statistics local (scaler, #operating conditions, constant sensors, class weights, KG facts) | the spec forbids sharing raw data; the held-out site normalizes with its own unlabeled history |
| Shared 14-sensor / 26-feature list | part of the agreed ontology: FL needs identical input dimensions |
| Validation split by engine (C-MAPSS), by time with a 24 h gap (Azure) | overlapping windows / look-ahead labels would leak |
| 1-layer LSTM (64) | same accuracy as 2 layers in a pilot at ~4× lower CPU cost and ~2× lower DP-SGD cost → 10 seeds feasible on CPU |
| Server keeps the best round using one validation scalar per client | the server never sees data; the scalar is a documented minor leak |
| DP unit = one training window, per client (sample-level DP) | client-level DP with 3 clients needs enormous noise; engine-level guarantee is weaker (group privacy) — stated in the report |
| KG facts carry `[domain]` / `[local]` provenance; local facts never leave the factory | every fact traceable; local facts summarize private data |
| Same JSON schema for grounded / ungrounded / template explainers | makes the comparison fair and automatically checkable |
