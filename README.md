# FedKG-Maint

Privacy-preserving federated predictive maintenance on NASA C-MAPSS.

## Setup
```bash
pip install torch numpy pandas scikit-learn scipy
```
Put `train_/test_/RUL_FD00{1..4}.txt` in `data/cmapss/` (already included).

## Run
```bash
cd src
python data.py                       # Stage 1: build factories, print shapes
python sanity_baseline.py            # sklearn sanity check (~30 s, no torch)
python baselines.py --seeds 0 1 2 3 4 --epochs 30   # Stage 2: LSTM local vs centralized
```

## Design decisions (defend these in your report)
| Decision | Why |
|---|---|
| Factory = one FD00x sub-dataset; FD001–003 train, FD004 held out | Sub-datasets differ in operating conditions (1 vs 6) and fault modes (1 vs 2) → genuinely non-IID. FD004 combines both hardest factors, so it is a strict generalization test. |
| Per-factory, per-condition z-score (KMeans k=6 on settings for FD002/FD004) | Spec requires local normalization; condition-wise scaling removes regime shifts that otherwise dominate the sensor signal. |
| Shared 14-sensor feature list | Constant sensors (s1, s5, s10, s16, s18, s19) are detected locally, but FL needs identical input dims → the feature list is part of the agreed ontology. |
| RUL capped at 125 | Standard piecewise-linear target; early-life degradation is unobservable. Test RUL also capped for RMSE. |
| Train/val split by engine, not by row | Overlapping windows from one engine in both sets would leak. |
| Window = 30 cycles, short series left-padded | FD001 test has engines with <30 cycles. |

## Stage 2 sanity result (sklearn gradient boosting, seed 0)
| Setup | Own test RMSE | FD004 held-out RMSE / NASA score |
|---|---|---|
| local FD001 | 11.96 | 20.73 / 1,868 |
| local FD002 | 14.07 | 19.93 / 1,656 |
| local FD003 | 13.36 | 17.80 / 1,762 |
| centralized FD001–003 | 13.2–13.5 | **16.33 / 1,115** |

Pooling helps generalization to an unseen site — the gap FL must close without pooling.

## Roadmap
- [x] Stage 1 data + preprocessing
- [x] Stage 2 baselines (LSTM code; sklearn sanity numbers above)
- [x] Stage 3 FedAvg / FedProx + personalization (`federated.py`)
- [x] Stage 4 DP-SGD (Opacus), ε sweep + clip-only control (`privacy.py --eps inf --out privacy_cliponly.csv`)
- [x] Stage 5 knowledge graph (`kg.py`): shared ontology + domain layer + private local layer
- [ ] Stage 6 LLM explanations with/without KG grounding
- [ ] Stage 7 ablations, 5 seeds, Wilcoxon
- [ ] Azure PdM dataset (not yet provided)
