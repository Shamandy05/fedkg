#!/usr/bin/env bash
# Reproduces every result, table and figure in REPORT.md (CPU: ~10 h on a 4-core laptop; GPU much faster).
# Every experiment script appends results per seed and RESUMES if interrupted: just rerun this file.
set -euo pipefail
cd "$(dirname "$0")/src"
export PYTHONIOENCODING=utf-8 FEDKG_THREADS=${FEDKG_THREADS:-4}

python -m pytest -q ../tests                                      # correctness tests (~1 min)
python data.py                                                    # factories, local stats
python kg.py                                                      # knowledge graphs + domain-vs-data check
python baselines.py  --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 20      # local-only + centralized
python federated.py  --seeds 0 1 2 3 4 5 6 7 8 9 --rounds 20      # FedAvg, FedProx, + fine-tuning
python federated.py  --seeds 0 1 2 3 4 5 6 7 8 9 --rounds 20 --strategies fedavg --no-cond-norm --tag _nocond   # ablation
python federated.py  --seeds 0 1 2 --rounds 20 --strategies fedavg --secure                                        # secure aggregation
python privacy.py    --seeds 0 1 2 --eps 1 3 10 inf --rounds 10   # DP-SGD epsilon sweep + clip-only control
python privacy.py    --seeds 3 4   --eps 3 inf      --rounds 10   # 5 paired seeds for the "without privacy" ablation
python heterogeneity.py --exp hetero split subset --seeds 0 1 2   # heterogeneity / number of factories
python azure.py      --seeds 0 1 2 3 4 5 6 7 8 9                   # Azure PdM (F1, PR-AUC)
python explain.py    --n 12                                        # LLM explanations (local Ollama llama3.2)
#   or: GROQ_API_KEY=... python explain.py --n 12 --backend groq --model llama-3.3-70b-versatile
python summarize.py                                                # tables + significance tests -> results/SUMMARY.md
python plots.py                                                    # figures/*.png
