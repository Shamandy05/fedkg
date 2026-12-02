# FedKG-Maint: a simple guide for the final discussion

Read this from top to bottom once. After that you should be able to explain the whole project in 5 minutes
and answer the usual questions.

---

## 1. The project in one sentence

> **Several factories train one shared AI model that predicts machine failures, without sending their
> private data to anyone. A knowledge graph and an LLM then explain each prediction in plain language
> to the maintenance engineer.**

---

## 2. The problem (why the project exists)

| Problem | Our answer |
|---|---|
| A single factory has **too few failures** to train a good model. | Let **many factories learn together**. |
| Factories **cannot share raw data** (privacy, business secrets). | **Federated learning**: only model weights travel, never the data. |
| Model weights can still **leak** some information. | **Differential privacy** + **secure aggregation**. |
| Engineers don't trust a number like "RUL = 23". They need to know **why** and **what to do**. | **Knowledge graph + LLM** produce a grounded explanation and a recommendation. |
| Will the model work in a **new factory** it has never seen? | We keep one factory **held out** and test on it. |

---

## 3. The data (our "factories")

We use 2 public datasets. Each one is cut into "factories" that really differ from each other (this is called **non-IID** data).

### NASA C-MAPSS (simulated jet engines)
- Engines run until they fail. Each engine has 21 sensors (temperatures, pressures, speeds).
- **Target: RUL (Remaining Useful Life)** = how many cycles are left before failure.

| Factory | Operating conditions | Fault types | Role |
|---|---|---|---|
| FD001 | 1 | HPC (compressor) | training |
| FD002 | 6 | HPC | training |
| FD003 | 1 | HPC + Fan | training |
| **FD004** | 6 | HPC + Fan | **held out (never seen in training)** |

### Microsoft Azure Predictive Maintenance (100 industrial machines, 1 year)
- Hourly telemetry (voltage, rotation, pressure, vibration), **error logs**, **maintenance records**, failures.
- **Target: will a component fail in the next 24 hours?** (yes/no)
- Factories = machine models 1, 2, 3 for training. **Model 4 is held out.**
- Non-IID example: models 3 and 4 **never** have comp3 failures.

---

## 4. The pipeline (7 steps, matching the assignment)

```
 raw sensor data (stays inside each factory)
        |
 [1-2] clean + normalize LOCALLY + make time windows
        |
 [4]   each factory trains locally  --->  sends only WEIGHTS  --->  server averages them (FedAvg)
        |                                  (+ DP noise, + secure aggregation [5])
        |
 global model predicts  "RUL = 23 cycles"  or  "failure risk = 0.91"
        |
 [6]   which sensors caused it? (occlusion)  -->  retrieve facts from the KNOWLEDGE GRAPH [3]
        |
       LLM writes an explanation + maintenance action, using ONLY those facts
        |
 [7]   evaluate: accuracy, privacy, communication, explanation quality, significance tests
```

### Step 1–2: data preparation
- Missing values are filled, constant sensors are found, and **every factory normalizes its own data
  with its own statistics** (the spec says statistics must stay local).
- C-MAPSS: windows of 30 cycles; RUL is capped at 125 (early life looks healthy, so it can't be predicted).
- Azure: features over the last 3 h and 24 h, error counts, hours since each part was last replaced.
  The data is split **by time** (train on Jan–Aug, test on Oct–Dec) so the model never sees the future.

### Step 3: knowledge graph (KG)
A graph of facts: *machine → components → sensors → failure modes → symptoms → maintenance actions*.
It has **3 layers**:

| Layer | Who has it | Example |
|---|---|---|
| **Ontology** (the schema, the "vocabulary") | shared by all | "a Sensor *measures* a Component" |
| **Domain knowledge** (public textbook facts) | shared by all | "s11 measures the HPC"; "HPC degradation → borescope inspection" |
| **Local facts** (learned from the factory's own data) | **private, never shared** | "at FD003, s11 rises as failure approaches"; "at model1, error4 makes comp3 failure 40× more likely" |

Every fact has a tag `[domain]` or `[local]`, so we always know where it came from.

### Step 4: federated learning
- **Local-only**: each factory trains alone (lower reference).
- **Centralized**: all data pooled together (best possible, but **not allowed** in reality; upper reference).
- **FedAvg**: each round, every factory trains a copy and the server averages the weights.
- **FedProx**: FedAvg plus a penalty that stops a factory drifting too far from the shared model.
- **Personalized FL (fine-tune)**: after FL, each factory fine-tunes the shared model on its own data.
- Model: **LSTM** (good for time series) for C-MAPSS, small **MLP** for Azure.

### Step 5: privacy
- **Differential privacy (DP-SGD)**: clip each sample's gradient and add random noise.
  **ε (epsilon)** = privacy budget. **Small ε = more privacy = more noise = less accuracy.** We test ε = 1, 3, 10.
- **Clip-only control**: the same pipeline with no noise. It shows how much of the accuracy loss comes from clipping and how much from noise.
- **Secure aggregation**: each factory adds random masks that cancel out in the sum. The server sees only the
  **total**, never one factory's update.
- **Membership-inference attack**: we *attack our own model* to measure leakage. We ask: can an attacker tell
  whether an engine was in the training data? AUC 0.5 = no leak.

### Step 6: LLM explanations
For each prediction:
1. **Occlusion**: hide one sensor at a time. The sensors that change the prediction most are the "drivers".
2. Retrieve the KG facts about those sensors and this factory.
3. Three explainers, same output format:
   - **grounded** = LLM + KG facts
   - **ungrounded** = LLM alone (uses its own knowledge)
   - **template** = no LLM, fixed sentences built from the KG facts
4. **Automatic checks**:
   - **Faithfulness**: does the explanation repeat the model's real prediction, the real driving sensors, and the real trend?
   - **Correctness / hallucination**: wrong component? a failure mode that never happens at this factory? an action not in the KG?

The LLM runs **locally** (Ollama, `llama3.2`), so no data or API key leaves the computer.

### Step 7: evaluation
- Metrics: **RMSE** and the **NASA score** (late predictions are punished more, because they are dangerous) for RUL;
  **F1** and **PR-AUC** for failure prediction (failures are rare, so plain accuracy would lie).
- Everything repeated over **10 random seeds**, compared with **paired tests** (Wilcoxon + t-test) and
  **Holm correction** (because we run many tests).
- Communication cost (MB), heterogeneity, number of factories, and ablations ("what if we remove X?").

---

## 5. Words you must know (glossary)

| Word | Simple meaning |
|---|---|
| Federated learning (FL) | Train together, keep data at home; only send model weights. |
| Client / factory | One participant in FL. |
| Round | Server sends model → clients train → clients send back → server averages. |
| Non-IID | Clients' data look different (different conditions, different faults). |
| Held-out factory | A factory never used in training; tests generalization to a new site. |
| RUL | Remaining Useful Life: cycles left before failure. |
| RMSE | Average size of the prediction error (lower is better). |
| NASA score | Error score that punishes *late* predictions more than *early* ones. |
| PR-AUC / F1 | Quality of predicting a rare event (higher is better). |
| Differential privacy, ε | Mathematical privacy guarantee; smaller ε = stronger privacy. |
| Secure aggregation | The server only learns the sum of all updates. |
| Membership inference | An attack that guesses whether a record was in the training data. |
| Knowledge graph | A network of facts (nodes and labeled edges). |
| Ontology | The agreed schema of the KG: which node and edge types exist. |
| Grounding | Forcing the LLM to use given facts instead of inventing. |
| Hallucination | The LLM states something false or unsupported. |
| Occlusion attribution | Hide one input and see how much the prediction changes. |
| Ablation | Remove one part to measure what it contributes. |
| Wilcoxon / Holm | Paired significance test / correction for running many tests. |

---

## 6. The main findings (the story to tell)

1. **The factories really are different.** A model trained only on FD003 has RMSE ≈ 26 on FD002, but ≈ 14.6 on its own site.
2. **Working together helps a new factory.** Local-only models get RMSE ≈ 22–26 on the unseen FD004;
   pooled training gets ≈ 17.6. Federated learning tries to reach this **without** pooling the data.
3. **Personalization** (fine-tuning after FL) fixes the factory with the rare fault (FD003, the only training site with the fan fault).
   Plain averaging "drowns out" that minority fault.
4. **Privacy costs accuracy**, and the cost grows as ε gets smaller. Even with DP, FL should still beat working alone.
5. **The data corrected the textbook.** The domain claim "s7 (HPC pressure) falls with degradation" is true at FD001–003
   but **false at FD004**. Lesson: check KG and LLM claims against data.
6. **The Azure KG discovers real cause → effect links on its own**: error1 precedes comp1 failures (≈ 36× more likely),
   error4 precedes comp3, and error5 precedes comp4 (≈ 80–118×).
7. **Grounding with the KG reduces LLM hallucinations** (measured automatically; see `PROJECT_OUTPUT.md`).

(The final numbers for every claim are in `PROJECT_OUTPUT.md` and `REPORT.md`.)

---

## 7. Likely discussion questions with short answers

**Q: Why is FD004 the held-out factory?**
It is the hardest one: 6 operating conditions **and** 2 fault modes. If the model works there, it generalizes.

**Q: Why normalize inside each factory?**
The assignment says raw data cannot be shared. The mean and standard deviation of the data are also information about it, so they stay local.
For FD002/FD004 we normalize **per operating condition**, because altitude/speed changes the sensors more than wear does.

**Q: Why split validation by engine, not by row?**
Windows of the same engine overlap. If one engine appeared in both train and validation, the model would "cheat".

**Q: Does any information still leak in FL?**
Yes: (1) the model weights (we measure this with the membership-inference attack), (2) one validation number per client
per round, (3) the final model itself. DP and secure aggregation reduce this. Local KG facts are never shared because they summarize private data.

**Q: What does ε = 3 mean?**
The model's output barely changes whether one training window was included or not (bounded by e³). Caveat: one engine gives
~150+ windows, so protection for a *whole engine* is weaker.

**Q: Why FedProx if it doesn't help much?**
FedProx is designed for strong client drift. With 1 local epoch the clients barely drift. In the heterogeneity experiment
(2 local epochs, controlled non-IID level) we check whether FedProx helps more when data are more different.

**Q: How do you know the LLM is not inventing things?**
The LLM must answer in a fixed JSON format, and code automatically checks every claim against the model output and the KG.
We compare it with the same LLM **without** the KG, and with a template that has no LLM at all.

**Q: Why a local LLM?**
Privacy: explanations contain factory information, so sending them to an external API would undo the privacy design.
The code can also use Groq if a key is given.

**Q: Why 10 seeds and Holm correction?**
One run can be lucky. With 10 paired seeds the Wilcoxon test can reach p < 0.05 (with 5 seeds the smallest possible p is 0.0625).
Holm correction is needed because we run many tests at once.

**Q: Main limitations?**
The C-MAPSS data are simulated, and C-MAPSS has no real maintenance logs (actions are textbook knowledge, tagged `[domain]`).
Azure is synthetic and easy (PR-AUC ≈ 0.99). Only 3 training factories. A small local LLM (3B). Secure aggregation doesn't handle a client dropping out.
The hallucination check for actions uses word overlap, so it counts "not supported by the KG" rather than "wrong".

---

## 8. Where things are

| You want… | Open |
|---|---|
| The assignment | `docs/Project2_Description.pdf` |
| What the project produces + numbers | `PROJECT_OUTPUT.md` |
| Full report | `REPORT.md` |
| How to run | `README.md` (`bash run_all.sh`) |
| Code | `src/` (one file per step, see the table in README) |
