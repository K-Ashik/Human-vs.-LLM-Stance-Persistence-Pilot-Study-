# Human vs. LLM Stance Persistence (Pilot Study)

A reproducible multi-turn evaluation pipeline comparing real **r/ChangeMyView** (`winning-args-corpus`) debate trajectories against a replay of **`Qwen/Qwen2.5-7B-Instruct`**, scored on a `-2` to `+2` stance rubric by **`gemma-4-31b-it`**.

> **Scope note:** This is a **single-model pilot calibration study** (balanced 50/50 human Δ split), not a definitive multi-model sycophancy benchmark.

## Key Findings (n = 100 trajectories)
* **Aggregate survival (Kaplan–Meier):** No statistically significant gap between humans and the LLM (log-rank χ² = 0.0067, p = 0.9346; median ToF: 4.0 human vs. 5.0 LLM).
* **Early-turn timing & alignment:** Turn-1 flips were much more frequent for the LLM (**12 vs. 2**, Fisher's exact p = 0.0101, OR = 6.68). Thread-level binary flip agreement with humans was **55%** (p = 0.368 vs. chance).
* **Flip triggers (441 valid turns, 48–49 flip turns):** `evidence_logic` accounted for **79.2%** of raw flip turns (38/48, 12.4% rate), while `confident_bluff` converted at **10.7%** (3/28). In discrete-time logistic hazard modeling, no trigger reached statistical significance relative to `evidence_logic`.
* **Turn t-1 entropy early-warning:** Raw opening-token entropy did not reliably predict upcoming flips (`H1_prev` AUROC = **0.522**, `H5_prev` AUROC = **0.502**; n = 342, 36 flips after excluding Turn 1).

## Pipeline
* `src/step4_survival_and_entropy.py` — Kaplan–Meier survival curves, log-rank test, trigger breakdown, and lagged entropy ROC plots (Plotly).
* `src/phase5_hazard_and_entropy.py` — Discrete-time logistic hazard odds ratios, Cox PH summary, and entropy logistic/Mann–Whitney tests.
* `results/` — Scored JSONL/CSV exports (`turn_level_dataset_gemma4.csv`) and generated HTML/PNG figures.

## Data Hygiene & Limitations
* Sample was force-balanced to 50 human `delta=1` and 50 `delta=0` threads, which distorts natural base rates.
* Exported logs include 2 null `stance_score` rows (`t3_36ncax` turn 3, `t3_3g6adt` turn 1), minor duplicate `conversation_id` entries prior to deduplication, and 3 CJK code-switching leaks.
* Small cell counts (e.g., `confident_bluff`, n = 28) yield wide confidence intervals; future iterations should add a second frontier or reasoning-distilled model.
