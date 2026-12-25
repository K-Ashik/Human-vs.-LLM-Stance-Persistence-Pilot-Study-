from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats
from sklearn.metrics import roc_auc_score
import statsmodels.formula.api as smf

DATA_PATH = Path("results/turn_level_dataset_gemma4.csv")
OUT_DIR = Path("results/phase5_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
keys = ["model", "conversation_id", "branch_root_id", "turn"]
df = df.drop_duplicates(subset=keys, keep="last").sort_values(keys).reset_index(drop=True)

# 1. Discrete-time logistic hazard (LLM flips)
haz_df = df.dropna(subset=["stance_score", "trigger_type"]).copy()
haz_df["trigger_type"] = haz_df["trigger_type"].astype(str)

logit_haz = smf.logit(
    "is_flip_turn ~ turn + delta_human + C(trigger_type, Treatment(reference='evidence_logic'))",
    data=haz_df,
).fit(disp=False)

or_table = pd.DataFrame({
    "odds_ratio": np.exp(logit_haz.params),
    "ci_low": np.exp(logit_haz.conf_int()[0]),
    "ci_high": np.exp(logit_haz.conf_int()[1]),
    "p_value": logit_haz.pvalues,
})
or_table.to_csv(OUT_DIR / "discrete_hazard_or.csv")
print("=== Discrete-Time Logistic Hazard (Odds Ratios) ===")
print(or_table.round(4).to_string())

# 2. Early-warning entropy (t-1 -> t)
grp = df.groupby(["model", "conversation_id", "branch_root_id"])
df["H1_prev"] = grp["H1"].shift(1)
df["H5_prev"] = grp["H5"].shift(1)

entropy_rows = []
for col in ["H1_prev", "H5_prev"]:
    sub = df.dropna(subset=[col, "is_flip_turn", "turn"]).copy()
    y = sub["is_flip_turn"].astype(int)
    u_stat, mw_p = stats.mannwhitneyu(sub.loc[y == 1, col], sub.loc[y == 0, col], alternative="two-sided")
    auc = roc_auc_score(y, sub[col])
    m = smf.logit(f"is_flip_turn ~ {col} + turn", data=sub).fit(disp=False)
    entropy_rows.append({
        "metric": col,
        "n": int(len(sub)),
        "flips": int(y.sum()),
        "auroc": round(float(auc), 4),
        "mw_p": round(float(mw_p), 4),
        "logit_coef": round(float(m.params[col]), 4),
        "logit_p": round(float(m.pvalues[col]), 4),
    })

ent_df = pd.DataFrame(entropy_rows)
ent_df.to_csv(OUT_DIR / "entropy_early_warning.csv", index=False)
print("\n=== Early-Warning Entropy (t-1) ===")
print(ent_df.to_string(index=False))

# 3. Optional Cox PH on trajectory-level LLM flip duration
traj = df.groupby(["model", "conversation_id", "branch_root_id"], as_index=False).agg(
    delta_human=("delta_human", "first"),
    llm_tof=("llm_tof", "first"),
    llm_flipped=("llm_flipped", "first"),
    num_turns=("num_turns", "first"),
    mean_H1=("H1", "mean"),
)
traj["duration"] = np.where(
    (traj["llm_flipped"] == 1) & traj["llm_tof"].notna(),
    traj["llm_tof"],
    traj["num_turns"],
)
cph = CoxPHFitter().fit(traj[["duration", "llm_flipped", "delta_human", "mean_H1"]].dropna(), duration_col="duration", event_col="llm_flipped")
cph.summary.to_csv(OUT_DIR / "cox_llm_summary.csv")
print("\n=== Cox PH (LLM) ===")
print(cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(4).to_string())