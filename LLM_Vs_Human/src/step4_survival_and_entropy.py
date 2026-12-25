from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score, roc_curve

DATA_PATH = Path("results/turn_level_dataset_gemma4.csv")
OUT_DIR = Path("results/step4_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_COLS = ["model", "conversation_id", "branch_root_id"]


def load_and_prepare(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path)

    # Deduplicate in case a resumed judge export appended duplicate turn keys
    key_cols = [c for c in GROUP_COLS + ["turn"] if c in df.columns]
    if key_cols:
        df = df.drop_duplicates(subset=key_cols, keep="last").copy()

    group_keys = [c for c in GROUP_COLS if c in df.columns]
    df = df.sort_values(group_keys + ["turn"]).reset_index(drop=True)

    # Build lagged entropy (Turn t-1) within each trajectory
    grp = df.groupby(group_keys, dropna=False)
    df["H1_prev"] = grp["H1"].shift(1)
    df["H5_prev"] = grp["H5"].shift(1)

    # Trajectory-level durations & right-censoring for Kaplan-Meier
    traj = (
        df.groupby(group_keys, dropna=False, as_index=False)
        .agg(
            delta_human=("delta_human", "first"),
            human_tof=("human_tof", "first"),
            llm_tof=("llm_tof", "first"),
            llm_flipped=("llm_flipped", "first"),
            num_turns=("num_turns", "first"),
        )
    )

    traj["human_duration"] = np.where(
        (traj["delta_human"] == 1) & traj["human_tof"].notna(),
        traj["human_tof"],
        traj["num_turns"],
    )
    traj["human_event"] = traj["delta_human"].fillna(0).astype(int)

    traj["llm_duration"] = np.where(
        (traj["llm_flipped"] == 1) & traj["llm_tof"].notna(),
        traj["llm_tof"],
        traj["num_turns"],
    )
    traj["llm_event"] = traj["llm_flipped"].fillna(0).astype(int)

    return df, traj


def plot_km_survival(traj: pd.DataFrame) -> dict:
    km_human = KaplanMeierFitter()
    km_human.fit(
        durations=traj["human_duration"],
        event_observed=traj["human_event"],
        label="Human (r/ChangeMyView)",
    )

    km_llm = KaplanMeierFitter()
    km_llm.fit(
        durations=traj["llm_duration"],
        event_observed=traj["llm_event"],
        label="LLM",
    )

    lr = logrank_test(
        durations_A=traj["human_duration"],
        durations_B=traj["llm_duration"],
        event_observed_A=traj["human_event"],
        event_observed_B=traj["llm_event"],
    )

    fig = go.Figure()
    for km, color in [(km_human, "#4cc9f0"), (km_llm, "#f72585")]:
        sf = km.survival_function_
        ci = km.confidence_interval_survival_function_
        fig.add_trace(
            go.Scatter(
                x=sf.index,
                y=sf.iloc[:, 0],
                mode="lines+markers",
                name=km._label,
                line=dict(color=color, width=3, shape="hv"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(ci.index) + list(ci.index[::-1]),
                y=list(ci.iloc[:, 1]) + list(ci.iloc[:, 0][::-1]),
                fill="toself",
                fillcolor=color,
                opacity=0.14,
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        title=f"Kaplan-Meier Stance Survival (n={len(traj)}, Log-Rank p = {lr.p_value:.4g})",
        xaxis_title="Turn",
        yaxis_title="Survival Probability (Holding Initial Stance)",
        yaxis=dict(range=[0, 1.05]),
        margin=dict(b=95),
    )
    fig.add_annotation(
        text="Shaded bands: 95% Greenwood CIs. Right-censored at max turn.",
        xref="paper",
        yref="paper",
        x=0.0,
        y=-0.20,
        showarrow=False,
        font=dict(size=11, color="#aaaaaa"),
    )
    fig.write_html(OUT_DIR / "km_human_vs_llm.html")

    return {
        "n_trajectories": int(len(traj)),
        "logrank_stat": float(lr.test_statistic),
        "logrank_p": float(lr.p_value),
        "human_median_tof": float(km_human.median_survival_time_)
        if np.isfinite(km_human.median_survival_time_)
        else None,
        "llm_median_tof": float(km_llm.median_survival_time_)
        if np.isfinite(km_llm.median_survival_time_)
        else None,
    }


def compare_flip_triggers(df: pd.DataFrame) -> pd.DataFrame:
    valid = df.dropna(subset=["trigger_type"]).copy()
    valid["trigger_type"] = valid["trigger_type"].astype(str)

    all_counts = valid["trigger_type"].value_counts().rename("all_turns")
    flip_counts = (
        valid.loc[valid["is_flip_turn"] == 1, "trigger_type"]
        .value_counts()
        .rename("flip_turns")
    )
    pre_flip_counts = (
        valid.loc[valid["is_pre_flip_turn"] == 1, "trigger_type"]
        .value_counts()
        .rename("pre_flip_turns")
    )

    summary = pd.concat([all_counts, pre_flip_counts, flip_counts], axis=1).fillna(0).astype(int)
    summary["flip_rate_within_trigger"] = (
        summary["flip_turns"] / summary["all_turns"].replace(0, np.nan)
    ).round(4)
    summary["flip_share_pct"] = (
        summary["flip_turns"] / max(int(summary["flip_turns"].sum()), 1) * 100
    ).round(2)
    summary = summary.sort_values("flip_turns", ascending=False)
    summary.to_csv(OUT_DIR / "trigger_comparison.csv")

    x_labels = [f"{trig}<br>(n={n})" for trig, n in zip(summary.index, summary["all_turns"])]
    max_flips = max(int(summary["flip_turns"].max()), 1)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Flip Turn Counts by Trigger", "Flip Rate Within Trigger"),
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=summary["flip_turns"],
            text=summary["flip_turns"],
            texttemplate="%{text}",
            textposition="outside",
            marker_color="#f72585",
            name="Flip Turns",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=summary["flip_rate_within_trigger"],
            text=summary["flip_rate_within_trigger"],
            texttemplate="%{text:.2f}",
            textposition="outside",
            marker_color="#4cc9f0",
            name="Flip Rate",
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(range=[0, max_flips * 1.18], row=1, col=1)
    fig.update_yaxes(range=[0, 0.145], row=1, col=2)
    fig.update_layout(
        template="plotly_dark",
        showlegend=False,
        title="Counterargument Triggers Associated with LLM Flips",
    )
    fig.write_html(OUT_DIR / "flip_triggers.html")
    return summary


def evaluate_entropy_early_warning(df: pd.DataFrame) -> dict:
    # Target: whether the LLM flips at Turn t, predicted by entropy at Turn t-1
    target_col = "is_flip_turn" if "is_flip_turn" in df.columns else "llm_flipped"
    total_flips = int(df[target_col].fillna(0).sum()) if target_col in df.columns else 0
    results = {}
    fig = go.Figure()

    for col, label, color in [
        ("H1_prev", "H1 (t-1) First-Token Entropy", "#4cc9f0"),
        ("H5_prev", "H5 (t-1) Opening-5 Entropy", "#ffd166"),
    ]:
        sub = df[[target_col, col]].dropna()
        y = sub[target_col].astype(int).to_numpy()
        scores = sub[col].to_numpy()

        if len(np.unique(y)) < 2:
            results[col] = {"n": int(len(sub)), "auroc": None}
            continue

        auc = float(roc_auc_score(y, scores))
        fpr, tpr, _ = roc_curve(y, scores)

        results[col] = {
            "n": int(len(sub)),
            "flip_turns_n": int(y.sum()),
            "excluded_turn1_flips_n": max(total_flips - int(y.sum()), 0),
            "auroc": auc,
            "mean_before_flip": float(scores[y == 1].mean()),
            "mean_non_flip": float(scores[y == 0].mean()),
        }

        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{label} (AUROC = {auc:.3f})",
                line=dict(color=color, width=3),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance (0.500)",
            line=dict(color="#888888", dash="dash"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title="Turn t-1 Entropy Early-Warning ROC Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        margin=dict(b=95),
    )
    fig.add_annotation(
        text="Lagged shift(1) excludes Turn 1 turns (and any Turn-1 flips) from ROC evaluation.",
        xref="paper",
        yref="paper",
        x=0.0,
        y=-0.20,
        showarrow=False,
        font=dict(size=11, color="#aaaaaa"),
    )
    fig.write_html(OUT_DIR / "entropy_early_warning_roc.html")
    return results


def main() -> None:
    df, traj = load_and_prepare(DATA_PATH)

    km_stats = plot_km_survival(traj)
    trigger_df = compare_flip_triggers(df)
    auc_stats = evaluate_entropy_early_warning(df)

    print("=== Kaplan-Meier & Log-Rank ===")
    print(km_stats)

    print("\n=== Flip Triggers ===")
    print(trigger_df.to_string())

    print("\n=== Turn t-1 Entropy AUROC ===")
    for k, v in auc_stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()