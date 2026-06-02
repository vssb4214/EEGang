"""
Build COGS 138 fast/slow recognition analysis tables and figures.
Run from project root: python scripts/build_cogs138_analysis.py
"""
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DS_DIR = ROOT / "ds005876"
ANALYSIS_DIR = ROOT / "analysis"
VIS_DIR = ROOT / "visuals" / "cogs138_final"
EEG_FEATURES_PATH = ANALYSIS_DIR / "cogs138_eeg_bandpower_features.csv"
TRIALS_PATH = ANALYSIS_DIR / "cogs138_fast_slow_trials.csv"

PALETTE = ["#2d5a27", "#7cb342", "#1a237e", "#7986cb"]
sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=1.05)


def load_participants():
    return pd.read_csv(DS_DIR / "participants.tsv", sep="\t")


def load_all_behavioral():
    frames = []
    for p in sorted(DS_DIR.glob("sub-*/beh/*_beh.tsv")):
        sub_id = p.parent.parent.name
        df = pd.read_csv(p, sep="\t")
        df["participant_id"] = sub_id
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build_fast_slow_trials() -> pd.DataFrame:
    beh = load_all_behavioral()
    beh["rt_numeric"] = pd.to_numeric(beh["rt"], errors="coerce")
    # Valid: responded (recognized) with valid RT
    valid = beh[(beh["responded"] == 1) & beh["rt_numeric"].notna()].copy()
    valid["trial_index"] = valid["trialNum"] - 1

    # Within-participant median split
    medians = valid.groupby("participant_id")["rt_numeric"].transform("median")
    valid["rt_median_within"] = medians
    valid["rt_z_within"] = valid.groupby("participant_id")["rt_numeric"].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )
    valid["recognition_speed"] = np.where(
        valid["rt_numeric"] <= valid["rt_median_within"], "fast", "slow"
    )
    valid["recognition_speed_code"] = (valid["recognition_speed"] == "fast").astype(int)

    # Merge EEG if available
    if EEG_FEATURES_PATH.exists():
        eeg = pd.read_csv(EEG_FEATURES_PATH)
        if len(eeg) > 0:
            valid = valid.merge(
                eeg,
                on=["participant_id", "trial_index"],
                how="left",
            )

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    valid.to_csv(TRIALS_PATH, index=False)
    return valid


def print_summary(df: pd.DataFrame):
    n_part = df["participant_id"].nunique()
    n_fast = (df["recognition_speed"] == "fast").sum()
    n_slow = (df["recognition_speed"] == "slow").sum()
    print(f"Participants: {n_part}")
    print(f"Valid RT trials (recognized): {len(df)}")
    print(f"Fast trials: {n_fast}")
    print(f"Slow trials: {n_slow}")
    if "delta" in df.columns:
        n_eeg = df["delta"].notna().sum()
        print(f"Trials with EEG features: {n_eeg}")


def plot_trial_overview(df: pd.DataFrame):
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    counts = df.groupby(["participant_id", "recognition_speed"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(counts))
    w = 0.35
    fast = counts.get("fast", pd.Series(0, index=counts.index)).values
    slow = counts.get("slow", pd.Series(0, index=counts.index)).values
    ax.bar(x - w / 2, fast, w, label="Fast", color=PALETTE[1])
    ax.bar(x + w / 2, slow, w, label="Slow", color=PALETTE[3])
    ax.set_xlabel("Participant")
    ax.set_ylabel("Trial count")
    ax.set_title("Valid fast vs. slow recognition trials per participant")
    ax.set_xticks(x[::2])
    ax.set_xticklabels(counts.index[::2], rotation=45, ha="right")
    ax.legend()
    fig.tight_layout()
    path = VIS_DIR / "01_trial_overview_fast_slow.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_rt_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, color in [("fast", PALETTE[1]), ("slow", PALETTE[3])]:
        sub = df[df["recognition_speed"] == label]["rt_numeric"]
        ax.hist(sub, bins=30, alpha=0.6, label=label.capitalize(), color=color, density=True)
    ax.axvline(df.groupby("participant_id")["rt_numeric"].median().mean(), color="gray", ls="--", label="Mean of within-participant medians")
    ax.set_xlabel("Reaction time (s)")
    ax.set_ylabel("Density")
    ax.set_title("RT distribution: fast vs. slow (within-participant median split)")
    ax.legend()
    fig.tight_layout()
    path = VIS_DIR / "02_rt_distribution_fast_slow.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_eeg_bandpower(df: pd.DataFrame):
    eeg_cols = ["delta", "theta", "alpha", "beta"]
    has_eeg = all(c in df.columns for c in eeg_cols)
    n_eeg_rows = df[eeg_cols].dropna().shape[0] if has_eeg else 0
    if not has_eeg or n_eeg_rows < 10:
        print("Skipping EEG bandpower plot: insufficient EEG features.")
        return False
    plot_df = df.dropna(subset=eeg_cols)
    long = plot_df.melt(
        id_vars=["recognition_speed"],
        value_vars=eeg_cols,
        var_name="band",
        value_name="power",
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=long, x="band", y="power", hue="recognition_speed",
        ax=ax, errorbar="se", palette=[PALETTE[1], PALETTE[3]],
    )
    ax.set_ylabel("Mean band power (Welch PSD)")
    ax.set_xlabel("Frequency band")
    ax.set_title("EEG band power (0–2 s post-onset): fast vs. slow trials")
    fig.tight_layout()
    path = VIS_DIR / "03_eeg_bandpower_fast_slow.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")
    return True


def run_classifier(df: pd.DataFrame) -> dict:
    feature_cols = ["delta", "theta", "alpha", "beta"]
    if not all(c in df.columns for c in feature_cols):
        return {"status": "insufficient_eeg", "n_trials": 0}
    model_df = df.dropna(subset=feature_cols + ["recognition_speed_code"]).copy()
    if len(model_df) < 50 or model_df["participant_id"].nunique() < 3:
        return {"status": "insufficient_eeg", "n_trials": len(model_df)}

    X = model_df[feature_cols].values
    y = model_df["recognition_speed_code"].values
    groups = model_df["participant_id"].values

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    clf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    lda_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearDiscriminantAnalysis()),
    ])
    dummy = DummyClassifier(strategy="stratified", random_state=42)

    def eval_model(pipe, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_validate(
                pipe, X, y, groups=groups, cv=cv,
                scoring=["accuracy", "balanced_accuracy", "f1", "roc_auc"],
                return_estimator=False,
            )
        return {
            "model": name,
            "accuracy": scores["test_accuracy"].mean(),
            "accuracy_std": scores["test_accuracy"].std(),
            "balanced_accuracy": scores["test_balanced_accuracy"].mean(),
            "balanced_accuracy_std": scores["test_balanced_accuracy"].std(),
            "f1": scores["test_f1"].mean(),
            "roc_auc": scores["test_roc_auc"].mean(),
            "n_trials": len(model_df),
            "n_participants": model_df["participant_id"].nunique(),
        }

    results = {
        "logistic": eval_model(clf_pipe, "LogisticRegression"),
        "lda": eval_model(lda_pipe, "LDA"),
        "dummy": eval_model(dummy, "DummyClassifier"),
    }

    # Confusion matrix on last fold fit for visualization
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    train_idx, test_idx = list(gkf.split(X, y, groups))[-1]
    clf_pipe.fit(X[train_idx], y[train_idx])
    y_pred = clf_pipe.predict(X[test_idx])
    cm = confusion_matrix(y[test_idx], y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Fast", "Slow"], yticklabels=["Fast", "Slow"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (LogisticRegression, one CV fold)")
    fig.tight_layout()
    path = VIS_DIR / "05_confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

    # Model comparison bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    names = ["LogisticRegression", "LDA", "DummyClassifier"]
    keys = ["logistic", "lda", "dummy"]
    bals = [results[k]["balanced_accuracy"] for k in keys]
    ax.bar(names, bals, color=[PALETTE[0], PALETTE[2], PALETTE[3]])
    ax.axhline(0.5, color="gray", ls="--", label="Chance (balanced)")
    ax.set_ylabel("Balanced accuracy (5-fold Group CV)")
    ax.set_title("Classifier vs. dummy baseline")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    path = VIS_DIR / "04_model_balanced_accuracy.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

    results["status"] = "ok"
    return results


def main():
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_fast_slow_trials()
    print_summary(df)
    plot_trial_overview(df)
    plot_rt_distribution(df)
    has_eeg_plot = plot_eeg_bandpower(df)
    results = run_classifier(df)
    if results.get("status") == "ok":
        print("\nModel results (5-fold StratifiedGroupKFold by participant):")
        for k in ["logistic", "lda", "dummy"]:
            r = results[k]
            print(f"  {r['model']}: balanced acc = {r['balanced_accuracy']:.3f} ± {r['balanced_accuracy_std']:.3f}, "
                  f"F1 = {r['f1']:.3f}, ROC-AUC = {r['roc_auc']:.3f}")
    else:
        print(f"\nEEG classifier not run: {results.get('status')} (n_trials={results.get('n_trials', 0)})")
    return df, results, has_eeg_plot


if __name__ == "__main__":
    main()
