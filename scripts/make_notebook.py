"""Generate FinalProject-GroupXYZ.ipynb from template cells."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "FinalProject-GroupXYZ.ipynb"

# Read analysis outputs for embedding if they exist
def read_metrics_snippet():
    trials = ROOT / "analysis" / "cogs138_fast_slow_trials.csv"
    results = ROOT / "analysis" / "model_results_cogs138.txt"
    if not trials.exists():
        return "# Run cells below to generate outputs"
    import pandas as pd
    df = pd.read_csv(trials)
    n_p = df["participant_id"].nunique()
    n = len(df)
    fast = (df["recognition_speed"] == "fast").sum()
    slow = (df["recognition_speed"] == "slow").sum()
    eeg_n = df[["delta", "theta", "alpha", "beta"]].dropna().shape[0] if "delta" in df.columns else 0
    eeg_p = df.dropna(subset=["delta"])["participant_id"].nunique() if "delta" in df.columns else 0
    text = (
        f"- **Participants (behavioral):** {n_p}\n"
        f"- **Valid recognized trials with RT:** {n}\n"
        f"- **Fast trials:** {fast}\n"
        f"- **Slow trials:** {slow}\n"
        f"- **Trials with EEG band power:** {eeg_n} ({eeg_p} participants with downloaded EEG)"
    )
    if results.exists():
        text += "\n\n**Model (participant-grouped CV on EEG trials):**\n\n```\n"
        text += results.read_text().strip()
        text += "\n```"
    return text


cells = []

def md(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source if isinstance(source, list) else [source]})

def code(source):
    cells.append({"cell_type": "code", "metadata": {}, "source": source if isinstance(source, list) else [source], "outputs": [], "execution_count": None})

md("# Can EEG Predict Fast vs. Slow Familiar Song Recognition?\n\n**COGS 138 Final Project — Group EEGang**\n\n- Aries Cole\n- Ryan Van Bruinisse\n- Suraj Bendi")

md("## Permissions\n\n* [X] YES - make available\n* [ ] NO - keep private")

md("# Overview\n\nWe use the OpenNeuro Song Familiarity EEG dataset to ask whether brain activity during music listening can predict how quickly someone recognizes a familiar song. We keep only trials where the participant actually recognized the song and had a valid reaction time. Each person's trials are labeled fast or slow using a within-participant median split on RT, so naturally fast responders do not dominate the labels. We extract simple EEG band-power features from the first two seconds after song onset and train a classifier with participant-grouped cross-validation.")

md("<a id='research_question'></a>\n# Research Question\n\n**Can EEG activity recorded during music listening predict whether a participant will recognize a familiar song quickly or slowly?**")

md("""<a id='background'></a>
# Background and Prior Work

Recognizing a familiar song involves both auditory processing and memory. When people hear a melody, the brain has to match what it hears to stored knowledge, and that match can happen quickly or after more listening time. EEG is useful here because it records brain electrical activity with high time resolution, so we can look at early responses right after a song starts.

Prior work has studied song familiarity with EEG and behavior. Kostic and Cleary (2009), described in the [PLOS ONE paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0141281), used melody recognition tasks similar in spirit to this dataset. The [OpenNeuro Song Familiarity dataset (ds005876)](https://openneuro.org/datasets/ds005876) provides EEG and behavioral responses from many participants listening to short melodies and pressing a button when a song feels familiar.

Machine learning methods like CSP and LDA, and deep models such as [EEGNet](https://pubmed.ncbi.nlm.nih.gov/29932424/), have been used to decode cognitive states from EEG. Our project applies a simpler decoding approach—band-power features plus logistic regression—to the new question of **recognition speed** (fast vs. slow RT) rather than familiar vs. not familiar.""")

md("""# Hypothesis

We expect that early EEG activity after song onset will contain some information about recognition speed, so a classifier should perform above chance at predicting fast vs. slow recognition. However, because EEG is noisy and recognition speed varies by participant, we expect performance to be modest.""")

md("""# Dataset

- **Dataset:** OpenNeuro Song Familiarity EEG dataset `ds005876`
- Participants listened to melodies and pressed a button when the song felt familiar
- **Behavioral files** contain reaction time (`rt`) and whether they responded (`responded`)
- **EEG files** contain continuous brain recordings during the task
- **This analysis** uses only trials with a valid response and valid RT (recognized songs)
- Labels: **fast** = RT at or below that participant's median RT; **slow** = RT above median""")

md("# Data Wrangling / Preprocessing")

code("""from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
ROOT = Path(".").resolve()
DS_DIR = ROOT / "ds005876"
ANALYSIS_DIR = ROOT / "analysis"
VIS_DIR = ROOT / "visuals" / "cogs138_final"
EEG_CACHE = ROOT / "eeg_cache"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = ["#2d5a27", "#7cb342", "#1a237e", "#7986cb"]
sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=1.05)
print("Project root:", ROOT)
print("Dataset exists:", DS_DIR.exists())""")

code("""def load_participants():
    return pd.read_csv(DS_DIR / "participants.tsv", sep="\\t")

def load_all_behavioral():
    frames = []
    for p in sorted(DS_DIR.glob("sub-*/beh/*_beh.tsv")):
        sub_id = p.parent.parent.name
        df = pd.read_csv(p, sep="\\t")
        df["participant_id"] = sub_id
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

participants = load_participants()
beh = load_all_behavioral()
print(f"Participants: {len(participants)}")
print(f"Behavioral rows: {len(beh)}")
beh.head()""")

code("""# Keep valid recognized trials with RT
beh["rt_numeric"] = pd.to_numeric(beh["rt"], errors="coerce")
valid = beh[(beh["responded"] == 1) & beh["rt_numeric"].notna()].copy()
valid["trial_index"] = valid["trialNum"] - 1

# Within-participant median split
valid["rt_median_within"] = valid.groupby("participant_id")["rt_numeric"].transform("median")
valid["rt_z_within"] = valid.groupby("participant_id")["rt_numeric"].transform(
    lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0.0
)
valid["recognition_speed"] = np.where(
    valid["rt_numeric"] <= valid["rt_median_within"], "fast", "slow"
)
valid["recognition_speed_code"] = (valid["recognition_speed"] == "fast").astype(int)

n_part = valid["participant_id"].nunique()
n_fast = (valid["recognition_speed"] == "fast").sum()
n_slow = (valid["recognition_speed"] == "slow").sum()
print(f"Participants: {n_part}")
print(f"Valid RT trials: {len(valid)}")
print(f"Fast: {n_fast}, Slow: {n_slow}")
valid[["participant_id", "trialNum", "rt_numeric", "rt_median_within", "recognition_speed"]].head(8)""")

md("""**Interpretation:** We filtered to recognized trials only. The median split is done within each participant so the fast/slow label reflects relative speed for that person, not overall RT differences between people.""")

code("""# Save behavioral table (EEG merge happens in next cell)
trials_path = ANALYSIS_DIR / "cogs138_fast_slow_trials.csv"
valid.to_csv(trials_path, index=False)
print("Saved", trials_path)""")

code("""# EEG band-power extraction (0-2 s post onset, Welch PSD)
EPOCH_TMIN, EPOCH_TMAX = 0.0, 2.0
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
EEG_OUT = ANALYSIS_DIR / "cogs138_eeg_bandpower_features.csv"
SKIP = {"sub-08"}

def get_trial_onsets(events_path):
    df = pd.read_csv(events_path, sep="\\t")
    starts = df[(df["value"].astype(str) == "1") & (df["stim_file"].astype(str) != "n/a")]
    return starts["onset"].values.astype(float)

def extract_one_subject(sub_id):
    import mne
    events_path = DS_DIR / sub_id / "eeg" / f"{sub_id}_task-songfamiliarity_events.tsv"
    cache_set = EEG_CACHE / sub_id / "eeg" / f"{sub_id}_task-songfamiliarity_eeg.set"
    local_set = DS_DIR / sub_id / "eeg" / f"{sub_id}_task-songfamiliarity_eeg.set"
    set_path = cache_set if cache_set.exists() else local_set
    if not events_path.exists() or not set_path.exists():
        return None
    try:
        if not set_path.resolve().exists():
            return None
    except OSError:
        return None
    onsets = get_trial_onsets(events_path)
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    sfreq = raw.info["sfreq"]
    events = np.column_stack([
        (onsets * sfreq).astype(int),
        np.zeros(len(onsets), dtype=int),
        np.ones(len(onsets), dtype=int),
    ])
    epochs = mne.Epochs(raw, events, event_id=1, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
                        baseline=None, preload=True, verbose=False)
    spectrum = epochs.compute_psd(method="welch", fmin=1, fmax=40, verbose=False)
    psds, freqs = spectrum.get_data(return_freqs=True)
    rows = []
    for i in range(psds.shape[0]):
        p = psds[i].mean(axis=0)
        row = {"participant_id": sub_id, "trial_index": i}
        for name, (lo, hi) in BANDS.items():
            row[name] = float(np.mean(p[(freqs >= lo) & (freqs < hi)]))
        rows.append(row)
    return pd.DataFrame(rows)

eeg_frames = []
eeg_errors = []
for sub_dir in sorted(DS_DIR.glob("sub-*/eeg")):
    sub_id = sub_dir.parent.name
    if sub_id in SKIP:
        continue
    try:
        df_sub = extract_one_subject(sub_id)
        if df_sub is not None:
            eeg_frames.append(df_sub)
    except Exception as e:
        eeg_errors.append((sub_id, str(e)))

if eeg_frames:
    eeg_feat = pd.concat(eeg_frames, ignore_index=True)
    eeg_feat.to_csv(EEG_OUT, index=False)
    valid = valid.merge(eeg_feat, on=["participant_id", "trial_index"], how="left")
    valid.to_csv(trials_path, index=False)
    print(f"EEG features: {len(eeg_feat)} trials, {eeg_feat['participant_id'].nunique()} subjects")
else:
    print("No EEG features extracted. Raw .set/.fdt may be missing (git-annex).")
    print("Download with: pip install openneuro-py && python scripts/download_and_extract_eeg.py")
    if EEG_OUT.exists():
        eeg_feat = pd.read_csv(EEG_OUT)
        if len(eeg_feat) > 0:
            valid = valid.merge(eeg_feat, on=["participant_id", "trial_index"], how="left")
            valid.to_csv(trials_path, index=False)
            print("Loaded precomputed EEG features from", EEG_OUT)

if eeg_errors:
    print("Subjects with errors:", eeg_errors[:5])""")

md("""**Interpretation:** If EEG files are on disk (or in `eeg_cache/` after OpenNeuro download), we compute delta/theta/alpha/beta power averaged across channels for each trial epoch. If extraction fails, the notebook still runs on behavioral data.""")

md("# Visualizations")

code("""# Plot 1: Fast vs slow trial counts per participant
counts = valid.groupby(["participant_id", "recognition_speed"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(counts))
w = 0.35
ax.bar(x - w/2, counts.get("fast", 0), w, label="Fast", color=PALETTE[1])
ax.bar(x + w/2, counts.get("slow", 0), w, label="Slow", color=PALETTE[3])
ax.set_xlabel("Participant")
ax.set_ylabel("Trial count")
ax.set_title("Valid fast vs. slow recognition trials per participant")
ax.set_xticks(x[::2])
ax.set_xticklabels(counts.index[::2], rotation=45, ha="right")
ax.legend()
fig.tight_layout()
p1 = VIS_DIR / "01_trial_overview_fast_slow.png"
fig.savefig(p1, dpi=150, bbox_inches="tight")
plt.show()
print("Saved", p1)""")

md("""**Interpretation:** This plot shows how many fast and slow trials each participant contributed. Counts are fairly balanced within participants by design of the median split, but the number of recognized trials still varies across people.""")

code("""# Plot 2: RT distribution with fast/slow split
fig, ax = plt.subplots(figsize=(7, 4))
for label, color in [("fast", PALETTE[1]), ("slow", PALETTE[3])]:
    ax.hist(valid[valid["recognition_speed"]==label]["rt_numeric"], bins=30, alpha=0.6,
            label=label.capitalize(), color=color, density=True)
ax.set_xlabel("Reaction time (s)")
ax.set_ylabel("Density")
ax.set_title("RT distribution: fast vs. slow (within-participant median split)")
ax.legend()
fig.tight_layout()
p2 = VIS_DIR / "02_rt_distribution_fast_slow.png"
fig.savefig(p2, dpi=150, bbox_inches="tight")
plt.show()
print("Saved", p2)""")

md("""**Interpretation:** Fast and slow groups separate by RT by definition. We use a within-participant median split because some people respond faster overall; a global RT cutoff would mix person effects with recognition speed.""")

code("""# Plot 3: EEG band power comparison
eeg_cols = ["delta", "theta", "alpha", "beta"]
if all(c in valid.columns for c in eeg_cols) and valid[eeg_cols].dropna().shape[0] >= 10:
    plot_df = valid.dropna(subset=eeg_cols)
    long = plot_df.melt(id_vars=["recognition_speed"], value_vars=eeg_cols,
                        var_name="band", value_name="power")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=long, x="band", y="power", hue="recognition_speed", ax=ax,
                errorbar="se", palette=[PALETTE[1], PALETTE[3]])
    ax.set_ylabel("Mean band power")
    ax.set_title("EEG band power (0-2 s post-onset): fast vs. slow")
    fig.tight_layout()
    p3 = VIS_DIR / "03_eeg_bandpower_fast_slow.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved", p3)
else:
    print("**Warning:** Not enough EEG features for Plot 3. Run EEG download script or check eeg_cache/.")""")

md("""**Interpretation:** If EEG data are available, we compare average band power between fast and slow trials. Small or overlapping differences would suggest weak separability in these simple features.""")

md("# Modeling")

code("""from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import seaborn as sns

feature_cols = ["delta", "theta", "alpha", "beta"]
model_results = {}

if all(c in valid.columns for c in feature_cols):
    model_df = valid.dropna(subset=feature_cols + ["recognition_speed_code"]).copy()
    if len(model_df) >= 50 and model_df["participant_id"].nunique() >= 3:
        X = model_df[feature_cols].values
        y = model_df["recognition_speed_code"].values
        groups = model_df["participant_id"].values
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        models = {
            "LogisticRegression": Pipeline([("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=42))]),
            "LDA": Pipeline([("scaler", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis())]),
            "DummyClassifier": DummyClassifier(strategy="stratified", random_state=42),
        }
        for name, pipe in models.items():
            scores = cross_validate(pipe, X, y, groups=groups, cv=cv,
                scoring=["accuracy", "balanced_accuracy", "f1", "roc_auc"])
            model_results[name] = {
                "accuracy": scores["test_accuracy"].mean(),
                "balanced_accuracy": scores["test_balanced_accuracy"].mean(),
                "f1": scores["test_f1"].mean(),
                "roc_auc": scores["test_roc_auc"].mean(),
            }
        res_df = pd.DataFrame(model_results).T
        print(res_df.round(3))
        print(f"\\nTrials used: {len(model_df)}, participants: {model_df['participant_id'].nunique()}")
        # Plot 4: model comparison
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(res_df.index, res_df["balanced_accuracy"], color=[PALETTE[0], PALETTE[2], PALETTE[3]])
        ax.axhline(0.5, color="gray", ls="--", label="Chance")
        ax.set_ylabel("Balanced accuracy")
        ax.set_title("Classifier vs. dummy (participant-grouped CV)")
        ax.set_ylim(0, 1)
        fig.tight_layout()
        p4 = VIS_DIR / "04_model_balanced_accuracy.png"
        fig.savefig(p4, dpi=150, bbox_inches="tight")
        plt.show()
    else:
        print("Not enough EEG trials for modeling:", len(model_df))
else:
    print("EEG features missing — classifier could not be run.")""")

md("""**Interpretation:** We use **balanced accuracy** as the main metric because fast/slow counts may not be perfectly equal in held-out folds. Performance near 0.5 (dummy baseline) means the EEG features did not generalize well across participants. Modest gains above dummy would weakly support the hypothesis.""")

code("""# Optional Plot 5: confusion matrix (if model ran)
if model_results and "LogisticRegression" in model_results:
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    train_idx, test_idx = list(gkf.split(X, y, groups))[-1]
    pipe = models["LogisticRegression"]
    pipe.fit(X[train_idx], y[train_idx])
    y_pred = pipe.predict(X[test_idx])
    cm = confusion_matrix(y[test_idx], y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Fast", "Slow"], yticklabels=["Fast", "Slow"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    p5 = VIS_DIR / "05_confusion_matrix.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved", p5)""")

md("""# Results Summary

""" + read_metrics_snippet())

md("""# Discussion and Limitations

**Does this answer the research question?** We tested whether early EEG band power predicts fast vs. slow familiar-song recognition using participant-grouped cross-validation. If model balanced accuracy stayed near the dummy baseline, the answer is mostly **no** with these features—any signal is weak at best.

**Limitations:**
- EEG is noisy and affected by artifacts we did not fully clean
- Sample size is modest (~29 participants)
- Simple band-power features may miss temporal patterns CSP or EEGNet could capture
- Median split turns continuous RT into two categories
- Not all subjects may have had raw EEG available without downloading large `.fdt` files

**Future work:** EEGNet, better artifact rejection, later time windows, regression on continuous RT instead of classification, and CSP+LDA on epoched data.""")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9.0"},
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, indent=1))
print("Wrote", OUT)
