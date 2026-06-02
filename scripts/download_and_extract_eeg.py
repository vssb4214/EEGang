"""
Download EEG (.set/.fdt) via openneuro-py and extract band-power features.
Uses behavioral/events from ds005876; stores raw EEG in eeg_cache/.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DS_DIR = ROOT / "ds005876"
EEG_CACHE = ROOT / "eeg_cache"
OUT_PATH = ROOT / "analysis" / "cogs138_eeg_bandpower_features.csv"

EPOCH_TMIN, EPOCH_TMAX = 0.0, 2.0
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
SKIP_SUBJECTS = {"sub-08"}


def get_trial_onset_times(events_path: Path) -> np.ndarray:
    df = pd.read_csv(events_path, sep="\t")
    trial_starts = df[
        (df["value"].astype(str) == "1") & (df["stim_file"].astype(str) != "n/a")
    ]
    return trial_starts["onset"].values.astype(float)


def ensure_eeg_on_disk(sub_id: str):
    """Download .set/.fdt into eeg_cache if missing."""
    cache_eeg = EEG_CACHE / sub_id / "eeg"
    set_path = cache_eeg / f"{sub_id}_task-songfamiliarity_eeg.set"
    fdt_path = cache_eeg / f"{sub_id}_task-songfamiliarity_eeg.fdt"
    if set_path.exists() and fdt_path.exists():
        return set_path
    try:
        from openneuro import download
    except ImportError:
        print("openneuro-py not installed")
        return None
    includes = [
        f"{sub_id}/eeg/{sub_id}_task-songfamiliarity_eeg.set",
        f"{sub_id}/eeg/{sub_id}_task-songfamiliarity_eeg.fdt",
    ]
    print(f"Downloading {sub_id}...")
    download(dataset="ds005876", target_dir=str(EEG_CACHE), include=includes)
    return set_path if set_path.exists() else None


def extract_subject(sub_id: str):
    import mne

    events_path = DS_DIR / sub_id / "eeg" / f"{sub_id}_task-songfamiliarity_events.tsv"
    cache_eeg = EEG_CACHE / sub_id / "eeg"
    set_path = cache_eeg / f"{sub_id}_task-songfamiliarity_eeg.set"
    fdt_path = cache_eeg / f"{sub_id}_task-songfamiliarity_eeg.fdt"
    if not events_path.exists():
        return None
    if not set_path.exists() or not fdt_path.exists():
        set_path = DS_DIR / sub_id / "eeg" / f"{sub_id}_task-songfamiliarity_eeg.set"
        fdt_path = DS_DIR / sub_id / "eeg" / f"{sub_id}_task-songfamiliarity_eeg.fdt"
    if not set_path.exists() or not fdt_path.exists():
        return None
    try:
        if not set_path.resolve().exists() or not fdt_path.resolve().exists():
            print(f"  {sub_id}: EEG not on disk")
            return None
        # Skip obviously incomplete downloads (< 100 MB for this dataset)
        if fdt_path.stat().st_size < 100_000_000:
            print(f"  {sub_id}: incomplete .fdt ({fdt_path.stat().st_size} bytes), skipping")
            return None
    except OSError:
        return None
    try:
        onsets_sec = get_trial_onset_times(events_path)
        if len(onsets_sec) == 0:
            return None
        raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    except Exception as e:
        print(f"  {sub_id}: load error ({e})")
        return None
    sfreq = raw.info["sfreq"]
    events = np.column_stack([
        (onsets_sec * sfreq).astype(int),
        np.zeros(len(onsets_sec), dtype=int),
        np.ones(len(onsets_sec), dtype=int),
    ])
    epochs = mne.Epochs(
        raw, events, event_id=1,
        tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
        baseline=None, preload=True, verbose=False,
    )
    if len(epochs) == 0:
        return None
    spectrum = epochs.compute_psd(method="welch", fmin=1, fmax=40, verbose=False)
    psds, freqs = spectrum.get_data(return_freqs=True)
    rows = []
    for i in range(psds.shape[0]):
        p = psds[i].mean(axis=0)
        row = {"participant_id": sub_id, "trial_index": i}
        for band_name, (lo, hi) in BANDS.items():
            mask = (freqs >= lo) & (freqs < hi)
            row[band_name] = float(np.mean(p[mask]))
        rows.append(row)
    print(f"  {sub_id}: {len(rows)} trials")
    return pd.DataFrame(rows)


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    subject_ids = sorted(
        d.parent.name for d in DS_DIR.glob("sub-*/eeg")
        if d.parent.name not in SKIP_SUBJECTS
    )
    all_dfs = []
    for sub_id in subject_ids:
        try:
            df = extract_subject(sub_id)
            if df is not None:
                all_dfs.append(df)
        except Exception as e:
            print(f"  {sub_id}: failed ({e})")
    if not all_dfs:
        pd.DataFrame(columns=["participant_id", "trial_index"] + list(BANDS.keys())).to_csv(
            OUT_PATH, index=False
        )
        print("No EEG features extracted.")
        return
    eeg = pd.concat(all_dfs, ignore_index=True)
    eeg.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(eeg)} rows, {eeg['participant_id'].nunique()} subjects -> {OUT_PATH}")


if __name__ == "__main__":
    main()
