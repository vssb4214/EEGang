# 8-Minute Backup Presentation Outline — EEGang

## 1. Introduction (~1 min)
- Team: Aries Cole, Ryan Van Bruinisse, Suraj Bendi — **EEGang**
- Course: COGS 138 / Neural Data Science final project
- Research question: Can EEG during music listening predict fast vs. slow familiar song recognition?

## 2. Background (~1.5 min)
- Familiar song recognition = auditory processing + memory retrieval
- EEG: high temporal resolution
- Prior work: PLOS ONE / Kostic & Cleary; OpenNeuro ds005876
- ML on EEG: CSP+LDA, EEGNet (cite PubMed link)
- **Our twist:** predict recognition **speed**, not familiar vs. unfamiliar

## 3. Dataset (~1 min)
- OpenNeuro `ds005876` — Song Familiarity
- ~29 participants, melody trials, button press when familiar
- Behavioral: `responded`, `rt`
- EEG: continuous recordings, events for trial onsets

## 4. Preprocessing (~1.5 min)
- Filter: `responded == 1` and valid RT only
- Within-participant median split → `recognition_speed` fast/slow
- Why median split? Control for individual RT baselines
- **Plot 1:** trial counts per participant (`01_trial_overview_fast_slow.png`)
- **Plot 2:** RT histograms (`02_rt_distribution_fast_slow.png`)
- Save: `analysis/cogs138_fast_slow_trials.csv`

## 5. EEG features (~1 min)
- Epoch 0–2 s after song onset
- Welch PSD → delta, theta, alpha, beta (channel-averaged)
- Note: raw `.fdt` files may require OpenNeuro download
- **Plot 3:** band power by speed (`03_eeg_bandpower_fast_slow.png`)

## 6. Model (~1.5 min)
- Features: band power only
- Pipeline: StandardScaler + LogisticRegression (also LDA)
- **StratifiedGroupKFold** by `participant_id` — no leakage across subjects
- DummyClassifier baseline
- Metrics: accuracy, **balanced accuracy**, F1, ROC-AUC
- **Plot 4:** model comparison (`04_model_balanced_accuracy.png`)
- **Plot 5:** confusion matrix (`05_confusion_matrix.png`)

## 7. Results interpretation (~0.5 min)
- Report actual balanced accuracy from notebook output
- Above 0.5 but close to dummy → weak signal
- Does not strongly support strong decoding

## 8. Limitations & conclusion (~0.5 min)
- Noisy EEG, modest N, simple features, binary RT split
- Future: EEGNet, artifact cleaning, continuous RT regression
- Answer: mostly inconclusive / weak with current approach
