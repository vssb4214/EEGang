# 2-Minute Presentation Script — EEGang (COGS 138)

**Total target: ~2 minutes**

---

## Intro + research question (~15 sec)

**[Slide: Question + Motivation]**

Hi, we're **EEGang** — Aries, Ryan, and Suraj. Our question is: **Can EEG recorded during music listening predict whether someone will recognize a familiar song quickly or slowly?** We used the OpenNeuro Song Familiarity dataset.

---

## Dataset (~20 sec)

**[Slide: Dataset + Preprocessing]**

Participants heard short melodies and pressed a button when a song felt familiar. We have EEG recordings and behavioral reaction times. We focused on trials where they actually recognized the song and had a valid RT — not guesses or misses.

---

## Preprocessing + labels (~25 sec)

**[Slide: RT Fast/Slow Split]**

**Show Plot 2:** `visuals/cogs138_final/02_rt_distribution_fast_slow.png`

Some people are just faster overall. So we labeled trials **fast** or **slow** using each person's **own median RT** — faster than their median is fast, slower is slow. That way the label means relative speed for that person.

**Show Plot 1:** `visuals/cogs138_final/01_trial_overview_fast_slow.png`

We ended up with recognized trials split fairly evenly into fast and slow across participants.

---

## Results + EEG features (~35 sec)

**[Slide: EEG Features + Model]**

**Show Plot 3:** `visuals/cogs138_final/03_eeg_bandpower_fast_slow.png` *(if available)*

We pulled simple EEG features from the **first two seconds** after song onset — delta, theta, alpha, and beta band power. Fast and slow trials did not look dramatically different in these averages.

**Show Plot 4:** `visuals/cogs138_final/04_model_balanced_accuracy.png` *(if available)*

We trained logistic regression on those features with **cross-validation grouped by participant**, and compared to a dummy classifier. **Balanced accuracy** was our main metric.

---

## Model result (~15 sec)

Our classifier was only **slightly above** the dummy baseline — or near chance — so early band power alone does not strongly predict recognition speed. That fits our hypothesis that any signal would be modest.

---

## Limitations + conclusion (~10 sec)

**[Slide: Results + Limitations]**

EEG is noisy, our features were simple, and we turned RT into two categories. Future work could use EEGNet or predict continuous RT. **Bottom line:** with this pipeline, EEG gives at best weak evidence for fast vs. slow recognition. Thanks!
