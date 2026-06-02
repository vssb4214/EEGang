# EEGang — COGS 138 Final Project Slides

## Slide 1: Question + Motivation
- **Can EEG predict fast vs. slow familiar song recognition?**
- Brain must match melody to memory — speed varies
- EEG captures timing of neural responses
- Group: **EEGang** (Aries, Ryan, Suraj)

## Slide 2: Dataset + Preprocessing
- OpenNeuro **ds005876** — Song Familiarity EEG
- Button press when song feels familiar + reaction time
- Only **recognized trials with valid RT**
- ~29 participants, ~1000+ valid trials

## Slide 3: RT Fast/Slow Split
- **Within-participant median split** on RT
- Fast = at or below person's median; Slow = above
- Controls for people who are always fast/slow
- Plot: RT distribution + per-participant trial counts

## Slide 4: EEG Features + Model
- First **2 seconds** after song onset
- Band power: delta, theta, alpha, beta
- **Logistic regression** + participant-grouped CV
- Compare to **dummy** baseline

## Slide 5: Results + Limitations
- Balanced accuracy: report actual notebook value
- Near chance → weak prediction with simple features
- Limits: noise, sample size, binary labels
- Future: EEGNet, better preprocessing, RT regression
