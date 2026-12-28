# Network Traffic Classification & Cyber Attack Detection

Multi-class classification of network traffic flows and detection of cyber attacks
using the **CICIDS2017** dataset — final-year B.Sc. project in Data Science at
Afeka Tel Aviv Academic College of Engineering.

**Authors:** Shaked Israel & Maya Danieli
**Supervisor:** Sharon Yalov-Handzel

> **Status (December 2026): work in progress.** Data cleaning, feature selection
> and exploratory analysis are complete. Model training and evaluation are the
> next phase, planned for the second semester.

## Problem

Intrusion detection systems must tell benign traffic apart from many different
attack types, under extreme class imbalance: benign traffic is 83.105% of all
records (2,094,218 of 2,519,959), while the rarest attack class (Heartbleed)
has only 11 records — an imbalance ratio of roughly 1:190,000. We keep all
**15 classes** (BENIGN + 14 attack types) separate instead of merging attack
families, to preserve full operational granularity.

![Class distribution](assets/eda_fig1_class_distribution.png)

## Dataset

[CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) — Canadian Institute
for Cybersecurity, University of New Brunswick. 3,119,345 network flow records
with 84 features, collected over five working days. The data itself is not
included in this repository; download it from the source above and place the
CSV files in `data/raw/`.

## Pipeline so far

1. **Merge** (`src/data_merge.py`) — combines the eight daily CSV files into a
   single Parquet file.
2. **Data cleaning** (`notebooks/01_data_cleaning.ipynb`) — removes 291,469
   records with missing or infinite values and 306,915 duplicates, leaving
   **2,520,961 valid records**, without losing any class.
3. **Feature selection, 84 → 32 features**
   (`notebooks/02_feature_selection_train_only.ipynb`), in two stages:
   - Removed 18 identifiers, environment-dependent and zero-variance features
     to prevent data leakage, leaving 66 features.
   - Froze a stratified 70/15/15 train/validation/test split, then removed 34
     more features **inside the training set only**, using dominance checks,
     Spearman correlation analysis and Random Forest importance on a
     150,000-record stratified sample from train. This prevents leakage from
     validation and test into feature selection.
   - The reduction created 1,002 full duplicate records (all BENIGN), which
     were removed. Final dataset: **2,519,959 records × 33 columns**
     (32 features + label), a 61.9% dimensionality reduction. No pair of
     selected features has Spearman correlation above 0.9.
4. **Exploratory data analysis** (`notebooks/03_eda.ipynb`) — class distribution
   and imbalance, descriptive statistics, feature separability across classes,
   and a Spearman correlation matrix over the 32 selected features. Features are
   highly skewed with long tails, so scaling will be essential, especially for
   neural networks.

## Planned modeling phase

- Compare tree-based models (Random Forest, XGBoost) against deep neural
  networks (PyTorch), all trained on the same frozen split.
- Handle the extreme imbalance explicitly (class weighting / resampling
  strategies, evaluated per class).
- Evaluate with **Macro F1**, per-class **Recall**, and **False Alarm Rate** —
  accuracy alone would be meaningless at this imbalance.

## Repository structure

```
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_feature_selection_train_only.ipynb
│   └── 03_eda.ipynb
├── src/
│   └── data_merge.py          # merge raw CSVs into one Parquet file
├── docs/
│   ├── semester_a_presentation.pptx
│   └── requirements_and_eda.pdf
├── data/
│   ├── raw/                   # CICIDS2017 CSVs (not tracked)
│   └── processed/             # generated Parquet files (not tracked)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python src/data_merge.py
```

Then run the notebooks in order: 01, 02, 03.
