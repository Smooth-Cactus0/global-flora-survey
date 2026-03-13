# Global Flora Survey — 5-Notebook Kaggle Series

> *30,000 field records. Fifteen species. One end-to-end botanical ML pipeline.*

[![Kaggle](https://img.shields.io/badge/Kaggle-Notebooks-20BEFF?logo=kaggle)](https://www.kaggle.com/alexycactus)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-✓-9b59b6)](https://lightgbm.readthedocs.io)
[![CatBoost](https://img.shields.io/badge/CatBoost-✓-2ecc71)](https://catboost.ai)
[![Optuna](https://img.shields.io/badge/Optuna-TPE-blue)](https://optuna.org)

---

## The Series

| # | Notebook | Key topics |
|---|----------|------------|
| 1 | [Exploratory Data Analysis](https://www.kaggle.com/code/alexycactus/notebook-01-eda) | Species distribution, missing data audit, t-SNE/PCA, flowering seasonality |
| 2 | [Feature Engineering](https://www.kaggle.com/code/alexycactus/notebook-02-feature-engineering) | MCAR/MAR/MNAR imputation, morphological ratios, cyclical encoding, OHE |
| 3 | [Clustering](https://www.kaggle.com/code/alexycactus/notebook-03-clustering) | K-Means elbow + silhouette, DBSCAN, Ward dendrogram on species centroids |
| 4 | [Classification](https://www.kaggle.com/code/alexycactus/notebook-04-classification) | 5 models compared, SHAP global + per-species, CatBoost native categoricals |
| 5 | [Tuning & Ensembling](https://www.kaggle.com/code/alexycactus/notebook-05-tuning-ensembling) | Optuna TPE, soft voting, rank averaging, stacking, calibration curves |

---

## The Dataset

A synthetic 3-year global biodiversity survey built specifically to teach realistic ML challenges:

- **30,000 samples** — 20,755 train / 8,895 test
- **25 features** — morphological measurements, ecological context, sensor-derived values
- **15 species** across 5 plant families with a **13:1 class imbalance** (common vs. rare)
- **Engineered missingness** across three mechanisms:

| Type | Features | Why it's missing in the field |
|------|----------|-------------------------------|
| MCAR | 5 features | Random equipment failures, lost samples |
| MAR | 3 features | Measurement skipped based on habitat (alpine soil, UV sensor) |
| MNAR | 2 features | Composite flowers too dense to count; scentless species not rated |

The synthetic origin makes every pattern interpretable — ideal for learning imputation strategies before applying them to messy real-world data.

---

## Results

### Classification (NB4 — default models, 5-fold CV)

| Model | Accuracy | Macro F1 | Train time |
|-------|----------|----------|-----------|
| CatBoost | 0.9996 | 0.9997 | 280 s |
| Random Forest | 0.9994 | 0.9996 | 3.2 s |
| Logistic Regression | 0.9993 | 0.9994 | 4.7 s |
| XGBoost | 0.9991 | 0.9991 | 9.3 s |
| LightGBM | 0.9990 | 0.9989 | 4.2 s |

> High scores are expected on synthetic data — the pedagogical value is in the *pipeline*, not the ceiling.

### Ensembling (NB5 — tuned models)

| Method | Macro F1 | Weighted F1 |
|--------|----------|-------------|
| Soft Voting (LGB + CB + XGB) | 0.9995 | 0.9993 |
| Rank Averaging | 0.8810 | 0.9331 |
| Stacking (LR meta-learner, OOF) | **0.9996** | **0.9994** |

### Clustering (NB3)

| Method | ARI (k=15) | Notes |
|--------|-----------|-------|
| K-Means | ~0.95 | Elbow at k=5 (family level), silhouette peaks k=15 (species level) |
| DBSCAN | — | Identifies dense species cores; rare species as outliers |
| Hierarchical | — | Ward dendrogram recovers all 5 plant families |

---

## Notebook Chaining

Notebooks are designed to chain on Kaggle — NB3/4/5 consume the outputs of NB2:

```
Dataset (train.csv, test.csv)
    └─► NB1 EDA             [reads raw CSVs]
    └─► NB2 Feature Eng     [reads raw → writes train/test_processed.csv]
              └─► NB3 Clustering      [reads NB2 output]
              └─► NB4 Classification  [reads NB2 output]
              └─► NB5 Tuning & Ens.   [reads NB2 output]
```

---

## What makes this series different

- **Botanical framing throughout** — every imputation choice and metric explained in ecological terms
- **Three missing data regimes** — MCAR, MAR, MNAR each require a different strategy, demonstrated side-by-side
- **SHAP at two levels** — global feature importance and per-species waterfall plots for rare species
- **Ensemble diversity** — soft voting vs. rank averaging vs. stacking, with explicit trade-off analysis
- **Cyclical month encoding** — sin/cos features so December and January are adjacent, not 11 months apart

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data & Features | pandas, numpy, scikit-learn (KNNImputer, IterativeImputer) |
| Models | LightGBM, CatBoost, XGBoost, RandomForest, LogisticRegression |
| Clustering | scikit-learn KMeans, DBSCAN, AgglomerativeClustering |
| Explainability | SHAP TreeExplainer |
| Tuning | Optuna (TPE sampler, 30 trials each) |
| Visualisation | matplotlib, seaborn |

---

## About

Built by **Alexy Louis** as a teaching-focused Kaggle notebook series exploring the full ML workflow on a clean, botanically-grounded synthetic dataset.

[Kaggle](https://www.kaggle.com/alexycactus) · [GitHub](https://github.com/Smooth-Cactus0)
