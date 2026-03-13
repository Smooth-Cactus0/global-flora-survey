# Global Flora Survey — Synthetic Dataset & Notebook Series Design

**Date:** 2026-03-13
**Status:** Approved

## Overview

A 5-notebook Kaggle series built on a custom synthetic botanical dataset (~30K samples, 25 features, 15 species). The dataset is engineered with realistic missing data patterns (MCAR, MAR, MNAR) to showcase the full ML lifecycle: EDA → Data Engineering → Clustering → Classification → Tuning & Ensembling.

**Narrative voice:** Field researcher / botanist analyzing survey data from a multi-year global biodiversity study.

---

## 1. Species Design

15 species across 5 plant families with intentional class imbalance:

| Tier | Species | Samples | Rationale |
|------|---------|---------|-----------|
| **Common** (4) | Meadow Buttercup, Common Daisy, Wild Clover, Dandelion | 2,500–3,500 each | Abundant field survey finds |
| **Moderate** (6) | Alpine Gentian, Marsh Orchid, Woodland Bluebell, Prairie Coneflower, Coastal Thrift, Forest Violet | 1,200–2,000 each | Habitat-specific, moderate encounters |
| **Rare** (5) | Ghost Orchid, Snow Lotus, Fire Lily, Venus Flytrap, Titan Arum | 300–600 each | Genuinely rare, drives class imbalance |

**Total:** ~30,000 samples. Imbalance ratio (common:rare ≈ 7:1).

Species within the same family share morphological traits to create natural clustering structure — unsupervised methods should partially recover family-level groupings.

---

## 2. Feature Design (25 features)

### Morphological measurements (continuous, 8 features)
- `stem_height_cm` — primary size indicator
- `stem_diameter_mm` — stem thickness
- `petal_length_mm` — classic taxonomic discriminator
- `petal_width_mm` — petal shape descriptor
- `leaf_length_cm` — foliage size
- `leaf_width_cm` — foliage breadth
- `sepal_length_mm` — for flowering plants with visible sepals
- `sepal_width_mm` — sepal shape

### Count features (discrete, 3 features)
- `petal_count` — integer, varies by species (5 for buttercups, 6 for lilies, etc.)
- `leaf_count` — number of leaves on sampled specimen
- `flower_cluster_size` — flowers per inflorescence (1 for solitary, 20+ for clusters)

### Categorical features (6 features)
- `flower_color` — white, yellow, blue, purple, red, pink, orange
- `leaf_shape` — ovate, lanceolate, lobed, linear, palmate, cordate
- `habitat` — temperate_forest, tropical, grassland, wetland, alpine, coastal
- `soil_type` — clay, sandy, loamy, peaty, chalky, silty
- `growth_form` — herb, shrub, vine, rosette, bulbous
- `symmetry` — radial, bilateral

### Temporal & environmental (continuous, 4 features)
- `flowering_month` — peak flowering (1–12, cyclical)
- `elevation_m` — collection altitude (0–4,500m)
- `annual_rainfall_mm` — site rainfall (200–3,000mm)
- `avg_temperature_c` — site mean temperature (-5 to 30°C)

### Derived / survey metadata (4 features)
- `fragrance_intensity` — 0 (none) to 5 (strong), subjective field rating
- `uv_reflectance_index` — 0.0–1.0, measured with UV sensor
- `pollinator_type` — bee, butterfly, moth, bird, wind, self (categorical)
- `specimen_age_days` — days since collection when measured

### Target
- `species` — 15 classes (multi-class classification)

**Summary:** 12 continuous, 4 discrete/ordinal, 8 categorical + target.

---

## 3. Missing Data Engineering

### MCAR — Missing Completely At Random (5 features, ~5–8% each)
- `stem_diameter_mm` — caliper battery died randomly
- `leaf_width_cm` — occasional measurement oversight
- `sepal_length_mm` — some researchers skipped sepal measurements
- `sepal_width_mm` — same as above
- `specimen_age_days` — collection date not always recorded

### MAR — Missing At Random (3 features, ~10–20% each)
- `flower_color` — more likely missing when `habitat == alpine` or `flowering_month` is winter (dormant season)
- `soil_type` — more likely missing when `elevation_m > 3000` (rocky terrain)
- `uv_reflectance_index` — more likely missing when `habitat == tropical` (UV sensor humidity malfunction)

### MNAR — Missing Not At Random (2 features, ~12–18% each)
- `fragrance_intensity` — missing when true value is 0 (researchers skip "no scent")
- `petal_count` — missing for species with very high counts (50+ tiny petals, too tedious)

**Overall:** ~8–15% missing across the dataset. 10 of 25 features affected.

---

## 4. Notebook Series

### NB1 — Exploratory Data Analysis & Visualization
- Botanist narrative opening: "You've received survey data from a 3-year global biodiversity study"
- Dataset overview: shape, dtypes, species distribution (bar chart showing imbalance)
- Missing data heatmap (missingno) — first hint that missingness isn't random
- Morphological distributions by species (violin plots, ridge plots)
- Categorical feature breakdowns (stacked bars, mosaic plots)
- Correlation heatmap + pairplots colored by species family
- Geographic/environmental analysis (elevation vs. rainfall scatter, colored by habitat)
- Close: "The data is messy — let's fix that next"

### NB2 — Data Cleaning & Feature Engineering
- Diagnose the three missingness types (Little's MCAR test, conditional missingness plots)
- 4 imputation strategies: mean/median (MCAR), KNN (MAR), iterative imputer (MAR), indicator + model-based (MNAR)
- Before/after distribution plots for each strategy
- Feature engineering: petal aspect ratio, leaf-to-stem ratio, size PCA score, cyclical encoding for flowering_month (sin/cos), one-hot vs. ordinal vs. CatBoost-native for categoricals
- Output `train_processed.csv` and `test_processed.csv`

### NB3 — Clustering & Unsupervised Analysis
- K-Means with elbow method + silhouette analysis
- DBSCAN for density-based clusters
- Hierarchical/agglomerative clustering with dendrogram
- Compare clusters vs. true species labels (adjusted Rand index, confusion heatmap)
- PCA and t-SNE/UMAP visualizations (clusters vs. species coloring)
- Discussion: "Clusters recover plant families, not individual species"

### NB4 — Classification Models
- Stratified train/test split or cross-validation
- Baselines: Logistic Regression, Random Forest
- Gradient boosters: XGBoost (one-hot), LightGBM (label encoded), CatBoost (native categoricals)
- Per-class F1, confusion matrix, macro vs. weighted metrics
- SHAP explainability: global + local (rare species focus)
- Discussion: which model handles rare species best?

### NB5 — Hyperparameter Tuning, Ensembling & Benchmarking
- Optuna tuning for top 2 models
- Ensemble methods: soft voting, rank averaging, stacking
- Final benchmark table (accuracy, macro-F1, weighted-F1, training time)
- Calibration analysis (multi-class reliability diagrams)
- Closing narrative + "try this yourself" challenges

---

## 5. Technical Decisions

### Data generation
- `generate_data.py` at project root, `RANDOM_STATE = 42`
- Each species: multivariate Gaussian for continuous features (mean + covariance)
- Categorical features: species-specific probability distributions
- Missing values injected *after* generation (clean ground truth preserved in logic)
- Outputs `data/train.csv` (~21K rows) and `data/test.csv` (~9K rows), stratified 70/30

### Target difficulty
- Best single model: ~85–90% weighted F1
- After ensembling: ~90–92% weighted F1
- Rare species: F1 ~60–70% (compelling class-imbalance story)

### Conventions
- `RANDOM_STATE = 42` everywhere
- Color palette: greens (common), blues (moderate), reds/oranges (rare)
- Each notebook opens with botanical narrative, closes with "try this yourself"
- NB2 outputs processed CSVs consumed by NB3–5
- CatBoost native categoricals vs. XGBoost/LightGBM encoding — explicitly compared

### File structure
```
synthetic_data/
├── CLAUDE.md
├── README.md
├── generate_data.py
├── docs/plans/
│   └── 2026-03-13-botanical-survey-design.md
├── data/
│   ├── train.csv
│   └── test.csv
└── notebooks/
    ├── nb1_eda.ipynb
    ├── nb2_feature_engineering.ipynb
    ├── nb3_clustering.ipynb
    ├── nb4_classification.ipynb
    └── nb5_tuning_ensembling.ipynb
```
