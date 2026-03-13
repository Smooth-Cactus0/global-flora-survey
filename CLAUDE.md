# CLAUDE.md — Global Flora Survey (Synthetic Data Project)

## Project Overview

A 5-notebook Kaggle series built on a custom synthetic botanical dataset (~30K samples, 25 features, 15 species). Engineered with realistic missing data patterns (MCAR, MAR, MNAR) to showcase: EDA → Data Engineering → Clustering → Classification → Tuning & Ensembling.

## Design Document

Full spec: `docs/plans/2026-03-13-botanical-survey-design.md`

## Commands

```bash
# Generate dataset
python generate_data.py

# Run notebooks (Jupyter)
jupyter notebook notebooks/
```

## Writing Guidelines

### Persona
Expert botanist / field researcher who understands both the ecology and the ML. Teach while doing — every feature and decision has a botanical justification.

### Notebook Conventions
- **Narrative voice:** "You're a botanist analyzing survey data from a 3-year global biodiversity study"
- **Open** each notebook with a botanical narrative paragraph (not code)
- **Close** each notebook with a "Try this yourself" challenge
- **Never explain basic pandas** — assume intermediate Kaggler with Python knowledge
- **Variety in visualizations** — never use the same chart type twice in a row
- **Domain framing** — every metric, imputation choice, and model result explained in ecological terms

### Color Palette
- Common species: greens (`#27ae60`, `#2ecc71`, `#1abc9c`, `#16a085`)
- Moderate species: blues (`#2980b9`, `#3498db`, `#2c3e50`, `#1a5276`, `#5dade2`, `#85c1e9`)
- Rare species: warm tones (`#e74c3c`, `#e67e22`, `#f39c12`, `#d35400`, `#c0392b`)
- Neutral/baseline: `#95a5a6`

### Constants
- `RANDOM_STATE = 42` in all notebooks and `generate_data.py`

### Notebook Linkage
```
Raw Data (train.csv, test.csv)
    ↓
[NB1 EDA] — visualizations & insights (reads raw CSVs)
    ↓
[NB2 Feature Eng] — generates train_processed.csv, test_processed.csv
    ↓
[NB3 Clustering] — reads processed CSVs
    ↓
[NB4 Classification] — reads processed CSVs
    ↓
[NB5 Tuning & Ensembling] — reads processed CSVs
```

### Key Botanical Context (use in explanations)
- Petal count is a primary taxonomic discriminator (e.g., monocots vs. dicots)
- Sepal measurements distinguish species within the same family
- Composite flowers (daisies) have 50+ tiny petals — hard to count in the field
- Fragrance intensity is subjective and often skipped for scentless flowers
- Alpine habitats above 3,000m have thin rocky soil — soil type hard to sample
- UV reflectance matters for pollinator attraction (bees see UV patterns)
- Flowering month is cyclical — December and January are adjacent, not 11 months apart

### Missing Data Types
- **MCAR** (5 features): mean/median imputation works
- **MAR** (3 features): KNN or iterative imputer needed
- **MNAR** (2 features): indicator variable + model-based approach

### Target Difficulty
- Best single model: ~85–90% weighted F1
- Ensembled: ~90–92% weighted F1
- Rare species: F1 ~60–70% (class imbalance story)

## File Structure
```
synthetic_data/
├── CLAUDE.md
├── README.md
├── generate_data.py
├── docs/plans/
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
