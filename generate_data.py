"""
Global Flora Survey — Synthetic Dataset Generator
===================================================
Generates ~29K botanical survey samples with 25 features and 15 species.
Three types of engineered missing data: MCAR, MAR, MNAR.

Usage:
    python generate_data.py

Outputs:
    data/train.csv  (~20K rows, 70%)
    data/test.csv   (~9K rows, 30%)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MORPHOLOGICAL CORRELATION MATRIX
# ═══════════════════════════════════════════════════════════════════════════════
# Feature order: stem_height, stem_diameter, petal_length, petal_width,
#                leaf_length, leaf_width, sepal_length, sepal_width

MORPHO_FEATURES = [
    'stem_height_cm', 'stem_diameter_mm', 'petal_length_mm', 'petal_width_mm',
    'leaf_length_cm', 'leaf_width_cm', 'sepal_length_mm', 'sepal_width_mm',
]

MORPHO_CORR = np.array([
    [1.00, 0.70, 0.30, 0.25, 0.40, 0.35, 0.20, 0.15],  # stem_height
    [0.70, 1.00, 0.25, 0.20, 0.35, 0.30, 0.15, 0.10],  # stem_diameter
    [0.30, 0.25, 1.00, 0.65, 0.15, 0.10, 0.50, 0.40],  # petal_length
    [0.25, 0.20, 0.65, 1.00, 0.10, 0.05, 0.40, 0.55],  # petal_width
    [0.40, 0.35, 0.15, 0.10, 1.00, 0.60, 0.10, 0.05],  # leaf_length
    [0.35, 0.30, 0.10, 0.05, 0.60, 1.00, 0.05, 0.00],  # leaf_width
    [0.20, 0.15, 0.50, 0.40, 0.10, 0.05, 1.00, 0.65],  # sepal_length
    [0.15, 0.10, 0.40, 0.55, 0.05, 0.00, 0.65, 1.00],  # sepal_width
])

# Environmental correlation: elevation ↔ rainfall ↔ temperature
ENV_CORR = np.array([
    [1.00, -0.20, -0.70],  # elevation
    [-0.20, 1.00,  0.30],  # rainfall
    [-0.70, 0.30,  1.00],  # temperature
])


# ═══════════════════════════════════════════════════════════════════════════════
# HABITAT → ENVIRONMENTAL PROFILES
# ═══════════════════════════════════════════════════════════════════════════════

HABITAT_ENV = {
    #                       elevation (m)     rainfall (mm)     temperature (°C)
    'alpine':           {'elevation_m': (3200, 500), 'annual_rainfall_mm': (800, 200),  'avg_temperature_c': (-2, 4)},
    'temperate_forest': {'elevation_m': (400, 200),  'annual_rainfall_mm': (900, 200),  'avg_temperature_c': (12, 4)},
    'tropical':         {'elevation_m': (200, 150),  'annual_rainfall_mm': (2200, 400), 'avg_temperature_c': (26, 3)},
    'grassland':        {'elevation_m': (300, 200),  'annual_rainfall_mm': (700, 200),  'avg_temperature_c': (15, 5)},
    'wetland':          {'elevation_m': (50, 30),    'annual_rainfall_mm': (1200, 300), 'avg_temperature_c': (18, 5)},
    'coastal':          {'elevation_m': (20, 15),    'annual_rainfall_mm': (600, 150),  'avg_temperature_c': (16, 4)},
}

HABITAT_SOIL = {
    'alpine':           {'chalky': 0.40, 'sandy': 0.30, 'loamy': 0.20, 'clay': 0.10},
    'temperate_forest': {'loamy': 0.50, 'clay': 0.20, 'silty': 0.20, 'sandy': 0.10},
    'tropical':         {'clay': 0.30, 'loamy': 0.30, 'silty': 0.20, 'peaty': 0.10, 'sandy': 0.10},
    'grassland':        {'loamy': 0.40, 'clay': 0.30, 'sandy': 0.20, 'silty': 0.10},
    'wetland':          {'peaty': 0.50, 'silty': 0.30, 'clay': 0.15, 'loamy': 0.05},
    'coastal':          {'sandy': 0.60, 'chalky': 0.20, 'loamy': 0.10, 'silty': 0.10},
}

# Family mapping (not included in dataset — revealed in NB3 for clustering analysis)
FAMILY_MAP = {
    'Asteraceae':        ['Common Daisy', 'Dandelion', 'Prairie Coneflower', 'Snow Lotus'],
    'Orchidaceae':       ['Marsh Orchid', 'Ghost Orchid'],
    'Ranunculaceae':     ['Meadow Buttercup', 'Alpine Gentian', 'Forest Violet'],
    'Mixed Herbs':       ['Wild Clover', 'Coastal Thrift', 'Woodland Bluebell'],
    'Tropical Exotics':  ['Fire Lily', 'Venus Flytrap', 'Titan Arum'],
}


# ═══════════════════════════════════════════════════════════════════════════════
# SPECIES CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
# Each species defines:
#   - tier, n_samples
#   - morpho_means / morpho_stds  (8 morphological features)
#   - petal_count, leaf_count, cluster_size  (count features: mean, std)
#   - flowering_month  (mean, std — wrapped cyclically 1–12)
#   - fragrance  (mean, std — clipped 0–5)
#   - uv_reflectance  (mean, std — clipped 0–1)
#   - specimen_age  (mean, std — clipped 1–90)
#   - flower_color, leaf_shape, habitat, growth_form, symmetry, pollinator
#     (categorical distributions as {value: probability})

SPECIES = {
    # ─── COMMON TIER (4 species, 2500–4500 samples each) ─────────────────

    'Meadow Buttercup': {
        'tier': 'common',
        'n_samples': 4500,
        #              stem_h  stem_d  pet_l  pet_w  leaf_l  leaf_w  sep_l  sep_w
        'morpho_means': [25,    3.0,    12,    8,     6,      5,      6,     4],
        'morpho_stds':  [5,     0.6,    2,     1.5,   1.5,    1.2,    1.2,   0.8],
        'petal_count':   (5, 0.5),
        'leaf_count':    (5, 2),
        'cluster_size':  (2, 1),
        'flowering_month': (5, 1.5),
        'fragrance':     (1.0, 0.8),
        'uv_reflectance': (0.7, 0.1),
        'specimen_age':  (12, 6),
        'flower_color':  {'yellow': 0.90, 'white': 0.05, 'orange': 0.05},
        'leaf_shape':    {'palmate': 0.85, 'lobed': 0.15},
        'habitat':       {'grassland': 0.75, 'temperate_forest': 0.15, 'wetland': 0.10},
        'growth_form':   {'herb': 0.95, 'rosette': 0.05},
        'symmetry':      {'radial': 0.95, 'bilateral': 0.05},
        'pollinator':    {'bee': 0.50, 'butterfly': 0.30, 'self': 0.15, 'wind': 0.05},
    },

    'Common Daisy': {
        'tier': 'common',
        'n_samples': 4000,
        'morpho_means': [12,    2.0,    8,     2,     4,      2,      4,     3],
        'morpho_stds':  [3,     0.4,    1.5,   0.5,   1,      0.5,    0.8,   0.6],
        'petal_count':   (34, 5),
        'leaf_count':    (8, 3),
        'cluster_size':  (1, 0.3),
        'flowering_month': (6, 2),
        'fragrance':     (0.5, 0.5),
        'uv_reflectance': (0.5, 0.15),
        'specimen_age':  (12, 6),
        'flower_color':  {'white': 0.70, 'pink': 0.25, 'yellow': 0.05},
        'leaf_shape':    {'ovate': 0.70, 'lanceolate': 0.30},
        'habitat':       {'grassland': 0.80, 'coastal': 0.10, 'temperate_forest': 0.10},
        'growth_form':   {'herb': 0.90, 'rosette': 0.10},
        'symmetry':      {'radial': 0.95, 'bilateral': 0.05},
        'pollinator':    {'bee': 0.50, 'butterfly': 0.30, 'self': 0.15, 'wind': 0.05},
    },

    'Wild Clover': {
        'tier': 'common',
        'n_samples': 3800,
        'morpho_means': [20,    2.5,    7,     3,     3,      2,      5,     3],
        'morpho_stds':  [4,     0.5,    1.2,   0.6,   0.8,    0.5,    1,     0.6],
        'petal_count':   (60, 10),
        'leaf_count':    (3, 1),
        'cluster_size':  (1, 0.3),
        'flowering_month': (6, 1.5),
        'fragrance':     (2.0, 1.0),
        'uv_reflectance': (0.3, 0.1),
        'specimen_age':  (12, 6),
        'flower_color':  {'pink': 0.60, 'white': 0.35, 'purple': 0.05},
        'leaf_shape':    {'ovate': 0.90, 'cordate': 0.10},
        'habitat':       {'grassland': 0.80, 'temperate_forest': 0.15, 'coastal': 0.05},
        'growth_form':   {'herb': 0.95, 'vine': 0.05},
        'symmetry':      {'radial': 0.85, 'bilateral': 0.15},
        'pollinator':    {'bee': 0.70, 'butterfly': 0.20, 'self': 0.10},
    },

    'Dandelion': {
        'tier': 'common',
        'n_samples': 3700,
        'morpho_means': [15,    3.0,    10,    2,     12,     4,      8,     4],
        'morpho_stds':  [4,     0.6,    2,     0.5,   3,      1.2,    1.5,   0.8],
        'petal_count':   (100, 15),
        'leaf_count':    (8, 3),
        'cluster_size':  (1, 0.3),
        'flowering_month': (4, 2),
        'fragrance':     (0.3, 0.3),
        'uv_reflectance': (0.6, 0.12),
        'specimen_age':  (12, 6),
        'flower_color':  {'yellow': 0.95, 'orange': 0.05},
        'leaf_shape':    {'lobed': 0.90, 'lanceolate': 0.10},
        'habitat':       {'grassland': 0.60, 'temperate_forest': 0.20, 'coastal': 0.10, 'wetland': 0.10},
        'growth_form':   {'rosette': 0.80, 'herb': 0.20},
        'symmetry':      {'radial': 0.95, 'bilateral': 0.05},
        'pollinator':    {'bee': 0.40, 'self': 0.30, 'butterfly': 0.20, 'wind': 0.10},
    },

    # ─── MODERATE TIER (6 species, 1400–2300 samples each) ───────────────

    'Alpine Gentian': {
        'tier': 'moderate',
        'n_samples': 2300,
        'morpho_means': [15,    2.0,    18,    10,    3,      1.5,    12,    5],
        'morpho_stds':  [3,     0.4,    3,     2,     0.8,    0.4,    2,     1],
        'petal_count':   (5, 0.5),
        'leaf_count':    (6, 2),
        'cluster_size':  (1, 0.3),
        'flowering_month': (7, 1),
        'fragrance':     (1.0, 0.8),
        'uv_reflectance': (0.4, 0.1),
        'specimen_age':  (20, 10),
        'flower_color':  {'blue': 0.75, 'purple': 0.20, 'white': 0.05},
        'leaf_shape':    {'lanceolate': 0.80, 'ovate': 0.20},
        'habitat':       {'alpine': 0.80, 'grassland': 0.15, 'temperate_forest': 0.05},
        'growth_form':   {'herb': 0.90, 'rosette': 0.10},
        'symmetry':      {'radial': 0.90, 'bilateral': 0.10},
        'pollinator':    {'bee': 0.60, 'butterfly': 0.30, 'moth': 0.10},
    },

    'Marsh Orchid': {
        'tier': 'moderate',
        'n_samples': 2100,
        'morpho_means': [40,    5.0,    15,    8,     10,     3,      12,    6],
        'morpho_stds':  [8,     1.0,    3,     1.5,   2,      0.8,    2,     1.2],
        'petal_count':   (5, 0.5),
        'leaf_count':    (5, 2),
        'cluster_size':  (15, 5),
        'flowering_month': (6, 1),
        'fragrance':     (3.0, 1.0),
        'uv_reflectance': (0.6, 0.12),
        'specimen_age':  (14, 7),
        'flower_color':  {'purple': 0.50, 'pink': 0.35, 'white': 0.15},
        'leaf_shape':    {'lanceolate': 0.75, 'linear': 0.25},
        'habitat':       {'wetland': 0.70, 'temperate_forest': 0.20, 'grassland': 0.10},
        'growth_form':   {'herb': 0.90, 'bulbous': 0.10},
        'symmetry':      {'bilateral': 0.92, 'radial': 0.08},
        'pollinator':    {'moth': 0.40, 'butterfly': 0.30, 'bee': 0.30},
    },

    'Woodland Bluebell': {
        'tier': 'moderate',
        'n_samples': 1900,
        'morpho_means': [35,    3.0,    15,    6,     15,     1.5,    10,    4],
        'morpho_stds':  [6,     0.6,    2.5,   1,     3,      0.4,    2,     0.8],
        'petal_count':   (6, 0.5),
        'leaf_count':    (5, 2),
        'cluster_size':  (10, 3),
        'flowering_month': (4, 0.8),
        'fragrance':     (3.0, 1.0),
        'uv_reflectance': (0.5, 0.1),
        'specimen_age':  (14, 7),
        'flower_color':  {'blue': 0.85, 'purple': 0.10, 'white': 0.05},
        'leaf_shape':    {'linear': 0.80, 'lanceolate': 0.20},
        'habitat':       {'temperate_forest': 0.85, 'grassland': 0.10, 'wetland': 0.05},
        'growth_form':   {'bulbous': 0.90, 'herb': 0.10},
        'symmetry':      {'radial': 0.85, 'bilateral': 0.15},
        'pollinator':    {'bee': 0.70, 'butterfly': 0.20, 'moth': 0.10},
    },

    'Prairie Coneflower': {
        'tier': 'moderate',
        'n_samples': 1700,
        'morpho_means': [70,    6.0,    30,    8,     10,     5,      10,    6],
        'morpho_stds':  [12,    1.2,    5,     1.5,   2,      1.2,    2,     1.2],
        'petal_count':   (10, 2),
        'leaf_count':    (12, 4),
        'cluster_size':  (2, 1),
        'flowering_month': (7, 1.5),
        'fragrance':     (0.5, 0.5),
        'uv_reflectance': (0.5, 0.12),
        'specimen_age':  (14, 7),
        'flower_color':  {'yellow': 0.60, 'red': 0.25, 'orange': 0.15},
        'leaf_shape':    {'lanceolate': 0.65, 'ovate': 0.35},
        'habitat':       {'grassland': 0.80, 'temperate_forest': 0.15, 'coastal': 0.05},
        'growth_form':   {'herb': 0.95, 'shrub': 0.05},
        'symmetry':      {'radial': 0.90, 'bilateral': 0.10},
        'pollinator':    {'butterfly': 0.50, 'bee': 0.40, 'bird': 0.10},
    },

    'Coastal Thrift': {
        'tier': 'moderate',
        'n_samples': 1500,
        'morpho_means': [20,    2.0,    8,     4,     8,      0.5,    5,     3],
        'morpho_stds':  [4,     0.4,    1.5,   0.8,   2,      0.15,   1,     0.6],
        'petal_count':   (5, 0.5),
        'leaf_count':    (15, 5),
        'cluster_size':  (20, 6),
        'flowering_month': (5, 1.5),
        'fragrance':     (1.0, 0.8),
        'uv_reflectance': (0.3, 0.1),
        'specimen_age':  (14, 7),
        'flower_color':  {'pink': 0.80, 'white': 0.15, 'purple': 0.05},
        'leaf_shape':    {'linear': 0.90, 'lanceolate': 0.10},
        'habitat':       {'coastal': 0.80, 'grassland': 0.10, 'alpine': 0.10},
        'growth_form':   {'rosette': 0.85, 'herb': 0.15},
        'symmetry':      {'radial': 0.95, 'bilateral': 0.05},
        'pollinator':    {'bee': 0.50, 'butterfly': 0.30, 'self': 0.10, 'wind': 0.10},
    },

    'Forest Violet': {
        'tier': 'moderate',
        'n_samples': 1500,
        'morpho_means': [12,    2.0,    12,    8,     4,      4,      5,     3],
        'morpho_stds':  [3,     0.4,    2,     1.5,   1,      1,      1,     0.6],
        'petal_count':   (5, 0.5),
        'leaf_count':    (6, 2),
        'cluster_size':  (1, 0.5),
        'flowering_month': (3, 1),
        'fragrance':     (4.0, 0.8),
        'uv_reflectance': (0.4, 0.1),
        'specimen_age':  (14, 7),
        'flower_color':  {'purple': 0.70, 'blue': 0.15, 'white': 0.10, 'yellow': 0.05},
        'leaf_shape':    {'cordate': 0.80, 'ovate': 0.20},
        'habitat':       {'temperate_forest': 0.75, 'grassland': 0.15, 'wetland': 0.10},
        'growth_form':   {'herb': 0.85, 'rosette': 0.15},
        'symmetry':      {'bilateral': 0.80, 'radial': 0.20},
        'pollinator':    {'bee': 0.50, 'self': 0.30, 'butterfly': 0.20},
    },

    # ─── RARE TIER (5 species, 350–700 samples each) ────────────────────

    'Ghost Orchid': {
        'tier': 'rare',
        'n_samples': 700,
        'morpho_means': [30,    3.0,    25,    12,    1,      0.3,    15,    8],
        'morpho_stds':  [6,     0.6,    4,     2,     0.3,    0.1,    2.5,   1.5],
        'petal_count':   (5, 0.5),
        'leaf_count':    (1, 0.5),
        'cluster_size':  (2, 1),
        'flowering_month': (8, 1.5),
        'fragrance':     (2.5, 1.0),
        'uv_reflectance': (0.8, 0.08),
        'specimen_age':  (20, 10),
        'flower_color':  {'white': 0.90, 'yellow': 0.10},
        'leaf_shape':    {'linear': 0.70, 'lanceolate': 0.30},
        'habitat':       {'tropical': 0.85, 'wetland': 0.10, 'temperate_forest': 0.05},
        'growth_form':   {'herb': 0.85, 'vine': 0.15},
        'symmetry':      {'bilateral': 0.92, 'radial': 0.08},
        'pollinator':    {'moth': 0.80, 'butterfly': 0.15, 'bee': 0.05},
    },

    'Snow Lotus': {
        'tier': 'rare',
        'n_samples': 600,
        'morpho_means': [15,    5.0,    10,    4,     5,      3,      8,     5],
        'morpho_stds':  [3,     1.0,    2,     0.8,   1.2,    0.8,    1.5,   1],
        'petal_count':   (20, 4),
        'leaf_count':    (10, 3),
        'cluster_size':  (1, 0.3),
        'flowering_month': (7, 0.8),
        'fragrance':     (0.5, 0.5),
        'uv_reflectance': (0.3, 0.1),
        'specimen_age':  (25, 12),
        'flower_color':  {'white': 0.80, 'yellow': 0.15, 'pink': 0.05},
        'leaf_shape':    {'lanceolate': 0.60, 'ovate': 0.40},
        'habitat':       {'alpine': 0.90, 'grassland': 0.10},
        'growth_form':   {'rosette': 0.85, 'herb': 0.15},
        'symmetry':      {'radial': 0.90, 'bilateral': 0.10},
        'pollinator':    {'wind': 0.40, 'self': 0.30, 'bee': 0.20, 'butterfly': 0.10},
    },

    'Fire Lily': {
        'tier': 'rare',
        'n_samples': 550,
        'morpho_means': [60,    6.0,    70,    25,    25,     3,      20,    8],
        'morpho_stds':  [10,    1.2,    12,    5,     5,      0.8,    3,     1.5],
        'petal_count':   (6, 0.5),
        'leaf_count':    (8, 3),
        'cluster_size':  (5, 2),
        'flowering_month': (10, 2),
        'fragrance':     (1.5, 0.8),
        'uv_reflectance': (0.2, 0.08),
        'specimen_age':  (18, 8),
        'flower_color':  {'red': 0.65, 'orange': 0.30, 'yellow': 0.05},
        'leaf_shape':    {'lanceolate': 0.75, 'linear': 0.25},
        'habitat':       {'tropical': 0.70, 'temperate_forest': 0.20, 'grassland': 0.10},
        'growth_form':   {'bulbous': 0.90, 'herb': 0.10},
        'symmetry':      {'radial': 0.90, 'bilateral': 0.10},
        'pollinator':    {'bird': 0.60, 'butterfly': 0.25, 'bee': 0.15},
    },

    'Venus Flytrap': {
        'tier': 'rare',
        'n_samples': 450,
        'morpho_means': [15,    2.0,    8,     4,     8,      4,      5,     3],
        'morpho_stds':  [3,     0.4,    1.5,   0.8,   2,      1,      1,     0.6],
        'petal_count':   (5, 0.5),
        'leaf_count':    (6, 2),
        'cluster_size':  (7, 2),
        'flowering_month': (5, 1),
        'fragrance':     (0.0, 0.3),
        'uv_reflectance': (0.4, 0.12),
        'specimen_age':  (18, 8),
        'flower_color':  {'white': 0.85, 'pink': 0.15},
        'leaf_shape':    {'ovate': 0.85, 'cordate': 0.15},
        'habitat':       {'wetland': 0.80, 'coastal': 0.15, 'grassland': 0.05},
        'growth_form':   {'rosette': 0.90, 'herb': 0.10},
        'symmetry':      {'radial': 0.85, 'bilateral': 0.15},
        'pollinator':    {'bee': 0.40, 'butterfly': 0.30, 'self': 0.20, 'wind': 0.10},
    },

    'Titan Arum': {
        'tier': 'rare',
        'n_samples': 350,
        'morpho_means': [200,   60.0,   150,   80,    50,     40,     30,    20],
        'morpho_stds':  [40,    12.0,   30,    15,    10,     8,      6,     4],
        'petal_count':   (1, 0.3),
        'leaf_count':    (1, 0.5),
        'cluster_size':  (1, 0.3),
        'flowering_month': (9, 2),
        'fragrance':     (5.0, 0.5),
        'uv_reflectance': (0.15, 0.08),
        'specimen_age':  (10, 5),
        'flower_color':  {'red': 0.50, 'purple': 0.40, 'pink': 0.10},
        'leaf_shape':    {'palmate': 0.80, 'lobed': 0.20},
        'habitat':       {'tropical': 0.90, 'wetland': 0.10},
        'growth_form':   {'bulbous': 0.85, 'herb': 0.15},
        'symmetry':      {'radial': 0.90, 'bilateral': 0.10},
        'pollinator':    {'moth': 0.50, 'bee': 0.20, 'self': 0.15, 'butterfly': 0.15},
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# GENERATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def sample_categorical(rng, dist, n):
    """Sample n values from a categorical distribution {value: probability}."""
    categories = list(dist.keys())
    probs = np.array(list(dist.values()))
    probs = probs / probs.sum()  # normalize in case of rounding
    return rng.choice(categories, size=n, p=probs)


def generate_species_data(name, config, rng):
    """Generate all features for one species."""
    n = config['n_samples']

    # ── Morphological features (correlated via MVN) ──────────────────────
    means = np.array(config['morpho_means'], dtype=float)
    stds = np.array(config['morpho_stds'], dtype=float)
    cov = np.outer(stds, stds) * MORPHO_CORR
    morpho = rng.multivariate_normal(means, cov, size=n)
    morpho = np.maximum(morpho, 0.1)  # no negative measurements

    # ── Habitat (categorical, drives environmental features) ─────────────
    habitats = sample_categorical(rng, config['habitat'], n)

    # ── Environmental features (conditioned on habitat, correlated) ──────
    env_data = np.zeros((n, 3))
    for hab in HABITAT_ENV:
        mask = habitats == hab
        n_hab = mask.sum()
        if n_hab == 0:
            continue
        env_means = np.array([
            HABITAT_ENV[hab]['elevation_m'][0],
            HABITAT_ENV[hab]['annual_rainfall_mm'][0],
            HABITAT_ENV[hab]['avg_temperature_c'][0],
        ])
        env_stds = np.array([
            HABITAT_ENV[hab]['elevation_m'][1],
            HABITAT_ENV[hab]['annual_rainfall_mm'][1],
            HABITAT_ENV[hab]['avg_temperature_c'][1],
        ])
        env_cov = np.outer(env_stds, env_stds) * ENV_CORR
        env_data[mask] = rng.multivariate_normal(env_means, env_cov, size=n_hab)

    # Clip environmental features to realistic ranges
    env_data[:, 0] = np.clip(env_data[:, 0], 0, 5000)     # elevation
    env_data[:, 1] = np.clip(env_data[:, 1], 50, 5000)     # rainfall
    env_data[:, 2] = np.clip(env_data[:, 2], -15, 40)      # temperature

    # ── Soil type (conditioned on habitat) ───────────────────────────────
    soil_types = np.empty(n, dtype=object)
    for hab in HABITAT_SOIL:
        mask = habitats == hab
        if mask.sum() > 0:
            soil_types[mask] = sample_categorical(rng, HABITAT_SOIL[hab], mask.sum())

    # ── Count features ───────────────────────────────────────────────────
    petal_count = np.round(rng.normal(config['petal_count'][0], config['petal_count'][1], n))
    petal_count = np.maximum(petal_count, 1).astype(int)

    leaf_count = np.round(rng.normal(config['leaf_count'][0], config['leaf_count'][1], n))
    leaf_count = np.maximum(leaf_count, 0).astype(int)

    cluster_size = np.round(rng.normal(config['cluster_size'][0], config['cluster_size'][1], n))
    cluster_size = np.maximum(cluster_size, 1).astype(int)

    # ── Flowering month (cyclical, wrapped 1–12) ─────────────────────────
    fm_mean, fm_std = config['flowering_month']
    flowering_month = rng.normal(fm_mean, fm_std, n)
    flowering_month = np.round(((flowering_month - 1) % 12) + 1).astype(int)
    flowering_month = np.clip(flowering_month, 1, 12)

    # ── Continuous derived features ──────────────────────────────────────
    fragrance = np.clip(
        np.round(rng.normal(config['fragrance'][0], config['fragrance'][1], n), 1),
        0, 5
    )
    uv_reflectance = np.clip(
        rng.normal(config['uv_reflectance'][0], config['uv_reflectance'][1], n),
        0, 1
    )
    specimen_age = np.clip(
        np.round(rng.normal(config['specimen_age'][0], config['specimen_age'][1], n)),
        1, 90
    ).astype(int)

    # ── Remaining categoricals ───────────────────────────────────────────
    flower_color = sample_categorical(rng, config['flower_color'], n)
    leaf_shape = sample_categorical(rng, config['leaf_shape'], n)
    growth_form = sample_categorical(rng, config['growth_form'], n)
    symmetry = sample_categorical(rng, config['symmetry'], n)
    pollinator = sample_categorical(rng, config['pollinator'], n)

    # ── Assemble DataFrame ───────────────────────────────────────────────
    df = pd.DataFrame({
        # Morphological
        'stem_height_cm':      np.round(morpho[:, 0], 1),
        'stem_diameter_mm':    np.round(morpho[:, 1], 1),
        'petal_length_mm':     np.round(morpho[:, 2], 1),
        'petal_width_mm':      np.round(morpho[:, 3], 1),
        'leaf_length_cm':      np.round(morpho[:, 4], 1),
        'leaf_width_cm':       np.round(morpho[:, 5], 1),
        'sepal_length_mm':     np.round(morpho[:, 6], 1),
        'sepal_width_mm':      np.round(morpho[:, 7], 1),
        # Counts
        'petal_count':         petal_count,
        'leaf_count':          leaf_count,
        'flower_cluster_size': cluster_size,
        # Categorical
        'flower_color':        flower_color,
        'leaf_shape':          leaf_shape,
        'habitat':             habitats,
        'soil_type':           soil_types,
        'growth_form':         growth_form,
        'symmetry':            symmetry,
        'pollinator_type':     pollinator,
        # Temporal & environmental
        'flowering_month':     flowering_month,
        'elevation_m':         np.round(env_data[:, 0], 0).astype(int),
        'annual_rainfall_mm':  np.round(env_data[:, 1], 0).astype(int),
        'avg_temperature_c':   np.round(env_data[:, 2], 1),
        # Derived / survey metadata
        'fragrance_intensity': fragrance,
        'uv_reflectance_index': np.round(uv_reflectance, 3),
        'specimen_age_days':   specimen_age,
        # Target
        'species':             name,
    })

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MISSING DATA INJECTION
# ═══════════════════════════════════════════════════════════════════════════════

def inject_missing(df, rng):
    """
    Inject three types of missing data into the dataset.

    MCAR: stem_diameter_mm, leaf_width_cm, sepal_length_mm, sepal_width_mm,
          specimen_age_days — random drops at 5–7%
    MAR:  flower_color (habitat/season-dependent), soil_type (elevation-dependent),
          uv_reflectance_index (humidity/habitat-dependent) — 10–20%
    MNAR: fragrance_intensity (missing when value=0), petal_count (missing when
          count>40) — 12–18%
    """
    n = len(df)

    # ── MCAR: random drops ───────────────────────────────────────────────
    mcar_features = {
        'stem_diameter_mm': 0.06,
        'leaf_width_cm': 0.05,
        'sepal_length_mm': 0.07,
        'sepal_width_mm': 0.07,
        'specimen_age_days': 0.05,
    }
    for feat, rate in mcar_features.items():
        mask = rng.random(n) < rate
        df.loc[mask, feat] = np.nan

    # ── MAR: conditional on other observed variables ─────────────────────

    # flower_color: more likely missing in alpine habitat or winter months
    p_color = np.full(n, 0.03)
    p_color[df['habitat'] == 'alpine'] = 0.15
    winter = df['flowering_month'].isin([11, 12, 1, 2])
    p_color[winter] = np.maximum(p_color[winter], 0.20)
    mask_color = rng.random(n) < p_color
    df.loc[mask_color, 'flower_color'] = np.nan

    # soil_type: more likely missing at high elevations (rocky terrain)
    p_soil = np.full(n, 0.05)
    p_soil[df['elevation_m'] > 3000] = 0.25
    p_soil[(df['elevation_m'] > 2000) & (df['elevation_m'] <= 3000)] = 0.12
    mask_soil = rng.random(n) < p_soil
    df.loc[mask_soil, 'soil_type'] = np.nan

    # uv_reflectance_index: more likely missing in tropical habitats (humidity)
    p_uv = np.full(n, 0.03)
    p_uv[df['habitat'] == 'tropical'] = 0.20
    p_uv[df['habitat'] == 'wetland'] = 0.10
    mask_uv = rng.random(n) < p_uv
    df.loc[mask_uv, 'uv_reflectance_index'] = np.nan

    # ── MNAR: depends on the (now-unobserved) value itself ───────────────

    # fragrance_intensity: missing when value is 0 (researchers skip "no scent")
    p_frag = np.full(n, 0.05)
    p_frag[df['fragrance_intensity'] == 0] = 0.70
    p_frag[df['fragrance_intensity'] <= 0.3] = np.maximum(
        p_frag[df['fragrance_intensity'] <= 0.3], 0.40
    )
    mask_frag = rng.random(n) < p_frag
    df.loc[mask_frag, 'fragrance_intensity'] = np.nan

    # petal_count: missing when count is very high (too tedious to count)
    p_petal = np.full(n, 0.05)
    p_petal[df['petal_count'] > 40] = 0.40
    p_petal[df['petal_count'] > 80] = 0.55
    mask_petal = rng.random(n) < p_petal
    df['petal_count'] = df['petal_count'].astype(pd.Int64Dtype())
    df.loc[mask_petal, 'petal_count'] = pd.NA

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    rng = np.random.default_rng(RANDOM_STATE)

    # Generate data for each species
    print("Generating species data...")
    all_data = []
    for name, config in SPECIES.items():
        df = generate_species_data(name, config, rng)
        all_data.append(df)
        print(f"  {name:.<30s} {len(df):>5,} samples ({config['tier']})")

    df = pd.concat(all_data, ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"\nTotal samples: {len(df):,}")

    # Inject missing data
    print("\nInjecting missing data...")
    df = inject_missing(df, rng)

    # Summary of missingness
    missing = df.isnull().mean()
    missing_features = missing[missing > 0].sort_values(ascending=False)
    print("\nMissing data rates:")
    for feat, rate in missing_features.items():
        print(f"  {feat:.<35s} {rate:>6.1%}")
    print(f"  {'Overall':.<35s} {missing.mean():>6.1%}")

    # Stratified train/test split (70/30)
    train, test = train_test_split(
        df, test_size=0.30, random_state=RANDOM_STATE, stratify=df['species']
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    # Save
    train.to_csv(DATA_DIR / 'train.csv', index=False)
    test.to_csv(DATA_DIR / 'test.csv', index=False)

    print(f"\nSaved:")
    print(f"  data/train.csv  ({len(train):>6,} rows × {train.shape[1]} cols)")
    print(f"  data/test.csv   ({len(test):>6,} rows × {test.shape[1]} cols)")
    print(f"  Species: {df['species'].nunique()}")

    # Class distribution
    print("\nSpecies distribution (train):")
    dist = train['species'].value_counts()
    for species, count in dist.items():
        pct = count / len(train) * 100
        bar = '#' * int(pct)
        print(f"  {species:.<30s} {count:>5,}  ({pct:>4.1f}%) {bar}")


if __name__ == '__main__':
    main()
