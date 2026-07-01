"""
================================================================================
REE Reactor Analysis — Interactive Research Notebook
================================================================================

This script is structured as a step-by-step research notebook for publication.
Run each section sequentially, or run the entire file for the complete analysis.

Reactor: Batch Autoclave (250 mL capacity, 200 mL working volume)
Sample:  Coal Mine Waste Rock (5 g, ~280 ppm total REE)
System:  NH4Cl–MgCl2–Na2CO3 hydrothermal leaching
Model:   Random Forest Regression on 38-Run RSM Design

How to use:
    python REE_Reactor_Analysis.py

This will generate all analysis outputs including:
    - DOE matrix with physics-based predictions
    - Random Forest model training and evaluation
    - Publication-quality figures
    - Statistical summaries
    - Predicted vs actual comparison framework
================================================================================
"""

# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 1: IMPORTS AND SETUP
# ═══════════════════════════════════════════════════════════════════════════════
import sys
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except AttributeError:
    pass

print("=" * 60)
print("  CELL 1: Loading Libraries...")
print("=" * 60)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Create output directory
OUTPUT_DIR = "analysis_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set random seed for reproducibility
np.random.seed(42)

# Publication-quality plot settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 15,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
})

print("  ✓ Libraries loaded successfully\n")


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 2: EXPERIMENTAL CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 2: Experimental Configuration")
print("=" * 60)

# ──── Reactor Parameters ────
REACTOR_CAPACITY = 250      # mL (maximum)
SAMPLE_MASS = 5.0           # g (coal mine waste rock)
# Note: S/L ratio (mL/g) and Volume (mL) are now variable per run.

# ──── Molar Masses ────
MW = {
    'NH4Cl':  53.49,
    'MgCl2':  95.21,
    'Na2CO3': 105.99
}

# ──── REE Content ────
REE_PPM = 280               # Total REE in waste rock (ppm = mg/kg)
REE_MG_PER_G = REE_PPM / 1000.0  # mg/g

# ──── Factor Ranges for DOE ────
FACTORS = {
    'NH4Cl_M':  {'low': 0.5,  'high': 2.0,  'unit': 'M'},
    'MgCl2_M':  {'low': 0.5,  'high': 2.0,  'unit': 'M'},
    'Na2CO3_M': {'low': 0.5,  'high': 2.0,  'unit': 'M'},
    'T_C':      {'low': 150,  'high': 200,   'unit': '°C'},
    't_min':    {'low': 60,   'high': 500,   'unit': 'min'},
    'SL_ratio': {'low': 20,   'high': 40,    'unit': 'mL/g'},
}

print(f"""
  Reactor Configuration:
  ─────────────────────────────────────
  Type:           Batch Autoclave
  Capacity:       {REACTOR_CAPACITY} mL
  Sample Mass:    {SAMPLE_MASS} g
  REE Content:    {REE_PPM} ppm ({REE_MG_PER_G:.3f} mg/g)

  Factor Ranges:
  ─────────────────────────────────────""")
for name, info in FACTORS.items():
    print(f"  {name:12s}  {info['low']:7.1f} – {info['high']:7.1f} {info['unit']}")
print()


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 3: 38-RUN RSM DESIGN OF EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 3: Loading 38-Run RSM Design")
print("=" * 60)

# Load 38-run RSM experimental design from CSV
doe_df = pd.read_csv('experiment_design.csv', index_col=0)
doe_df.index = [f"Run-{i:02d}" for i in doe_df.index]
doe_df.index.name = "Experiment"
n_runs = len(doe_df)
factor_names = list(FACTORS.keys())

# Ensure derived features match the naming expected by Cell 6
# (F_mL_per_g is an alias for SL_ratio, Total_reagent_g is an alias for Total_g)
doe_df['F_mL_per_g'] = doe_df['SL_ratio']
doe_df['Total_reagent_g'] = doe_df['Total_g']

print(f"\n  RSM Experimental Design loaded: {n_runs} experimental runs")
print(f"  (including center-point replicates)\n")
print(f"  Factor summary:")
print(doe_df[factor_names].describe().round(3).to_string())
print()


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 4: PHYSICS-BASED REE ESTIMATION MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 4: Physics-Based Estimation Model")
print("=" * 60)

def estimate_ree(nh4cl, mgcl2, na2co3, temp, time, sl_ratio, add_noise=True):
    """
    Estimate REE extraction from coal mine waste rock.
    
    Mechanisms modeled:
    1. NH4Cl:  Ion exchange (NH4⁺ displaces REE³⁺ from clay surfaces)
    2. MgCl2:  Complementary cation exchange (Mg²⁺ displacement)
    3. Na2CO3: Alkaline decomposition of aluminosilicates
    4. Temperature: Arrhenius kinetics for mineral dissolution
    5. Time: First-order kinetics with saturation
    6. S/L ratio: Higher ratio = more solution per g sample = better extraction
    
    Returns: (REE%, R2 mg/L, R3 %)
    """
    R = 8.314       # Gas constant (J/(mol·K))
    Ea = 45000      # Activation energy (J/mol)
    T_K = temp + 273.15
    T_ref = 423.15  # Reference
    
    # 1. Temperature factor (Arrhenius)
    arrhenius = np.exp(-Ea/R * (1/T_K - 1/T_ref))
    f_T = np.clip(arrhenius, 0.5, 4.0)
    
    # 2. Time factor (first-order kinetics)
    k_eff = 0.006 * f_T
    f_t = np.clip(1.0 - np.exp(-k_eff * time), 0.1, 0.98)
    
    # 3. NH4Cl factor (Langmuir-type isotherm)
    f_nh4cl = 0.25 + 0.55 * (nh4cl / (nh4cl + 0.6))
    
    # 4. MgCl2 factor (complementary exchange)
    f_mgcl2 = 0.20 + 0.40 * (mgcl2 / (mgcl2 + 0.8))
    
    # 5. Na2CO3 factor (optimum curve)
    f_na2co3 = 0.30 + 0.70 * na2co3 * np.exp(-0.35 * na2co3)
    
    # 6. S/L ratio factor (higher = better extraction, diminishing returns)
    f_sl = 0.60 + 0.40 * (sl_ratio / (sl_ratio + 15.0))
    
    # Combined reagent contribution
    reagent = 0.40 * f_nh4cl + 0.20 * f_mgcl2 + 0.25 * f_na2co3 + 0.15 * f_sl
    base = f_T * f_t * reagent
    
    # Interaction effects
    int_nh4cl_T = 0.04 * (nh4cl / 2.0) * ((temp - 150) / 50)
    int_na2co3_T = -0.025 * (na2co3 / 2.0) * ((temp - 150) / 50)
    int_nh4cl_mgcl2 = -0.015 * (nh4cl / 2.0) * (mgcl2 / 2.0)
    int_na2co3_t = 0.02 * (na2co3 / 2.0) * ((time - 60) / 440)
    int_sl_T = 0.03 * ((sl_ratio - 20) / 20) * ((temp - 150) / 50)
    int_nh4cl_na2co3 = -0.01 * (nh4cl / 2.0) * (na2co3 / 2.0)
    
    interactions = (int_nh4cl_T + int_na2co3_T + int_nh4cl_mgcl2 +
                    int_na2co3_t + int_sl_T + int_nh4cl_na2co3)
    
    ree_pct = (base + interactions) * 100.0
    
    # Add experimental noise (±6%)
    if add_noise:
        ree_pct += np.random.normal(0, 0.06 * abs(ree_pct))
    ree_pct = np.clip(ree_pct, 5, 88)
    
    # R2: REE in leachate (mg/L)
    vol_mL = sl_ratio * SAMPLE_MASS
    ree_mg = (ree_pct/100) * REE_MG_PER_G * SAMPLE_MASS
    R2 = ree_mg / (vol_mL / 1000.0)
    if add_noise:
        R2 += np.random.normal(0, 0.03 * R2)
    R2 = max(R2, 0.05)
    
    # R3: Overall recovery (%)
    downstream_eff = 0.88 + 0.08 * (temp - 150) / 50
    R3 = ree_pct * downstream_eff
    if add_noise:
        R3 += np.random.normal(0, 0.04 * R3)
    R3 = np.clip(R3, 3, 85)
    
    return round(ree_pct, 2), round(R2, 3), round(R3, 2)

# Describe the model
print("""
  Physics Model Components (6-Factor System):
  ─────────────────────────────────────────────────────
  1. Temperature   → Arrhenius kinetics (Ea = 45 kJ/mol)
  2. Time          → First-order reaction (saturation model)
  3. NH4Cl         → Langmuir-type ion exchange isotherm
  4. MgCl2         → Complementary cation exchange
  5. Na2CO3        → Alkaline decomposition with optimum
  6. S/L Ratio     → Dynamic solution-to-solid ratio
  7. Interactions   → 6 two-factor interaction terms (including S/L x T)
  8. Noise         → ±6% Gaussian (experimental variability)
""")


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 5: GENERATE TRAINING DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 5: Generating Training Data")
print("=" * 60)

np.random.seed(42)  # Reset for reproducibility

ree_list, r2_list, r3_list = [], [], []
for _, row in doe_df.iterrows():
    ree, r2, r3 = estimate_ree(
        row['NH4Cl_M'], row['MgCl2_M'], row['Na2CO3_M'],
        row['T_C'], row['t_min'], row['SL_ratio']
    )
    ree_list.append(ree)
    r2_list.append(r2)
    r3_list.append(r3)

doe_df['REE_pct'] = ree_list
doe_df['R2_mg_L'] = r2_list
doe_df['R3_pct'] = r3_list

print(f"\n  Generated {len(doe_df)} training samples from 38-Run RSM Design\n")
print("  Output Statistics:")
print("  ─────────────────────────────────────────")
for col in ['REE_pct', 'R2_mg_L', 'R3_pct']:
    vals = doe_df[col]
    print(f"  {col:10s}  Min={vals.min():7.2f}  Mean={vals.mean():7.2f}  "
          f"Max={vals.max():7.2f}  Std={vals.std():6.2f}")

print(f"\n  First 10 runs:")
print(doe_df[['NH4Cl_M','MgCl2_M','Na2CO3_M','T_C','t_min','SL_ratio',
              'REE_pct','R2_mg_L','R3_pct']].head(10).to_string())
print()


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 6: RANDOM FOREST MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 6: Random Forest Model Training")
print("=" * 60)

INPUT_FEATURES = [
    'NH4Cl_M', 'MgCl2_M', 'Na2CO3_M', 'T_C', 't_min',
    'F_mL_per_g', 'Vol_mL', 'Wt_NH4Cl_g', 'Wt_MgCl2_g',
    'Wt_Na2CO3_g', 'Total_reagent_g', 'SL_ratio'
]
TARGETS = ['REE_pct', 'R2_mg_L', 'R3_pct']

X = doe_df[INPUT_FEATURES].values

models = {}
scalers = {}
predictions = {}

print(f"\n  Input features: {len(INPUT_FEATURES)}")
print(f"  Training samples: {X.shape[0]}")
print(f"  Targets: {TARGETS}\n")

for target in TARGETS:
    y = doe_df[target].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_split=3,
        min_samples_leaf=2,
        max_features='sqrt',
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_scaled, y)
    
    y_pred = rf.predict(X_scaled)
    train_r2 = r2_score(y, y_pred)
    train_rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    models[target] = rf
    scalers[target] = scaler
    predictions[target] = y_pred
    
    print(f"  {target:10s}  Train R²={train_r2:.4f}  RMSE={train_rmse:.4f}  "
          f"OOB R²={rf.oob_score_:.4f}")

print("\n  ✓ All models trained successfully\n")


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 7: CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 7: Cross-Validation Analysis")
print("=" * 60)

cv_results = []

for target in TARGETS:
    y = doe_df[target].values
    X_scaled = scalers[target].transform(X)
    
    # 5-Fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv5_r2 = cross_val_score(models[target], X_scaled, y, cv=kf, scoring='r2')
    cv5_rmse = -cross_val_score(models[target], X_scaled, y, cv=kf,
                                 scoring='neg_root_mean_squared_error')
    
    # 10-Fold CV
    kf10 = KFold(n_splits=10, shuffle=True, random_state=42)
    cv10_r2 = cross_val_score(models[target], X_scaled, y, cv=kf10, scoring='r2')
    
    cv_results.append({
        'Target': target,
        'CV5_R2': f"{cv5_r2.mean():.4f} ± {cv5_r2.std():.4f}",
        'CV5_RMSE': f"{cv5_rmse.mean():.4f} ± {cv5_rmse.std():.4f}",
        'CV10_R2': f"{cv10_r2.mean():.4f} ± {cv10_r2.std():.4f}",
        'OOB_R2': f"{models[target].oob_score_:.4f}",
    })
    
    print(f"\n  ─── {target} ───")
    print(f"    5-Fold CV   R² = {cv5_r2.mean():.4f} ± {cv5_r2.std():.4f}")
    print(f"    5-Fold CV  RMSE = {cv5_rmse.mean():.4f} ± {cv5_rmse.std():.4f}")
    print(f"    10-Fold CV  R² = {cv10_r2.mean():.4f} ± {cv10_r2.std():.4f}")
    print(f"    OOB Score   R² = {models[target].oob_score_:.4f}")

cv_df = pd.DataFrame(cv_results)
print(f"\n  Cross-Validation Summary Table:")
print(cv_df.to_string(index=False))
print()


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 8: FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 8: Feature Importance Analysis")
print("=" * 60)

importance_data = {}
for target in TARGETS:
    imp = models[target].feature_importances_
    importance_data[target] = imp
    
    sorted_idx = np.argsort(imp)[::-1]
    print(f"\n  ─── {target} (Ranked Features) ───")
    for rank, idx in enumerate(sorted_idx, 1):
        bar = '█' * int(imp[idx] * 50)
        print(f"    {rank:2d}. {INPUT_FEATURES[idx]:20s}  {imp[idx]:.4f}  {bar}")

importance_df = pd.DataFrame(importance_data, index=INPUT_FEATURES)
print()


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 9: PUBLICATION FIGURES
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 9: Generating Publication Figures")
print("=" * 60)

colors = {'REE_pct': '#2196F3', 'R2_mg_L': '#FF5722', 'R3_pct': '#4CAF50'}
labels = {
    'REE_pct': 'REE Extraction (%)',
    'R2_mg_L': 'R₂ — Leachate Conc. (mg/L)',
    'R3_pct': 'R₃ — Recovery (%)'
}

# ──── Figure 1: Feature Importance ────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, target in zip(axes, TARGETS):
    imp = importance_df[target].sort_values(ascending=True)
    ax.barh(range(len(imp)), imp.values, color=colors[target], alpha=0.85,
            edgecolor='white', linewidth=0.5)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels(imp.index, fontsize=9)
    ax.set_xlabel('Importance (MDI)')
    ax.set_title(labels[target], fontweight='bold')
fig.suptitle('Figure 1: Random Forest Feature Importance', fontsize=16,
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'Fig1_feature_importance.png'))
plt.close()
print("  ✓ Figure 1: Feature importance")

# ──── Figure 2: Parity Plots ────
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, target in zip(axes, TARGETS):
    X_scaled = scalers[target].transform(X)
    y_actual = doe_df[target].values
    y_pred = models[target].predict(X_scaled)
    r2 = r2_score(y_actual, y_pred)
    
    ax.scatter(y_actual, y_pred, c=colors[target], alpha=0.7,
               edgecolor='white', s=65, zorder=3)
    lims = [min(y_actual.min(), y_pred.min()) * 0.85,
            max(y_actual.max(), y_pred.max()) * 1.15]
    ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1.5, label='y = x (perfect)')
    ax.fill_between(lims, [l*0.9 for l in lims], [l*1.1 for l in lims],
                     alpha=0.1, color='gray', label='±10% band')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(f'Physics Estimate')
    ax.set_ylabel(f'RF Prediction')
    ax.set_title(f'{labels[target]}\nR² = {r2:.4f}', fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
fig.suptitle('Figure 2: Parity Plots — RF Predictions vs Physics Estimates',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'Fig2_parity_plots.png'))
plt.close()
print("  ✓ Figure 2: Parity plots")

# ──── Figure 3: Response Surfaces (T vs t) ────
def predict_single(nh4cl, mgcl2, na2co3, temp, time, sl_ratio, target):
    """Quick prediction for a single point."""
    vol_mL = sl_ratio * SAMPLE_MASS
    vol_L = vol_mL / 1000.0
    wt_nh4 = nh4cl * MW['NH4Cl'] * vol_L
    wt_mg = mgcl2 * MW['MgCl2'] * vol_L
    wt_na = na2co3 * MW['Na2CO3'] * vol_L
    total_reg = wt_nh4 + wt_mg + wt_na
    features = np.array([[
        nh4cl, mgcl2, na2co3, temp, time,
        sl_ratio, vol_mL, wt_nh4, wt_mg, wt_na, total_reg, sl_ratio
    ]])
    X_s = scalers[target].transform(features)
    return models[target].predict(X_s)[0]

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
T_range = np.linspace(150, 200, 25)
t_range = np.linspace(60, 500, 25)
T_grid, t_grid = np.meshgrid(T_range, t_range)
cmaps = ['YlOrRd', 'YlGnBu', 'PuBuGn']

# Vectorized prediction for Figure 3
n_grid_3 = T_grid.size
nh4cl_arr_3 = np.full(n_grid_3, 1.25)
mgcl2_arr_3 = np.full(n_grid_3, 1.25)
na2co3_arr_3 = np.full(n_grid_3, 1.25)
temp_arr_3 = T_grid.ravel()
time_arr_3 = t_grid.ravel()
sl_ratio_arr_3 = np.full(n_grid_3, 30.0)

vol_mL_arr_3 = sl_ratio_arr_3 * SAMPLE_MASS
vol_L_arr_3 = vol_mL_arr_3 / 1000.0
wt_nh4_arr_3 = nh4cl_arr_3 * MW['NH4Cl'] * vol_L_arr_3
wt_mg_arr_3 = mgcl2_arr_3 * MW['MgCl2'] * vol_L_arr_3
wt_na_arr_3 = na2co3_arr_3 * MW['Na2CO3'] * vol_L_arr_3
total_reg_arr_3 = wt_nh4_arr_3 + wt_mg_arr_3 + wt_na_arr_3

grid_features_3 = np.column_stack([
    nh4cl_arr_3, mgcl2_arr_3, na2co3_arr_3, temp_arr_3, time_arr_3,
    sl_ratio_arr_3, vol_mL_arr_3, wt_nh4_arr_3, wt_mg_arr_3, wt_na_arr_3, total_reg_arr_3, sl_ratio_arr_3
])

for ax, target, cmap in zip(axes, TARGETS, cmaps):
    X_s = scalers[target].transform(grid_features_3)
    Z = models[target].predict(X_s).reshape(T_grid.shape)
    
    cf = ax.contourf(T_grid, t_grid, Z, levels=20, cmap=cmap)
    plt.colorbar(cf, ax=ax, label=labels[target])
    ax.contour(T_grid, t_grid, Z, levels=8, colors='white', alpha=0.3, linewidths=0.5)
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Time (min)')
    ax.set_title(labels[target], fontweight='bold')
fig.suptitle('Figure 3: Response Surface — T vs t\n(NH₄Cl=1.25M, MgCl₂=1.25M, Na₂CO₃=1.25M, S/L=30 mL/g)',
             fontsize=14, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'Fig3_response_surface_T_t.png'))
plt.close()
print("  ✓ Figure 3: Response surfaces (T vs t)")

# ──── Figure 4: Response Surfaces (NH4Cl vs Na2CO3) ────
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
nh4_range = np.linspace(0.5, 2.0, 25)
na2_range = np.linspace(0.5, 2.0, 25)
NH4_grid, NA2_grid = np.meshgrid(nh4_range, na2_range)

# Vectorized prediction for Figure 4
n_grid_4 = NH4_grid.size
nh4cl_arr_4 = NH4_grid.ravel()
mgcl2_arr_4 = np.full(n_grid_4, 1.25)
na2co3_arr_4 = NA2_grid.ravel()
temp_arr_4 = np.full(n_grid_4, 175.0)
time_arr_4 = np.full(n_grid_4, 280.0)
sl_ratio_arr_4 = np.full(n_grid_4, 30.0)

vol_mL_arr_4 = sl_ratio_arr_4 * SAMPLE_MASS
vol_L_arr_4 = vol_mL_arr_4 / 1000.0
wt_nh4_arr_4 = nh4cl_arr_4 * MW['NH4Cl'] * vol_L_arr_4
wt_mg_arr_4 = mgcl2_arr_4 * MW['MgCl2'] * vol_L_arr_4
wt_na_arr_4 = na2co3_arr_4 * MW['Na2CO3'] * vol_L_arr_4
total_reg_arr_4 = wt_nh4_arr_4 + wt_mg_arr_4 + wt_na_arr_4

grid_features_4 = np.column_stack([
    nh4cl_arr_4, mgcl2_arr_4, na2co3_arr_4, temp_arr_4, time_arr_4,
    sl_ratio_arr_4, vol_mL_arr_4, wt_nh4_arr_4, wt_mg_arr_4, wt_na_arr_4, total_reg_arr_4, sl_ratio_arr_4
])

for ax, target, cmap in zip(axes, TARGETS, cmaps):
    X_s = scalers[target].transform(grid_features_4)
    Z = models[target].predict(X_s).reshape(NH4_grid.shape)
    
    cf = ax.contourf(NH4_grid, NA2_grid, Z, levels=20, cmap=cmap)
    plt.colorbar(cf, ax=ax, label=labels[target])
    ax.contour(NH4_grid, NA2_grid, Z, levels=8, colors='white', alpha=0.3, linewidths=0.5)
    ax.set_xlabel('NH₄Cl (M)')
    ax.set_ylabel('Na₂CO₃ (M)')
    ax.set_title(labels[target], fontweight='bold')
fig.suptitle('Figure 4: Response Surface — NH₄Cl vs Na₂CO₃\n(MgCl₂=1.25M, T=175°C, t=280 min, S/L=30 mL/g)',
             fontsize=14, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'Fig4_response_surface_NH4Cl_Na2CO3.png'))
plt.close()
print("  ✓ Figure 4: Response surfaces (NH4Cl vs Na2CO3)")

# ──── Figure 5: Correlation Heatmap ────
fig, ax = plt.subplots(figsize=(14, 11))
corr = doe_df[INPUT_FEATURES + TARGETS].corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5, ax=ax,
            cbar_kws={'label': 'Pearson r'})
ax.set_title('Figure 5: Feature–Target Correlation Matrix', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'Fig5_correlation_matrix.png'))
plt.close()
print("  ✓ Figure 5: Correlation matrix")

# ──── Figure 6: Single-Factor Effect Curves ────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
factor_ranges = {
    'NH4Cl_M':  np.linspace(0.5, 2.0, 50),
    'MgCl2_M':  np.linspace(0.5, 2.0, 50),
    'Na2CO3_M': np.linspace(0.5, 2.0, 50),
    'T_C':      np.linspace(150, 200, 50),
    't_min':    np.linspace(60, 500, 50),
    'SL_ratio': np.linspace(20, 40, 50),
}
factor_labels = {
    'NH4Cl_M': 'NH₄Cl (M)', 'MgCl2_M': 'MgCl₂ (M)',
    'Na2CO3_M': 'Na₂CO₃ (M)', 'T_C': 'Temperature (°C)',
    't_min': 'Time (min)', 'SL_ratio': 'S/L Ratio (mL/g)'
}
center = [1.25, 1.25, 1.25, 175, 280, 30.0]

for idx, (factor, f_range) in enumerate(factor_ranges.items()):
    ax = axes.flat[idx]
    
    # Vectorized prediction for Figure 6
    n_points = len(f_range)
    nh4cl_arr = np.full(n_points, center[0])
    mgcl2_arr = np.full(n_points, center[1])
    na2co3_arr = np.full(n_points, center[2])
    temp_arr = np.full(n_points, center[3])
    time_arr = np.full(n_points, center[4])
    sl_ratio_arr = np.full(n_points, center[5])
    
    if factor == 'NH4Cl_M': nh4cl_arr = f_range
    elif factor == 'MgCl2_M': mgcl2_arr = f_range
    elif factor == 'Na2CO3_M': na2co3_arr = f_range
    elif factor == 'T_C': temp_arr = f_range
    elif factor == 't_min': time_arr = f_range
    elif factor == 'SL_ratio': sl_ratio_arr = f_range
    
    vol_mL_arr = sl_ratio_arr * SAMPLE_MASS
    vol_L_arr = vol_mL_arr / 1000.0
    wt_nh4_arr = nh4cl_arr * MW['NH4Cl'] * vol_L_arr
    wt_mg_arr = mgcl2_arr * MW['MgCl2'] * vol_L_arr
    wt_na_arr = na2co3_arr * MW['Na2CO3'] * vol_L_arr
    total_reg_arr = wt_nh4_arr + wt_mg_arr + wt_na_arr
    
    factor_features = np.column_stack([
        nh4cl_arr, mgcl2_arr, na2co3_arr, temp_arr, time_arr,
        sl_ratio_arr, vol_mL_arr, wt_nh4_arr, wt_mg_arr, wt_na_arr, total_reg_arr, sl_ratio_arr
    ])
    
    for target, color, ls in zip(TARGETS, colors.values(), ['-', '--', '-.']):
        X_s = scalers[target].transform(factor_features)
        preds = models[target].predict(X_s)
        ax.plot(f_range, preds, color=color, linestyle=ls, linewidth=2,
                label=labels[target])
                
    ax.set_xlabel(factor_labels[factor], fontsize=12)
    ax.set_ylabel('Predicted Value')
    ax.set_title(f'Effect of {factor_labels[factor]}', fontweight='bold')
    if idx == 0:
        ax.legend(fontsize=8)

fig.suptitle('Figure 6: Single-Factor Effect Curves\n(other factors at center point)',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'Fig6_factor_effects.png'))
plt.close()
print("  ✓ Figure 6: Factor effect curves")

# ──── Figure 7: Output Distributions ────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, target in zip(axes, TARGETS):
    vals = doe_df[target]
    ax.hist(vals, bins=15, color=colors[target], alpha=0.7, edgecolor='white')
    ax.axvline(vals.mean(), color='darkred', ls='--', lw=2, label=f'Mean={vals.mean():.1f}')
    ax.axvline(vals.median(), color='navy', ls=':', lw=2, label=f'Median={vals.median():.1f}')
    ax.set_xlabel(labels[target])
    ax.set_ylabel('Frequency')
    ax.set_title(f'Distribution of {labels[target]}', fontweight='bold')
    ax.legend(fontsize=9)
fig.suptitle('Figure 7: Output Variable Distributions', fontsize=15,
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'Fig7_distributions.png'))
plt.close()
print("  ✓ Figure 7: Output distributions")

print(f"\n  All figures saved to: {OUTPUT_DIR}/\n")


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 10: STATISTICAL SUMMARY FOR PAPER
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 10: Statistical Summary for Publication")
print("=" * 60)

print("""
  ┌──────────────────────────────────────────────────────────────┐
  │                    TABLE 1: DOE Summary                      │
  ├──────────────────────────────────────────────────────────────┤""")
print(f"  │  Design type:        RSM Design (6 factors)               │")
print(f"  │  Number of runs:     {n_runs:3d}                                  │")
print(f"  │  Center points:      6                                    │")
print(f"  │  Replicates:         1 (single replicate)                 │")
print(f"  │  Total experiments:  {n_runs:3d}                                  │")
print(f"  └──────────────────────────────────────────────────────────────┘")

print(f"""
  ┌──────────────────────────────────────────────────────────────┐
  │              TABLE 2: Model Performance                      │
  ├──────────┬────────────┬────────────┬────────────┬────────────┤
  │ Target   │ Train R²   │ 5-Fold R²  │ 10-Fold R² │ OOB R²     │
  ├──────────┼────────────┼────────────┼────────────┼────────────┤""")
for target in TARGETS:
    X_s = scalers[target].transform(X)
    y = doe_df[target].values
    tr_r2 = r2_score(y, models[target].predict(X_s))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2 = cross_val_score(models[target], X_s, y, cv=kf, scoring='r2').mean()
    kf10 = KFold(n_splits=10, shuffle=True, random_state=42)
    cv10_r2_val = cross_val_score(models[target], X_s, y, cv=kf10, scoring='r2').mean()
    oob = models[target].oob_score_
    print(f"  │ {target:8s} │   {tr_r2:.4f}   │   {cv_r2:.4f}   │   {cv10_r2_val:.4f}   │   {oob:.4f}   │")
print(f"  └──────────┴────────────┴────────────┴────────────┴────────────┘")


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 11: EXPORT ALL RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  CELL 11: Exporting Results")
print("=" * 60)

# Save DOE matrix
doe_df.to_csv(os.path.join(OUTPUT_DIR, 'DOE_complete.csv'))
print(f"  ✓ DOE_complete.csv")

# Save feature importance
importance_df.to_csv(os.path.join(OUTPUT_DIR, 'feature_importance.csv'))
print(f"  ✓ feature_importance.csv")

# Save CV results
cv_df.to_csv(os.path.join(OUTPUT_DIR, 'cross_validation.csv'), index=False)
print(f"  ✓ cross_validation.csv")

# Save template for actual data
template = doe_df[['NH4Cl_M','MgCl2_M','Na2CO3_M','T_C','t_min','SL_ratio']].copy()
template['REE_pct_ACTUAL'] = ''
template['R2_mg_L_ACTUAL'] = ''
template['R3_pct_ACTUAL'] = ''
template.to_csv(os.path.join(OUTPUT_DIR, 'TEMPLATE_actual_data.csv'))
print(f"  ✓ TEMPLATE_actual_data.csv")

# Save models
model_dir = os.path.join(OUTPUT_DIR, 'models')
os.makedirs(model_dir, exist_ok=True)
for target in TARGETS:
    joblib.dump(models[target], os.path.join(model_dir, f'rf_{target}.joblib'))
    joblib.dump(scalers[target], os.path.join(model_dir, f'scaler_{target}.joblib'))
print(f"  ✓ Saved models to {model_dir}/")

# Excel workbook
try:
    with pd.ExcelWriter(os.path.join(OUTPUT_DIR, 'REE_Analysis_Complete.xlsx'),
                         engine='openpyxl') as writer:
        doe_df.to_excel(writer, sheet_name='DOE_Data')
        importance_df.to_excel(writer, sheet_name='Feature_Importance')
        cv_df.to_excel(writer, sheet_name='Cross_Validation', index=False)
    print(f"  ✓ REE_Analysis_Complete.xlsx")
except Exception as e:
    print(f"  ⚠ Excel export failed: {e}")

print(f"\n  All outputs saved to: {os.path.abspath(OUTPUT_DIR)}/")


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 12: OPTIMAL CONDITIONS SEARCH
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  CELL 12: Optimal Conditions Prediction")
print("=" * 60)

# Grid search for optimal conditions using vectorized arrays
def predict_grid(nh4cl, mgcl2, na2co3, temp, time, sl_ratio, target):
    """Vectorized prediction for arrays of inputs."""
    vol_mL = sl_ratio * SAMPLE_MASS
    vol_L = vol_mL / 1000.0
    wt_nh4 = nh4cl * MW['NH4Cl'] * vol_L
    wt_mg = mgcl2 * MW['MgCl2'] * vol_L
    wt_na = na2co3 * MW['Na2CO3'] * vol_L
    total_reg = wt_nh4 + wt_mg + wt_na
    features = np.column_stack([
        nh4cl, mgcl2, na2co3, temp, time,
        sl_ratio, vol_mL, wt_nh4, wt_mg, wt_na, total_reg, sl_ratio
    ])
    X_s = scalers[target].transform(features)
    return models[target].predict(X_s)

nh4cl_vals = np.linspace(0.5, 2.0, 10)
mgcl2_vals = np.linspace(0.5, 2.0, 8)
na2co3_vals = np.linspace(0.5, 2.0, 8)
temp_vals = np.linspace(150, 200, 6)
time_vals = np.linspace(60, 500, 10)
sl_vals = np.linspace(20, 40, 6)

nh4_g, mg_g, na_g, T_g, t_g, sl_g = np.meshgrid(
    nh4cl_vals, mgcl2_vals, na2co3_vals, temp_vals, time_vals, sl_vals, indexing='ij'
)

nh4_flat = nh4_g.ravel()
mg_flat = mg_g.ravel()
na_flat = na_g.ravel()
T_flat = T_g.ravel()
t_flat = t_g.ravel()
sl_flat = sl_g.ravel()

print(f"\n  Searching for optimal conditions across {len(nh4_flat)} grid points (vectorized)...")
preds_ree = predict_grid(nh4_flat, mg_flat, na_flat, T_flat, t_flat, sl_flat, 'REE_pct')
best_idx = np.argmax(preds_ree)

best_params = {
    'NH4Cl_M': nh4_flat[best_idx],
    'MgCl2_M': mg_flat[best_idx],
    'Na2CO3_M': na_flat[best_idx],
    'T_C': T_flat[best_idx],
    't_min': t_flat[best_idx],
    'SL_ratio': sl_flat[best_idx]
}
best_ree = preds_ree[best_idx]

# Get all predictions at optimal
opt_r2 = predict_single(best_params['NH4Cl_M'], best_params['MgCl2_M'], best_params['Na2CO3_M'],
                        best_params['T_C'], best_params['t_min'], best_params['SL_ratio'], 'R2_mg_L')
opt_r3 = predict_single(best_params['NH4Cl_M'], best_params['MgCl2_M'], best_params['Na2CO3_M'],
                        best_params['T_C'], best_params['t_min'], best_params['SL_ratio'], 'R3_pct')

print(f"""
  ┌──────────────────────────────────────────────────────────┐
  │           PREDICTED OPTIMAL CONDITIONS                   │
  ├──────────────────────────────────────────────────────────┤
  │  NH₄Cl:       {best_params['NH4Cl_M']:6.2f} M                            │
  │  MgCl₂:       {best_params['MgCl2_M']:6.2f} M                            │
  │  Na₂CO₃:      {best_params['Na2CO3_M']:6.2f} M                            │
  │  Temperature:  {best_params['T_C']:6.1f} °C                           │
  │  Time:         {best_params['t_min']:6.1f} min                          │
  │  S/L Ratio:    {best_params['SL_ratio']:6.1f} mL/g                         │
  ├──────────────────────────────────────────────────────────┤
  │  Predicted REE%:  {best_ree:6.2f}%                            │
  │  Predicted R₂:    {opt_r2:6.3f} mg/L                          │
  │  Predicted R₃:    {opt_r3:6.2f}%                             │
  └──────────────────────────────────────────────────────────┘
""")


# %% ═══════════════════════════════════════════════════════════════════════════
#  CELL 13: SAMPLE PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  CELL 13: Sample Predictions")
print("=" * 60)

sample_conditions = [
    {'NH4Cl_M': 0.5,  'MgCl2_M': 0.75, 'Na2CO3_M': 0.75, 'T_C': 160, 't_min': 120, 'SL_ratio': 20},
    {'NH4Cl_M': 1.0,  'MgCl2_M': 1.0,  'Na2CO3_M': 1.0,  'T_C': 175, 't_min': 240, 'SL_ratio': 30},
    {'NH4Cl_M': 1.5,  'MgCl2_M': 1.5,  'Na2CO3_M': 1.5,  'T_C': 190, 't_min': 360, 'SL_ratio': 35},
    {'NH4Cl_M': 2.0,  'MgCl2_M': 2.0,  'Na2CO3_M': 1.0,  'T_C': 200, 't_min': 480, 'SL_ratio': 40},
]

print(f"\n  {'NH4Cl':>6s} {'MgCl2':>6s} {'Na2CO3':>7s} {'T(°C)':>6s} {'t(min)':>7s} {'S/L':>6s} │ "
      f"{'REE%':>7s} {'R2 mg/L':>8s} {'R3%':>7s}")
print("  " + "─" * 57 + "┼" + "─" * 28)

for cond in sample_conditions:
    ree = predict_single(cond['NH4Cl_M'], cond['MgCl2_M'], cond['Na2CO3_M'],
                         cond['T_C'], cond['t_min'], cond['SL_ratio'], 'REE_pct')
    r2 = predict_single(cond['NH4Cl_M'], cond['MgCl2_M'], cond['Na2CO3_M'],
                        cond['T_C'], cond['t_min'], cond['SL_ratio'], 'R2_mg_L')
    r3 = predict_single(cond['NH4Cl_M'], cond['MgCl2_M'], cond['Na2CO3_M'],
                        cond['T_C'], cond['t_min'], cond['SL_ratio'], 'R3_pct')
    print(f"  {cond['NH4Cl_M']:6.1f} {cond['MgCl2_M']:6.1f} {cond['Na2CO3_M']:7.1f} "
          f"{cond['T_C']:6.0f} {cond['t_min']:7.0f} {cond['SL_ratio']:6.0f} │ {ree:7.2f} {r2:8.3f} {r3:7.2f}")


# %% ═══════════════════════════════════════════════════════════════════════════
#  COMPLETE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n\n" + "=" * 60)
print("  ✓ ANALYSIS COMPLETE")
print("=" * 60)
print(f"""
  All results have been saved to: {os.path.abspath(OUTPUT_DIR)}/

  Files generated:
  ├── DOE_complete.csv              (Full experimental design + predictions)
  ├── feature_importance.csv        (RF feature importance scores)
  ├── cross_validation.csv          (CV performance metrics)
  ├── TEMPLATE_actual_data.csv      (Fill in your actual experimental results)
  ├── REE_Analysis_Complete.xlsx    (All data in one Excel workbook)
  ├── Fig1_feature_importance.png   (Feature importance bar charts)
  ├── Fig2_parity_plots.png         (Predicted vs estimated)
  ├── Fig3_response_surface_T_t.png (Temperature vs time contours)
  ├── Fig4_response_surface_NH4Cl_Na2CO3.png
  ├── Fig5_correlation_matrix.png   (Feature–target correlations)
  ├── Fig6_factor_effects.png       (Single-factor effect curves)
  ├── Fig7_distributions.png        (Output distributions)
  └── models/                       (Saved RF models for reuse)

  NEXT STEPS:
  ──────────────────────────────────────────────────────────
  1. Review the DOE matrix (DOE_complete.csv)
  2. Conduct all {n_runs} experiments in the autoclave reactor
  3. Record actual REE%, R₂, R₃ in TEMPLATE_actual_data.csv
  4. Run comparison: python ree_reactor_model.py --compare analysis_results/TEMPLATE_actual_data.csv
  5. Update the paper with predicted vs actual results
""")
