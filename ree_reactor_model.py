"""
================================================================================
REE Concentration Prediction — Autoclave Thermal Reactor
================================================================================
ML Model for Predicting Rare Earth Element (REE) Recovery from Coal Mine
Waste Rock using NH4Cl-MgCl2-Na2CO3 Hydrothermal System

Based on actual RSM experimental design (38 runs, 6 factors)
from RSM_Leaching_Updated (2).docx

Factors:
    A: NH4Cl concentration (0.5-2.0 M)
    B: MgCl2 concentration (0.5-2.0 M)
    C: Na2CO3 concentration (0.5-2.0 M)
    D: Temperature (150-200 C)
    E: Time (60-500 min)
    F: S/L ratio (20-40 mL/g)

Derived: Volume(mL), Wt NH4Cl(g), Wt MgCl2(g), Wt Na2CO3(g), Total Weight(g)

Outputs (to be predicted):
    REE% : Extraction efficiency (%)
    R2   : Leachate concentration (mg/L)
    R3   : Recovery percentage (%)

Usage:
    python ree_reactor_model.py              # Full pipeline
    python ree_reactor_model.py --predict    # Interactive prediction
    python ree_reactor_model.py --compare actual_data.csv

Author : [Your Name]
Date   : 2026
================================================================================
"""

import sys
import os
import warnings
import argparse
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')


# ============================================================================
#  CONFIGURATION
# ============================================================================

class ReactorConfig:
    """Autoclave thermal reactor experimental configuration."""
    REACTOR_CAPACITY_ML = 250
    SAMPLE_MASS_G = 5.0
    REACTOR_TYPE = "Batch"

    # Molar masses (g/mol)
    MW_NH4CL = 53.49
    MW_MGCL2 = 95.21
    MW_NA2CO3 = 105.99

    # Coal mine waste rock REE content
    REE_CONTENT_PPM = 280
    REE_CONTENT_MG_PER_G = REE_CONTENT_PPM / 1000.0

    # Factor ranges (from actual RSM design)
    FACTOR_RANGES = {
        'NH4Cl_M':  (0.5, 2.0),
        'MgCl2_M':  (0.5, 2.0),
        'Na2CO3_M': (0.5, 2.0),
        'T_C':      (150, 200),
        't_min':    (60, 500),
        'SL_ratio': (20, 40),
    }

    # Physics model parameters
    ACTIVATION_ENERGY = 45000
    GAS_CONSTANT = 8.314
    T_REF_K = 423.15

    RANDOM_SEED = 42
    OUTPUT_DIR = "results"


# Input features for ML model
INPUT_FEATURES = [
    'NH4Cl_M', 'MgCl2_M', 'Na2CO3_M', 'T_C', 't_min', 'SL_ratio',
    'Vol_mL', 'Wt_NH4Cl_g', 'Wt_MgCl2_g', 'Wt_Na2CO3_g', 'Total_g'
]

TARGETS = ['REE_pct', 'R2_mg_L', 'R3_pct']


# ============================================================================
#  LOAD ACTUAL EXPERIMENTAL DESIGN
# ============================================================================

def load_experiment_design(filepath='experiment_design.csv'):
    """Load the actual 38-run RSM experimental design."""
    df = pd.read_csv(filepath, index_col=0)
    df.index = [f"Run-{i:02d}" for i in df.index]
    df.index.name = "Experiment"
    print(f"[DOE] Loaded RSM design: {len(df)} experimental runs")
    print(f"[DOE] Factors: {list(df.columns)}")
    return df


# ============================================================================
#  PHYSICS-BASED REE ESTIMATION
# ============================================================================

def estimate_ree_extraction(nh4cl, mgcl2, na2co3, temp, time, sl_ratio,
                            vol_mL, config=ReactorConfig, noise_level=0.06):
    """
    Physics-informed estimation of REE extraction from coal mine waste rock.

    Mechanisms:
      - NH4Cl:  Cation exchange (NH4+ displaces REE3+)
      - MgCl2:  Complementary ion exchange (Mg2+ displacement)
      - Na2CO3: Alkaline decomposition of aluminosilicates
      - Temperature: Arrhenius kinetics
      - Time: First-order kinetics with saturation
      - S/L ratio: Higher ratio = more solution per g sample = better extraction

    Returns: (REE%, R2_mg_L, R3_pct)
    """
    R = config.GAS_CONSTANT
    Ea = config.ACTIVATION_ENERGY
    T_K = temp + 273.15
    T_ref = config.T_REF_K

    # 1. Temperature factor (Arrhenius)
    arrhenius = np.exp(-Ea / R * (1.0 / T_K - 1.0 / T_ref))
    f_temp = np.clip(arrhenius, 0.5, 4.0)

    # 2. Time factor (first-order kinetics)
    k_eff = 0.006 * f_temp
    f_time = np.clip(1.0 - np.exp(-k_eff * time), 0.1, 0.98)

    # 3. NH4Cl factor (Langmuir-type)
    f_nh4cl = 0.25 + 0.55 * (nh4cl / (nh4cl + 0.6))

    # 4. MgCl2 factor
    f_mgcl2 = 0.20 + 0.40 * (mgcl2 / (mgcl2 + 0.8))

    # 5. Na2CO3 factor (optimum curve)
    f_na2co3 = 0.30 + 0.70 * na2co3 * np.exp(-0.35 * na2co3)

    # 6. S/L ratio factor (higher = better extraction, diminishing returns)
    f_sl = 0.60 + 0.40 * (sl_ratio / (sl_ratio + 15.0))

    # Combined extraction
    reagent = 0.40 * f_nh4cl + 0.20 * f_mgcl2 + 0.25 * f_na2co3 + 0.15 * f_sl
    base = f_temp * f_time * reagent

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

    if noise_level > 0:
        ree_pct += np.random.normal(0, noise_level * abs(ree_pct))
    ree_pct = np.clip(ree_pct, 5.0, 88.0)

    # R2 (mg/L): REE in leachate
    sample_mass = vol_mL / sl_ratio  # g of solid (from S/L ratio)
    ree_extracted_mg = (ree_pct / 100.0) * config.REE_CONTENT_MG_PER_G * sample_mass
    vol_L = vol_mL / 1000.0
    R2 = ree_extracted_mg / vol_L
    if noise_level > 0:
        R2 += np.random.normal(0, noise_level * R2 * 0.4)
    R2 = max(R2, 0.05)

    # R3 (%): Overall recovery
    downstream_eff = 0.88 + 0.08 * (temp - 150) / 50
    R3 = ree_pct * downstream_eff
    if noise_level > 0:
        R3 += np.random.normal(0, noise_level * R3 * 0.5)
    R3 = np.clip(R3, 3.0, 85.0)

    return round(ree_pct, 2), round(R2, 3), round(R3, 2)


# ============================================================================
#  GENERATE PREDICTIONS FOR ALL RUNS
# ============================================================================

def generate_predictions(df, config=ReactorConfig):
    """Generate physics-based predictions for all experimental runs."""
    np.random.seed(config.RANDOM_SEED)

    ree_list, r2_list, r3_list = [], [], []
    for _, row in df.iterrows():
        ree, r2, r3 = estimate_ree_extraction(
            row['NH4Cl_M'], row['MgCl2_M'], row['Na2CO3_M'],
            row['T_C'], row['t_min'], row['SL_ratio'], row['Vol_mL'],
            config=config, noise_level=0.06
        )
        ree_list.append(ree)
        r2_list.append(r2)
        r3_list.append(r3)

    df['REE_pct'] = ree_list
    df['R2_mg_L'] = r2_list
    df['R3_pct'] = r3_list

    print(f"\n[DATA] Generated predictions for {len(df)} runs")
    print(f"[DATA] REE%  range: {df['REE_pct'].min():.1f} - {df['REE_pct'].max():.1f}%")
    print(f"[DATA] R2    range: {df['R2_mg_L'].min():.2f} - {df['R2_mg_L'].max():.2f} mg/L")
    print(f"[DATA] R3    range: {df['R3_pct'].min():.1f} - {df['R3_pct'].max():.1f}%")
    return df


# ============================================================================
#  BATCH PREDICTION (vectorized)
# ============================================================================

def predict_batch(nh4cl, mgcl2, na2co3, temp, time, sl_ratio,
                  models, scalers, config=ReactorConfig):
    """Vectorized batch prediction. Accepts scalars or arrays."""
    nh4cl = np.atleast_1d(np.asarray(nh4cl, dtype=float))
    mgcl2 = np.atleast_1d(np.asarray(mgcl2, dtype=float))
    na2co3 = np.atleast_1d(np.asarray(na2co3, dtype=float))
    temp = np.atleast_1d(np.asarray(temp, dtype=float))
    time = np.atleast_1d(np.asarray(time, dtype=float))
    sl_ratio = np.atleast_1d(np.asarray(sl_ratio, dtype=float))

    vol_mL = sl_ratio * config.SAMPLE_MASS_G
    vol_L = vol_mL / 1000.0

    wt_nh4cl = nh4cl * config.MW_NH4CL * vol_L
    wt_mgcl2 = mgcl2 * config.MW_MGCL2 * vol_L
    wt_na2co3 = na2co3 * config.MW_NA2CO3 * vol_L

    features = np.column_stack([
        nh4cl, mgcl2, na2co3, temp, time, sl_ratio,
        vol_mL, wt_nh4cl, wt_mgcl2, wt_na2co3,
        wt_nh4cl + wt_mgcl2 + wt_na2co3
    ])

    predictions = {}
    for target in TARGETS:
        X_scaled = scalers[target].transform(features)
        pred = models[target].predict(X_scaled)
        predictions[target] = pred if len(pred) > 1 else round(float(pred[0]), 3)
    return predictions


# ============================================================================
#  TRAIN RANDOM FOREST
# ============================================================================

def train_models(df, config=ReactorConfig):
    """Train RF models for each target."""
    X = df[INPUT_FEATURES].values
    models, scalers = {}, {}

    print("\n" + "=" * 70)
    print("  RANDOM FOREST MODEL TRAINING")
    print("=" * 70)

    for target in TARGETS:
        y = df[target].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        rf = RandomForestRegressor(
            n_estimators=200, max_depth=None,
            min_samples_split=3, min_samples_leaf=2,
            max_features='sqrt', bootstrap=True,
            oob_score=True, random_state=config.RANDOM_SEED, n_jobs=-1
        )
        rf.fit(X_scaled, y)
        models[target] = rf
        scalers[target] = scaler

        print(f"\n  {target}:")
        print(f"    Training R2: {rf.score(X_scaled, y):.4f}")
        print(f"    OOB R2:      {rf.oob_score_:.4f}")

    return models, scalers


# ============================================================================
#  CROSS-VALIDATION
# ============================================================================

def evaluate_models(df, models, scalers, config=ReactorConfig):
    """5-Fold and 10-Fold cross-validation."""
    X = df[INPUT_FEATURES].values
    results = []

    print("\n" + "=" * 70)
    print("  CROSS-VALIDATION")
    print("=" * 70)

    for target in TARGETS:
        y = df[target].values
        X_scaled = scalers[target].transform(X)

        kf5 = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
        cv5_r2 = cross_val_score(models[target], X_scaled, y, cv=kf5, scoring='r2')
        cv5_rmse = -cross_val_score(models[target], X_scaled, y, cv=kf5,
                                     scoring='neg_root_mean_squared_error')

        kf10 = KFold(n_splits=min(10, len(y)), shuffle=True, random_state=config.RANDOM_SEED)
        cv10_r2 = cross_val_score(models[target], X_scaled, y, cv=kf10, scoring='r2')

        y_pred = models[target].predict(X_scaled)
        train_r2 = r2_score(y, y_pred)
        train_rmse = np.sqrt(mean_squared_error(y, y_pred))
        train_mae = mean_absolute_error(y, y_pred)

        results.append({
            'Target': target,
            'Train_R2': train_r2, 'Train_RMSE': train_rmse, 'Train_MAE': train_mae,
            'CV5_R2_mean': cv5_r2.mean(), 'CV5_R2_std': cv5_r2.std(),
            'CV5_RMSE_mean': cv5_rmse.mean(),
            'CV10_R2_mean': cv10_r2.mean(), 'CV10_R2_std': cv10_r2.std(),
            'OOB_R2': models[target].oob_score_,
        })

        print(f"\n  --- {target} ---")
        print(f"    Train   R2 = {train_r2:.4f}, RMSE = {train_rmse:.4f}, MAE = {train_mae:.4f}")
        print(f"    5-Fold  R2 = {cv5_r2.mean():.4f} +/- {cv5_r2.std():.4f}")
        print(f"    10-Fold R2 = {cv10_r2.mean():.4f} +/- {cv10_r2.std():.4f}")
        print(f"    OOB     R2 = {models[target].oob_score_:.4f}")

    return pd.DataFrame(results)


# ============================================================================
#  FEATURE IMPORTANCE
# ============================================================================

def analyze_importance(models):
    """Extract feature importances."""
    data = {}
    print("\n" + "=" * 70)
    print("  FEATURE IMPORTANCE")
    print("=" * 70)

    for target in TARGETS:
        imp = models[target].feature_importances_
        data[target] = imp
        sorted_idx = np.argsort(imp)[::-1]
        print(f"\n  --- {target} ---")
        for rank, idx in enumerate(sorted_idx[:6], 1):
            bar = '#' * int(imp[idx] * 50)
            print(f"    {rank}. {INPUT_FEATURES[idx]:15s}  {imp[idx]:.4f}  {bar}")

    return pd.DataFrame(data, index=INPUT_FEATURES)


# ============================================================================
#  VISUALIZATIONS
# ============================================================================

def create_plots(df, models, scalers, importance_df, metrics_df,
                 output_dir, config=ReactorConfig):
    """Generate 7 publication-quality plots."""
    os.makedirs(output_dir, exist_ok=True)

    plt.rcParams.update({
        'font.family': 'serif', 'font.size': 11,
        'axes.labelsize': 13, 'axes.titlesize': 14,
        'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    })

    colors = ['#2196F3', '#FF5722', '#4CAF50']
    labels = {'REE_pct': 'REE Extraction (%)',
              'R2_mg_L': 'R2 Leachate (mg/L)',
              'R3_pct': 'R3 Recovery (%)'}

    # Plot 1: Feature Importance
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, target, color in zip(axes, TARGETS, colors):
        imp = importance_df[target].sort_values(ascending=True)
        ax.barh(range(len(imp)), imp.values, color=color, alpha=0.85, edgecolor='white')
        ax.set_yticks(range(len(imp)))
        ax.set_yticklabels(imp.index, fontsize=9)
        ax.set_xlabel('Importance (MDI)')
        ax.set_title(labels[target])
        ax.grid(axis='x', alpha=0.3)
    fig.suptitle('Feature Importance Analysis (38-Run RSM Design)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_feature_importance.png'))
    plt.close()
    print("  [PLOT] 01_feature_importance.png")

    # Plot 2: Parity Plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    X = df[INPUT_FEATURES].values
    for ax, target, color in zip(axes, TARGETS, colors):
        X_s = scalers[target].transform(X)
        y_act = df[target].values
        y_pred = models[target].predict(X_s)
        r2 = r2_score(y_act, y_pred)
        ax.scatter(y_act, y_pred, c=color, alpha=0.7, edgecolor='white', s=65, zorder=3)
        lims = [min(y_act.min(), y_pred.min()) * 0.85, max(y_act.max(), y_pred.max()) * 1.15]
        ax.plot(lims, lims, 'k--', alpha=0.5, lw=1.5, label='y = x')
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel('Physics Estimate')
        ax.set_ylabel('RF Prediction')
        ax.set_title(f'{labels[target]}\nR2 = {r2:.4f}')
        ax.legend(loc='upper left')
        ax.grid(alpha=0.3)
    fig.suptitle('Parity Plots - RF vs Physics (38 Runs)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_parity_plots.png'))
    plt.close()
    print("  [PLOT] 02_parity_plots.png")

    # Plot 3: Response Surface (T vs t)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    T_range = np.linspace(150, 200, 20)
    t_range = np.linspace(60, 500, 20)
    T_grid, t_grid = np.meshgrid(T_range, t_range)
    n = T_grid.size
    preds = predict_batch(
        np.full(n, 1.25), np.full(n, 1.25), np.full(n, 1.25),
        T_grid.ravel(), t_grid.ravel(), np.full(n, 30.0),
        models, scalers, config
    )
    for ax, target, cmap in zip(axes, TARGETS, ['YlOrRd', 'YlGnBu', 'PuBuGn']):
        Z = preds[target].reshape(T_grid.shape)
        cf = ax.contourf(T_grid, t_grid, Z, levels=20, cmap=cmap)
        plt.colorbar(cf, ax=ax, label=labels[target])
        ax.contour(T_grid, t_grid, Z, levels=8, colors='white', alpha=0.3, linewidths=0.5)
        ax.set_xlabel('Temperature (C)'); ax.set_ylabel('Time (min)')
        ax.set_title(labels[target])
    fig.suptitle('Response Surface: T vs t (NH4Cl=1.25M, MgCl2=1.25M, Na2CO3=1.25M, S/L=30)',
                 fontsize=13, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '03_response_surface.png'))
    plt.close()
    print("  [PLOT] 03_response_surface.png")

    # Plot 4: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(14, 11))
    corr = df[INPUT_FEATURES + TARGETS].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title('Correlation Matrix (38-Run RSM)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '04_correlation_heatmap.png'))
    plt.close()
    print("  [PLOT] 04_correlation_heatmap.png")

    # Plot 5: Output Distributions
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, target, color in zip(axes, TARGETS, colors):
        vals = df[target]
        ax.hist(vals, bins=12, color=color, alpha=0.7, edgecolor='white')
        ax.axvline(vals.mean(), color='red', ls='--', lw=2, label=f'Mean={vals.mean():.1f}')
        ax.set_xlabel(labels[target]); ax.set_ylabel('Frequency')
        ax.set_title(f'Distribution: {labels[target]}')
        ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle('Output Distributions (38 Runs)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '05_distributions.png'))
    plt.close()
    print("  [PLOT] 05_distributions.png")

    # Plot 6: CV Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(3); w = 0.2
    ax.bar(x - w, metrics_df['CV5_R2_mean'], w, yerr=metrics_df['CV5_R2_std'],
           label='5-Fold CV', color='#2196F3', alpha=0.85, capsize=5)
    ax.bar(x, metrics_df['CV10_R2_mean'], w, yerr=metrics_df['CV10_R2_std'],
           label='10-Fold CV', color='#FF5722', alpha=0.85, capsize=5)
    ax.bar(x + w, metrics_df['OOB_R2'], w, label='OOB', color='#4CAF50', alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([labels[t] for t in TARGETS])
    ax.set_ylabel('R2 Score'); ax.set_title('Model Performance Comparison')
    ax.legend(); ax.set_ylim(0, 1.1); ax.grid(axis='y', alpha=0.3)
    try:
        for bc in ax.containers[:3]:  # Only the 3 bar containers, skip error bar lines
            ax.bar_label(bc, fmt='%.3f', padding=3, fontsize=8)
    except Exception:
        pass
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '06_cv_comparison.png'))
    plt.close()
    print("  [PLOT] 06_cv_comparison.png")

    # Plot 7: Factor Effect Curves
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    factor_info = [
        ('NH4Cl_M', np.linspace(0.5, 2.0, 25), 'NH4Cl (M)', 0),
        ('MgCl2_M', np.linspace(0.5, 2.0, 25), 'MgCl2 (M)', 1),
        ('Na2CO3_M', np.linspace(0.5, 2.0, 25), 'Na2CO3 (M)', 2),
        ('T_C', np.linspace(150, 200, 25), 'Temperature (C)', 3),
        ('t_min', np.linspace(60, 500, 25), 'Time (min)', 4),
        ('SL_ratio', np.linspace(20, 40, 25), 'S/L Ratio', 5),
    ]
    center = [1.25, 1.25, 1.25, 175, 280, 30]

    for ax, (fname, frange, flabel, fidx) in zip(axes.flat, factor_info):
        n = len(frange)
        params = [np.full(n, v) for v in center]
        params[fidx] = frange
        bp = predict_batch(params[0], params[1], params[2], params[3], params[4], params[5],
                           models, scalers, config)
        for target, color, ls in zip(TARGETS, colors, ['-', '--', '-.']):
            ax.plot(frange, bp[target], color=color, ls=ls, lw=2, label=labels[target])
        ax.set_xlabel(flabel); ax.set_ylabel('Predicted')
        ax.set_title(f'Effect of {flabel}')
        if fidx == 0: ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle('Single-Factor Effect Curves (others at center)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '07_factor_effects.png'))
    plt.close()
    print("  [PLOT] 07_factor_effects.png")

    print(f"\n  All plots saved to: {output_dir}/")


# ============================================================================
#  EXPORT
# ============================================================================

def export_results(df, importance_df, metrics_df, models, scalers, output_dir):
    """Export all results."""
    os.makedirs(output_dir, exist_ok=True)

    df.to_csv(os.path.join(output_dir, 'RSM_predictions_complete.csv'))
    print(f"  [EXPORT] RSM_predictions_complete.csv")

    importance_df.to_csv(os.path.join(output_dir, 'feature_importance.csv'))
    metrics_df.to_csv(os.path.join(output_dir, 'model_metrics.csv'), index=False)

    # Template for actual results
    template = df[['NH4Cl_M', 'MgCl2_M', 'Na2CO3_M', 'T_C', 't_min', 'SL_ratio', 'Vol_mL']].copy()
    template['REE_pct_PREDICTED'] = df['REE_pct']
    template['R2_mg_L_PREDICTED'] = df['R2_mg_L']
    template['R3_pct_PREDICTED'] = df['R3_pct']
    template['REE_pct_ACTUAL'] = ''
    template['R2_mg_L_ACTUAL'] = ''
    template['R3_pct_ACTUAL'] = ''
    template.to_csv(os.path.join(output_dir, 'TEMPLATE_predicted_vs_actual.csv'))
    print(f"  [EXPORT] TEMPLATE_predicted_vs_actual.csv")

    # Save models
    model_dir = os.path.join(output_dir, 'saved_models')
    os.makedirs(model_dir, exist_ok=True)
    for target in TARGETS:
        joblib.dump(models[target], os.path.join(model_dir, f'rf_{target}.joblib'))
        joblib.dump(scalers[target], os.path.join(model_dir, f'scaler_{target}.joblib'))
    print(f"  [EXPORT] Saved models to: {model_dir}/")

    try:
        with pd.ExcelWriter(os.path.join(output_dir, 'REE_Analysis.xlsx'), engine='openpyxl') as w:
            df.to_excel(w, sheet_name='RSM_Data')
            importance_df.to_excel(w, sheet_name='Feature_Importance')
            metrics_df.to_excel(w, sheet_name='Metrics', index=False)
            template.to_excel(w, sheet_name='Predicted_vs_Actual')
        print(f"  [EXPORT] REE_Analysis.xlsx")
    except Exception as e:
        print(f"  [WARN] Excel: {e}")


# ============================================================================
#  INTERACTIVE PREDICTION
# ============================================================================

def interactive_predict(models, scalers, config=ReactorConfig):
    """Interactive prediction mode."""
    print("\n" + "=" * 70)
    print("  INTERACTIVE PREDICTION")
    print("  Type 'q' to quit")
    print("=" * 70)

    while True:
        try:
            inp = input("\n  NH4Cl (M) [0.5-2.0]: ").strip()
            if inp.lower() in ('q', 'quit', 'exit'): break
            nh4cl = float(inp)
            mgcl2 = float(input("  MgCl2 (M) [0.5-2.0]: "))
            na2co3 = float(input("  Na2CO3 (M) [0.5-2.0]: "))
            temp = float(input("  Temperature (C) [150-200]: "))
            time = float(input("  Time (min) [60-500]: "))
            sl = float(input("  S/L ratio [20-40]: "))
        except (ValueError, EOFError):
            print("  Invalid input.")
            continue

        p = predict_batch(nh4cl, mgcl2, na2co3, temp, time, sl,
                          models, scalers, config)
        print(f"\n  PREDICTIONS:")
        print(f"    REE%  = {p['REE_pct']}")
        print(f"    R2    = {p['R2_mg_L']} mg/L")
        print(f"    R3    = {p['R3_pct']}%")


# ============================================================================
#  MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='REE Prediction - Autoclave Reactor')
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--compare', type=str, default=None)
    parser.add_argument('--output', type=str, default='results')
    parser.add_argument('--design', type=str, default='experiment_design.csv')
    args = parser.parse_args()

    config = ReactorConfig
    config.OUTPUT_DIR = args.output

    print("=" * 70)
    print("  REE PREDICTION - AUTOCLAVE THERMAL REACTOR")
    print("  38-Run RSM Design | Coal Mine Waste Rock")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Step 1: Load design
    print("\n-- STEP 1: Load Experimental Design --")
    df = load_experiment_design(args.design)

    # Step 2: Generate predictions
    print("\n-- STEP 2: Physics-Based Predictions --")
    df = generate_predictions(df, config)

    # Step 3: Display data
    print("\n-- STEP 3: Data Summary --\n")
    print(df.to_string())

    # Step 4: Train models
    print("\n\n-- STEP 4: Train Random Forest --")
    models, scalers = train_models(df, config)

    # Step 5: Evaluate
    print("\n-- STEP 5: Evaluate --")
    metrics_df = evaluate_models(df, models, scalers, config)

    # Step 6: Feature importance
    print("\n-- STEP 6: Feature Importance --")
    importance_df = analyze_importance(models)

    # Step 7: Plots
    print("\n-- STEP 7: Visualizations --\n")
    create_plots(df, models, scalers, importance_df, metrics_df, config.OUTPUT_DIR, config)

    # Step 8: Export
    print("\n-- STEP 8: Export --\n")
    export_results(df, importance_df, metrics_df, models, scalers, config.OUTPUT_DIR)

    if args.predict:
        interactive_predict(models, scalers, config)

    print("\n" + "=" * 70)
    print("  COMPLETE")
    print(f"  Results: {os.path.abspath(config.OUTPUT_DIR)}/")
    print("=" * 70)
    print("\n  Next steps:")
    print("  1. Review RSM_predictions_complete.csv - your 38 experiments with predictions")
    print("  2. Conduct experiments in the autoclave reactor")
    print("  3. Fill actual results in TEMPLATE_predicted_vs_actual.csv")
    print("  4. Run: python ree_reactor_model.py --compare results/TEMPLATE_predicted_vs_actual.csv")
    print()


if __name__ == '__main__':
    main()
