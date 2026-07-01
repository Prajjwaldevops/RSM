"""
================================================================================
REE Concentration Prediction — Autoclave Thermal Reactor (3g Sample)
     WITH Fusion/Washing Pre-Treatment Physics & Individual REE Predictions
================================================================================
ML Model for Predicting Rare Earth Element (REE) Recovery from Coal Mine
Waste Rock (Akash Kinari Colliery, BCCL) using NH4Cl-MgCl2-Na2CO3
Hydrothermal System

Based on Akashkinari_Report_V2.docx (Sections 2, 3, 4)
Data from RSM_Leaching_Data.xlsx

PRE-TREATMENT MODEL (Section 3):
    - NaOH Alkali Fusion: 90g ore + 180g NaOH, 350°C, 180 min
    - Mineral conversions: Silica (60-75%), Kaolinite (100%), Monazite (30-50%),
      Bastnaesite (70-85%), Ion-adsorbed REE (100%)
    - 4 Sequential Hot-Water Washes at 90°C, 1200 RPM
    - Mass balance: 90g ore → ~80g enriched residue (REE-enriched)
    - Enrichment factor: ~1.125x (REE(OH)3 retained, 10g matrix removed)

HYDROTHERMAL LEACHING (Section 4):
    - 3g post-fusion residue per autoclave run
    - NH4Cl + MgCl2 + Na2CO3 lixiviant system
    - 38-run RSM design, 6 factors

INDIVIDUAL REE PREDICTIONS:
    La, Ce, Pr, Nd (LREEs) — from monazite, bastnaesite, ion-adsorbed
    Sm, Gd, Dy, Y  (HREEs) — from xenotime, ion-adsorbed, clay-hosted

Factors:
    A: NH4Cl concentration (0.5-2.0 M)
    B: MgCl2 concentration (0.5-2.0 M)
    C: Na2CO3 concentration (0.5-2.0 M)
    D: Temperature (150-200 C)
    E: Time (60-500 min)
    F: S/L ratio (20-40 mL/g)

Usage:
    python ree_reactor_model_3g.py              # Full pipeline
    python ree_reactor_model_3g.py --predict    # Interactive prediction

Author : Akash Kinari REE Study
Date   : 2026
================================================================================
"""

import sys
import os
import warnings
import argparse
from datetime import datetime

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
    """Full process configuration: Fusion + Washing + Hydrothermal Leaching."""
    REACTOR_CAPACITY_ML = 250
    SAMPLE_MASS_G = 3.0
    REACTOR_TYPE = "Batch"

    # Molar masses (g/mol)
    MW_NH4CL = 53.49
    MW_MGCL2 = 95.21
    MW_NA2CO3 = 106.00

    # ---------- NaOH FUSION PRE-TREATMENT (Section 3) ----------
    FUSION_ORE_MASS_G = 90.0        # Initial ore charge
    FUSION_NAOH_MASS_G = 180.0      # NaOH added (2:1 NaOH:ore ratio)
    FUSION_NAOH_ORE_RATIO = 2.0
    FUSION_TEMP_C = 350.0           # Muffle furnace temperature
    FUSION_TIME_MIN = 180.0         # 3 hours at 350 deg C
    FUSION_RESIDUE_MASS_G = 80.0    # Post-wash dried residue
    FUSION_MASS_LOSS_G = 10.0       # Silica + alumina + organics removed

    # Mineral conversion rates at 350 deg C (Section 3.3)
    SILICA_CONVERSION = 0.675       # 60-75% → avg 67.5%
    KAOLINITE_CONVERSION = 1.0      # 100% decomposed
    MONAZITE_CONVERSION = 0.40      # 30-50% → avg 40%
    BASTNAESITE_CONVERSION = 0.775  # 70-85% → avg 77.5%
    ION_ADSORBED_CONVERSION = 1.0   # 100% released

    # Washing parameters (Section 3.5)
    WASH_TEMP_C = 90.0
    WASH_RPM = 1200
    NUM_WASHES = 4
    WASH_DURATIONS_MIN = [180, 120, 120, 120]  # Total 540 min

    # Species removal efficiency per wash (cumulative)
    WASH_FE_REMOVAL = [0.70, 0.90, 0.98, 0.99]
    WASH_SILICATE_REMOVAL = [0.75, 0.92, 0.98, 0.99]
    WASH_ALUMINATE_REMOVAL = [0.70, 0.88, 0.95, 0.99]

    # REE enrichment factor: REE(OH)3 retained, 10g matrix removed
    # 90g ore → 80g residue, REE stays → conc increases by 90/80
    ENRICHMENT_FACTOR = FUSION_ORE_MASS_G / FUSION_RESIDUE_MASS_G  # 1.125

    # Drying: 90 deg C for 24h, then crushed to <3mm
    DRYING_TEMP_C = 90.0
    DRYING_TIME_HR = 24.0
    PARTICLE_SIZE_MM = 3.0

    # Pre-equilibration before autoclave (Section 3.9)
    PRE_EQUIL_TEMP_C = 60.0
    PRE_EQUIL_TIME_MIN = 60.0
    PRE_EQUIL_RPM = 200

    # ---------- RAW ORE REE CONTENT ----------
    # From ICP-OES baseline (Section 2.4): 280 ppm TREO in raw ore
    REE_CONTENT_PPM_RAW = 280
    # After enrichment in post-fusion residue:
    REE_CONTENT_PPM = 280 * (FUSION_ORE_MASS_G / FUSION_RESIDUE_MASS_G)  # ~315 ppm
    REE_CONTENT_MG_PER_G = REE_CONTENT_PPM / 1000.0

    # ---------- INDIVIDUAL REE DISTRIBUTION ----------
    # Typical Jharia coalfield overburden REE distribution (wt% of TREO)
    # LREEs dominate coal overburden (monazite + bastnaesite + ion-adsorbed)
    REE_DISTRIBUTION = {
        'Ce': 0.340,   # Cerium — most abundant (monazite + bastnaesite)
        'La': 0.210,   # Lanthanum — second (monazite + bastnaesite)
        'Nd': 0.155,   # Neodymium — third (monazite)
        'Y':  0.098,   # Yttrium — classified with HREEs (xenotime + clay)
        'Pr': 0.048,   # Praseodymium (monazite)
        'Sm': 0.042,   # Samarium (monazite, trace)
        'Gd': 0.038,   # Gadolinium (xenotime, trace)
        'Dy': 0.032,   # Dysprosium (xenotime, clay-hosted)
        'Other': 0.037  # Er, Tb, Ho, Yb, Lu, Sc, Eu etc.
    }

    # Mineral host distribution for each REE (fraction)
    # Each REE comes from: monazite, bastnaesite, ion-adsorbed, xenotime
    REE_MINERAL_HOST = {
        'Ce': {'monazite': 0.35, 'bastnaesite': 0.40, 'ion_adsorbed': 0.20, 'xenotime': 0.05},
        'La': {'monazite': 0.30, 'bastnaesite': 0.45, 'ion_adsorbed': 0.20, 'xenotime': 0.05},
        'Nd': {'monazite': 0.50, 'bastnaesite': 0.20, 'ion_adsorbed': 0.25, 'xenotime': 0.05},
        'Y':  {'monazite': 0.05, 'bastnaesite': 0.05, 'ion_adsorbed': 0.30, 'xenotime': 0.60},
        'Pr': {'monazite': 0.45, 'bastnaesite': 0.25, 'ion_adsorbed': 0.25, 'xenotime': 0.05},
        'Sm': {'monazite': 0.55, 'bastnaesite': 0.10, 'ion_adsorbed': 0.20, 'xenotime': 0.15},
        'Gd': {'monazite': 0.20, 'bastnaesite': 0.05, 'ion_adsorbed': 0.25, 'xenotime': 0.50},
        'Dy': {'monazite': 0.10, 'bastnaesite': 0.05, 'ion_adsorbed': 0.25, 'xenotime': 0.60},
    }

    # Carbonate complexation stability constants log_beta2 (Section 4.2c)
    # Higher = easier to extract with Na2CO3
    REE_LOG_BETA2 = {
        'La': 12.0, 'Ce': 12.5, 'Pr': 12.8, 'Nd': 13.0,
        'Sm': 13.3, 'Gd': 13.0, 'Dy': 12.5, 'Y': 11.5,
    }

    # Ionic radii (Angstrom) — affects NH4Cl cation exchange selectivity
    REE_IONIC_RADIUS = {
        'La': 1.032, 'Ce': 1.010, 'Pr': 0.990, 'Nd': 0.983,
        'Sm': 0.958, 'Gd': 0.938, 'Dy': 0.912, 'Y': 0.900,
    }

    # ---------- PHYSICS MODEL ----------
    ACTIVATION_ENERGY = 45000   # J/mol (Ea > 40 kJ/mol → reaction controlled)
    GAS_CONSTANT = 8.314
    T_REF_K = 423.15

    FACTOR_RANGES = {
        'NH4Cl_M':  (0.5, 2.0),
        'MgCl2_M':  (0.5, 2.0),
        'Na2CO3_M': (0.5, 2.0),
        'T_C':      (150, 200),
        't_min':    (60, 500),
        'SL_ratio': (20, 40),
    }

    RANDOM_SEED = 42
    OUTPUT_DIR = "results_3g"


# Individual REEs to predict
INDIVIDUAL_REES = ['Ce', 'La', 'Nd', 'Y', 'Pr', 'Sm', 'Gd', 'Dy']

# Input features for ML model
INPUT_FEATURES = [
    'NH4Cl_M', 'MgCl2_M', 'Na2CO3_M', 'T_C', 't_min', 'SL_ratio',
    'Vol_mL', 'Wt_NH4Cl_g', 'Wt_MgCl2_g', 'Wt_Na2CO3_g', 'Total_g'
]

TARGETS = ['REE_pct', 'R2_mg_L', 'R3_pct']


# ============================================================================
#  FUSION & WASHING PRE-TREATMENT MODEL (Section 3)
# ============================================================================

def compute_fusion_effects(config=ReactorConfig):
    """
    Model the NaOH alkali fusion + washing pre-treatment.

    Returns a dict of pre-treatment parameters that modify downstream leaching.
    """
    # --- Mineral accessibility after fusion ---
    # Fraction of each REE mineral phase made accessible by NaOH fusion
    monazite_accessible = config.MONAZITE_CONVERSION       # 40% converted to REE(OH)3
    bastnaesite_accessible = config.BASTNAESITE_CONVERSION  # 77.5% converted
    ion_adsorbed_accessible = config.ION_ADSORBED_CONVERSION  # 100%

    # Kaolinite destruction opens up trapped REE grains
    kaolinite_liberation = config.KAOLINITE_CONVERSION * 0.85  # 85% of REE in clay released

    # Silica dissolution opens mineral matrix
    matrix_opening = config.SILICA_CONVERSION * 0.70  # Matrix opened proportional to SiO2 dissolved

    # --- Washing efficiency ---
    # After 4 washes: Fe removed (99%), silicate removed (99%), aluminate removed (99%)
    fe_cleaned = config.WASH_FE_REMOVAL[-1]
    silicate_cleaned = config.WASH_SILICATE_REMOVAL[-1]

    # Iron coating removal factor: Fe on mineral surfaces blocks reagent access
    # Higher Fe removal → better reagent-mineral contact
    fe_coating_factor = 0.70 + 0.30 * fe_cleaned  # 0.70 base + 0.30 boost from cleaning

    # Silicate glass dissolution: Na2SiO3 glass encapsulates REE(OH)3 particles
    # Must be dissolved to expose REE(OH)3 to lixiviant
    glass_dissolved = 0.60 + 0.40 * silicate_cleaned  # REE(OH)3 exposure factor

    # --- Enrichment ---
    enrichment = config.ENRICHMENT_FACTOR  # 1.125x

    # --- Overall pre-treatment effectiveness ---
    # Combined fusion + washing quality metric (0 to 1)
    pretreatment_quality = (
        0.25 * (monazite_accessible + bastnaesite_accessible) / 2.0 +
        0.20 * ion_adsorbed_accessible +
        0.15 * kaolinite_liberation +
        0.15 * matrix_opening +
        0.15 * fe_coating_factor +
        0.10 * glass_dissolved
    )

    return {
        'enrichment_factor': enrichment,
        'pretreatment_quality': pretreatment_quality,
        'monazite_accessible': monazite_accessible,
        'bastnaesite_accessible': bastnaesite_accessible,
        'ion_adsorbed_accessible': ion_adsorbed_accessible,
        'kaolinite_liberation': kaolinite_liberation,
        'matrix_opening': matrix_opening,
        'fe_coating_factor': fe_coating_factor,
        'glass_dissolved': glass_dissolved,
    }


def compute_element_extraction_factor(element, nh4cl, na2co3, temp,
                                       fusion_effects, config=ReactorConfig):
    """
    Compute element-specific extraction selectivity factor.

    Different REEs extract at different rates based on:
    1. Their mineral host (monazite vs bastnaesite vs ion-adsorbed vs xenotime)
    2. Their ionic radius (affects NH4Cl cation exchange selectivity)
    3. Their carbonate complexation stability (affects Na2CO3 effectiveness)
    4. How well fusion pre-treatment made their host mineral accessible
    """
    hosts = config.REE_MINERAL_HOST.get(element, {})
    log_beta = config.REE_LOG_BETA2.get(element, 12.0)
    ionic_r = config.REE_IONIC_RADIUS.get(element, 0.95)

    # --- Host mineral accessibility (from fusion) ---
    host_access = (
        hosts.get('monazite', 0) * fusion_effects['monazite_accessible'] +
        hosts.get('bastnaesite', 0) * fusion_effects['bastnaesite_accessible'] +
        hosts.get('ion_adsorbed', 0) * fusion_effects['ion_adsorbed_accessible'] +
        hosts.get('xenotime', 0) * 0.25  # Xenotime barely converted at 350 C
    )

    # --- NH4Cl cation exchange selectivity ---
    # Larger ionic radius → easier exchange with NH4+ (lower charge density)
    # Normalized: La (1.032) easiest, Dy/Y (0.90) hardest
    exchange_factor = 0.60 + 0.40 * ((ionic_r - 0.88) / (1.05 - 0.88))
    exchange_factor = np.clip(exchange_factor, 0.55, 1.0)
    nh4cl_selectivity = exchange_factor * (nh4cl / (nh4cl + 0.5))

    # --- Na2CO3 carbonate complexation ---
    # Higher log_beta2 → more stable REE-carbonate complex → more extraction
    # Normalized: Sm (13.3) best, Y (11.5) worst
    carbonate_factor = 0.50 + 0.50 * ((log_beta - 11.0) / (13.5 - 11.0))
    carbonate_factor = np.clip(carbonate_factor, 0.40, 1.0)
    na2co3_selectivity = carbonate_factor * (na2co3 / (na2co3 + 0.6))

    # --- Temperature sensitivity ---
    # HREEs (smaller ionic radius) require higher activation energy
    # LREEs extract more readily at lower temperatures
    temp_norm = (temp - 150) / 50.0
    temp_sensitivity = 0.70 + 0.30 * temp_norm * (1.0 + 0.15 * (1.0 - ionic_r / 1.032))

    # Combined element-specific factor
    element_factor = (
        0.35 * host_access +
        0.20 * nh4cl_selectivity +
        0.25 * na2co3_selectivity +
        0.20 * temp_sensitivity
    )

    return np.clip(element_factor, 0.10, 1.0)


# ============================================================================
#  LOAD EXPERIMENTAL DESIGN
# ============================================================================

def load_experiment_design(filepath='experiment_design_3g.csv'):
    """Load the actual 38-run RSM experimental design (3g sample basis)."""
    df = pd.read_csv(filepath, index_col=0)
    df.index = [f"Run-{i:02d}" for i in df.index]
    df.index.name = "Experiment"
    print(f"[DOE] Loaded RSM design (3g sample): {len(df)} experimental runs")
    print(f"[DOE] Sample mass: {ReactorConfig.SAMPLE_MASS_G} g per run")
    print(f"[DOE] Volume range: {df['Vol_mL'].min():.0f} - {df['Vol_mL'].max():.0f} mL")
    return df


# ============================================================================
#  PHYSICS-BASED REE ESTIMATION (with fusion/washing model)
# ============================================================================

def estimate_ree_extraction(nh4cl, mgcl2, na2co3, temp, time, sl_ratio,
                            vol_mL, config=ReactorConfig, noise_level=0.06):
    """
    Physics-informed estimation of REE extraction with full pre-treatment model.

    Stage 1: NaOH Fusion (350 C, 3h) — breaks aluminosilicates, converts REE minerals
    Stage 2: 4x Hot Water Wash (90 C) — removes Na2SiO3, NaAlO2, Fe species
    Stage 3: Hydrothermal leaching — NH4Cl + MgCl2 + Na2CO3 in autoclave

    Returns: (REE%, R2_mg_L, R3_pct, individual_ree_dict)
    """
    R = config.GAS_CONSTANT
    Ea = config.ACTIVATION_ENERGY
    T_K = temp + 273.15
    T_ref = config.T_REF_K

    # --- Pre-treatment effects ---
    fusion_fx = compute_fusion_effects(config)
    pt_quality = fusion_fx['pretreatment_quality']
    enrichment = fusion_fx['enrichment_factor']

    # --- Temperature factor (Arrhenius) ---
    arrhenius = np.exp(-Ea / R * (1.0 / T_K - 1.0 / T_ref))
    f_temp = np.clip(arrhenius, 0.5, 4.0)

    # --- Time factor (first-order kinetics + SCM influence) ---
    # Pre-treatment quality affects kinetic rate: better fusion → faster kinetics
    k_base = 0.005 + 0.004 * pt_quality  # 0.005-0.009 depending on fusion quality
    k_eff = k_base * f_temp
    f_time = np.clip(1.0 - np.exp(-k_eff * time), 0.1, 0.98)

    # --- NH4Cl factor (Section 4.2a) ---
    # REE(OH)3 + 3NH4Cl → REECl3 + 3NH3·H2O
    # Fusion quality boosts: better-exposed REE(OH)3 reacts faster with NH4Cl
    f_nh4cl = (0.20 + 0.60 * (nh4cl / (nh4cl + 0.55))) * (0.85 + 0.15 * pt_quality)

    # --- MgCl2 factor (Section 4.2b) ---
    # 2REE(OH)3 + 3MgCl2 → 2REECl3 + 3Mg(OH)2↓
    # Mg(OH)2 precipitation drives equilibrium (Ksp = 5.6e-12)
    f_mgcl2 = (0.18 + 0.42 * (mgcl2 / (mgcl2 + 0.75))) * (0.80 + 0.20 * fusion_fx['fe_coating_factor'])

    # --- Na2CO3 factor (Section 4.2c) ---
    # REE3+ + 2CO32- → [REE(CO3)2]- (log β2 ≈ 12-15)
    # Glass dissolution quality affects this: Na2SiO3 must be removed to expose REE(OH)3
    f_na2co3 = (0.25 + 0.75 * na2co3 * np.exp(-0.30 * na2co3)) * (0.75 + 0.25 * fusion_fx['glass_dissolved'])

    # --- S/L ratio factor ---
    f_sl = 0.55 + 0.45 * (sl_ratio / (sl_ratio + 12.0))

    # --- Combined extraction with pre-treatment weighting ---
    reagent = (0.35 * f_nh4cl + 0.20 * f_mgcl2 + 0.28 * f_na2co3 + 0.17 * f_sl)

    # Pre-treatment multiplier: fusion quality directly scales extraction efficiency
    base = f_temp * f_time * reagent * (0.80 + 0.20 * pt_quality)

    # --- Interaction effects (including fusion-leaching cross-effects) ---
    int_nh4cl_T = 0.04 * (nh4cl / 2.0) * ((temp - 150) / 50)
    int_na2co3_T = -0.025 * (na2co3 / 2.0) * ((temp - 150) / 50)
    int_nh4cl_mgcl2 = -0.015 * (nh4cl / 2.0) * (mgcl2 / 2.0)
    int_na2co3_t = 0.02 * (na2co3 / 2.0) * ((time - 60) / 440)
    int_sl_T = 0.03 * ((sl_ratio - 20) / 20) * ((temp - 150) / 50)
    int_nh4cl_na2co3 = -0.01 * (nh4cl / 2.0) * (na2co3 / 2.0)

    # Fusion-specific interaction: monazite conversion boosts high-T extraction
    int_monazite_T = 0.015 * fusion_fx['monazite_accessible'] * ((temp - 150) / 50)

    # Matrix opening boosts reagent penetration at higher S/L
    int_matrix_sl = 0.012 * fusion_fx['matrix_opening'] * ((sl_ratio - 20) / 20)

    interactions = (int_nh4cl_T + int_na2co3_T + int_nh4cl_mgcl2 +
                    int_na2co3_t + int_sl_T + int_nh4cl_na2co3 +
                    int_monazite_T + int_matrix_sl)

    ree_pct = (base + interactions) * 100.0

    if noise_level > 0:
        ree_pct += np.random.normal(0, noise_level * abs(ree_pct))
    ree_pct = np.clip(ree_pct, 5.0, 88.0)

    # --- R2 (mg/L): REE in leachate ---
    sample_mass = config.SAMPLE_MASS_G
    ree_extracted_mg = (ree_pct / 100.0) * config.REE_CONTENT_MG_PER_G * sample_mass
    vol_L = vol_mL / 1000.0
    R2 = ree_extracted_mg / vol_L
    if noise_level > 0:
        R2 += np.random.normal(0, noise_level * R2 * 0.4)
    R2 = max(R2, 0.05)

    # --- R3 (%): Overall recovery ---
    downstream_eff = 0.88 + 0.08 * (temp - 150) / 50
    R3 = ree_pct * downstream_eff
    if noise_level > 0:
        R3 += np.random.normal(0, noise_level * R3 * 0.5)
    R3 = np.clip(R3, 3.0, 85.0)

    # --- Individual REE concentrations (mg/L in leachate) ---
    individual_ree = {}
    for element in INDIVIDUAL_REES:
        fraction = config.REE_DISTRIBUTION.get(element, 0.0)
        elem_factor = compute_element_extraction_factor(
            element, nh4cl, na2co3, temp, fusion_fx, config)

        # Element-specific extraction %
        elem_pct = ree_pct * elem_factor
        if noise_level > 0:
            elem_pct += np.random.normal(0, noise_level * elem_pct * 0.3)
        elem_pct = np.clip(elem_pct, 1.0, 95.0)

        # Concentration in leachate (mg/L)
        elem_conc = (elem_pct / 100.0) * fraction * config.REE_CONTENT_MG_PER_G * sample_mass / vol_L
        if noise_level > 0:
            elem_conc += np.random.normal(0, noise_level * elem_conc * 0.2)
        elem_conc = max(elem_conc, 0.001)

        individual_ree[f'{element}_pct'] = round(elem_pct, 2)
        individual_ree[f'{element}_mg_L'] = round(elem_conc, 4)

    return round(ree_pct, 2), round(R2, 3), round(R3, 2), individual_ree


# ============================================================================
#  GENERATE PREDICTIONS
# ============================================================================

def generate_predictions(df, config=ReactorConfig):
    """Generate physics-based predictions with individual REE breakdown."""
    np.random.seed(config.RANDOM_SEED)

    ree_list, r2_list, r3_list = [], [], []
    elem_data = {f'{e}_pct': [] for e in INDIVIDUAL_REES}
    elem_data.update({f'{e}_mg_L': [] for e in INDIVIDUAL_REES})

    for _, row in df.iterrows():
        ree, r2, r3, indiv = estimate_ree_extraction(
            row['NH4Cl_M'], row['MgCl2_M'], row['Na2CO3_M'],
            row['T_C'], row['t_min'], row['SL_ratio'], row['Vol_mL'],
            config=config, noise_level=0.06
        )
        ree_list.append(ree)
        r2_list.append(r2)
        r3_list.append(r3)
        for key in elem_data:
            elem_data[key].append(indiv[key])

    df['REE_pct'] = ree_list
    df['R2_mg_L'] = r2_list
    df['R3_pct'] = r3_list
    for key, values in elem_data.items():
        df[key] = values

    print(f"\n[DATA] Generated predictions for {len(df)} runs (3g sample, post-fusion residue)")
    print(f"[DATA] REE%  range: {df['REE_pct'].min():.1f} - {df['REE_pct'].max():.1f}%")
    print(f"[DATA] R2    range: {df['R2_mg_L'].min():.2f} - {df['R2_mg_L'].max():.2f} mg/L")
    print(f"[DATA] R3    range: {df['R3_pct'].min():.1f} - {df['R3_pct'].max():.1f}%")
    print(f"\n[DATA] Individual REE predictions:")
    for elem in INDIVIDUAL_REES:
        pct_col = f'{elem}_pct'
        conc_col = f'{elem}_mg_L'
        print(f"  {elem:3s}: Extraction {df[pct_col].min():.1f}-{df[pct_col].max():.1f}%, "
              f"Conc {df[conc_col].min():.4f}-{df[conc_col].max():.4f} mg/L")

    return df


# ============================================================================
#  BATCH PREDICTION
# ============================================================================

def predict_batch(nh4cl, mgcl2, na2co3, temp, time, sl_ratio,
                  models, scalers, config=ReactorConfig):
    """Vectorized batch prediction for total REE targets."""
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

    # Also predict individual REEs using their models
    for elem in INDIVIDUAL_REES:
        for suffix in ['_pct', '_mg_L']:
            key = f'{elem}{suffix}'
            if key in models:
                X_scaled = scalers[key].transform(features)
                pred = models[key].predict(X_scaled)
                predictions[key] = pred if len(pred) > 1 else round(float(pred[0]), 4)

    return predictions


# ============================================================================
#  TRAIN RANDOM FOREST
# ============================================================================

def train_models(df, config=ReactorConfig):
    """Train RF models for all targets including individual REEs."""
    X = df[INPUT_FEATURES].values
    models, scalers = {}, {}

    # All targets: total REE + individual element predictions
    all_targets = list(TARGETS)
    for elem in INDIVIDUAL_REES:
        all_targets.append(f'{elem}_pct')
        all_targets.append(f'{elem}_mg_L')

    print("\n" + "=" * 70)
    print("  RANDOM FOREST MODEL TRAINING")
    print("  Total REE + 8 Individual Elements (3g Post-Fusion Residue)")
    print("=" * 70)

    for target in all_targets:
        if target not in df.columns:
            continue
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

    # Print summary for main targets
    for target in TARGETS:
        print(f"\n  {target}:")
        print(f"    Training R2: {models[target].score(scalers[target].transform(X), df[target].values):.4f}")
        print(f"    OOB R2:      {models[target].oob_score_:.4f}")

    print(f"\n  Individual REE models trained: {len(INDIVIDUAL_REES)} elements x 2 (pct + mg/L)")
    for elem in INDIVIDUAL_REES:
        pct_key = f'{elem}_pct'
        conc_key = f'{elem}_mg_L'
        pct_oob = models[pct_key].oob_score_ if pct_key in models else 0
        conc_oob = models[conc_key].oob_score_ if conc_key in models else 0
        print(f"    {elem:3s}: OOB R2 (pct) = {pct_oob:.4f}, OOB R2 (mg/L) = {conc_oob:.4f}")

    return models, scalers


# ============================================================================
#  CROSS-VALIDATION
# ============================================================================

def evaluate_models(df, models, scalers, config=ReactorConfig):
    """Cross-validation for main targets."""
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
    """Extract feature importances for main targets."""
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
#  FUSION PARAMETERS SUMMARY
# ============================================================================

def print_fusion_summary(config=ReactorConfig):
    """Print detailed fusion and washing pre-treatment summary."""
    fx = compute_fusion_effects(config)

    print("\n" + "=" * 70)
    print("  NaOH FUSION & WASHING PRE-TREATMENT MODEL")
    print("=" * 70)

    print("\n  --- Stage 1: NaOH Alkali Fusion ---")
    print(f"    Ore charge:       {config.FUSION_ORE_MASS_G:.0f} g (-200 mesh, <72 um)")
    print(f"    NaOH added:       {config.FUSION_NAOH_MASS_G:.0f} g (ratio {config.FUSION_NAOH_ORE_RATIO:.0f}:1)")
    print(f"    Temperature:      {config.FUSION_TEMP_C:.0f} C (muffle furnace)")
    print(f"    Duration:         {config.FUSION_TIME_MIN:.0f} min (3 hours)")
    print(f"    Mineral conversions:")
    print(f"      Silica (SiO2):      {config.SILICA_CONVERSION*100:.1f}% → Na2SiO3 (water glass)")
    print(f"      Kaolinite:          {config.KAOLINITE_CONVERSION*100:.0f}% → NaAlO2 + Na2SiO3")
    print(f"      Monazite (REEPO4):  {config.MONAZITE_CONVERSION*100:.0f}% → REE(OH)3 + Na3PO4")
    print(f"      Bastnaesite (CeCO3F): {config.BASTNAESITE_CONVERSION*100:.1f}% → Ce(OH)3 + NaF")
    print(f"      Ion-adsorbed REE:   {config.ION_ADSORBED_CONVERSION*100:.0f}% → REE(OH)3")

    print("\n  --- Stage 2: Sequential Hot-Water Washing ---")
    print(f"    Temperature:      {config.WASH_TEMP_C:.0f} C")
    print(f"    Stirring:         {config.WASH_RPM} RPM")
    print(f"    Wash 1: {config.WASH_DURATIONS_MIN[0]:.0f} min — Reddish-brown (Fe3+ dominant)")
    print(f"    Wash 2: {config.WASH_DURATIONS_MIN[1]:.0f} min — Light reddish-brown (Fe depleting)")
    print(f"    Wash 3: {config.WASH_DURATIONS_MIN[2]:.0f} min — Transitional (Fe → humate/FeS)")
    print(f"    Wash 4: {config.WASH_DURATIONS_MIN[3]:.0f} min — Black (humate + FeS + Mn3O4)")
    print(f"    Fe removal:       {config.WASH_FE_REMOVAL[-1]*100:.0f}%")
    print(f"    Silicate removal: {config.WASH_SILICATE_REMOVAL[-1]*100:.0f}%")

    print("\n  --- Stage 3: Drying & Preparation ---")
    print(f"    Drying:           {config.DRYING_TEMP_C:.0f} C for {config.DRYING_TIME_HR:.0f} h")
    print(f"    Particle size:    <{config.PARTICLE_SIZE_MM:.0f} mm (crushed)")

    print("\n  --- Mass Balance ---")
    print(f"    Initial ore:      {config.FUSION_ORE_MASS_G:.0f} g")
    print(f"    Post-wash residue: {config.FUSION_RESIDUE_MASS_G:.0f} g")
    print(f"    Mass removed:     {config.FUSION_MASS_LOSS_G:.0f} g (SiO2, Al2O3, organics, Fe)")
    print(f"    REE enrichment:   {config.ENRICHMENT_FACTOR:.3f}x")

    print(f"\n  --- Pre-treatment Quality Score ---")
    print(f"    Overall quality:  {fx['pretreatment_quality']:.4f}")
    print(f"    Matrix opening:   {fx['matrix_opening']:.4f}")
    print(f"    Fe coating clean: {fx['fe_coating_factor']:.4f}")
    print(f"    Glass dissolved:  {fx['glass_dissolved']:.4f}")

    print(f"\n  --- Enriched Feedstock (for autoclave) ---")
    print(f"    REE in raw ore:   {config.REE_CONTENT_PPM_RAW} ppm")
    print(f"    REE in residue:   {config.REE_CONTENT_PPM:.1f} ppm (enriched)")
    print(f"    Sample per run:   {config.SAMPLE_MASS_G} g")
    print(f"    Pre-equilibration: {config.PRE_EQUIL_TEMP_C:.0f} C, {config.PRE_EQUIL_TIME_MIN:.0f} min, {config.PRE_EQUIL_RPM} RPM")


# ============================================================================
#  INDIVIDUAL REE SUMMARY
# ============================================================================

def print_ree_element_summary(df, config=ReactorConfig):
    """Print individual REE element predictions summary."""
    print("\n" + "=" * 70)
    print("  INDIVIDUAL REE ELEMENT PREDICTIONS")
    print("  Akash Kinari Overburden | Post-NaOH Fusion Residue | 3g Sample")
    print("=" * 70)

    print(f"\n  REE Distribution in Feedstock (wt% of TREO = {config.REE_CONTENT_PPM:.0f} ppm):")
    print(f"  {'Element':<8} {'Type':<6} {'Fraction':<10} {'ppm in residue':<16} {'Primary Host'}")
    print(f"  {'-'*65}")
    host_labels = {
        'Ce': 'Bastnaesite+Monazite', 'La': 'Bastnaesite+Monazite',
        'Nd': 'Monazite', 'Y': 'Xenotime+Clay',
        'Pr': 'Monazite', 'Sm': 'Monazite',
        'Gd': 'Xenotime', 'Dy': 'Xenotime+Clay'
    }
    for elem in INDIVIDUAL_REES:
        frac = config.REE_DISTRIBUTION[elem]
        ppm = frac * config.REE_CONTENT_PPM
        etype = 'LREE' if elem in ['La', 'Ce', 'Pr', 'Nd', 'Sm'] else 'HREE'
        host = host_labels.get(elem, 'Mixed')
        print(f"  {elem:<8} {etype:<6} {frac*100:>6.1f}%     {ppm:>8.1f} ppm      {host}")

    print(f"\n  Predicted Extraction & Concentration Ranges (38 runs):")
    print(f"  {'Element':<8} {'Extraction% (min-max)':<25} {'Concentration mg/L (min-max)':<30}")
    print(f"  {'-'*65}")
    for elem in INDIVIDUAL_REES:
        pct_col = f'{elem}_pct'
        conc_col = f'{elem}_mg_L'
        if pct_col in df.columns and conc_col in df.columns:
            print(f"  {elem:<8} {df[pct_col].min():>6.1f}% - {df[pct_col].max():>5.1f}%"
                  f"          {df[conc_col].min():>8.4f} - {df[conc_col].max():.4f}")


# ============================================================================
#  VISUALIZATIONS
# ============================================================================

def create_plots(df, models, scalers, importance_df, metrics_df,
                 output_dir, config=ReactorConfig):
    """Generate publication-quality plots including individual REE charts."""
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
    fig.suptitle('Feature Importance (38-Run RSM, 3g Post-Fusion Residue)', fontsize=16, fontweight='bold', y=1.02)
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
    fig.suptitle('Parity Plots - RF vs Physics (3g Post-Fusion)', fontsize=16, fontweight='bold', y=1.02)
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
    fig.suptitle('Response Surface: T vs t\n(NH4Cl=1.25M, MgCl2=1.25M, Na2CO3=1.25M, S/L=30, 3g Sample)',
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
    ax.set_title('Correlation Matrix (3g Post-Fusion Residue)', fontsize=14, fontweight='bold')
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
    fig.suptitle('Output Distributions (38 Runs, 3g Post-Fusion)', fontsize=14, fontweight='bold', y=1.02)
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
        for bc in ax.containers[:3]:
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
    fig.suptitle('Single-Factor Effects (3g Post-Fusion, others at center)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '07_factor_effects.png'))
    plt.close()
    print("  [PLOT] 07_factor_effects.png")

    # Plot 8: Individual REE Extraction Comparison (NEW)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    elem_colors = plt.cm.Set2(np.linspace(0, 1, len(INDIVIDUAL_REES)))

    # 8a: Mean extraction % per element
    ax = axes[0]
    means = [df[f'{e}_pct'].mean() for e in INDIVIDUAL_REES]
    stds = [df[f'{e}_pct'].std() for e in INDIVIDUAL_REES]
    bars = ax.bar(INDIVIDUAL_REES, means, yerr=stds, color=elem_colors,
                  alpha=0.85, edgecolor='white', capsize=5, linewidth=1.5)
    ax.set_ylabel('Extraction (%)')
    ax.set_title('Mean Extraction % per REE Element')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2,
                f'{mean:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 8b: Mean concentration (mg/L) per element
    ax = axes[1]
    means_c = [df[f'{e}_mg_L'].mean() for e in INDIVIDUAL_REES]
    stds_c = [df[f'{e}_mg_L'].std() for e in INDIVIDUAL_REES]
    bars = ax.bar(INDIVIDUAL_REES, means_c, yerr=stds_c, color=elem_colors,
                  alpha=0.85, edgecolor='white', capsize=5, linewidth=1.5)
    ax.set_ylabel('Concentration (mg/L)')
    ax.set_title('Mean Leachate Concentration per REE Element')
    ax.grid(axis='y', alpha=0.3)
    for bar, mean in zip(bars, means_c):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    fig.suptitle('Individual REE Element Predictions\n(3g Post-Fusion Residue, 38 Runs)',
                 fontsize=15, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '08_individual_ree.png'))
    plt.close()
    print("  [PLOT] 08_individual_ree.png")

    # Plot 9: REE Distribution Pie Chart (NEW)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 9a: Feedstock distribution
    dist = ReactorConfig.REE_DISTRIBUTION
    elems = list(dist.keys())
    vals = [dist[e] for e in elems]
    pie_colors = plt.cm.Paired(np.linspace(0, 1, len(elems)))
    ax = axes[0]
    wedges, texts, autotexts = ax.pie(vals, labels=elems, autopct='%1.1f%%',
                                       colors=pie_colors, startangle=90, pctdistance=0.8)
    for at in autotexts:
        at.set_fontsize(9)
    ax.set_title('REE Distribution in Feedstock\n(Post-Fusion Residue)', fontsize=13, fontweight='bold')

    # 9b: Extraction efficiency comparison (LREE vs HREE)
    ax = axes[1]
    lree_elems = ['La', 'Ce', 'Pr', 'Nd', 'Sm']
    hree_elems = ['Gd', 'Dy', 'Y']
    lree_mean = np.mean([df[f'{e}_pct'].mean() for e in lree_elems])
    hree_mean = np.mean([df[f'{e}_pct'].mean() for e in hree_elems])
    bars = ax.bar(['LREEs\n(La,Ce,Pr,Nd,Sm)', 'HREEs\n(Gd,Dy,Y)'],
                  [lree_mean, hree_mean],
                  color=['#2196F3', '#FF5722'], alpha=0.85, edgecolor='white', width=0.5)
    ax.set_ylabel('Mean Extraction (%)')
    ax.set_title('LREE vs HREE Extraction\n(Fusion + Hydrothermal)', fontsize=13, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, [lree_mean, hree_mean]):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '09_ree_distribution.png'))
    plt.close()
    print("  [PLOT] 09_ree_distribution.png")

    # Plot 10: Fusion-Leaching Process Flow Heatmap (NEW)
    fig, ax = plt.subplots(figsize=(14, 6))
    elem_data = []
    stages = ['Fusion\nAccessibility', 'NH4Cl\nExchange', 'Na2CO3\nComplex', 'Temperature\nSensitivity', 'Overall\nExtraction%']
    fusion_fx = compute_fusion_effects(config)
    for elem in INDIVIDUAL_REES:
        hosts = config.REE_MINERAL_HOST.get(elem, {})
        host_acc = (hosts.get('monazite', 0) * fusion_fx['monazite_accessible'] +
                    hosts.get('bastnaesite', 0) * fusion_fx['bastnaesite_accessible'] +
                    hosts.get('ion_adsorbed', 0) * 1.0 +
                    hosts.get('xenotime', 0) * 0.25)
        ionic_r = config.REE_IONIC_RADIUS.get(elem, 0.95)
        exchange = 0.60 + 0.40 * ((ionic_r - 0.88) / (1.05 - 0.88))
        log_b = config.REE_LOG_BETA2.get(elem, 12.0)
        carb = 0.50 + 0.50 * ((log_b - 11.0) / (13.5 - 11.0))
        temp_s = 0.85 + 0.15 * (1.0 - ionic_r / 1.032)
        overall = df[f'{elem}_pct'].mean()
        elem_data.append([host_acc * 100, exchange * 100, carb * 100, temp_s * 100, overall])

    hm_data = pd.DataFrame(elem_data, index=INDIVIDUAL_REES, columns=stages)
    sns.heatmap(hm_data, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax,
                linewidths=1, cbar_kws={'label': 'Score / Extraction %'})
    ax.set_title('Fusion-to-Leaching Process: Element-Specific Response\n'
                 '(Accessibility, Selectivity, and Mean Extraction %)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '10_fusion_leaching_heatmap.png'))
    plt.close()
    print("  [PLOT] 10_fusion_leaching_heatmap.png")

    print(f"\n  All 10 plots saved to: {output_dir}/")


# ============================================================================
#  EXPORT
# ============================================================================

def export_results(df, importance_df, metrics_df, models, scalers, output_dir):
    """Export all results including individual REE data."""
    os.makedirs(output_dir, exist_ok=True)

    df.to_csv(os.path.join(output_dir, 'RSM_predictions_3g_complete.csv'))
    print(f"  [EXPORT] RSM_predictions_3g_complete.csv")

    importance_df.to_csv(os.path.join(output_dir, 'feature_importance_3g.csv'))
    metrics_df.to_csv(os.path.join(output_dir, 'model_metrics_3g.csv'), index=False)

    # Individual REE summary
    ree_summary = []
    for elem in INDIVIDUAL_REES:
        ree_summary.append({
            'Element': elem,
            'Type': 'LREE' if elem in ['La', 'Ce', 'Pr', 'Nd', 'Sm'] else 'HREE',
            'Fraction_of_TREO': ReactorConfig.REE_DISTRIBUTION[elem],
            'ppm_in_residue': ReactorConfig.REE_DISTRIBUTION[elem] * ReactorConfig.REE_CONTENT_PPM,
            'Mean_Extraction_pct': df[f'{elem}_pct'].mean(),
            'Min_Extraction_pct': df[f'{elem}_pct'].min(),
            'Max_Extraction_pct': df[f'{elem}_pct'].max(),
            'Mean_Conc_mg_L': df[f'{elem}_mg_L'].mean(),
            'Min_Conc_mg_L': df[f'{elem}_mg_L'].min(),
            'Max_Conc_mg_L': df[f'{elem}_mg_L'].max(),
        })
    ree_df = pd.DataFrame(ree_summary)
    ree_df.to_csv(os.path.join(output_dir, 'individual_ree_summary.csv'), index=False)
    print(f"  [EXPORT] individual_ree_summary.csv")

    # Template
    template = df[['NH4Cl_M', 'MgCl2_M', 'Na2CO3_M', 'T_C', 't_min', 'SL_ratio', 'Vol_mL']].copy()
    template['REE_pct_PREDICTED'] = df['REE_pct']
    template['R2_mg_L_PREDICTED'] = df['R2_mg_L']
    template['R3_pct_PREDICTED'] = df['R3_pct']
    for elem in INDIVIDUAL_REES:
        template[f'{elem}_pct_PREDICTED'] = df[f'{elem}_pct']
        template[f'{elem}_mg_L_PREDICTED'] = df[f'{elem}_mg_L']
    template['REE_pct_ACTUAL'] = ''
    template['R2_mg_L_ACTUAL'] = ''
    template['R3_pct_ACTUAL'] = ''
    template.to_csv(os.path.join(output_dir, 'TEMPLATE_predicted_vs_actual_3g.csv'))
    print(f"  [EXPORT] TEMPLATE_predicted_vs_actual_3g.csv")

    # Save models
    model_dir = os.path.join(output_dir, 'saved_models')
    os.makedirs(model_dir, exist_ok=True)
    for key in models:
        joblib.dump(models[key], os.path.join(model_dir, f'rf_{key}_3g.joblib'))
        joblib.dump(scalers[key], os.path.join(model_dir, f'scaler_{key}_3g.joblib'))
    print(f"  [EXPORT] Saved {len(models)} models to: {model_dir}/")

    try:
        with pd.ExcelWriter(os.path.join(output_dir, 'REE_Analysis_3g.xlsx'), engine='openpyxl') as w:
            df.to_excel(w, sheet_name='RSM_Data_3g')
            importance_df.to_excel(w, sheet_name='Feature_Importance')
            metrics_df.to_excel(w, sheet_name='Metrics', index=False)
            ree_df.to_excel(w, sheet_name='Individual_REE', index=False)
            template.to_excel(w, sheet_name='Predicted_vs_Actual')
        print(f"  [EXPORT] REE_Analysis_3g.xlsx")
    except Exception as e:
        print(f"  [WARN] Excel: {e}")


# ============================================================================
#  INTERACTIVE PREDICTION
# ============================================================================

def interactive_predict(models, scalers, config=ReactorConfig):
    """Interactive prediction with individual REE breakdown."""
    print("\n" + "=" * 70)
    print("  INTERACTIVE PREDICTION (3g Post-Fusion Residue)")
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
        print(f"\n  === TOTAL REE PREDICTIONS ===")
        print(f"    REE%  = {p.get('REE_pct', 'N/A')}")
        print(f"    R2    = {p.get('R2_mg_L', 'N/A')} mg/L")
        print(f"    R3    = {p.get('R3_pct', 'N/A')}%")

        print(f"\n  === INDIVIDUAL REE BREAKDOWN ===")
        print(f"  {'Element':<8} {'Extraction%':<14} {'Conc (mg/L)'}")
        print(f"  {'-'*40}")
        for elem in INDIVIDUAL_REES:
            pct_key = f'{elem}_pct'
            conc_key = f'{elem}_mg_L'
            pct_val = p.get(pct_key, 'N/A')
            conc_val = p.get(conc_key, 'N/A')
            print(f"  {elem:<8} {pct_val:<14} {conc_val}")


# ============================================================================
#  MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='REE Prediction - 3g Post-Fusion Residue')
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--compare', type=str, default=None)
    parser.add_argument('--output', type=str, default='results_3g')
    parser.add_argument('--design', type=str, default='experiment_design_3g.csv')
    args = parser.parse_args()

    config = ReactorConfig
    config.OUTPUT_DIR = args.output

    print("=" * 70)
    print("  REE PREDICTION — AUTOCLAVE THERMAL REACTOR")
    print("  WITH Fusion/Washing Pre-Treatment & Individual REE Predictions")
    print("=" * 70)
    print(f"  Feedstock: 3g Post-NaOH Fusion Residue (Akash Kinari Colliery)")
    print(f"  Pre-treatment: {config.FUSION_NAOH_MASS_G:.0f}g NaOH, {config.FUSION_TEMP_C:.0f}C, "
          f"{config.FUSION_TIME_MIN:.0f}min + {config.NUM_WASHES} washes")
    print(f"  Lixiviant: NH4Cl + MgCl2 + Na2CO3")
    print(f"  REE elements: {', '.join(INDIVIDUAL_REES)}")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Step 0: Fusion summary
    print("\n-- STEP 0: Pre-Treatment Model --")
    print_fusion_summary(config)

    # Step 1: Load design
    print("\n\n-- STEP 1: Load Experimental Design --")
    df = load_experiment_design(args.design)

    # Step 2: Generate predictions
    print("\n-- STEP 2: Physics-Based Predictions --")
    df = generate_predictions(df, config)

    # Step 3: Individual REE summary
    print_ree_element_summary(df, config)

    # Step 4: Data summary
    print("\n-- STEP 4: Data Summary --\n")
    # Print main columns
    main_cols = ['NH4Cl_M', 'MgCl2_M', 'Na2CO3_M', 'T_C', 't_min', 'SL_ratio',
                 'Vol_mL', 'REE_pct', 'R2_mg_L', 'R3_pct']
    print(df[main_cols].to_string())

    # Step 5: Train models
    print("\n\n-- STEP 5: Train Random Forest --")
    models, scalers = train_models(df, config)

    # Step 6: Evaluate
    print("\n-- STEP 6: Evaluate --")
    metrics_df = evaluate_models(df, models, scalers, config)

    # Step 7: Feature importance
    print("\n-- STEP 7: Feature Importance --")
    importance_df = analyze_importance(models)

    # Step 8: Plots
    print("\n-- STEP 8: Visualizations --\n")
    create_plots(df, models, scalers, importance_df, metrics_df, config.OUTPUT_DIR, config)

    # Step 9: Export
    print("\n-- STEP 9: Export --\n")
    export_results(df, importance_df, metrics_df, models, scalers, config.OUTPUT_DIR)

    if args.predict:
        interactive_predict(models, scalers, config)

    print("\n" + "=" * 70)
    print("  COMPLETE")
    print(f"  Results: {os.path.abspath(config.OUTPUT_DIR)}/")
    print("=" * 70)
    print()


if __name__ == '__main__':
    main()
