# ============================================================
# TRADING STRATEGY TRAINING SCRIPT
# ============================================================

import os
import re
import glob
import random
import pickle
import json

import numpy as np
import pandas as pd

from datetime import time as dtime

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from scipy.stats import spearmanr
from tqdm import tqdm

import matplotlib.pyplot as plt

# ============================================================
# TRAINING CONFIGURATION
# ============================================================

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Data paths
#go one dir back from FINAL to access Datasets folder
TRAIN_DATA_PATH = "../Datasets/EBX"                       # For training

# Training configuration
N_TRAIN_DAYS      = 50      # Days to use for training
FORWARD_HORIZON   = 60      # Seconds ahead for prediction
TOP_K_FEATURES    = 20      # Top correlated features

# Trading parameters (will be saved to inference_config.json)
ENTRY_Z           = 1.0     # Min |S_t| to start trading
FULL_Z            = 2.5     # |S_t| at which we hit max position
MAX_UNITS_CAP     = 100     # Hard cap on position size
COOLDOWN_STEPS    = 5       # Seconds between trades
MAX_TRADES_PER_DAY = 6      # Daily trade limit
TCOST_RATE        = 0.0002  # Transaction cost (0.02%)
EOD_PENALTY       = 0.01    # End-of-day penalty (1%)

# Model save directory
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Global variables (will be filled during training)
ALL_FEATURE_COLS  = None
TOP_FEATURES      = None
FAMILY_MAP        = None
SCALER_X          = None
RIDGE_MODEL       = None
RESIDUAL_SIGMA    = None

print("✓ Configuration loaded")
print(f"  Training on: {TRAIN_DATA_PATH}")
print(f"  Model directory: {MODEL_DIR}")


# ============================================================
# DATA LOADING FUNCTIONS
# ============================================================

def synthesize_time(n):
    """If Time column missing or broken: synthesize 00:00:00, 00:00:01, ..."""
    from datetime import time
    return pd.Series([time(0, 0, i % 60) for i in range(n)])


def load_day_raw(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    
    # Ensure Price column
    if "Price" not in df.columns:
        raise ValueError(f"'Price' column missing in {filepath}")
    
    # Fix Time column (if exists)
    if "Time" in df.columns:
        df["Time"] = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="coerce").dt.time
        if df["Time"].isna().any():
            df["Time"] = synthesize_time(len(df))
    else:
        df.insert(0, "Time", synthesize_time(len(df)))
    
    # Make Price numeric + forward/back fill
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Price"] = df["Price"].ffill().bfill()
    
    # Clean all other columns (keep as candidate features)
    for c in df.columns:
        if c in ["Time", "Price"]:
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].ffill().bfill().fillna(0.0)
    
    return df


def get_all_files(data_path: str):
    pattern = os.path.join(data_path, "day*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise RuntimeError(f"No files found at {pattern}")
    return files


print("✓ Data loading functions defined")


# ============================================================
# BUILD TRAINING SET & COMPUTE CORRELATIONS
# ============================================================

def get_common_features_ebx_eby():
    """
    Find features common to both EBX and EBY dataset TYPES.
    Uses ONLY the first file from each dataset folder to check schema.
    Does NOT use actual test data.
    """
    print("Checking feature compatibility between EBX and EBY dataset types...")
    
    # Load ONE sample file from each dataset TYPE
    ebx_sample_path = "../Datasets/EBX/day1.csv"
    eby_sample_path = "../Datasets/EBY/day1.csv"
    
    df_ebx = pd.read_csv(ebx_sample_path)
    df_eby = pd.read_csv(eby_sample_path)
    
    # Get feature columns (exclude Time, Price)
    ebx_feats = set([c for c in df_ebx.columns if c not in ['Time', 'Price']])
    eby_feats = set([c for c in df_eby.columns if c not in ['Time', 'Price']])
    
    # Find intersection
    common = sorted(list(ebx_feats & eby_feats))
    
    print(f"  EBX features: {len(ebx_feats)}")
    print(f"  EBY features: {len(eby_feats)}")
    print(f"  Common features: {len(common)}")
    print(f"  EBX-only: {len(ebx_feats - eby_feats)}")
    print(f"  EBY-only: {len(eby_feats - ebx_feats)}")
    
    return common


def build_training_day_list(files, n_train=N_TRAIN_DAYS):
    if len(files) < n_train:
        raise RuntimeError(f"Not enough files ({len(files)}) for N_TRAIN_DAYS={n_train}")
    train_files = files[:n_train]
    
    train_days = []
    for fp in train_files:
        df = load_day_raw(fp)
        train_days.append(df)
    return train_days


def compute_feature_price_correlations(train_days, method="spearman", 
                                      allowed_features=None):
    """
    allowed_features: if provided, only compute correlation for these features
    """
    global ALL_FEATURE_COLS
    
    big = pd.concat(train_days, axis=0, ignore_index=True)
    feature_cols = [c for c in big.columns if c not in ["Time", "Price"]]
    
    # Filter to allowed features if specified
    if allowed_features is not None:
        feature_cols = [c for c in feature_cols if c in allowed_features]
    
    ALL_FEATURE_COLS = feature_cols

    corr_list = []
    for c in feature_cols:
        try:
            if method == "spearman":
                corr, _ = spearmanr(big["Price"], big[c], nan_policy='omit')
            else:
                corr = big["Price"].corr(big[c])
        except:
            corr = 0.0
        corr_list.append((c, corr))

    corr_df = pd.DataFrame(corr_list, columns=["feature", "corr_with_price"])
    corr_df["abs_corr"] = corr_df["corr_with_price"].abs().fillna(0.0)
    return corr_df.sort_values("abs_corr", ascending=False).reset_index(drop=True)


# ---- RUN ----
print("\nStep 1: Finding common features between EBX and EBY dataset types...")
COMMON_FEATURES = get_common_features_ebx_eby()

print(f"\nStep 2: Loading {N_TRAIN_DAYS} training days from {TRAIN_DATA_PATH}...")
train_files = get_all_files(TRAIN_DATA_PATH)
train_days = build_training_day_list(train_files, N_TRAIN_DAYS)

print("\nStep 3: Computing feature correlations (only on common features)...")
corr_df = compute_feature_price_correlations(train_days, 
                                            method="spearman",
                                            allowed_features=COMMON_FEATURES)

print("\n✓ Training data loaded and analyzed")
print(f"  Training days: {len(train_days)}")
print(f"  Features used: {len(COMMON_FEATURES)}")

print("\nTop 20 features by |spearman-rank correlation|:")
print(corr_df.head(20).to_string(index=False))


# ============================================================
# ADD BREAKOUT + LIQUIDITY SWEEP FEATURES
# ============================================================

def add_breakout_liquidity_features(df, 
                                    lookback=50,
                                    wick_ratio_threshold=0.6):
    """
    Adds breakout buildup + liquidity sweep features.
    Works on a single day's DataFrame.
    """
    price = df["Price"]

    # Rolling high & low
    df["range_high"] = price.rolling(lookback).max()
    df["range_low"]  = price.rolling(lookback).min()
    df["range_width"] = df["range_high"] - df["range_low"]

    # Compression ratio: smaller range = buildup
    df["compression_ratio"] = df["range_width"] / df["range_high"]

    # Detect breakouts above / below
    df["breakout_up"] = (price > df["range_high"])
    df["breakout_down"] = (price < df["range_low"])

    # Wicks
    df["wick_up_strength"] = (df["range_high"] - price).clip(lower=0)
    df["wick_down_strength"] = (price - df["range_low"]).clip(lower=0)

    # Liquidity sweep
    df["sweep_up"] = (
        (price > df["range_high"]) & 
        (df["wick_up_strength"] > wick_ratio_threshold * df["range_width"])
    )

    df["sweep_down"] = (
        (price < df["range_low"]) & 
        (df["wick_down_strength"] > wick_ratio_threshold * df["range_width"])
    )

    # Sweep strength metric
    df["sweep_strength"] = (
        df["wick_up_strength"] + df["wick_down_strength"]
    ) / df["range_width"].replace(0, np.nan)

    # Breakout energy
    df["breakout_energy"] = (
        df["compression_ratio"].shift(1) * 
        df["sweep_strength"].fillna(0)
    )

    return df


# ---- Apply to all training days ----
print("\nAdding breakout + liquidity sweep features...")
train_days_augmented = []
for day_df in train_days:
    day_df = add_breakout_liquidity_features(day_df)
    train_days_augmented.append(day_df)

train_days = train_days_augmented

print("✓ Breakout + liquidity sweep features added to training set")


# ============================================================
# ADD ADX TREND STRENGTH FEATURE
# ============================================================

def compute_adx(df, period=14):
    """
    Classic ADX formula, vectorized.
    """
    price = df["Price"]

    # directional movements
    df["up_move"] = price.diff()
    df["down_move"] = -df["up_move"]

    df["+dm"] = np.where((df["up_move"] > df["down_move"]) & (df["up_move"] > 0),
                         df["up_move"], 0)

    df["-dm"] = np.where((df["down_move"] > df["up_move"]) & (df["down_move"] > 0),
                         df["down_move"], 0)

    # True range
    df["tr"] = price.diff().abs()

    atr = df["tr"].rolling(period).mean()

    # DI+
    df["+di"] = 100 * (df["+dm"].rolling(period).sum() / atr)
    # DI-
    df["-di"] = 100 * (df["-dm"].rolling(period).sum() / atr)

    # ADX calculation
    df["dx"] = 100 * (df["+di"] - df["-di"]).abs() / (df["+di"] + df["-di"])
    df["adx"] = df["dx"].rolling(period).mean()

    # Clean up
    df = df.drop(columns=["up_move", "down_move", "+dm", "-dm", "tr", "+di", "-di", "dx"])
    return df


# ---- Apply to all training days ----
print("\nAdding ADX trend strength feature...")
train_days_augmented_3 = []
for df in train_days:
    df = compute_adx(df)
    train_days_augmented_3.append(df)

train_days = train_days_augmented_3

print("✓ ADX trend strength feature added")


# ============================================================
# SELECT TOP-K FEATURES & BUILD FAMILY MAP
# ============================================================

def parse_family_and_T(col_name: str):
    """
    Accepts PB1_T3, PB_1_T3, PB1T3 etc.
    """
    m = re.search(r"([A-Za-z]+[0-9]*)[_\-]?[Tt]?_?([0-9]+)$", col_name)
    if m:
        return m.group(1), int(m.group(2))
    return None, None


def build_family_map(feature_cols):
    fam_map = {}
    for c in feature_cols:
        fam, T = parse_family_and_T(c)
        if fam is None:
            continue
        fam_map.setdefault(fam, []).append((c, T))
    for fam in fam_map:
        fam_map[fam] = sorted(fam_map[fam], key=lambda x: x[1])
    return fam_map


# Choose top-k most robust features
TOP_FEATURES = corr_df.head(TOP_K_FEATURES)["feature"].tolist()

print(f"\nSelected TOP {TOP_K_FEATURES} features:")
for i, f in enumerate(TOP_FEATURES, 1):
    print(f"  {i}. {f}")

FAMILY_MAP = build_family_map(ALL_FEATURE_COLS)

print(f"\n✓ Feature families detected: {len(FAMILY_MAP)}")
print("\nFirst 5 families (sample):")
for i, (fam, cols_T) in enumerate(FAMILY_MAP.items()):
    if i >= 5: break
    print(f"  {fam}: {len(cols_T)} time scales")


# ============================================================
# BUILD DESIGN MATRIX X, y FOR ONE DAY
# ============================================================

def build_design_for_day(df: pd.DataFrame,
                         top_features,
                         family_map,
                         forward_horizon=FORWARD_HORIZON):
    """
    Returns X_day, y_day for one day's data.
    X_day shape: (n_samples, n_features)
    y_day shape: (n_samples,)
    """
    prices = df["Price"].values.astype(float)
    n = len(df)
    if n <= forward_horizon + 1:
        return None, None
    
    # Forward returns: r(t,Δ) = (P_{t+Δ} - P_t) / P_t
    fwd = (prices[forward_horizon:] - prices[:-forward_horizon]) / prices[:-forward_horizon]
    n_samples = len(fwd)  # = n - forward_horizon
    
    # 1) Raw top features at time t
    raw_feats = []
    for c in top_features:
        if c not in df.columns:
            v = np.zeros(n, dtype=float)
        else:
            v = df[c].values.astype(float)
        raw_feats.append(v[:n_samples])
    
    raw_feats = np.stack(raw_feats, axis=1)
    
    # 2) Family features: Spread, Slope, Energy
    fam_feat_list = []
    
    for fam, cols_T in family_map.items():
        cols = [c for (c, T) in cols_T if c in df.columns]
        if len(cols) < 2:
            continue
        
        Ts = [T for (c, T) in cols_T if c in df.columns]
        V = df[cols].values.astype(float)
        
        # Spread = first - last
        spread = V[:, 0] - V[:, -1]
        # Slope
        T_first, T_last = Ts[0], Ts[-1]
        denom = (T_last - T_first) if (T_last > T_first) else 1.0
        slope = (V[:, -1] - V[:, 0]) / denom
        # Energy = mean of squares
        energy = np.mean(V * V, axis=1)
        
        spread = spread[:n_samples]
        slope  = slope[:n_samples]
        energy = energy[:n_samples]
        
        fam_feat_list.append(spread)
        fam_feat_list.append(slope)
        fam_feat_list.append(energy)
    
    if fam_feat_list:
        fam_feats = np.stack(fam_feat_list, axis=1)
        X = np.concatenate([raw_feats, fam_feats], axis=1)
    else:
        X = raw_feats
    
    y = fwd
    
    return X, y


print("\n✓ Design matrix builder defined")


# ============================================================
# BUILD TRAINING MATRIX & FIT RIDGE WITH CV
# ============================================================

def build_full_training_matrix(train_days, top_features, family_map,
                               forward_horizon=FORWARD_HORIZON):
    X_list = []
    y_list = []
    
    for df in train_days:
        X_day, y_day = build_design_for_day(df, top_features, family_map,
                                            forward_horizon=forward_horizon)
        if X_day is None or y_day is None:
            continue
        if X_day.shape[0] != len(y_day):
            continue
        X_list.append(X_day)
        y_list.append(y_day)
    
    if not X_list:
        raise RuntimeError("No valid training samples built — check data / horizon.")
    
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y


def fit_ridge_with_cv(X, y, alphas=[1e-3, 1e-2, 1e-1, 1.0], cv=3):
    best_alpha = alphas[0]
    best_score = -999

    kf = KFold(n_splits=cv, shuffle=True, random_state=SEED)

    for a in alphas:
        scores = []
        for tr, te in kf.split(X):
            m = Ridge(alpha=a, fit_intercept=True)
            m.fit(X[tr], y[tr])
            pred = m.predict(X[te])
            corr = np.corrcoef(pred, y[te])[0,1]
            if np.isnan(corr): corr = 0
            scores.append(corr)
        if np.mean(scores) > best_score:
            best_score = np.mean(scores)
            best_alpha = a

    model = Ridge(alpha=best_alpha, fit_intercept=True)
    model.fit(X, y)
    return model, best_alpha


# ---- Build design matrix ----
print("\nBuilding training matrix...")
X_train, y_train = build_full_training_matrix(train_days, TOP_FEATURES, FAMILY_MAP)

print(f"Training samples: {X_train.shape[0]:,}")
print(f"Features: {X_train.shape[1]}")

# Scale features
SCALER_X = StandardScaler()
X_train_scaled = SCALER_X.fit_transform(X_train)

# Train model with cross-validation
print("\nTraining Ridge model with cross-validation...")
RIDGE_MODEL, chosen_alpha = fit_ridge_with_cv(X_train_scaled, y_train)
print(f"✓ Chosen Ridge α = {chosen_alpha}")

# Compute residual sigma
y_pred = RIDGE_MODEL.predict(X_train_scaled)
RESIDUAL_SIGMA = np.std(y_train - y_pred) + 1e-8
print(f"✓ Residual sigma = {RESIDUAL_SIGMA:.6f}")

print("\n✓ Model training complete!")


# ============================================================
# SAVE TRAINED MODEL AND CONFIG FILES
# ============================================================

print("\nSaving model artifacts...")
print("=" * 60)

# Save scaler
with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
    pickle.dump(SCALER_X, f)

# Save Ridge model
with open(f"{MODEL_DIR}/ridge_model.pkl", "wb") as f:
    pickle.dump(RIDGE_MODEL, f)

# Save TRAINING config (model architecture - FIXED)
training_config = {
    "TOP_FEATURES": TOP_FEATURES,
    "ALL_FEATURE_COLS": ALL_FEATURE_COLS,
    "FAMILY_MAP": {k: [(col, int(T)) for col, T in v] for k, v in FAMILY_MAP.items()},
    "RESIDUAL_SIGMA": float(RESIDUAL_SIGMA),
    "FORWARD_HORIZON": FORWARD_HORIZON,
    "N_TRAIN_DAYS": N_TRAIN_DAYS,
    "SEED": SEED
}

with open(f"{MODEL_DIR}/train_config.json", "w") as f:
    json.dump(training_config, f, indent=2)

# Save INFERENCE config (trading params - TUNABLE)
inference_config = {
    "ENTRY_Z": ENTRY_Z,
    "FULL_Z": FULL_Z,
    "MAX_UNITS_CAP": MAX_UNITS_CAP,
    "COOLDOWN_STEPS": COOLDOWN_STEPS,
    "MAX_TRADES_PER_DAY": MAX_TRADES_PER_DAY,
    "TCOST_RATE": TCOST_RATE,
    "EOD_PENALTY": EOD_PENALTY
}

with open(f"{MODEL_DIR}/test_config.json", "w") as f:
    json.dump(inference_config, f, indent=2)

print(f"✓ Model saved to {MODEL_DIR}/")
print(f"  - scaler.pkl ({os.path.getsize(f'{MODEL_DIR}/scaler.pkl')/1024:.1f} KB)")
print(f"  - ridge_model.pkl ({os.path.getsize(f'{MODEL_DIR}/ridge_model.pkl')/1024:.1f} KB)")
print(f"  - train_config.json ({os.path.getsize(f'{MODEL_DIR}/train_config.json')/1024:.1f} KB)")
print(f"  - test_config.json ({os.path.getsize(f'{MODEL_DIR}/test_config.json')/1024:.1f} KB)")

# Test loading
print("\nTesting model loading...")
with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
    test_scaler = pickle.load(f)
with open(f"{MODEL_DIR}/ridge_model.pkl", "rb") as f:
    test_model = pickle.load(f)
with open(f"{MODEL_DIR}/train_config.json", "r") as f:
    test_train_cfg = json.load(f)
with open(f"{MODEL_DIR}/test_config.json", "r") as f:
    test_infer_cfg = json.load(f)
print("✓ All artifacts loading successful!")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)
print("\nYou can now use the inference script for predictions.")