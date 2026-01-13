# ============================================================
# TRADING STRATEGY INFERENCE - COMPLETE SCRIPT
# ============================================================

import os
import re
import glob
import random
import pickle
import json
import warnings

import numpy as np
import pandas as pd
from datetime import time as dtime
from tqdm import tqdm
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")



TEST_DATA_PATH = "../Datasets/EBY"  # Path to test data directory
MODEL_DIR = "models"

# ------------------------------------------------------------
# TESTING CONFIGURATION
# ------------------------------------------------------------
USE_ALL_FILES = False      # Set to False to use subset
N_TEST_FILES = 252         # Number of files to test (if not using all)
USE_RANDOM_SUBSET = True   # True = random selection, False = sequential (0 to N_TEST_FILES)

print("=" * 60)
print("LOADING PRE-TRAINED MODEL")
print("=" * 60)

# Load model artifacts
with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
    SCALER_X = pickle.load(f)

with open(f"{MODEL_DIR}/ridge_model.pkl", "rb") as f:
    RIDGE_MODEL = pickle.load(f)

# Load TRAINING config (model architecture - fixed)
with open(f"{MODEL_DIR}/train_config.json", "r") as f:
    train_config = json.load(f)

# Load INFERENCE config (trading parameters - tunable)
with open(f"{MODEL_DIR}/test_config.json", "r") as f:
    test_config = json.load(f)

print("\n✓ Model loaded successfully!")

print("\nTRAINING CONFIG (Fixed):")
print(f"  Features: {len(train_config['TOP_FEATURES'])}")
print(f"  Families: {len(train_config['FAMILY_MAP'])}")
print(f"  Forward Horizon: {train_config['FORWARD_HORIZON']}s")
print(f"  Residual Sigma: {train_config['RESIDUAL_SIGMA']:.6f}")

print("\nINFERENCE CONFIG (Tunable - edit inference_config.json if needed):")
print(f"  Entry Z: {test_config['ENTRY_Z']}")
print(f"  Full Z: {test_config['FULL_Z']}")
print(f"  Max Position: {test_config['MAX_UNITS_CAP']}")
print(f"  Cooldown: {test_config['COOLDOWN_STEPS']}s")
print(f"  Max Trades/Day: {test_config['MAX_TRADES_PER_DAY']}")
print(f"  Transaction Cost: {test_config['TCOST_RATE']*100:.3f}%")
print(f"  EOD Penalty: {test_config['EOD_PENALTY']*100:.1f}%")

# Extract training config
TOP_FEATURES = train_config["TOP_FEATURES"]
ALL_FEATURE_COLS = train_config["ALL_FEATURE_COLS"]
FAMILY_MAP = {k: [(col, T) for col, T in v] for k, v in train_config["FAMILY_MAP"].items()}
RESIDUAL_SIGMA = train_config["RESIDUAL_SIGMA"]
FORWARD_HORIZON = train_config["FORWARD_HORIZON"]
SEED = train_config["SEED"]

# Extract inference config
ENTRY_Z = test_config["ENTRY_Z"]
FULL_Z = test_config["FULL_Z"]
MAX_UNITS_CAP = test_config["MAX_UNITS_CAP"]
COOLDOWN_STEPS = test_config["COOLDOWN_STEPS"]
MAX_TRADES_PER_DAY = test_config["MAX_TRADES_PER_DAY"]
TCOST_RATE = test_config["TCOST_RATE"]
EOD_PENALTY = test_config["EOD_PENALTY"]

random.seed(SEED)
np.random.seed(SEED)

print("\n" + "=" * 60)
print("✅ READY FOR INFERENCE!")
print("=" * 60)


# ============================================================
# SECTION 2: UTILITY FUNCTIONS
# ============================================================

# ------------------------------------------------------------
# Data Loading Functions
# ------------------------------------------------------------

def synthesize_time(n):
    from datetime import time
    return pd.Series([time(0, 0, i % 60) for i in range(n)])


def load_day_raw(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    
    if "Price" not in df.columns:
        raise ValueError(f"'Price' column missing in {filepath}")
    
    if "Time" in df.columns:
        df["Time"] = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="coerce").dt.time
        if df["Time"].isna().any():
            df["Time"] = synthesize_time(len(df))
    else:
        df.insert(0, "Time", synthesize_time(len(df)))
    
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Price"] = df["Price"].ffill().bfill()
    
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


# ------------------------------------------------------------
# Feature Engineering Functions
# ------------------------------------------------------------

def add_breakout_liquidity_features(df, lookback=50, wick_ratio_threshold=0.6):
    price = df["Price"]
    
    df["range_high"] = price.rolling(lookback).max()
    df["range_low"]  = price.rolling(lookback).min()
    df["range_width"] = df["range_high"] - df["range_low"]
    
    df["compression_ratio"] = df["range_width"] / df["range_high"]
    
    df["breakout_up"] = (price > df["range_high"])
    df["breakout_down"] = (price < df["range_low"])
    
    df["wick_up_strength"] = (df["range_high"] - price).clip(lower=0)
    df["wick_down_strength"] = (price - df["range_low"]).clip(lower=0)
    
    df["sweep_up"] = (
        (price > df["range_high"]) & 
        (df["wick_up_strength"] > wick_ratio_threshold * df["range_width"])
    )
    
    df["sweep_down"] = (
        (price < df["range_low"]) & 
        (df["wick_down_strength"] > wick_ratio_threshold * df["range_width"])
    )
    
    df["sweep_strength"] = (
        df["wick_up_strength"] + df["wick_down_strength"]
    ) / df["range_width"].replace(0, np.nan)
    
    df["breakout_energy"] = (
        df["compression_ratio"].shift(1) * 
        df["sweep_strength"].fillna(0)
    )
    
    return df


def compute_adx(df, period=14):
    price = df["Price"]
    
    df["up_move"] = price.diff()
    df["down_move"] = -df["up_move"]
    
    df["+dm"] = np.where((df["up_move"] > df["down_move"]) & (df["up_move"] > 0),
                         df["up_move"], 0)
    
    df["-dm"] = np.where((df["down_move"] > df["up_move"]) & (df["down_move"] > 0),
                         df["down_move"], 0)
    
    df["tr"] = price.diff().abs()
    
    atr = df["tr"].rolling(period).mean()
    
    df["+di"] = 100 * (df["+dm"].rolling(period).sum() / atr)
    df["-di"] = 100 * (df["-dm"].rolling(period).sum() / atr)
    
    df["dx"] = 100 * (df["+di"] - df["-di"]).abs() / (df["+di"] + df["-di"])
    df["adx"] = df["dx"].rolling(period).mean()
    
    df = df.drop(columns=["up_move", "down_move", "+dm", "-dm", "tr", "+di", "-di", "dx"])
    return df


# ------------------------------------------------------------
# Model Prediction Functions
# ------------------------------------------------------------

def build_design_for_day(df, top_features, family_map, forward_horizon):
    prices = df["Price"].values.astype(float)
    n = len(df)
    if n <= forward_horizon + 1:
        return None, None
    
    fwd = (prices[forward_horizon:] - prices[:-forward_horizon]) / prices[:-forward_horizon]
    n_samples = len(fwd)
    
    raw_feats = []
    for c in top_features:
        if c not in df.columns:
            v = np.zeros(n, dtype=float)
        else:
            v = df[c].values.astype(float)
        raw_feats.append(v[:n_samples])
    
    raw_feats = np.stack(raw_feats, axis=1)
    
    fam_feat_list = []
    
    for fam, cols_T in family_map.items():
        cols = [c for (c, T) in cols_T if c in df.columns]
        if len(cols) < 2:
            continue
        
        Ts = [T for (c, T) in cols_T if c in df.columns]
        V = df[cols].values.astype(float)
        
        spread = V[:, 0] - V[:, -1]
        T_first, T_last = Ts[0], Ts[-1]
        denom = (T_last - T_first) if (T_last > T_first) else 1.0
        slope = (V[:, -1] - V[:, 0]) / denom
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


def compute_mu_and_S_for_day(df, top_features, family_map, forward_horizon):
    prices = df["Price"].values.astype(float)
    n = len(df)
    
    X_day, _ = build_design_for_day(df, top_features, family_map, forward_horizon)
    if X_day is None:
        return np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
    
    X_scaled = SCALER_X.transform(X_day)
    mu_valid = RIDGE_MODEL.predict(X_scaled)
    
    mu = np.zeros(n)
    S = np.zeros(n)
    mask = np.zeros(n, dtype=bool)
    
    L = len(mu_valid)
    mu[:L] = mu_valid
    S[:L] = mu_valid / RESIDUAL_SIGMA
    mask[:L] = True
    
    return mu, S, mask


# ------------------------------------------------------------
# Trading Simulation Function
# ------------------------------------------------------------

def simulate_day(df, top_features, family_map,
                 forward_horizon, entry_z, full_z,
                 tcost_rate, cooldown_steps, max_units_cap,
                 eod_penalty, max_trades_per_day):
   
    prices = df["Price"].values.astype(float)
    n = len(df)
   
    mu, S, mask = compute_mu_and_S_for_day(df, top_features, family_map, forward_horizon)
   
    start_price = prices[0]
    cash = 100 * start_price
    position = 0
   
    last_trade = -cooldown_steps - 1
    trades_today = 0
   
    for t in range(n):
        price_t = prices[t]
       
        if t >= n - forward_horizon:
            continue
       
        if (t - last_trade) < cooldown_steps:
            continue
       
        if not mask[t]:
            continue
       
        if trades_today >= max_trades_per_day:
            continue
       
        S_t = S[t]
        if abs(S_t) < entry_z:
            continue
       
        max_pos = int(cash / price_t)
        max_pos = min(max_pos, max_units_cap)
        if max_pos <= 0:
            continue
       
        raw_frac = (abs(S_t) - entry_z) / max(1e-6, (full_z - entry_z))
        frac = min(1.0, np.sqrt(max(raw_frac, 0)))
       
        target_pos = int(round(frac * max_pos))
        if S_t < 0:
            target_pos = -target_pos
       
        if target_pos == position:
            continue
       
        delta = target_pos - position
        notional = abs(delta) * price_t
        tcost = tcost_rate * notional
       
        cash -= delta * price_t
        cash -= tcost
        position = target_pos
        last_trade = t
        trades_today += 1
   
    # EOD square-off
    final_price = prices[-1]
    if position != 0:
        delta = -position
        notional = abs(delta) * final_price
        tcost = tcost_rate * notional
        cash -= delta * final_price
        cash -= tcost
        position = 0
   
    raw_ret = (cash / (100 * start_price)) - 1
    penalized = raw_ret * (1 - eod_penalty)
   
    return penalized


# ------------------------------------------------------------
# Backtest Summary Function
# ------------------------------------------------------------

def summarize_backtest(daily_rets):
    if len(daily_rets) == 0:
        return None
    
    mean_r = np.mean(daily_rets)
    std_r  = np.std(daily_rets, ddof=1) if len(daily_rets) > 1 else 0.0
    
    cum = np.cumprod(1.0 + daily_rets)
    total_ret = cum[-1] - 1.0
    
    ann_ret = (1.0 + mean_r)**252 - 1.0
    
    sharpe = (mean_r / std_r) * np.sqrt(252) if std_r > 1e-12 else 0.0
    
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = dd.min() if len(dd) > 0 else 0.0
    calmar = ann_ret / abs(max_dd) if (max_dd < 0) else 0.0
    
    summary = {
        "n_days": float(len(daily_rets)),
        "mean_daily_ret": float(mean_r),
        "total_return": float(total_ret),
        "annualized_return": float(ann_ret),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "calmar": float(calmar),
    }
    return summary


# ------------------------------------------------------------
# Plotting Function
# ------------------------------------------------------------

def plot_backtest_metrics(daily_rets, per_day_info):
    """
    Plot time series of daily returns, cumulative returns, and drawdown
    """
    if len(daily_rets) == 0:
        print("No data to plot")
        return
    
    # Calculate metrics
    cum_rets = np.cumprod(1.0 + daily_rets)
    peak = np.maximum.accumulate(cum_rets)
    drawdown = (cum_rets - peak) / peak
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle('Backtest Performance Metrics', fontsize=16, fontweight='bold')
    
    days = np.arange(1, len(daily_rets) + 1)
    
    # Plot 1: Daily Returns
    axes[0].plot(days, daily_rets * 100, color='steelblue', linewidth=0.8, alpha=0.7)
    axes[0].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    axes[0].fill_between(days, 0, daily_rets * 100, 
                          where=(daily_rets >= 0), color='green', alpha=0.3, interpolate=True)
    axes[0].fill_between(days, 0, daily_rets * 100, 
                          where=(daily_rets < 0), color='red', alpha=0.3, interpolate=True)
    axes[0].set_ylabel('Daily Return (%)', fontsize=11, fontweight='bold')
    axes[0].set_title('Daily Returns Over Time', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(days[0], days[-1])
    
    # Plot 2: Cumulative Returns
    axes[1].plot(days, (cum_rets - 1) * 100, color='darkgreen', linewidth=1.5)
    axes[1].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    axes[1].fill_between(days, 0, (cum_rets - 1) * 100, color='green', alpha=0.2)
    axes[1].set_ylabel('Cumulative Return (%)', fontsize=11, fontweight='bold')
    axes[1].set_title('Cumulative Returns Over Time', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(days[0], days[-1])
    
    # Plot 3: Drawdown
    axes[2].fill_between(days, 0, drawdown * 100, color='red', alpha=0.4)
    axes[2].plot(days, drawdown * 100, color='darkred', linewidth=1.5)
    axes[2].set_xlabel('Day Number', fontsize=11, fontweight='bold')
    axes[2].set_ylabel('Drawdown (%)', fontsize=11, fontweight='bold')
    axes[2].set_title('Drawdown Over Time', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xlim(days[0], days[-1])
    
    plt.tight_layout()
    plt.savefig('Results/backtest_metrics.png', dpi=300, bbox_inches='tight')
    print("\n✓ Plots saved to Results/backtest_metrics.png")
    plt.show()


print("✓ All functions loaded")


# ============================================================
# SECTION 3: RUN INFERENCE ON TEST DATA
# ============================================================

print("\n" + "=" * 60)
print("RUNNING INFERENCE")
print("=" * 60)
print(f"\nTest data path: {TEST_DATA_PATH}")

all_files = get_all_files(TEST_DATA_PATH)
print(f"Total files available: {len(all_files)}")

# Choose which files to test
if USE_ALL_FILES:
    # Option A: Test on ALL files
    test_files = all_files
    print(f"Testing on: ALL {len(test_files)} files")
else:
    # Option B: Test on subset
    if len(all_files) <= N_TEST_FILES:
        test_files = all_files
        print(f"Testing on: ALL {len(test_files)} files (less than requested {N_TEST_FILES})")
    else:
        if USE_RANDOM_SUBSET:
            # Random selection
            test_files = random.sample(all_files, N_TEST_FILES)
            print(f"Testing on: {len(test_files)} RANDOM files (out of {len(all_files)})")
        else:
            # Sequential selection (first N files)
            test_files = all_files[:N_TEST_FILES]
            print(f"Testing on: {len(test_files)} SEQUENTIAL files (0 to {N_TEST_FILES-1})")

# Run inference
print("\nProcessing files...")
daily_returns = []
per_day_info = []

for fp in tqdm(test_files, desc="Running inference"):
    df = load_day_raw(fp)
    
    # Apply feature engineering
    df = add_breakout_liquidity_features(df)
    df = compute_adx(df)
    
    # Simulate
    ret = simulate_day(df, TOP_FEATURES, FAMILY_MAP,
                      forward_horizon=FORWARD_HORIZON,
                      entry_z=ENTRY_Z,
                      full_z=FULL_Z,
                      tcost_rate=TCOST_RATE,
                      cooldown_steps=COOLDOWN_STEPS,
                      max_units_cap=MAX_UNITS_CAP,
                      eod_penalty=EOD_PENALTY,
                      max_trades_per_day=MAX_TRADES_PER_DAY)
    
    daily_returns.append(ret)
    per_day_info.append({
        "file": os.path.basename(fp),
        "daily_ret_pct": ret * 100.0
    })

daily_returns = np.array(daily_returns)
perf_df = pd.DataFrame(per_day_info).sort_values("daily_ret_pct", ascending=False)

# Summary
summary = summarize_backtest(daily_returns)

print("\n" + "="*60)
print("SUMMARY OF BACKTEST RESULTS")
print("="*60)
print(f"Files tested: {len(test_files)}")
for k, v in summary.items():
    if "ret" in k or "drawdown" in k:
        print(f"{k:20s}: {v*100:8.2f}%")
    else:
        print(f"{k:20s}: {v:8.4f}")

print("\n" + "="*60)
print("Top 10 days by return:")
print("="*60)
print(perf_df.head(10).to_string(index=False))

print("\n" + "="*60)
print("Bottom 10 days by return:")
print("="*60)
print(perf_df.tail(10).to_string(index=False))

# Save results
perf_df.to_csv("Results/results.csv", index=False)
print("\n✓ Results saved to Results/results.csv")

# Generate plots
print("\n" + "="*60)
print("GENERATING PLOTS")
print("="*60)
plot_backtest_metrics(daily_returns, per_day_info)

print("\n" + "="*60)
print("✅ INFERENCE COMPLETE!")
print("="*60)