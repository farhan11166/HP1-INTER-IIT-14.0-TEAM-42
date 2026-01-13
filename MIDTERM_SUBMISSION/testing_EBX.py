import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from datetime import time as dtime
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

# ===============================================================
# CONFIGURATION
# ===============================================================
EBX_PATH = r"./EBX"#change according to the dataset
SCALER_PATH = r"scaler_EBX.pkl"
WEIGHTS_PATH = r"model_EBX.weights.h5"

LOOKBACK_MINUTES = 10
TCOST_BIPS = 2.0  # transaction cost per side

# Tuned thresholds from your tuning phase
LONG_THR = 0.56#optimal from training 
SHORT_THR = 0.45#optimal from training

CORRELATED_FEATURES= [
    'PB10_T2','PB9_T1','PB9_T2','PB9_T3','PB9_T4','PB9_T5',
    'PB11_T1','PB10_T1','PB11_T2','PB11_T3','PB10_T3','PB11_T4',
    'PB10_T4','PB10_T4','PB10_T5','PB11_T6','PB10_T6','PB11_T7',
    'PB10_T7','PB11_T8','PB11_T10','PB10_T9','PB11_T9','PB10_T8','PB11_T8'
]

OPTIMAL_CONFIG = {
    'ASSET_TBD': {
        'features': CORRELATED_FEATURES,
        'entry_time': dtime(0, 30, 0),
        'exit_time': dtime(3, 30, 0)
    }
}

# ===============================================================
# BUILD MODEL (same structure as training)
# ===============================================================
def build_nn_model(input_dim):
    model = Sequential([
        Dense(128, activation='relu', kernel_regularizer=l2(1e-3), input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.2),

        Dense(64, activation='relu', kernel_regularizer=l2(1e-3)),
        BatchNormalization(),
        Dropout(0.2),

        Dense(32, activation='relu', kernel_regularizer=l2(1e-3)),
        BatchNormalization(),
        Dropout(0.2),

        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

# ===============================================================
# TRADING UTILS
# ===============================================================
def _get_price_at_or_after(df, t):
    mask = np.array([tt >= t for tt in df['Time']])
    return df['Price'].iat[mask.argmax()] if mask.any() else df['Price'].iat[-1]

def _synthesize_time(n):
    return pd.Series([dtime((i // 60) % 24, i % 60, 0) for i in range(n)])

def _metrics_from_daily_returns(rets):
    rets = np.array(rets)
    traded = rets[rets != 0]
    total = np.prod(1 + rets) - 1
    mean, std = rets.mean(), rets.std()
    ann = (1 + mean)**252 - 1
    sharpe = (mean / std) * np.sqrt(252) if std > 0 else 0
    cum = np.cumprod(1 + rets)
    mmax = np.maximum.accumulate(cum)
    dd = (cum - mmax) / mmax
    max_dd = dd.min() if len(dd) else 0
    calmar = (ann / abs(max_dd)) if max_dd < 0 else 0
    return total, ann, sharpe, max_dd, calmar, len(traded)

def trade_pnl(df, prob, lt, st):
    entry_t, exit_t = dtime(0, 30), dtime(3, 30)
    if prob > lt:
        pos = 1
    elif prob < st:
        pos = -1
    else:
        return 0.0

    entry = _get_price_at_or_after(df, entry_t)
    exit_ = _get_price_at_or_after(df, exit_t)
    gross = (exit_ - entry) if pos == 1 else (entry - exit_)
    tcost = ((entry * TCOST_BIPS) + (exit_ * TCOST_BIPS)) * 1e-4
    return (gross - tcost) / entry

# ===============================================================
# MAIN TRADING PIPELINE
# ===============================================================
def trade_with_model():
    cfg = OPTIMAL_CONFIG['ASSET_TBD']
    features = cfg['features']
    scaler = joblib.load(SCALER_PATH)
    input_dim = LOOKBACK_MINUTES * len(features)

    # Load trained model weights
    model = build_nn_model(input_dim)
    model.load_weights(WEIGHTS_PATH)
    print(" Model & Scaler loaded successfully!")

    pattern = os.path.join(EBX_PATH, 'day*.csv')
    files = sorted([f for f in os.listdir(EBX_PATH) if f.endswith('.csv')])
    if not files:
        print(" No CSV files found.")
        return

    pnls, probs = [], []
    long_ct, short_ct = 0, 0

    for fp in files:
        df = pd.read_csv(os.path.join(EBX_PATH, fp))
        if 'Time' not in df.columns:
            df.insert(0, 'Time', _synthesize_time(len(df)))
        else:
            df['Time'] = pd.to_datetime(df['Time'], format='%H:%M:%S', errors='coerce').dt.time
            if df['Time'].isna().any():
                df['Time'] = _synthesize_time(len(df))
        df.ffill(inplace=True)
        df.bfill(inplace=True)

        entry_t = cfg['entry_time']
        mask = np.array([tt < entry_t for tt in df['Time']])
        if mask.sum() < LOOKBACK_MINUTES:
            continue

        feat = df[mask].iloc[-LOOKBACK_MINUTES:][features].values.reshape(1, -1)
        feat_s = scaler.transform(feat)
        prob = model.predict(feat_s, verbose=0)[0, 0]
        probs.append(prob)

        pnl = trade_pnl(df, prob, LONG_THR, SHORT_THR)
        pnls.append(pnl)
        if prob > LONG_THR:
            long_ct += 1
        elif prob < SHORT_THR:
            short_ct += 1
        
    # --- Evaluation ---
    total, ann, sharpe, max_dd, calmar, trades = _metrics_from_daily_returns(pnls)
    win_rate = (np.sum(np.array(pnls) > 0) / trades * 100) if trades > 0 else 0

    print("\n" + "="*90)
    print("📊 TRADING PERFORMANCE SUMMARY")
    print("="*90)
    print(f"Total Days        : {len(pnls)}")
    print(f"Trades Executed   : {trades} (Long: {long_ct}, Short: {short_ct})")
    print(f"Win Rate (%)      : {win_rate:.2f}")
    print(f"Total Return (%)  : {total*100:.2f}")
    print(f"Annualized (%)    : {ann*100:.2f}")
    print(f"Sharpe Ratio      : {sharpe:.3f}")
    print(f"Max Drawdown (%)  : {max_dd*100:.2f}")
    print(f"Calmar Ratio      : {calmar:.3f}")
    print("="*90)

if __name__ == "__main__":
    trade_with_model()
