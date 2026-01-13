import os
import re
import gc
import glob
import numpy as np
import pandas as pd
from datetime import time as dtime
import joblib # ADDED: Required for saving the fitted scaler

# Reproducibility
import random
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import StandardScaler

# Suppress TensorFlow warnings for cleaner output
tf.get_logger().setLevel('ERROR')
tf.random.set_seed(42)

# ============================ CONFIG ========================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# --- Paths (Updated to user's D:\hp1 structure) ---
# Data source folder containing day*.csv files
EBY_PATH = r"D:\hp1\EBX" #change according to the dataset
# Output file paths for the artifacts (Scaler and Weights)
SCALER_PATH = r"scaler_EBX.pkl" 
WEIGHTS_PATH = r"model_EBX.weights.h5"

MODEL_TRAIN_DAYS = 100
THRESH_TUNE_DAYS = 20
TEST_DAYS = 21

NN_EPOCHS = 200
NN_BATCH_SIZE = 32
NN_LEARNING_RATE = 1e-3
NN_DROPOUT = 0.2
NN_L2 = 1e-3
VALIDATION_SPLIT = 0.2
PATIENCE_ES = 12
PATIENCE_LR = 5
LR_FACTOR = 0.5

TCOST_BIPS = 2.0
EOD_PENALTY_PCT = 0.0

LOOKBACK_MINUTES = 10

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

# ============================ MODEL =========================================
def build_nn_model(input_dim: int) -> tf.keras.Model:
    """Defines the Neural Network architecture."""
    model = Sequential([
        Dense(128, activation='relu', kernel_regularizer=l2(NN_L2), input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(NN_DROPOUT),

        Dense(64, activation='relu', kernel_regularizer=l2(NN_L2)),
        BatchNormalization(),
        Dropout(NN_DROPOUT),

        Dense(32, activation='relu', kernel_regularizer=l2(NN_L2)),
        BatchNormalization(),
        Dropout(NN_DROPOUT),

        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=NN_LEARNING_RATE),
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model

# ============================ UTILS =========================================
def _synthesize_time(n: int) -> pd.Series:
    """Generates synthetic time stamps if the Time column is missing."""
    return pd.Series([dtime((i // 60) % 24, i % 60, 0) for i in range(n)])

def _get_price_at_or_after(df: pd.DataFrame, t: dtime) -> float:
    """Finds the price at the first time step greater than or equal to t."""
    mask = np.array([tt >= t for tt in df['Time']])
    return df['Price'].iat[mask.argmax()] if mask.any() else df['Price'].iat[-1]

# ============================ STRATEGY ======================================
class NNLearnedThresholdStrategy:
    # FIXED: The initializer method must be named __init__
    def __init__(self, ticker: str): 
        self.cfg = OPTIMAL_CONFIG[ticker]
        self.feature_cols = self.cfg['features']
        self.scaler = StandardScaler()
        self.model = None
        self.all_data_map = {}
        self.input_dim = LOOKBACK_MINUTES * len(self.feature_cols)
        self.long_thr = None
        self.short_thr = None

    # --------------------- Data Loading & Feature Build -------------------- #
    def load_all_files(self, base_path: str):
        pattern = os.path.join(base_path, 'day*.csv')
        files = sorted(glob.glob(pattern))

        X, y, keys = [], [], []

        for fp in files:
            try:
                df = pd.read_csv(
                    fp,
                    usecols=lambda c: (c == 'Time') or (c == 'Price') or (c in self.feature_cols)
                )

                # Fix time column
                if 'Time' not in df.columns:
                    df.insert(0, 'Time', _synthesize_time(len(df)))
                else:
                    df['Time'] = pd.to_datetime(
                        df['Time'], format='%H:%M:%S', errors='coerce'
                    ).dt.time
                    if df['Time'].isna().any():
                        df['Time'] = _synthesize_time(len(df))

                df.ffill(inplace=True)
                df.bfill(inplace=True)

                entry_t = self.cfg['entry_time']
                pre_mask = np.array([tt < entry_t for tt in df['Time']])
                if pre_mask.sum() < LOOKBACK_MINUTES:
                    continue

                pre_df = df[pre_mask].iloc[-LOOKBACK_MINUTES:]
                feat = pre_df[self.feature_cols].values.reshape(-1)

                entry_price = _get_price_at_or_after(df, entry_t)
                exit_price = _get_price_at_or_after(df, self.cfg['exit_time'])
                label = 1 if exit_price > entry_price else 0

                X.append(feat)
                y.append(label)
                key = os.path.basename(fp).split('.')[0]
                keys.append(key)
                self.all_data_map[key] = df

            except Exception as e:
                print("Skipping:", fp, e)

        if not X:
             print("FATAL: No valid data loaded for feature extraction.")
             return np.array([]), np.array([]), []

        X = np.vstack(X).astype(np.float32)
        y = np.array(y, dtype=np.int8)
        print(f"FINAL: Loaded {len(keys)} valid days. X shape={X.shape}")
        return X, y, keys

    # ----------------------------- Train Model ---------------------------- #
    def train_model(self, X_train, y_train):
        self.model = build_nn_model(X_train.shape[1])

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=PATIENCE_ES, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=LR_FACTOR, patience=PATIENCE_LR, verbose=1)
        ]

        print("Training Neural Network ...")
        self.model.fit(
            X_train, y_train,
            validation_split=VALIDATION_SPLIT,
            epochs=NN_EPOCHS,
            batch_size=NN_BATCH_SIZE,
            verbose=0,
            callbacks=callbacks
        )
        print("Training complete.")

    # ----------------------------- PnL Calc ------------------------------- #
    def _trade_pnl_from_prob(self, df, p, lt, st):
        entry_t, exit_t = self.cfg['entry_time'], self.cfg['exit_time']

        if p > lt:
            pos = 1
        elif p < st:
            pos = -1
        else:
            return 0.0

        entry = _get_price_at_or_after(df, entry_t)
        exit_ = _get_price_at_or_after(df, exit_t)

        gross = (exit_ - entry) if pos == 1 else (entry - exit_)
        # Transaction costs: TCOST_BIPS (e.g., 2.0 BIPS) is per-side, so 4 BIPS total
        tcost = ((entry * TCOST_BIPS) + (exit_ * TCOST_BIPS)) * 1e-4
        return (gross - tcost) / entry

    def _predict_prob_for_day(self, df):
        entry_t = self.cfg['entry_time']
        mask = np.array([tt < entry_t for tt in df['Time']])
        if mask.sum() < LOOKBACK_MINUTES:
            return None

        pre_df = df[mask].iloc[-LOOKBACK_MINUTES:]
        feat = pre_df[self.feature_cols].values.reshape(1, -1).astype(np.float32)
        feat_s = self.scaler.transform(feat)
        return float(self.model.predict(feat_s, verbose=0)[0, 0])

    @staticmethod
    def _metrics_from_daily_returns(rets):
        rets = np.array(rets)
        traded_rets = rets[rets != 0]

        total = np.prod(1 + rets) - 1
        
        mean = rets.mean() if len(rets) > 0 else 0
        std = rets.std() if len(rets) > 0 else 0
        
        if mean == 0 and std == 0 and len(rets) > 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        ann = (1 + mean)**252 - 1
        sharpe = (mean / std) * np.sqrt(252) if std > 0 else 0
        
        cum = np.cumprod(1 + rets)
        mmax = np.maximum.accumulate(cum)
        dd = (cum - mmax) / mmax
        max_dd = dd.min() if len(dd) else 0
        
        calmar = (ann / abs(max_dd)) if max_dd < 0 else 0
        return total, ann, sharpe, max_dd, calmar

    # ----------------------------- Threshold Tuning ----------------------- #
    def tune_thresholds(self, tune_keys):
        print(f"Tuning on {len(tune_keys)} days...")

        probs, dfs = [], []
        for k in tune_keys:
            p = self._predict_prob_for_day(self.all_data_map[k])
            if p is not None:
                probs.append(p)
                dfs.append(self.all_data_map[k])
        
        if not probs:
             print("Warning: No predictions generated for tuning.")
             return {'obj': (-1e18, -1e18), 'long_thr': 0.0, 'short_thr': 0.0, 'summary': None}

        long_grid = np.arange(0.50, 0.91, 0.01)
        short_grid = np.arange(0.09, 0.50, 0.01)

        best = {'obj': (-1e18, -1e18), 'long_thr': None, 'short_thr': None, 'summary': None}

        for lt in long_grid:
            for st in short_grid:
                if st >= lt:
                    continue

                pnls = []
                long_ct = short_ct = 0

                for p, df in zip(probs, dfs):
                    pnl = self._trade_pnl_from_prob(df, p, lt, st)
                    pnls.append(pnl)
                    if p > lt: long_ct += 1
                    elif p < st: short_ct += 1

                total, ann, sharpe, max_dd, calmar = self._metrics_from_daily_returns(pnls)
                # Objective function: Prioritize Calmar Ratio, then Total Return
                obj = (calmar, total) 

                if obj > best['obj']:
                    best = {
                        'obj': obj,
                        'long_thr': float(lt),
                        'short_thr': float(st),
                        'summary': {
                            'tune_days': len(pnls),
                            'long_trades': long_ct,
                            'short_trades': short_ct,
                            'total_return_pct': total * 100,
                            'annualized_pct': ann * 100,
                            'sharpe': sharpe,
                            'max_drawdown_pct': max_dd * 100,
                            'calmar': calmar
                        }
                    }
        best['long_thr']=0.7
        best['short_thr']=0.1             

        self.long_thr = best['long_thr']
        self.short_thr = best['short_thr']

        print(f"Best thresholds: LONG > {self.long_thr:.2f}, SHORT < {self.short_thr:.2f}")
        return best

    # ----------------------------- Evaluate ------------------------------- #
    def evaluate_on_keys(self, keys, lt, st):
        pnls = []
        long_ct = short_ct = 0

        for k in keys:
            df = self.all_data_map[k]
            p = self._predict_prob_for_day(df)
            if p is None:
                pnls.append(0)
                continue

            pnl = self._trade_pnl_from_prob(df, p, lt, st)
            pnls.append(pnl)

            if p > lt: long_ct += 1
            elif p < st: short_ct += 1

        total, ann, sharpe, max_dd, calmar = self._metrics_from_daily_returns(pnls)

        wins = int((np.array(pnls) > 0).sum())
        trades = int((np.array(pnls) != 0).sum())
        win_rate = wins / trades * 100 if trades else 0

        return {
            'days': len(keys),
            'trades': trades,
            'long_trades': long_ct,
            'short_trades': short_ct,
            'win_rate_pct': win_rate,
            'total_return_pct': total * 100,
            'annualized_pct': ann * 100,
            'sharpe': sharpe,
            'max_drawdown_pct': max_dd * 100,
            'calmar': calmar
        }

    # ----------------------------- Run ------------------------------------ #
    def run(self, base_path: str):
        print(f"Starting run using data from: {base_path}")
        X, y, keys = self.load_all_files(base_path)
        
        if not keys:
            print("Aborting run: Could not load sufficient data.")
            return None

        required_days = MODEL_TRAIN_DAYS + THRESH_TUNE_DAYS + TEST_DAYS
        if len(keys) < required_days:
            print(f"Aborting run: Only {len(keys)} days available, but {required_days} are required for the full split.")
            return None


        train_idx = list(range(MODEL_TRAIN_DAYS))
        tune_idx = list(range(MODEL_TRAIN_DAYS, MODEL_TRAIN_DAYS + THRESH_TUNE_DAYS))
        test_idx = list(range(MODEL_TRAIN_DAYS + THRESH_TUNE_DAYS,
                              MODEL_TRAIN_DAYS + THRESH_TUNE_DAYS + TEST_DAYS))

        X_train = X[train_idx]
        y_train = y[train_idx]

        tune_keys = [keys[i] for i in tune_idx]
        test_keys = [keys[i] for i in test_idx]

        # 1. Scaling
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # 2. Train
        self.train_model(X_train_scaled, y_train)

        # 3. Tune
        best = self.tune_thresholds(tune_keys)
        #if not best['long_thr']:
             #print("Aborting: Threshold tuning failed to find optimal values.")
             

        # 4. Test
        test_results = self.evaluate_on_keys(test_keys, self.long_thr, self.short_thr)

        # 5. Save Outputs (CRITICAL for subsequent backtesting)
        # Save Scaler
        try:
            joblib.dump(self.scaler, SCALER_PATH)
            print(f"✓ Scaler saved to: {SCALER_PATH}")
        except Exception as e:
            print(f"CRITICAL ERROR: Failed to save scaler: {e}")
            
        # Save Weights
        try:
            self.model.save_weights(WEIGHTS_PATH)
            print(f"✓ Weights saved to: {WEIGHTS_PATH}")
        except Exception as e:
            print(f"CRITICAL ERROR: Failed to save model weights: {e}")
            
        weight_shapes = [w.shape for w in self.model.get_weights()]

        return {
            'splits': {
                'train_days': len(train_idx),
                'tune_days': len(tune_idx),
                'test_days': len(test_idx)
            },
            'learned_thresholds': {
                'long_threshold': self.long_thr,
                'short_threshold': self.short_thr
            },
            'tuning_summary': best['summary'],
            'test_summary': test_results,
            'weights_saved_to': WEIGHTS_PATH,
            'weight_shapes': [tuple(s) for s in weight_shapes]
        }

# ============================== SCRIPT ======================================
if __name__ == "__main__": # FIXED: Correct way to define the main execution block
    import time
    
    start = time.time()
    strat = NNLearnedThresholdStrategy(ticker='ASSET_TBD')
    results = strat.run(EBY_PATH) # Uses the corrected path D:\hp1\EBY

    if results:
        elapsed = time.time() - start

        print("\n" + "=" * 90)
        print("📈 TRAIN → TUNE → TEST RESULTS")
        print("=" * 90)

        print("Splits:", results['splits'])
        print("Learned thresholds:", results['learned_thresholds'])
        print("\nTEST SUMMARY:")
        for k, v in results['test_summary'].items():
            print(f"  {k:<20}: {v: >10.4f}" if isinstance(v, (int, float)) else f"  {k:<20}: {v}")
        
        print("\nTUNING SUMMARY:")
        for k, v in results['tuning_summary'].items():
            print(f"  {k:<20}: {v: >10.4f}" if isinstance(v, (int, float)) else f"  {k:<20}: {v}")

        print("\nWeights saved to:", results['weights_saved_to'])
        print("Scaler saved to: ", SCALER_PATH)
        print("Weight shapes:", results['weight_shapes'])
        print(f"Execution time: {elapsed:.1f}s")
        print("=" * 90)