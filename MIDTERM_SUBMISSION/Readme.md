# Neural Network Trading Strategy Backtester

## ⚙️ Overview

### 1. Training Phase (`completetrain(EBX/EBY).py`)

**Note:** This script is provided only as a reference for how the model was trained and thresholds were tuned. It is **not intended to be executed**.

For EBX and EBY, the same strategy is followed, with different feature columns being used. Therefore, the resulting models and scalers are different and should be tested separately.

The training script:

- Loads daily CSV files (`day*.csv`) from the dataset directory.
- Builds and trains a Neural Network classifier using pre-entry market features.
- Tunes long/short probability thresholds to optimize performance metrics such as Calmar Ratio and Total Return.
- Saves the trained artifacts:
  - `scaler_EBX.pkl`
  - `model_EBX.weights.h5`

---

After training and tuning, the following files are generated.

### EBX

- `model_EBX.weights.h5` – Neural network weights.
- `scaler_EBX.pkl` – Feature scaler used during training.

### EBY

- `model_EBY.weights.h5` – Neural network weights.
- `scaler_EBY.pkl` – Feature scaler used during training.

### Tuned Thresholds

| Stock | Long Threshold | Short Threshold |
|--------|--------|--------|
| EBX | 0.56 | 0.45 |
| EBY | 0.65 | 0.35 |

---

### Strategy Execution

The backtester loads the dataset, model weights, and scaler files and evaluates the strategy across all available trading days.

Using per-second market data, the model predicts trade probabilities and generates long or short signals subject to the constraints below.

#### Dataset Size

- **EBY:** 279 trading days
- **EBX:** 510 trading days

#### Trading Constraints

- Initial Capital: ₹100,000 (reset daily)
- Transaction Cost: 2 bps (0.02%) per side
- Maximum Exposure: ±1 unit (no leverage)
- End-of-Day Square-Off: All positions are closed before market close
- Penalty: 1% of open PnL if positions remain open after EOD

---

## 2. Testing Phase (`testing_EBX.py` / `testing_EBY.py`)

This is the main executable component.

The testing script:

- Loads the saved model weights and scaler.
- Iterates through daily CSV files.
- Predicts trade probabilities.
- Executes simulated trades based on thresholds and constraints.
- Computes key performance metrics including:
  - Total Return
  - Annualized Return
  - Sharpe Ratio
  - Maximum Drawdown
  - Calmar Ratio
  - Win Rate

A detailed performance summary is displayed in the terminal after execution.

---

## 📦 Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## 🧩 Configuration

### User Editable Paths

Before running the testing scripts, update the dataset path according to your local directory structure.

Required:

- Path to the folder containing all `day*.csv` files.

The model and scaler paths should remain unchanged unless the files are moved.

---

## ▶️ Running the Backtester

### EBY

```bash
python3 -m testing_EBY
```

### EBX

```bash
python3 -m testing_EBX
```

---

## 📈 Example Output

```text
Total Days : 252
Trades Executed : 156 (Long: 131, Short: 25)
Win Rate (%) : 70.51%
Total Return (%) : 34.58%
Annualized (%) : 31.03%
Sharpe Ratio : 4.288
Max Drawdown (%) : -2.97
Calmar Ratio : 10.460
```
