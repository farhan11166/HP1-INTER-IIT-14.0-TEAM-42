---

## ⚙️ Overview

### **1. Training Phase (`completetrain(EBX/EBY).py`)**
> ⚠️ This script is **not meant to be executed** — it only serves as a reference for how the model was trained and thresholds were tuned.
For EBX and EBY, the same strategy is being followed, only different columns are being used. Thus, the resulting model and scalers are different; one may run both of them separately while testing.

The training script:
- Loads daily CSV files (`day*.csv`) from the dataset directory.
- Builds and trains a Neural Network classifier on pre-entry market features.
- Tunes long/short probability thresholds to optimize performance metrics (Calmar ratio & total return).
- Saves artifacts:
  - `scaler(EBX).pkl`
  - `model(EBX).weights.h5`

---

Now after training and tuning we get the following files:

### For EBX:

- `model_EBX.weights.h5`: Contains the weights of nodes of the neural network.
- `scaler_EBX.pkl`: Standardized weights of the features.

Same for EBY:
- `model_EBY.weights.h5`
- `scaler_EBY.pkl`

We get the thresholds for both the stocks:

- EBX - Long: 0.56, Short: 0.45
- EBY - Long: 0.65, Short: 0.35

### How the model runs?

When we run the backtester (`testing(EBX/EBY).py`), the backtester loads the dataset along with model weights (.h5 file) and scalars (.pkl files).
Then it tests on entire dataset based on the strategy, the thresholds, and the weights.
It takes per-second data and predicts buy signal or sell signal and accordingly trades according to the given constraints:
- EBY: 279 trading days
- EBX: 510 days

Constraints:
- Capital: Rs. 100,000 reset daily
- Transaction Cost: 2 bips (0.02%) per side
- Max Exposure: ±1 unit (no leverage)
- Square-off: All positions closed by EOD
- Penalty: 1% of open PnL if not squared off

### **2. Testing Phase (`testing(EBX/EBY).py`)**

> This is the **main executable script**.

The testing script:

- Loads the **saved model weights** and **scaler**.
- Iterates through daily CSV files.
- Predicts trade probabilities and executes simulated trades.
- Computes key performance metrics like:
  - Total & Annualized Return
  - Sharpe Ratio
  - Max Drawdown
  - Calmar Ratio
  - Win Rate
- Displays a detailed performance summary in the terminal.

---

## Download Requirements

```bash
pip install -r requirements.txt
```

## 🧩 Configuration

### **Paths (User Editable)**

Before running `testing_EBX.py` / `testing_EBY.py`, update the dataset and model paths as per your directory structure:

Path to folder containing `day*.csv` files

The scaler and model paths must remain the same. Both testing files need to be run separately as per the stock. However, the strategy is the same for both.

### To run the file

#### FOR EBY

```bash
python3 -m testing_EBY
```

#### FOR EBX

```bash
python3 -m testing_EBX
```

## Example Output

```
Total Days : 252
Trades Executed : 156 (Long: 131, Short: 25)
Win Rate (%) : 70.51%
Total Return (%) : 34.58%
Annualized (%) : 31.03%
Sharpe Ratio : 4.288
Max Drawdown (%) : -2.97
Calmar Ratio : 10.460
```
