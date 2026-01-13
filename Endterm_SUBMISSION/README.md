# Trading Strategy Backtesting and Evaluation

This project implements a machine learning-based trading strategy, covering model training, feature engineering, and backtesting. The goal is to evaluate the strategy's performance on historical data for two different datasets: EBX and EBY.

## Project Structure

-   `train.py`: Script for training the machine learning model.
-   `test_EBX.py`: Script for backtesting the trained model on the EBX dataset.
-   `test_EBY.py`: Script for backtesting the trained model on the EBY dataset.
-   `requirements.txt`: A list of Python dependencies required for the project.
-   `models/`: Directory containing the trained model, scaler, and configuration files.
    -   `ridge_model.pkl`: The trained Ridge regression model.
    -   `scaler.pkl`: The fitted data scaler.
    -   `train_config.json`: Configuration derived from the training process.
    -   `test_config.json`: Tunable trading parameters for backtesting.
-   `TEST_Results/`: Directory where backtesting results (CSV and plots) are saved.
    -   `EBX/`: Results for the EBX dataset.
    -   `EBY/`: Results for the EBY dataset.

## Getting Started

### 1. Prerequisites

Before you begin, make sure you have Python 3 installed. Then, install the required dependencies using `pip`:

```bash
pip install -r requirements.txt
```

### 2. Train the Model

#### a. Configuration

-   **Training Data Path**: Open `train.py` and modify the `TRAIN_DATA_PATH` variable to point to your training dataset directory. The default is `../Datasets/EBX`.
-   **Number of Training Days**: In `train.py`, you can adjust `N_TRAIN_DAYS` to control how many data files are used for training.

#### b. Execution

Once configured, run the training script from your terminal:

```bash
python train.py
```

This saves the trained model and configuration files into the `models/` directory.

### 3. Test on New Data

#### a. Configuration

1.  **Prepare Your Data**: Place your new `day*.csv` files into a dedicated directory. For example, `../Datasets/EBX_New` or `../Datasets/EBY_New`.

2.  **Set Data Path**: Open `test_EBX.py` or `test_EBY.py` and modify the `TEST_DATA_PATH` variable to point to your new data directory.

    For `test_EBX.py`:
    ```python
    # In test_EBX.py, update this line:
    TEST_DATA_PATH = "../Datasets/EBX_New"  # Change this to your data path
    ```

    For `test_EBY.py`:
    ```python
    # In test_EBY.py, update this line:
    TEST_DATA_PATH = "../Datasets/EBY_New"  # Change this to your data path
    ```

3.  **Adjust Testing Parameters (Optional)**: In `test_EBX.py` or `test_EBY.py`, you can fine-tune the backtest behavior:
    -   `USE_ALL_FILES`: Set to `True` to test on all files, or `False` to use a subset.
    -   `N_TEST_FILES`: If using a subset, this determines the number of files to test.
    -   `USE_RANDOM_SUBSET`: If using a subset, `True` selects files randomly, while `False` selects them sequentially.

#### b. Execution

After setting up the configuration, run the appropriate backtest script:

To test on the EBX dataset:
```bash
python test_EBX.py
```

To test on the EBY dataset:
```bash
python test_EBY.py
```

### 4. Review Results

The backtesting results will be saved in the `TEST_Results/` directory, in their respective subdirectories (`EBX/` or `EBY/`).

For each dataset, you will find:
-   `results.csv`: A CSV file containing the daily returns for each tested day.
-   `backtest_metrics.png`: A plot visualizing the backtest performance, including daily returns, cumulative returns, and drawdown.

## Configuration Files

The `train.py` script generates two JSON configuration files in the `models/` directory:

-   `models/train_config.json`: Stores the fixed configuration from the training process (e.g., selected features, forward horizon). **It should not be modified manually.**
-   `models/test_config.json`: Contains tunable trading parameters (e.g., `ENTRY_Z`, `FULL_Z`, `MAX_UNITS_CAP`, `TCOST_RATE`). You can edit this file to experiment with different trading strategies without retraining the model.

Train_Results contains the  output we got when we tested on the data provided.
