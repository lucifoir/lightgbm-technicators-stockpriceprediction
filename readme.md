# US Stock Price Prediction using LightGBM (ΔClose)

This project implements a **single-step regression framework** to predict **next-day US stock price movement** using **LightGBM**, based on a **delta target (ΔClose)** and multiple **technical indicator scenarios**.  
The codebase is modular, reproducible, and designed for clean experimentation and academic use.

## Core Idea
Instead of predicting the absolute stock price directly, the model predicts the **price difference**:

y_diff = Close(t+1) − Close(t)

The final predicted price is reconstructed as:

Close_pred(t+1) = Close(t) + y_diff_pred

This formulation improves numerical stability and aligns well with short-horizon forecasting.

## Data Source
- Historical market data is fetched from **Yahoo Finance** via `yfinance`
- Only the **Close price** is used as the base signal
- Dataset configuration is centralized in `config/settings.py`

Default configuration:
- Ticker: NVDA
- Date range: 2020-01-01 to 2025-01-01

## Experiment Scenarios
All experiments are controlled using the `Scenario` enum.

- basic  
  Uses lag-based features only

- tuned  
  Same features as `basic`, with **Optuna hyperparameter tuning**

- single_it  
  Lag features plus **one** technical indicator:
  - rsi
  - roc
  - stoch
  - macd
  - bb

- combo_it  
  Lag features plus **all technical indicators combined**

## Features
### Baseline Features
- lag_1
- lag_3
- lag_7

### Technical Indicators
All indicators are implemented manually (no TA-Lib dependency):
- RSI (14)
- ROC (12)
- Stochastic Oscillator (K=14, D=3)
- MACD (12, 26, 9)
- Bollinger Bands (20, 2)
  - upper band
  - lower band
  - percent_b

Feature selection is scenario-aware and handled centrally in `features/dataset.py`.

## Dataset Construction Flow
1. Download Close price data from Yahoo Finance
2. Generate lag features
3. Apply technical indicators based on scenario
4. Create target variables:
   - y_next = Close.shift(-1)
   - y_diff = y_next − Close
5. Drop missing values
6. Apply time-based split

No shuffling is used to prevent data leakage.

## Data Splitting
Time-based split is applied as follows:
- Train: 64%
- Validation: 16%
- Test: 20%

Split ratios are configurable in `config/settings.py`.

## Feature Scaling
- Optional standardization using `StandardScaler`
- Scaler is fitted **only on training data**
- Validation and test sets use the same scaler
- Scaler is saved as an artifact when enabled

## Model
- LightGBM Regressor
- Single-step regression
- Deterministic configuration:
  - fixed random seed
  - single-thread execution
  - row-wise forcing

The model is wrapped in `SingleStepLGBM` to ensure feature consistency during inference.

## Hyperparameter Tuning
- Applied only in the `tuned` scenario
- Uses Optuna with deterministic TPE sampler
- Objective: minimize RMSE on validation set (ΔClose)
- Best parameters are saved as JSON artifacts

## Training Pipeline
Main entry point:
python trainer.py

## High-level execution flow

1. Build dataset
2. Split data by time
3. Select scenario-specific features
4. Apply optional scaling
5. Run optional Optuna tuning
6. Train final model on train + validation
7. Save model artifacts
8. Evaluate on train, validation, and test sets

## Evaluation
Metrics are computed on the reconstructed Close price, not directly on ΔClose.

Reported metrics
- RMSE
- MAE
- R²

Evaluation sets
- Training set
- Validation set
- Test set

#### Metrics are saved as timestamped JSON files under: results/

### Artifacts & Outputs
For each experiment scenario, artifacts are stored under:
artifacts/scenario_name/

## Saved artifacts
- LightGBM model (*_lgbm_model.pkl)
- Feature scaler (*_scaler.pkl, if enabled)
- Feature list (*_features.json)
- Best hyperparameters (*_best_params.json, tuned scenario only)

Each run is timestamped to avoid overwriting previous experiments.

## Logging
Console logging with timestamps and log levels is enabled to track:
- experiment execution
- tuning progress
- artifact saving
- evaluation results

This improves transparency and debugging during experimentation.

## Reproducibility
The pipeline is designed for deterministic execution:
- global seeding (Python, NumPy, LightGBM)
- fixed data splits
- single-thread LightGBM execution

An optional reproducibility mode allows reusing previously saved best parameters.

## Configuration
All experiment settings are centralized in:
config/settings.py
- Key configurable options
- ticker and date range
- experiment scenario
- train / validation split ratios
- feature scaling toggle
- Optuna trial count
- artifact and result directories

## Notes
- Time-series safety is preserved throughout the pipeline
- No future leakage in feature engineering
- Indicator calculations are explicit and transparent
- Suitable for thesis-level experiments and ablation studies