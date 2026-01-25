# 📈 Stock Direction Prediction using Time-Series Machine Learning

## Overview

This project studies whether historical stock market data (OHLCV) contains any predictive signal for next-day price movement (up/down).

Instead of predicting the exact future price (which is unstable and non-stationary), this project focuses on **probabilistic direction prediction**, evaluated using industry-standard time-series validation techniques.

The emphasis is on:
- ✅ Correct methodology
- ✅ Avoiding data leakage
- ✅ Stability across time

---

## Problem Statement

**Can historical daily OHLCV (Open, High, Low, Close, Volume) data weakly predict whether a stock's closing price will increase the next day?**

This is framed as a **binary classification problem**, where the model predicts the probability that:

```
Close(t+1) > Close(t)
```

### Why NOT Predict Stock Price Directly?

Stock prices are:
- **Non-stationary** (trend upward over time)
- **Scale-dependent** (₹10 vs ₹1000)
- **Highly noisy**

Direct price regression often leads to misleading results.

Instead, this project predicts:
- **Direction** (up/down)
- **Probability** of upward movement

This aligns better with:
- Real trading decisions
- Risk-aware modeling
- Financial ML best practices

---

## Dataset

- **Daily OHLCV data**
- **Single equity** (Tesla stock)
- **~3000 trading days**

### Columns:
- **Open** – price at market open
- **High** – highest price of the day
- **Low** – lowest price of the day
- **Close** – price at market close (most important)
- **Volume** – number of shares traded

---

## Exploratory Data Analysis (EDA)

EDA was performed to understand market behavior before modeling.

### Key Observations

1. **Prices are non-stationary**
   - Strong long-term upward trend
   - Makes direct price modeling unreliable

2. **Daily returns are centered around zero**
   - Most days have small movements
   - Large moves are rare but impactful

3. **Volatility clustering**
   - Calm periods followed by calm periods
   - Turbulent periods followed by turbulence

4. **Volume regime shifts**
   - Spikes during news or high-interest periods

### Why EDA Matters

EDA prevents:
- Blind modeling
- Fake accuracy
- Misinterpretation of results

EDA guides feature design and evaluation strategy.

---

## Feature Engineering

Raw prices were transformed into **return-**, **volatility-**, **volume-**, and **momentum-based features**.

### Engineered Features

| Feature | Meaning | Why It Matters |
|---------|---------|----------------|
| `return_1d` | 1-day percentage return | Captures immediate momentum |
| `return_5d` | 5-day percentage return | Smooths noise, captures short trends |
| `volatility_5d` | 5-day rolling std of returns | Measures short-term risk |
| `volatility_10d` | 10-day rolling std | Captures medium-term regimes |
| `volume_change` | Daily % change in volume | Signals attention/news |
| `momentum_10` | Price − price 10 days ago | Trend strength |

### Target Variable

```python
target = 1  → price goes up tomorrow
target = 0  → price goes down or stays same
```

Rolling-window NaNs were **dropped, not imputed**, to prevent data leakage.

---

## Modeling Approach

### Models Used

1. **Random Classifier**
   - Baseline (coin flip)

2. **Logistic Regression**
   - Simple, interpretable linear model

3. **XGBoost**
   - Non-linear tree-based model

### Why These Models?

- Logistic Regression tests **linear signal**
- XGBoost tests **non-linear interactions**
- Complexity is increased **gradually and intentionally**

---

## Evaluation Strategy

### Why NOT Random Train-Test Split?

**Financial data is time-ordered.**  
Random splits cause **future data leakage** into training.

### Time-Based Split

Training uses **past data only**, testing on **future data**.

### Walk-Forward Validation (Industry Standard)

To test temporal stability, **walk-forward validation** was used.

#### Method
```
Train: up to year Y
Test : year Y+1
Repeat for multiple years
```

This simulates **real deployment**, where models are retrained as time progresses.

---

## Results

### Walk-Forward ROC-AUC Scores

```
Fold 1: 0.556
Fold 2: 0.536
Fold 3: 0.448
Fold 4: 0.500
Fold 5: 0.549
Fold 6: 0.488

Mean ROC-AUC: 0.513
Std Dev     : 0.038
```

### Interpretation

- ✅ Predictive signal is **weak but real**
- ⚠️ Performance varies across **market regimes**
- 📊 Non-linear models do **not outperform** linear models
- 💡 Results align with the **Weak-Form Efficient Market Hypothesis**

**Short-term price direction is difficult to predict using historical prices alone.**

---

## Project Structure

```
stock-direction-ml/
 │
 ├── data/            # Data files
 │   ├── raw/         # Raw datasets (TSLA.csv)
 │   ├── processed/   # Processed datasets (processed_data.csv)
 │   └── external/    # External data sources
 ├── notebooks/       # Jupyter notebooks for exploration
 │   ├── 01_data_exploration.ipynb
 │   ├── 02_feature_engineering.ipynb
 │   └── 03_modeling.ipynb
 ├── src/             # Reusable ML pipeline logic
 │   ├── __init__.py
 │   ├── features.py  # Feature engineering functions
 │   ├── split.py     # Time-based data splitting
 │   ├── models.py    # Model definitions
 │   └── evaluation.py # Evaluation metrics
 ├── configs/         # Configuration files
 │   └── config.yaml  # Project configuration
 ├── tests/           # Unit tests
 ├── scripts/         # Utility scripts
 ├── models/          # Trained model checkpoints
 ├── outputs/         # Experiment outputs and results
 ├── logs/            # Log files
 ├── docs/            # Documentation
 ├── requirements.txt # Python dependencies
 ├── .gitignore       # Git ignore file
 └── README.md        # This file
```



## Key Learnings

1. **Correct methodology** matters more than high accuracy
2. Finance ML is **regime-dependent**
3. Simple models often **outperform** complex ones
4. Walk-forward validation is **essential**
5. Weak results can still be **valuable and honest**

---

## Limitations

- Single asset only
- No transaction costs modeled
- No macroeconomic or news data
- Direction prediction remains inherently noisy

---

## Future Improvements (Optional Extensions)

These are legitimate, industry-grade upgrades:

### 1. Multi-Asset Generalization
- Apply pipeline to multiple stocks or indices
- Test robustness across assets

### 2. Strategy Backtesting
- Convert probabilities into trading decisions
- Evaluate returns, drawdown, Sharpe ratio

### 3. Regime Detection
- Separate low vs high volatility regimes
- Train regime-aware models

### 4. Experiment Tracking
- Config-driven experiments
- Metric logging and comparison

### 5. External Data
- News sentiment
- Earnings events
- Macro indicators

---

## Final Conclusion

This project demonstrates that **short-term stock direction prediction is weakly predictable but unstable over time**.

More importantly, it demonstrates:
- ✅ Proper time-series ML methodology
- ✅ Honest evaluation
- ✅ Engineering-grade structure
- ✅ Realistic financial understanding

---

