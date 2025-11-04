# Final Project - Advanced Machine Learning Competition (RUNI 2025)
### Machine Learning from Data - Final Competition  
**Achievement:** 🥈 **2nd Place** in the [Advanced Machine Learning 2025 RUNI Kaggle Competition](https://www.kaggle.com/competitions/advanced-machine-learning-competition-2025-runi/leaderboard?tab=public)

---

## Project Overview
This project presents our final submission for the **Advanced Machine Learning 2025 Kaggle competition**, where the task was to forecast **store-level revenues** across multiple time horizons using historical sales and calendar data.  
Our final solution is a **hybrid ensemble** of three gradient-boosting models — **LightGBM**, **XGBoost**, and **CatBoost** — combined using an equal-weight averaging strategy.  

Through extensive feature engineering, recursive forecasting, and ensemble blending, our model achieved **2nd place** on the public leaderboard with strong generalization performance.

---

## Key Topics Covered
- Time-series forecasting with tabular data  
- Feature engineering for calendar and lag features  
- Gradient boosting algorithms (LightGBM, XGBoost, CatBoost)  
- Recursive multi-step forecasting  
- Ensemble averaging and model blending  
- Handling holidays, seasonality, and event effects  
- Revenue prediction and variance stabilization via log transforms  
- Visualization of forecast vs historical data  
- Kaggle submission pipeline and evaluation  

---

## Data Description
The competition provided three key files:

| File | Description |
|------|--------------|
| `train.csv` | Historical daily revenues for multiple stores (2011–2015) |
| `calendar_events.csv` | Calendar-level features (holidays, events, day types) |
| `forecast_submission.csv` | Submission template for forecasted revenue |

The dataset included **aggregated (store_id = 0)** and **individual store** data.  
Our model trained only on **individual stores** (`store_id ≠ 0`) to avoid data leakage and allow store-level forecasting.

---

## Methodology

### 1. **Data Preprocessing**
- Converted all date columns to `datetime` objects.  
- Extracted `store_id` and `date` from the submission template.  
- Applied `log1p` transformation to stabilize revenue variance.  
- Merged the training and calendar datasets.  
- Removed aggregate entries and filled missing events with `"NoEvent"`.

### 2. **Feature Engineering**
We created both **time-based** and **holiday-based** features to capture seasonality and event-driven fluctuations.

#### Temporal Features
- `month`, `dayofweek`, `year`  
- `sin_dayofyear`, `cos_dayofyear` (cyclic encoding)  

#### Holiday & Event Features
For each major holiday (Christmas, Thanksgiving):
- Computed distance (`days_from_holiday`) from the nearest holiday date.  

#### Lag & Rolling Features
- Weekly, bi-weekly, monthly, and yearly lags: `[7, 14, 28, 35, 364]`  
- Rolling mean windows (7 & 14 days) based on lagged revenue.  

These features provided temporal context and seasonal recurrence to the model.

---

## Model Architecture

### 1. **Base Learners**
We trained three high-performing tree-based gradient boosting models:

| Model | Framework | Key Parameters |
|--------|------------|----------------|
| **LightGBM** | `lgb.LGBMRegressor` | `num_leaves=128`, `learning_rate=0.02`, `n_estimators=2000`, `feature_fraction=0.8` |
| **XGBoost** | `xgb.XGBRegressor` | `max_depth=7`, `learning_rate=0.02`, `colsample_bytree=0.8`, `n_estimators=2000` |
| **CatBoost** | `cb.CatBoostRegressor` | `depth=7`, `iterations=2000`, `learning_rate=0.02` |

Each model was trained on the **same feature set**, using only pre-2015-10-01 data for training.

---

### 2. **Ensemble Forecasting**
We used **recursive forecasting** - predicting one day at a time and feeding predictions back into the model to generate features for the next day.  

At each step:
\[
\text{Prediction}_{ensemble} = \frac{\text{LightGBM} + \text{XGBoost} + \text{CatBoost}}{3}
\]

Special rule: revenue predictions for **December 25 (Christmas)** were forced to **zero**, as stores were closed.

---

## Evaluation and Results

### Ensemble Performance
- Achieved **lowest RMSE** among all ensemble variants tested.  
- Outperformed individual models on both validation and Kaggle test data.  
- Displayed strong **stability** under recursive prediction (minimal drift).  

### Kaggle Leaderboard
- **2nd Place Overall**  
- Competition link: [Kaggle Leaderboard](https://www.kaggle.com/competitions/advanced-machine-learning-competition-2025-runi/leaderboard?tab=public)

---

## Visualization

### Forecast vs Historical Data (2015)
Plots demonstrate how ensemble predictions align with true revenue trends across multiple stores.  
- Store 0 (aggregate): Accurate recovery of global seasonality  
- Store 1 & 10: Sharp short-term tracking and smooth event season effects  
- Overlay with 2014 (shifted one year ahead) confirms alignment with cyclical patterns

---

## Libraries Used
- `pandas`, `numpy`
- `matplotlib`, `seaborn`
- `lightgbm`, `xgboost`, `catboost`
- `sklearn` (metrics, preprocessing)
- `tqdm` for progress tracking 

---

## Key Takeaways
- Combining multiple boosting frameworks increases robustness.  
- Recursive ensemble forecasting improves temporal coherence.  
- Proper feature engineering (lags, rolling means, cyclic time) is critical for high accuracy.  
- Event and holiday proximity features enhance real-world interpretability.  
- Achieving **2nd place** demonstrates strong generalization and reproducibility.  
