# Strawberry Sales Forecasting

Sales forecasting model for Fortinos strawberry data using time-series features, weather data, holiday flags, and multiple ML models.

Built on real company data. Validated against actual 2027 sales.

---

## Results

### Model Performance (Pure Time-Series — No Qty)

| Model | R² | RMSE | MAE |
|-------|-----|------|-----|
| Linear Regression | 0.446 | ~55.5k | ~41.6k |
| Random Forest | 0.438 | ~55.9k | ~40.9k |


### Real-World Validation (2027 Weeks 6–16)

- **Direction accuracy:** 90% (predicted UP when actual went UP)
- **Best prediction:** Week 9 — 0.2% error
- **Event weeks (Valentine's, Easter):** 23.5% avg error
- **Normal weeks:** 24.5% avg error

---

## Features Engineered

| Feature | Type | Purpose |
|---------|------|---------|
| `sales_lag_1`, `lag_2`, `lag_4` | Lag | Recent sales momentum |
| `sales_lag_52` | Lag | Same week last year (yearly seasonality) |
| `sales_roll_4`, `roll_13` | Rolling avg | Smoothed trend (monthly + quarterly) |
| `week_sin`, `week_cos` | Cyclical | Circular week encoding (week 52 ≈ week 1) |
| `is_peak` | Binary | Peak strawberry season flag |
| `sales_change` | Derived | Week-over-week momentum |
| `is_holiday` | Binary | Ontario statutory holidays (year-specific) |
| `is_special_event` | Binary | Valentine's Day, Easter, Mother's Day, Father's Day |
| `avg_temp` | External | Weekly avg temperature from Environment Canada |

---

## Key Findings

1. **Holiday flags fixed event-week errors** — Valentine's/Easter error dropped from 40–70% to 23.5%
2. **Week 9 predicted within 0.2%** — weather + holiday features enabled near-perfect prediction
3. **Error propagation compounds** — recursive multi-week forecasting degrades beyond 2–3 weeks

---

## Data Sources

| Source | Data | Cost |
|--------|------|------|
| Company database | Strawberry sales (FY2018–FY2027) | Internal |
| Environment Canada | Daily temperature (Vaughan, ON) |
| Ontario.ca | Statutory holiday dates | 
| Manual research | Valentine's, Easter, Mother's Day dates |

---

## Fiscal Calendar

Company uses a custom fiscal calendar (not calendar year):

| Fiscal Year | Week 1 Start |
|-------------|-------------|
| FY2018 | Jan 28, 2017 |
| FY2019 | Jan 27, 2018 |
| FY2020 | Jan 26, 2019 |
| FY2021 | Feb 1, 2020 |
| FY2022 | Jan 30, 2021 |
| FY2023 | Jan 29, 2022 |
| FY2024 | Jan 28, 2023 |
| FY2025 | Jan 27, 2024 |
| FY2026 | Feb 1, 2025 |
| FY2027 | Jan 31, 2026 |

---

## Project Structure
ml-project-strawberries/
├── data/
│   ├── raw/                 ← original company data
│   └── processed/           ← cleaned data + weather data
├── src/
│   ├── main.py
│   ├── added_data.py
├── output/
│   └── plots/               ← charts and visualizations
├── docs/
│   └── Strawberry_Sales_ML_Project.pptx
├── .gitignore
├── requirements.txt
└── README.md

# Tech Stack

Python 3.12
pandas, NumPy, Matplotlib, Plotly
scikit-learn (LinearRegression, RandomForestRegressor)
statsmodels (ADF test, seasonal decomposition)

# Author
Khushal Shambu
GitHub: https://github.com/khushal-shambu