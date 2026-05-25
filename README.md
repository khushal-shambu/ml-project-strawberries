# Strawberry Sales Forecasting

Sales forecasting model for Fortinos strawberry data using 
time-series features and multiple ML models.

## Results
- Linear Regression: R² = 0.825 (with Qty), R² = 0.42 (pure time-series)
- Random Forest: R² = 0.811 (with Qty), R² = 0.45 (pure time-series)
- Real-world validation: 90% directional accuracy over 11 weeks (minor hiccups as the model does not have real-world data for weather)

## Project Structure
- `data/` — raw and processed datasets
- `src/` — model training and forecasting scripts
- `output/` — charts and forecast exports
- `docs/` — project documentation

## Setup
pip install -r requirements.txt

## Author
Khushal Shambu