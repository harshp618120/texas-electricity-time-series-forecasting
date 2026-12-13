# Texas Electricity Generation: SARIMA Time Series Forecasting

Group project for Time Series Modeling for Business (Rutgers Business School, Spring 2026). We forecast monthly utility-scale electricity generation in Texas for February 2026 through January 2027 using SARIMA models in Python.

**Tools:** Python (pandas, statsmodels), SARIMA, Excel, Terminal

## Data
- Source: U.S. Energy Information Administration (EIA), monthly net generation for all fuels (utility-scale), Texas
- Period: January 2001 – December 2024 (288 monthly observations, in thousand MWh)
- Train/test split: training set is January 2001 – November 2022; the last 25 months (December 2022 – December 2024) are the holdout test set

## Approach
1. **Data quality checks:** complete monthly index, no duplicates, no missing values, outlier review.
2. **Exploration:** strong annual seasonality (summer peaks) and an upward long-term trend.
3. **Model fitting:** compared four SARIMA candidates using AIC and BIC.
4. **Diagnostics:** residual analysis with Ljung-Box tests and ACF bands.
5. **Evaluation:** tested the selected model on the holdout set against a seasonal naive benchmark.
6. **Forecast:** 12-month forecast with 95% confidence intervals.

## Results
- Selected model: **SARIMA(1,0,0)(0,1,1)[12]**, which had the lowest AIC and BIC of the four candidates.
- Holdout performance: MAE 3,190, RMSE 4,020, **MAPE 6.64%**, compared with 6.99% MAPE for the seasonal naive benchmark.
- Ljung-Box passed at lags 1–11; some autocorrelation remains at lags 12 and beyond.
- The forecast peaks at about 59,238 thousand MWh in August 2026.
- Limitations: the model does not account for extreme weather events (such as Winter Storm Uri), policy-driven structural breaks, or planned renewable capacity additions.

## Repository layout
- `code/model_fitting_comparison.py`: fits and compares the four SARIMA candidates (AIC/BIC)
- `code/diagnostics.py`: residual diagnostics (Ljung-Box, ACF) for each candidate
- `data/`: cleaned dataset and the forecasting/evaluation workbook
- `reports/final_report.pdf`: full written report (methodology, diagnostics, results, forecast)

## How to run
```bash
pip install -r requirements.txt
cd code
python model_fitting_comparison.py
python diagnostics.py
```
