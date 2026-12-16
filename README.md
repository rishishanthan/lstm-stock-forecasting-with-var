# LSTM Stock Forecasting with Value-at-Risk (PyTorch)

Next-day closing-price forecasting for Dropbox (**DBX**) with a very small LSTM, plus a one-day 95% Value-at-Risk estimate from the forecasts.

## Results (test set: last 5% of days)

| Metric | Value |
|---|---|
| RMSE | $0.708 |
| MAE | $0.433 |
| MAPE | 1.51% |
| R² | 0.908 |
| 1-day VaR (95%) | 2.82% (about $0.75 on a $26.47 position) |

**How to read these numbers.** Daily closing prices are highly autocorrelated, so a model that predicts "tomorrow equals today" already scores a low MAPE and a high R². The useful next comparison is against that naive baseline, and against direction-of-move accuracy, which this notebook does not compute yet.

## Data

- Daily DBX prices from Yahoo Finance through `yfinance`, requested from 2000-01-01 to 2025-04-01. The data starts at Dropbox's 2018 IPO and is saved in `DBX.csv`.
- Feature: closing price only (univariate).
- Lookback window: the previous **7** closes predict the next close.
- Scaling: `MinMaxScaler` to the range [-1, 1].
- Split: chronological, first 95% for training (1,670 samples) and last 5% for testing.

## Model and training

- `nn.LSTM` (input size 1, **hidden size 4**, 1 layer) followed by a linear layer. About 117 parameters in total.
- MSE loss, Adam (learning rate 1e-3), batch size 16, 100 epochs.
- Trained weights are saved in `lstm_stock_model.pt`.

## Value-at-Risk

The VaR is the 5th percentile of the day-to-day returns implied by the **predicted** test-set prices, expressed as a percentage and in dollars at the last predicted close. A risk estimate would normally use actual historical returns, so treat this figure as a description of the forecast path, not a calibrated risk number.

## Known limitations and next steps

- **Scaler fit before the split.** The scaler sees the full series, including the test period. Fit it on training data only.
- **No separate validation set.** The per-epoch "validation" loss is computed on the test split. Add a validation slice for model selection.
- **No naive baseline.** Report the persistence model (tomorrow = today) and directional accuracy next to the LSTM.
- **Empirical VaR.** Compute VaR from actual returns and backtest exceedances.

## How to run

```bash
pip install torch yfinance scikit-learn pandas numpy matplotlib
jupyter notebook lstm_stock_forecasting_with_var.ipynb
```
