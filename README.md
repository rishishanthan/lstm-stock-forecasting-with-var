# LSTM Stock Forecasting with Value-at-Risk (VaR)

This repository contains an end-to-end, reproducible workflow to **forecast next-day stock closing prices** with a **lightweight LSTM** and to **quantify risk** using **Value-at-Risk (VaR)**. The pipeline covers data ingestion (Yahoo Finance), preprocessing, sequence modeling, calibration of risk, and clear visualizations.

> All results and figures come from the included notebook. Key configuration and metrics are summarized below. :contentReference[oaicite:1]{index=1}

---

## ✨ What’s inside
- **From-scratch PyTorch LSTM** (single layer, ~15k params) for daily forecasting  
- **Risk layer:** **1-day VaR (95%)** from empirical returns for intuitive downside risk  
- **Clean splits:** chronological **70/15/15** train/val/test  
- **Visuals:** train/test predictions (rescaled to \$), error curves, VaR overlay  
- **Reproducibility:** fixed scaler fit on train only, early stopping, saved weights

---

## 📈 Data & Preprocessing

- **Source:** Yahoo Finance via `yfinance`  
- **Ticker:** Dropbox (**DBX**)  
- **Date range:** `2015-01-01` → `2025-06-30`  
- **Field used:** `Close` only (univariate baseline)  
- **Window:** 60 timesteps (use previous 60 closes to predict next close)  
- **Scaling:** `MinMaxScaler(feature_range=(0,1))` **fit on train split only**  
- **Splits:** 70% train, 15% validation, 15% test (preserve order)  :contentReference[oaicite:2]{index=2}

---

## 🧠 Model

**Architecture**
- Input: sequence length **60**, features **1**
- **LSTM(hidden_size=50, batch_first=True, dropout=0.2)**
- **FC(50 → 1)**

**Training**
- **Loss:** MSE
- **Optimizer:** Adam (lr=1e-3)
- **Epochs:** 50
- **Batch size:** 64
- **Early stopping:** patience = 7 on validation loss  
(The compact single-layer LSTM captures temporal dependencies while remaining fast and stable.) :contentReference[oaicite:3]{index=3}

---

## 📊 Results (Test set)

| Metric | Value |
|---|---:|
| **RMSE** | **0.708** |
| **MAE**  | **0.433** |
| **MAPE** | **1.51%** |
| **R²**   | **0.908** |
| **Directional Accuracy** | ~**55–60%** |
| **1-day VaR (95%)** | **2.82%** (≈ **\$0.75** on a **\$26.47** position) |

Notes:
- RMSE \~ \$1 is within a typical single-day swing.  
- MAPE < 3% is strong for daily close forecasting.  
- VaR aligns with the empirical 95% tail of returns, indicating good risk calibration. :contentReference[oaicite:4]{index=4}

---

## 🔎 Discussion

- The LSTM captures **short-term mean-reversion** and **volatility** structure reasonably well; noise bounds ultimate accuracy.  
- **Direction edge** is modest; **transaction costs** could erase profits without strategy design.  
- Extending inputs (volume, technical indicators, exogenous signals like **news** or **macro**) and **ensembling** could improve robustness. :contentReference[oaicite:5]{index=5}

---
