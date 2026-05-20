# Model Selection for NASDAQ-100 Daily Risk Management
## MLP, Price-Only LSTM, and News-Sentiment LSTM — A Controlled Business Evaluation of FinBERT-LSTM

**Authors:** Wu Ke (225020271), Tan Jing (225020256), Chen Yan (225020307), Li Qian (225020350), Chen Jinshuo (225020305)

---

## Business Question

> Should institutional investors incorporate low-cost public news sentiment into a daily NASDAQ-100 risk monitoring and position management workflow?

## Key Results

| Model | MAE (USD) | MAPE | Accuracy |
|-------|-----------|------|----------|
| MLP | 340.29 | 1.70% | 98.30% |
| **LSTM** | **284.58** | **1.40%** | **98.60%** |
| FinBERT-LSTM | 291.21 | 1.43% | 98.57% |

- **H1 Supported:** LSTM (1.40%) outperforms MLP (1.70%) — temporal modeling helps.
- **H2 Not Supported:** FinBERT-LSTM (1.43%) does not outperform price-only LSTM (1.40%) — NYT sentiment provides no incremental value.
- **Selected Model:** Price-only LSTM for daily risk monitoring.

## Project Structure

```
NASDAQ100_Risk_Monitoring.ipynb   # Main notebook (fully executed with outputs)
news1.csv                         # NYT financial news headlines
news_data1.csv                    # Cleaned & aligned news data
sentiment1.csv                    # FinBERT sentiment scores (pre-computed)
stock_price1.csv                  # NASDAQ-100 daily closing prices
comparison_chart.png              # Three-model prediction comparison chart
lstm_model.h5                     # Saved LSTM model weights
bertmodel.keras                   # Saved FinBERT-LSTM model weights
requirements.txt                  # Python dependencies
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook NASDAQ100_Risk_Monitoring.ipynb
```

The notebook checks for pre-existing CSV files and skips data collection / FinBERT inference if they already exist. All results are reproducible from the saved data.

## Methodology

- **Data:** 247 trading days (2024-03-27 to 2025-03-26), Yahoo Finance + NYT API
- **Preprocessing:** Leakage-controlled MinMaxScaler (fitted on training set only)
- **Models:** MLP baseline → LSTM → FinBERT-LSTM (early fusion of price + sentiment)
- **Evaluation:** MAE, MAPE on chronologically split test set (85/15)

## Attribution

This project is inspired by prior FinBERT-LSTM stock prediction work:
- Halder, S. (2022). FinBERT-LSTM: Deep learning based stock price prediction using news sentiment analysis. arXiv:2211.07392.
- [xraptorgg/FinBERT-LSTM](https://github.com/xraptorgg/FinBERT-LSTM)
- [harshm2601/News-Based-Stock-Index-Prediction](https://github.com/harshm2601/News-Based-Stock-Index-Prediction)

The contribution of this project is to reframe the task as a **business model-selection problem** with leakage-controlled evaluation.
