# Hyperliquid Trader Performance × Bitcoin Fear & Greed Index

**Primetrade.ai Data Science Assignment**

## Overview

This project analyzes the relationship between Bitcoin market sentiment (Fear & Greed Index) and trader performance on Hyperliquid. It covers exploratory analysis, statistical testing, a win/loss ML classifier, and a sentiment-conditional strategy backtest.

## Project Structure

```
hyperliquid-analysis/
├── data/                    # Datasets (download separately)
│   ├── trader_data.csv
│   └── fear_greed.csv
├── src/
│   ├── preprocessing.py     # Data loading & merging
│   ├── sentiment_analysis.py # Metrics & statistical tests
│   └── models.py            # ML classifier & backtesting
├── notebooks/
│   └── analysis.ipynb       # Main analysis notebook
├── outputs/figures/         # Generated charts
├── run_analysis.py          # Run full pipeline from CLI
└── requirements.txt
```

## Setup

```bash
cd hyperliquid-analysis
pip install -r requirements.txt
```

### Download Data

```bash
python -c "import gdown; gdown.download('https://drive.google.com/uc?id=1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs', 'data/trader_data.csv'); gdown.download('https://drive.google.com/uc?id=1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf', 'data/fear_greed.csv')"
```

## Run

```bash
# CLI pipeline (generates all figures)
python run_analysis.py

# Jupyter notebook
jupyter notebook notebooks/analysis.ipynb
```

## Key Findings

1. **Sentiment regimes show statistically different PnL** — Kruskal-Wallis p < 0.001 across Fear/Greed classifications.

2. **Extreme Greed is the strongest regime** — 89% win rate, 11× profit factor, highest avg PnL per trade ($130).

3. **Raw sentiment score is a weak linear predictor** (r ≈ −0.10 vs daily PnL). The **direction × sentiment interaction** carries more signal.

4. **Long positions outperform during Greed/Extreme Greed**; short positions show higher avg PnL during Fear.

5. **Random Forest win/loss classifier** achieves ROC-AUC ~0.97 on held-out test data.

6. **December 2024** accounts for ~29% of total PnL — significant concentration risk.

## Author

Data Science Assignment Submission — Primetrade.ai
