"""Generate analysis.ipynb from project modules."""

import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


cells.append(md("""# Hyperliquid Trader Performance × Bitcoin Fear & Greed Index
**Primetrade.ai — Data Science Assignment**

### Objective
Explore how Bitcoin market sentiment (Fear & Greed Index) correlates with Hyperliquid trader performance.
Uncover directional patterns, build a predictive model, and backtest a sentiment-driven trading strategy.

### Datasets
| Dataset | Rows | Key Columns |
|---|---|---|
| Historical Trader Data | 211,224 | Account, Coin, Side, Closed PnL, Size USD, Timestamp IST |
| Bitcoin Fear & Greed Index | 2,644 | date, value, classification |

---
"""))

cells.append(md("## 1. Setup & Data Loading"))
cells.append(code("""import sys, os

project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
os.chdir(project_root)
sys.path.insert(0, "src")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import warnings
warnings.filterwarnings("ignore")

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

from preprocessing import load_trader_data, load_sentiment_data, merge_datasets, get_closed_trades, sentiment_order

traders  = load_trader_data()
sent_df  = load_sentiment_data()
merged   = merge_datasets(traders, sent_df)
closed   = get_closed_trades(merged)

print(f"Trader rows loaded  : {len(traders):,}")
print(f"After date-merge    : {len(merged):,}")
print(f"Closed trades       : {len(closed):,}  ({len(closed)/len(merged)*100:.1f}% of total)")
print(f"Unique accounts     : {closed['Account'].nunique()}")
print(f"Unique trading days : {closed['date'].nunique()}")
print(f"Date range          : {closed['date'].min()} → {closed['date'].max()}")
"""))

cells.append(md("---\n## 2. Exploratory Data Analysis"))
cells.append(code("""order = sentiment_order()
COLORS = {"Extreme Fear":"#E24B4A","Fear":"#D85A30","Neutral":"#888780","Greed":"#639922","Extreme Greed":"#1D9E75"}

counts = merged["classification"].value_counts().reindex(order).dropna()
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].bar(counts.index, counts.values, color=[COLORS[s] for s in counts.index])
axes[0].set_title("Trade volume by market sentiment")
axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"{int(x):,}"))
axes[0].tick_params(axis="x", rotation=15)

closed_copy = closed.copy()
closed_copy["month"] = pd.to_datetime(closed_copy["date"]).dt.to_period("M")
monthly = closed_copy.groupby(["month","classification"])["Closed PnL"].count().unstack(fill_value=0)
monthly[[c for c in order if c in monthly.columns]].plot(
    kind="bar", stacked=True, ax=axes[1],
    color=[COLORS[c] for c in order if c in monthly.columns], legend=True)
axes[1].set_title("Trade count per month by sentiment")
axes[1].tick_params(axis="x", rotation=45, labelsize=7)
axes[1].legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig("outputs/figures/eda_overview.png", bbox_inches="tight")
plt.show()
"""))

cells.append(code("""print("=== Closed PnL — summary statistics ===")
print(closed["Closed PnL"].describe(percentiles=[0.05,0.25,0.5,0.75,0.95]).round(2))
print(f"\\nSkewness : {closed['Closed PnL'].skew():.3f}")
print(f"Kurtosis : {closed['Closed PnL'].kurtosis():.3f}")
print(f"Win rate : {closed['is_win'].mean()*100:.1f}%")
print(f"Total PnL: ${closed['Closed PnL'].sum():,.0f}")
print(f"Fees paid: ${closed['Fee'].sum():,.0f}")
"""))

cells.append(code("""closed_copy = closed.copy()
closed_copy["month"] = pd.to_datetime(closed_copy["date"]).dt.to_period("M")
monthly_pnl = closed_copy.groupby("month")["Closed PnL"].sum().reset_index()
monthly_pnl["color"] = monthly_pnl["Closed PnL"].apply(lambda x: "#639922" if x >= 0 else "#E24B4A")

fig, ax = plt.subplots(figsize=(13, 4))
ax.bar(monthly_pnl["month"].astype(str), monthly_pnl["Closed PnL"] / 1e6,
       color=monthly_pnl["color"], edgecolor="white", linewidth=0.4)
ax.axhline(0, color="black", linewidth=0.6)
ax.set_title("Monthly total PnL ($M)")
ax.set_ylabel("PnL ($M)")
ax.tick_params(axis="x", rotation=45, labelsize=8)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"${x:.1f}M"))
plt.tight_layout()
plt.savefig("outputs/figures/monthly_pnl.png")
plt.show()
"""))

cells.append(md("---\n## 3. Sentiment-Performance Analysis"))
cells.append(code("""from sentiment_analysis import pnl_by_sentiment, win_rate_by_sentiment, profit_factor_by_sentiment, long_short_breakdown

pnl_df = pnl_by_sentiment(closed)
wr_df  = win_rate_by_sentiment(closed)
pf_df  = profit_factor_by_sentiment(closed)
ls_df  = long_short_breakdown(closed)

summary = pd.concat([
    pnl_df[["total_pnl","mean_pnl","median_pnl","trade_count"]],
    wr_df[["win_rate_pct"]],
    pf_df.rename("profit_factor"),
], axis=1)
summary.columns = ["Total PnL ($)", "Avg PnL/trade ($)", "Median PnL ($)", "Trades", "Win Rate (%)", "Profit Factor"]
print("=== Core Metrics by Sentiment ===")
print(summary.round(2))
"""))

cells.append(code("""order_present = [s for s in order if s in pnl_df.index]
colors = [COLORS[s] for s in order_present]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].bar(order_present, pnl_df["total_pnl"]/1e6, color=colors)
axes[0].set_title("Total PnL ($M)")
axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"${x:.1f}M"))

axes[1].bar(order_present, wr_df["win_rate_pct"], color=colors)
axes[1].set_title("Win rate (%)")
axes[1].axhline(closed["is_win"].mean()*100, color="black", linestyle="--", linewidth=0.9, label="Overall avg")
axes[1].legend(fontsize=8)

axes[2].bar(order_present, pf_df.values, color=colors)
axes[2].set_title("Profit factor")
axes[2].axhline(1, color="red", linestyle="--", linewidth=0.9, label="Break-even")
axes[2].legend(fontsize=8)

for ax in axes:
    ax.set_xticks(range(len(order_present)))
    ax.set_xticklabels(order_present, rotation=18, ha="right", fontsize=8)
fig.suptitle("Performance metrics by Bitcoin market sentiment", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/figures/sentiment_performance.png", bbox_inches="tight")
plt.show()
"""))

cells.append(code("""ls_long  = ls_df[ls_df["side"] == "Long"].set_index("sentiment").reindex(order_present)
ls_short = ls_df[ls_df["side"] == "Short"].set_index("sentiment").reindex(order_present)

x = np.arange(len(order_present))
w = 0.35

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].bar(x-w/2, ls_long["avg_pnl"],  w, label="Long",  color="#378ADD", alpha=0.85)
axes[0].bar(x+w/2, ls_short["avg_pnl"], w, label="Short", color="#D85A30", alpha=0.85)
axes[0].set_xticks(x); axes[0].set_xticklabels(order_present, rotation=18, ha="right", fontsize=9)
axes[0].set_title("Avg PnL per trade: Long vs Short")
axes[0].set_ylabel("$ per trade")
axes[0].legend()

axes[1].bar(x-w/2, ls_long["win_rate"],  w, label="Long",  color="#378ADD", alpha=0.85)
axes[1].bar(x+w/2, ls_short["win_rate"], w, label="Short", color="#D85A30", alpha=0.85)
axes[1].set_xticks(x); axes[1].set_xticklabels(order_present, rotation=18, ha="right", fontsize=9)
axes[1].set_title("Win rate: Long vs Short (%)")
axes[1].set_ylabel("%")
axes[1].legend()

plt.suptitle("Long vs Short performance by sentiment regime", fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig("outputs/figures/long_short_breakdown.png", bbox_inches="tight")
plt.show()
"""))

cells.append(md("---\n## 4. Statistical Significance Tests"))
cells.append(code("""from sentiment_analysis import kruskal_wallis_test, pairwise_mannwhitney

kw = kruskal_wallis_test(closed)
print(f"Kruskal-Wallis p-value: {kw['p_value']:.2e}  significant={kw['significant']}")

print("\\n=== Pairwise Mann-Whitney U ===")
pw = pairwise_mannwhitney(closed)
print(pw.to_string(index=False))
print(f"\\nSignificant pairs: {pw['significant'].sum()} / {len(pw)}")
"""))

cells.append(code("""daily = closed.groupby("date").agg(total_pnl=("Closed PnL","sum"), sent_value=("value","mean")).dropna()
corr = daily["sent_value"].corr(daily["total_pnl"])
print(f"Pearson r (sentiment score vs daily PnL): {corr:.4f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(daily["sent_value"], daily["total_pnl"]/1e3, alpha=0.4, s=15, color="#378ADD")
ax.axhline(0, color="black", linewidth=0.6)
m, b = np.polyfit(daily["sent_value"], daily["total_pnl"]/1e3, 1)
xs = sorted(daily["sent_value"])
ax.plot(xs, [m*x+b for x in xs], color="red", linewidth=1.5, label=f"r = {corr:.3f}")
ax.set_xlabel("Fear & Greed score (0=Extreme Fear, 100=Extreme Greed)")
ax.set_ylabel("Daily PnL ($K)")
ax.set_title("Sentiment score vs daily PnL")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/figures/sentiment_scatter.png")
plt.show()
"""))

cells.append(md("---\n## 5. Machine Learning — Win/Loss Classifier"))
cells.append(code("""from models import build_features, train_win_classifier

X, y = build_features(closed)
print(f"Feature matrix: {X.shape}")
print(f"Target balance: {y.value_counts().to_dict()}  (class 1 = win)")
print(f"\\nFeatures: {X.columns.tolist()}")
"""))

cells.append(code("""classifier_results = train_win_classifier(closed)
best = classifier_results["best_name"]
print(f"\\nBest model : {best}")
print(f"ROC-AUC    : {classifier_results['scores'][best]['roc_auc']:.4f}")
"""))

cells.append(code("""from IPython.display import Image
Image("outputs/figures/feature_importance.png")
"""))

cells.append(md("---\n## 6. Strategy Backtesting"))
cells.append(code("""from models import backtest_strategies

backtest_df = backtest_strategies(closed)
print(backtest_df.to_string(index=False))
"""))

cells.append(code("""Image("outputs/figures/strategy_backtest.png")
"""))

cells.append(md("---\n## 7. Key Findings Summary"))
cells.append(code("""# Top/bottom coins by PnL
coin_pnl = closed.groupby("Coin")["Closed PnL"].sum().sort_values()
top_coin = coin_pnl.index[-1]
bot_coin = coin_pnl.index[0]

fear_long = ls_df[(ls_df.sentiment=="Fear") & (ls_df.side=="Long")]["avg_pnl"].values[0]
greed_long = ls_df[(ls_df.sentiment=="Extreme Greed") & (ls_df.side=="Long")]["avg_pnl"].values[0]
fear_short = ls_df[(ls_df.sentiment=="Fear") & (ls_df.side=="Short")]["avg_pnl"].values[0]
greed_short = ls_df[(ls_df.sentiment=="Extreme Greed") & (ls_df.side=="Short")]["avg_pnl"].values[0]

dec_pnl = closed_copy[closed_copy["month"]=="2024-12"]["Closed PnL"].sum()
total_pnl = closed["Closed PnL"].sum()

print(f'''
+------------------------------------------------------------------+
|          HYPERLIQUID x FEAR & GREED  --  KEY FINDINGS           |
+------------------------------------------------------------------+
|  1. SENTIMENT MATTERS — Kruskal-Wallis p < 0.001                |
|     PnL distributions differ significantly across regimes.       |
|                                                                  |
|  2. EXTREME GREED = best risk-adjusted conditions               |
|     Win rate {wr_df.loc["Extreme Greed","win_rate_pct"]:.1f}%, profit factor {pf_df["Extreme Greed"]:.1f}x. |
|     Avg PnL/trade: ${pnl_df.loc["Extreme Greed","mean_pnl"]:.0f} (highest of all regimes).    |
|                                                                  |
|  3. DIRECTION x SENTIMENT interaction is the real signal        |
|     Pearson r (score vs daily PnL) = {corr:.3f} — weak linear link. |
|     Long avg ${fear_long:.0f}/trade in Fear vs ${greed_long:.0f} in Ext. Greed. |
|     Short avg ${fear_short:.0f}/trade in Fear vs ${greed_short:.0f} in Ext. Greed. |
|                                                                  |
|  4. ML classifier achieves ROC-AUC {classifier_results["scores"][best]["roc_auc"]:.3f}       |
|     direction_x_sentiment ranks high in feature importance.      |
|                                                                  |
|  5. Dec 2024 = {dec_pnl/total_pnl*100:.0f}% of total PnL (${dec_pnl/1e6:.1f}M).              |
|     Concentration risk in a single month.                        |
|                                                                  |
|  6. Top asset: {top_coin} (${coin_pnl[top_coin]/1e6:.2f}M)                          |
|     Worst asset: {bot_coin} (${coin_pnl[bot_coin]/1e3:.0f}K)                          |
+------------------------------------------------------------------+
''')
"""))

nb.cells = cells
out = Path(__file__).parent / "notebooks" / "analysis.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook written to {out}")
