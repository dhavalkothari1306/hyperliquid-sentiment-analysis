"""Run full analysis pipeline and print key metrics."""

import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_root)
sys.path.insert(0, "src")

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from preprocessing import (
    get_closed_trades,
    load_sentiment_data,
    load_trader_data,
    merge_datasets,
    sentiment_order,
)
from sentiment_analysis import (
    kruskal_wallis_test,
    long_short_breakdown,
    pairwise_mannwhitney,
    pnl_by_sentiment,
    profit_factor_by_sentiment,
    win_rate_by_sentiment,
)
from models import backtest_strategies, build_features, train_win_classifier

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

FIGURES = "outputs/figures"
os.makedirs(FIGURES, exist_ok=True)

COLORS = {
    "Extreme Fear": "#E24B4A",
    "Fear": "#D85A30",
    "Neutral": "#888780",
    "Greed": "#639922",
    "Extreme Greed": "#1D9E75",
}

traders = load_trader_data()
sent_df = load_sentiment_data()
merged = merge_datasets(traders, sent_df)
closed = get_closed_trades(merged)

print(f"Trader rows loaded  : {len(traders):,}")
print(f"After date-merge    : {len(merged):,}")
print(f"Closed trades       : {len(closed):,}  ({len(closed)/len(merged)*100:.1f}% of total)")
print(f"Unique accounts     : {closed['Account'].nunique()}")
print(f"Unique trading days : {closed['date'].nunique()}")
print(f"Date range          : {closed['date'].min()} -> {closed['date'].max()}")

# EDA
order = sentiment_order()
counts = merged["classification"].value_counts().reindex(order).dropna()
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].bar(counts.index, counts.values, color=[COLORS[s] for s in counts.index])
axes[0].set_title("Trade volume by market sentiment")
axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{int(x):,}"))
axes[0].tick_params(axis="x", rotation=15)

closed_copy = closed.copy()
closed_copy["month"] = pd.to_datetime(closed_copy["date"]).dt.to_period("M")
monthly = closed_copy.groupby(["month", "classification"])["Closed PnL"].count().unstack(fill_value=0)
monthly[[c for c in order if c in monthly.columns]].plot(
    kind="bar", stacked=True, ax=axes[1],
    color=[COLORS[c] for c in order if c in monthly.columns], legend=True)
axes[1].set_title("Trade count per month by sentiment")
axes[1].tick_params(axis="x", rotation=45, labelsize=7)
axes[1].legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig(f"{FIGURES}/eda_overview.png", bbox_inches="tight")
plt.close()

closed_copy = closed.copy()
closed_copy["month"] = pd.to_datetime(closed_copy["date"]).dt.to_period("M")
monthly_pnl = closed_copy.groupby("month")["Closed PnL"].sum().reset_index()
monthly_pnl["color"] = monthly_pnl["Closed PnL"].apply(lambda x: "#639922" if x >= 0 else "#E24B4A")
fig, ax = plt.subplots(figsize=(13, 4))
ax.bar(monthly_pnl["month"].astype(str), monthly_pnl["Closed PnL"] / 1e6, color=monthly_pnl["color"])
ax.axhline(0, color="black", linewidth=0.6)
ax.set_title("Monthly total PnL ($M)")
ax.tick_params(axis="x", rotation=45, labelsize=8)
plt.tight_layout()
plt.savefig(f"{FIGURES}/monthly_pnl.png")
plt.close()

# Sentiment performance
pnl_df = pnl_by_sentiment(closed)
wr_df = win_rate_by_sentiment(closed)
pf_df = profit_factor_by_sentiment(closed)
ls_df = long_short_breakdown(closed)

print("\n=== Core Metrics by Sentiment ===")
summary = pd.concat([
    pnl_df[["total_pnl", "mean_pnl", "median_pnl", "trade_count"]],
    wr_df[["win_rate_pct"]],
    pf_df.rename("profit_factor"),
], axis=1)
print(summary.round(2))

order_present = [s for s in order if s in pnl_df.index]
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
axes[0].bar(order_present, pnl_df["total_pnl"] / 1e6, color=[COLORS[s] for s in order_present])
axes[0].set_title("Total PnL ($M)")
axes[1].bar(order_present, wr_df["win_rate_pct"], color=[COLORS[s] for s in order_present])
axes[1].set_title("Win rate (%)")
axes[2].bar(order_present, pf_df.values, color=[COLORS[s] for s in order_present])
axes[2].set_title("Profit factor")
axes[2].axhline(1, color="red", linestyle="--")
for ax in axes:
    ax.set_xticks(range(len(order_present)))
    ax.set_xticklabels(order_present, rotation=18, ha="right", fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIGURES}/sentiment_performance.png", bbox_inches="tight")
plt.close()

ls_long = ls_df[ls_df["side"] == "Long"].set_index("sentiment").reindex(order_present)
ls_short = ls_df[ls_df["side"] == "Short"].set_index("sentiment").reindex(order_present)
x = np.arange(len(order_present))
w = 0.35
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(x - w / 2, ls_long["avg_pnl"], w, label="Long", color="#378ADD")
axes[0].bar(x + w / 2, ls_short["avg_pnl"], w, label="Short", color="#D85A30")
axes[0].set_xticks(x)
axes[0].set_xticklabels(order_present, rotation=18, ha="right")
axes[0].legend()
axes[0].set_title("Avg PnL per trade")
axes[1].bar(x - w / 2, ls_long["win_rate"], w, label="Long", color="#378ADD")
axes[1].bar(x + w / 2, ls_short["win_rate"], w, label="Short", color="#D85A30")
axes[1].set_xticks(x)
axes[1].set_xticklabels(order_present, rotation=18, ha="right")
axes[1].legend()
axes[1].set_title("Win rate (%)")
plt.tight_layout()
plt.savefig(f"{FIGURES}/long_short_breakdown.png", bbox_inches="tight")
plt.close()

print("\n=== Long/Short Breakdown ===")
print(ls_df.round(2).to_string(index=False))

# Stats
kw = kruskal_wallis_test(closed)
print(f"\nKruskal-Wallis p-value: {kw['p_value']:.2e} (significant={kw['significant']})")

daily = closed.groupby("date").agg(total_pnl=("Closed PnL", "sum"), sent_value=("value", "mean")).dropna()
corr = daily["sent_value"].corr(daily["total_pnl"])
print(f"Pearson r (sentiment vs daily PnL): {corr:.4f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(daily["sent_value"], daily["total_pnl"] / 1e3, alpha=0.4, s=15, color="#378ADD")
ax.axhline(0, color="black", linewidth=0.6)
m, b = np.polyfit(daily["sent_value"], daily["total_pnl"] / 1e3, 1)
xs = sorted(daily["sent_value"])
ax.plot(xs, [m * x + b for x in xs], color="red", linewidth=1.5, label=f"r = {corr:.3f}")
ax.set_xlabel("Fear & Greed score")
ax.set_ylabel("Daily PnL ($K)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIGURES}/sentiment_scatter.png")
plt.close()

# ML
X, y = build_features(closed)
print(f"\nFeature matrix: {X.shape}, target balance: {y.value_counts().to_dict()}")

clf = train_win_classifier(closed)
print(f"Best model: {clf['best_name']}, ROC-AUC: {clf['scores'][clf['best_name']]['roc_auc']:.4f}")

# Backtest
bt = backtest_strategies(closed)
print("\n=== Strategy Backtest ===")
print(bt.to_string(index=False))

print("\nAnalysis complete. Figures saved to outputs/figures/")
