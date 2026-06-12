"""Sentiment-conditioned performance metrics and statistical tests."""

import pandas as pd
from scipy import stats

from preprocessing import sentiment_order


def pnl_by_sentiment(closed: pd.DataFrame) -> pd.DataFrame:
    order = sentiment_order()
    grouped = closed.groupby("classification")["Closed PnL"]
    result = pd.DataFrame({
        "total_pnl": grouped.sum(),
        "mean_pnl": grouped.mean(),
        "median_pnl": grouped.median(),
        "trade_count": grouped.count(),
    })
    return result.reindex([s for s in order if s in result.index])


def win_rate_by_sentiment(closed: pd.DataFrame) -> pd.DataFrame:
    order = sentiment_order()
    wr = closed.groupby("classification")["is_win"].mean() * 100
    return pd.DataFrame({"win_rate_pct": wr}).reindex([s for s in order if s in wr.index])


def profit_factor_by_sentiment(closed: pd.DataFrame) -> pd.Series:
    order = sentiment_order()

    def _pf(group: pd.Series) -> float:
        wins = group[group > 0].sum()
        losses = abs(group[group < 0].sum())
        return wins / losses if losses > 0 else float("inf")

    pf = closed.groupby("classification")["Closed PnL"].apply(_pf)
    return pf.reindex([s for s in order if s in pf.index])


def long_short_breakdown(closed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sentiment in sentiment_order():
        subset = closed[closed["classification"] == sentiment]
        for side in ("Long", "Short"):
            s = subset[subset["position_side"] == side]
            if len(s) == 0:
                continue
            rows.append({
                "sentiment": sentiment,
                "side": side,
                "avg_pnl": s["Closed PnL"].mean(),
                "win_rate": s["is_win"].mean() * 100,
                "trade_count": len(s),
            })
    return pd.DataFrame(rows)


def kruskal_wallis_test(closed: pd.DataFrame) -> dict:
    groups = [
        closed.loc[closed["classification"] == s, "Closed PnL"].values
        for s in sentiment_order()
        if s in closed["classification"].values
    ]
    stat, pval = stats.kruskal(*groups)
    return {"statistic": stat, "p_value": pval, "significant": pval < 0.05}


def pairwise_mannwhitney(closed: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    present = [s for s in sentiment_order() if s in closed["classification"].values]
    rows = []
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            x = closed.loc[closed["classification"] == a, "Closed PnL"]
            y = closed.loc[closed["classification"] == b, "Closed PnL"]
            stat, pval = stats.mannwhitneyu(x, y, alternative="two-sided")
            rows.append({
                "group_a": a,
                "group_b": b,
                "u_statistic": stat,
                "p_value": pval,
                "significant": pval < alpha,
            })
    return pd.DataFrame(rows)
