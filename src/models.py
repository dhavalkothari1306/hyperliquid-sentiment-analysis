"""Feature engineering, win/loss classification, and strategy backtesting."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing import sentiment_order

FIGURES_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"


def build_features(closed: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = closed.copy()
    df["sentiment_ordinal"] = df["classification"].map(
        {s: i for i, s in enumerate(sentiment_order())}
    )
    df["is_long"] = (df["position_side"] == "Long").astype(int)
    df["direction_x_sentiment"] = df["is_long"] * df["sentiment_ordinal"]
    df["log_size_usd"] = np.log1p(df["Size USD"])
    df["leverage_proxy"] = df["Size USD"] / (df["Size USD"].median() + 1)

    feature_cols = [
        "value",
        "sentiment_ordinal",
        "is_long",
        "direction_x_sentiment",
        "log_size_usd",
        "leverage_proxy",
        "Fee",
        "Execution Price",
    ]
    X = df[feature_cols].fillna(0)
    y = df["is_win"].astype(int)
    return X, y


def train_win_classifier(closed: pd.DataFrame, random_state: int = 42) -> dict:
    X, y = build_features(closed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    candidates = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=random_state),
    }

    scores: dict[str, dict] = {}
    best_name, best_auc = "", 0.0

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        cv_auc = cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()
        scores[name] = {"roc_auc": auc, "cv_auc_mean": cv_auc}
        if auc > best_auc:
            best_auc, best_name = auc, name

    rf = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    rf.fit(X_train, y_train)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot(kind="barh", ax=ax, color="#378ADD")
    ax.set_title("Random Forest feature importance (win/loss classifier)")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close()

    return {"best_name": best_name, "scores": scores}


def _max_drawdown(cumulative: pd.Series) -> float:
    peak = cumulative.cummax()
    drawdown = cumulative - peak
    return abs(drawdown.min())


def backtest_strategies(closed: pd.DataFrame) -> pd.DataFrame:
    """Compare baseline (all trades) vs sentiment-conditional strategy."""
    df = closed.sort_values("date").copy()

    fear_greed_long = {"Extreme Fear", "Fear"}
    fear_greed_short = {"Greed", "Extreme Greed"}

    def strategy_filter(row):
        if row["classification"] in fear_greed_long and row["position_side"] == "Long":
            return True
        if row["classification"] in fear_greed_short and row["position_side"] == "Short":
            return True
        return False

    strat = df[df.apply(strategy_filter, axis=1)].copy()
    baseline_pnl = df["Closed PnL"].cumsum()
    strat_pnl = strat["Closed PnL"].cumsum()

    def metrics(trades: pd.DataFrame, label: str) -> dict:
        pnl = trades["Closed PnL"]
        cumulative = pnl.cumsum()
        gross_profit = pnl[pnl > 0].sum()
        gross_loss = abs(pnl[pnl < 0].sum())
        pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        return {
            "strategy": label,
            "trades": len(trades),
            "total_pnl": pnl.sum(),
            "profit_factor": pf,
            "max_drawdown": _max_drawdown(cumulative) if len(cumulative) > 0 else 0,
        }

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(len(baseline_pnl)), baseline_pnl.values / 1e6, label="Baseline", color="#888780", linewidth=1.5)
    ax.plot(range(len(strat_pnl)), strat_pnl.values / 1e6, label="Sentiment-conditional", color="#378ADD", linewidth=2)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Trade sequence")
    ax.set_ylabel("Cumulative PnL ($M)")
    ax.set_title("Strategy backtest: sentiment-conditional vs baseline")
    ax.legend()
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "strategy_backtest.png", bbox_inches="tight")
    plt.close()

    return pd.DataFrame([
        metrics(df, "All trades (baseline)"),
        metrics(strat, "Sentiment-conditional (Long/Fear + Short/Greed)"),
    ])
