"""Data loading and preprocessing for Hyperliquid trader × Fear & Greed analysis."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]


def sentiment_order() -> list[str]:
    return SENTIMENT_ORDER.copy()


def load_trader_data(path: Path | str | None = None) -> pd.DataFrame:
    path = Path(path) if path else DATA_DIR / "trader_data.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["Timestamp IST"], format="%d-%m-%Y %H:%M", errors="coerce").dt.normalize()
    return df


def load_sentiment_data(path: Path | str | None = None) -> pd.DataFrame:
    path = Path(path) if path else DATA_DIR / "fear_greed.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def merge_datasets(traders: pd.DataFrame, sentiment: pd.DataFrame) -> pd.DataFrame:
    sent_cols = sentiment[["date", "value", "classification"]].drop_duplicates("date")
    merged = traders.merge(sent_cols, on="date", how="left")
    return merged


def _map_position_side(row: pd.Series) -> str | None:
    direction = row["Direction"]
    if direction in ("Close Long", "Long > Short"):
        return "Long"
    if direction in ("Close Short", "Short > Long"):
        return "Short"
    if direction == "Sell":
        return "Long"
    if direction == "Buy":
        return "Short"
    if "Long" in direction:
        return "Long"
    if "Short" in direction:
        return "Short"
    return None


def get_closed_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with realized PnL (position closes)."""
    closed = df[df["Closed PnL"] != 0].copy()
    closed["position_side"] = closed.apply(_map_position_side, axis=1)
    closed = closed.dropna(subset=["position_side", "classification"])
    closed["is_win"] = closed["Closed PnL"] > 0
    return closed
