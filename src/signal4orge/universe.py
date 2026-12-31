"""Universe cuts, listings, sectors, and score bands for goldmine train and score."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
EXCHANGES = PACKAGE_DIR / "resources" / "exchanges.csv"
SECTORS = Path(
    os.environ.get(
        "SIGNAL4ORGE_SECTOR_CACHE",
        str(PACKAGE_DIR / "resources" / "yahoo_sectors.csv"),
    )
)

CAP_FLOOR = 2_000_000_000
TRAIN_START_YEAR = 2010
MIN_NAMES = 50
LISTINGS = ("NYSE", "Nasdaq")


def canon(ticker: object) -> str:
    """Yahoo-style symbol: upper case, dots and slashes written as hyphens."""
    text = str(ticker).upper().strip().replace(".", "-").replace("/", "-")
    return text.split("[", 1)[0].strip()


def load_listings(path: Path = EXCHANGES) -> pd.DataFrame:
    """Current SEC exchange for each ticker. The file is not a historical listing."""
    frame = pd.read_csv(path)
    frame["ticker"] = frame["ticker"].map(canon)
    frame["exchange"] = frame["exchange"].fillna("").astype(str).str.strip()
    return frame.drop_duplicates("ticker")[["ticker", "exchange"]]


def load_sectors(path: Path = SECTORS) -> pd.DataFrame:
    """Yahoo sector cache. A missing file yields an empty map, and every name becomes Unknown."""
    if not path.is_file():
        return pd.DataFrame(columns=["ticker", "sector"])
    frame = pd.read_csv(path)
    frame["ticker"] = frame["ticker"].map(canon)
    frame["sector"] = frame["sector"].fillna("").astype(str).str.strip()
    frame.loc[frame["sector"] == "", "sector"] = pd.NA
    return frame.dropna(subset=["ticker"]).drop_duplicates("ticker")[["ticker", "sector"]]


def assign_bands(scores: pd.Series) -> pd.Series:
    """Deciles of `scores` inside one quarter. Band 10 is the highest score."""
    ranks = scores.rank(method="first", ascending=True)
    return pd.qcut(ranks, 10, labels=list(range(1, 11))).astype(int)
