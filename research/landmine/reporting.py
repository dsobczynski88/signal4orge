"""Small helpers for writing the markdown reports under ``research/reports/landmine/``."""

import math
from pathlib import Path

import pandas as pd

from research.landmine import config


def _cell(value: object, digits: int) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def md_table(df: pd.DataFrame, digits: int = 3, index: bool = False) -> str:
    """Render a DataFrame as a GitHub markdown table without extra dependencies."""
    frame = df.reset_index() if index else df
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = [
        "| " + " | ".join(_cell(v.item() if hasattr(v, "item") else v, digits) for v in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, rule, *rows])


def write_report(name: str, text: str) -> Path:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.REPORT_DIR / name
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path
