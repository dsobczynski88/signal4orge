"""Stream the signalforge3 CSV dumps into the Parquet files the study reads.

The bars and facts dumps are 2.9 GB and 7.2 GB, so DuckDB filters them while reading
and nothing large passes through pandas. Run once; later steps read only
``data/derived/``.
"""

import argparse
import time

import duckdb

from research.landmine import config


def build_panel(con: duckdb.DuckDBPyConnection) -> int:
    """Panel rows with zero-padded CIKs and quarter keys, minus the pre-2010 rows."""
    con.execute(
        f"""
        copy (
            select
                lpad(cast(cik as varchar), 10, '0') as cik,
                ticker,
                start_year, start_quarter, end_year, end_quarter,
                end_year * 4 + (end_quarter - 1) as post_q,
                end_year * 4 + end_quarter as now_q,
                (end_year * 4 + end_quarter) // 4 as now_year,
                cast(timepoint_a as date) as timepoint_a,
                filing_form,
                {", ".join(config.PANEL_FEATURES)},
                forward_return as stored_forward_return,
                label as stored_label
            from read_csv('{config.PANEL_CSV.as_posix()}')
            where end_year >= 2010 and ticker is not null
            order by now_q, cik
        ) to '{config.PANEL_PARQUET.as_posix()}' (format parquet)
        """
    )
    return con.execute(f"select count(*) from '{config.PANEL_PARQUET.as_posix()}'").fetchone()[0]


def build_bars(con: duckdb.DuckDBPyConnection) -> int:
    """Daily yfinance bars (split-adjusted, not dividend-adjusted), one row per ticker and date."""
    con.execute(
        f"""
        copy (
            select ticker, trading_date, close, volume, fetched_at
            from read_csv('{config.BARS_CSV.as_posix()}')
            where source = 'yfinance' and adjusted = false and close is not null and close > 0
            order by ticker, trading_date
        ) to '{config.BARS_PARQUET.as_posix()}' (format parquet, row_group_size 1000000)
        """
    )
    return con.execute(f"select count(*) from '{config.BARS_PARQUET.as_posix()}'").fetchone()[0]


def build_shares(con: duckdb.DuckDBPyConnection) -> int:
    """As-reported EDGAR share counts for the three share concepts."""
    concepts = ", ".join(f"'{c}'" for c in config.SHARES_CONCEPTS)
    con.execute(
        f"""
        copy (
            select cik, ticker, concept, value, period_start, period_end, filed, form, accession
            from read_csv(
                '{config.FACTS_CSV.as_posix()}',
                types = {{'cik': 'VARCHAR', 'value': 'DOUBLE', 'period_start': 'DATE',
                          'period_end': 'DATE', 'filed': 'DATE'}}
            )
            where unit = 'shares' and concept in ({concepts}) and value > 0
            order by cik, period_end, filed
        ) to '{config.SHARES_PARQUET.as_posix()}' (format parquet)
        """
    )
    return con.execute(f"select count(*) from '{config.SHARES_PARQUET.as_posix()}'").fetchone()[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=("panel", "bars", "shares"), help="rebuild one file instead of all three"
    )
    args = parser.parse_args()
    config.DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    steps = {"panel": build_panel, "bars": build_bars, "shares": build_shares}
    for name, step in steps.items():
        if args.only and args.only != name:
            continue
        t = time.time()
        n = step(con)
        print(f"{name}: {n:,} rows in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
