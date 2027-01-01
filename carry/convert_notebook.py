# /// script
# dependencies = ["polars"]
# ///
"""Converts the 10 min book samples behind scratchpad.ipynb into the BBO parquet
layout read by `impl test <dir>`.

receive.py wrote bid and ask swapped, this undoes it.
"""

import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent


def leg(path, prefix, suffix):
    ts = pl.col("src_ts").dt.epoch("ms")
    return pl.read_parquet(path).select(
        instrument=pl.lit(prefix) + pl.col("symbol") + pl.lit(suffix),
        pair=pl.col("symbol"),
        received_at=ts,
        observed_at=ts,
        ask=pl.col("bid_price"),
        ask_qty=pl.col("bid_qty"),
        bid=pl.col("ask_price"),
        bid_qty=pl.col("ask_qty"),
    )


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "impl" / "pq-notebook"

    spot = leg(HERE / "spot-book-resampled-10min.parquet", "spot:mexc:", "usdt")
    fut = leg(HERE / "future-book-resampled-10min.parquet", "fut:kucoin:", "usdtm")

    # spot has stray rows back to 1970, keep only the time covered by both legs
    lo = max(fut["received_at"].min(), spot["received_at"].min())
    hi = min(fut["received_at"].max(), spot["received_at"].max())
    df = (
        pl.concat([spot, fut])
        .filter(
            pl.col("received_at").is_between(lo, hi),
            pl.col("bid") > 0,
            pl.col("ask") > 0,
        )
        .sort("received_at")
    )
    assert df.select((pl.col("bid") <= pl.col("ask")).all()).item()

    out.mkdir(parents=True, exist_ok=True)
    path = out / "bbo-notebook.parquet"
    df.write_parquet(path, compression="zstd", statistics=True)
    print(f"{path}: {df.height} quotes, {df['pair'].n_unique()} pairs")


if __name__ == "__main__":
    main()
