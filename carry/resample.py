from tempfile import TemporaryDirectory
from pathlib import Path

import duckdb
import polars as pl


def run(from_glob, to_path):
    out_dir = Path("resampled")
    out_dir.mkdir(exist_ok=True)

    out_files = []

    with TemporaryDirectory() as tmp_dir_s:
        tmp_dir = Path(tmp_dir_s)

        for in_path in Path(".").glob(from_glob):
            db_path = tmp_dir / f"{in_path.name}.db"
            out_path = tmp_dir / in_path.name

            with duckdb.connect(str(db_path)) as con:
                con.sql("""
                    set enable_progress_bar = true;
                    set progress_bar_time = 100;
                    set max_memory = '30GB';
                    set threads = 1;
                """)
                print(f"read {in_path}")
                resample(
                    str(in_path),
                    str(out_path),
                    con,
                )

                out_files.append(out_path)

        print(f"write {to_path}")
        lf = (
            pl.concat([pl.scan_parquet(p) for p in sorted(out_files)])
            .sort("src_ts")
            .unique(["symbol", "ts"], keep="last", maintain_order=True)
            .sort(["symbol", "ts"])
        )
        lf.sink_parquet(to_path)


def resample(from_glob, to_path, con):
    con.sql(f"""
        copy (
            select * exclude (rn)
            from (
                select
                    * exclude (ts),
                    ts as src_ts,
                    time_bucket(interval '10 minutes', ts) + interval '10 minutes' as ts,
                    row_number() over (
                        partition by symbol, time_bucket(interval '10 minutes', ts)
                        order by ts desc
                    ) as rn
                from '{from_glob}'
            )
            where rn = 1
        ) to '{to_path}' (format 'parquet');
    """)


def main():
    # run("spot-book-2026-*.parquet", "spot-book-resampled-1m.parquet")
    # run("future-book-2026-*.parquet", "future-book-resampled-1m.parquet")
    run("future-funding-2026-*.parquet", "future-funding-resampled-10m.parquet")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(e)
