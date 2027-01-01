//! Replays recorded BBO parquet files as basis samples.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use arrow::array::{Array, AsArray, StringViewArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use chrono::DateTime;
use log::{debug, error, warn};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::statistics::Statistics;
use rust_decimal::Decimal;
use rust_decimal::prelude::FromPrimitive;
use tokio::spawn;
use tokio::sync::mpsc;

use crate::state::{Asset, Book, Fee};
use crate::{Basis, Context, ContextRef, Sample};

/// Replays the trailing `horizon` (`None`: everything) of recorded BBO parquet files
/// (every `<dir>/*.parquet` with BBO columns) as basis samples on the `timescale` grid, with
/// backpressure. Mirrors the live sampler: the sample at boundary `t` holds
/// the latest quote per leg received at or before `t`, stamped `t`. The
/// recordings have no fees: `spot_fee`/`fut_fee` apply to every asset, `None`
/// means no fees.
pub fn load_parquet_samples(
    ctx: ContextRef,
    dir: impl Into<PathBuf>,
    timescale: Duration,
    horizon: impl Into<Option<Duration>>,
    spot_fee: impl Into<Option<Fee>>,
    fut_fee: impl Into<Option<Fee>>,
) -> mpsc::Receiver<Arc<Sample<Basis>>> {
    let (tx, rx) = mpsc::channel(1);
    let dir = dir.into();
    let horizon = horizon.into();
    let spot_fee = spot_fee.into().unwrap_or_default();
    let fut_fee = fut_fee.into().unwrap_or_default();

    spawn(async move {
        let res = tokio::task::spawn_blocking(move || {
            replay_parquet(&ctx, &dir, timescale, horizon, spot_fee, fut_fee, &tx)
        })
        .await;

        match res {
            Ok(Ok(n)) => debug!("parquet replay: {n} samples"),
            Ok(Err(err)) => error!("parquet replay: {err:#}"),
            Err(err) => error!("parquet replay panicked: {err}"),
        }
    });

    rx
}

/// Latest quote of one leg as read from parquet.
struct ParquetLeg {
    observed_at: i64,
    bid: f64,
    bid_qty: i64,
    ask: f64,
    ask_qty: i64,
}

impl ParquetLeg {
    fn book(&self) -> Option<Book> {
        Some(Book {
            observed_at: DateTime::from_timestamp_millis(self.observed_at)?,
            bid: Decimal::from_f64(self.bid)?,
            bid_qty: Decimal::from(self.bid_qty),
            ask: Decimal::from_f64(self.ask)?,
            ask_qty: Decimal::from(self.ask_qty),
            last: Decimal::ZERO,
            last_ts: None,
            last_qty: Decimal::ZERO,
        })
    }
}

/// Columns a BBO parquet file must have; other parquet files are skipped.
const COLUMNS: [&str; 8] =
    ["instrument", "pair", "received_at", "observed_at", "bid", "bid_qty", "ask", "ask_qty"];

/// Per row group `(min, max)` of `received_at`, from the footer statistics.
fn received_at_ranges(meta: &ParquetMetaData) -> Result<Vec<(i64, i64)>> {
    let schema = meta.file_metadata().schema_descr();
    let Some(col) = schema.columns().iter().position(|c| c.name() == "received_at") else {
        bail!("no received_at column");
    };

    meta.row_groups()
        .iter()
        .map(|rg| match rg.column(col).statistics() {
            Some(Statistics::Int64(s)) => match (s.min_opt(), s.max_opt()) {
                (Some(lo), Some(hi)) => Ok((*lo, *hi)),
                _ => bail!("received_at statistics without min/max"),
            },
            _ => bail!("received_at has no int64 statistics"),
        })
        .collect()
}

fn replay_parquet(
    ctx: &Context,
    dir: &Path,
    timescale: Duration,
    horizon: Option<Duration>,
    spot_fee: Fee,
    fut_fee: Fee,
    tx: &mpsc::Sender<Arc<Sample<Basis>>>,
) -> Result<usize> {
    let ts = timescale.as_millis() as i64;
    let spread_capture = ctx.config.execution.spread_capture;

    // (path, row group ranges), ordered by first receive time
    let mut files = Vec::new();
    let mut skipped = 0;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "parquet") {
            continue;
        }

        let builder = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&path)?)?;
        let schema = builder.parquet_schema();
        if !COLUMNS.iter().all(|c| schema.columns().iter().any(|d| d.name() == *c)) {
            skipped += 1;
            continue;
        }

        let ranges = received_at_ranges(builder.metadata())
            .with_context(|| format!("{}", path.display()))?;
        if !ranges.is_empty() {
            files.push((path, ranges));
        }
    }
    files.sort_by_key(|(_, r)| r.iter().map(|(lo, _)| *lo).min());
    if skipped > 0 {
        warn!("parquet replay: skipped {skipped} files without BBO columns in {}", dir.display());
    }

    let Some(last) = files.iter().flat_map(|(_, r)| r.iter().map(|(_, hi)| *hi)).max() else {
        bail!("no BBO parquet files in {}", dir.display());
    };
    let cutoff = horizon.map_or(i64::MIN, |h| last - h.as_millis() as i64);

    let mut books: HashMap<Asset, [Option<ParquetLeg>; 2]> = HashMap::new();
    let mut next: Option<i64> = None; // next boundary to emit
    let mut last_rx: Option<i64> = None;
    let mut sent = 0;

    for (path, ranges) in files {
        let groups = ranges
            .iter()
            .enumerate()
            .filter(|(_, (_, hi))| *hi > cutoff)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        if groups.is_empty() {
            continue;
        }

        debug!("parquet replay: {}", path.display());

        let builder = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&path)?)?;
        let mask = ProjectionMask::columns(builder.parquet_schema(), COLUMNS);
        let reader = builder
            .with_row_groups(groups)
            .with_projection(mask)
            .with_batch_size(1 << 16)
            .build()?;

        for batch in reader {
            if ctx.cancel.is_cancelled() {
                return Ok(sent);
            }

            let batch = batch?;
            let col = |name: &str| {
                batch
                    .column_by_name(name)
                    .with_context(|| format!("{}: missing column {name}", path.display()))
            };
            let strings = |name: &str| -> Result<StringViewArray> {
                Ok(cast(col(name)?, &DataType::Utf8View)?.as_string_view().clone())
            };

            let instrument = strings("instrument")?;
            let pair = strings("pair")?;
            let received_at = col("received_at")?.as_primitive::<Int64Type>();
            let observed_at = col("observed_at")?.as_primitive::<Int64Type>();
            let bid = col("bid")?.as_primitive::<Float64Type>();
            let bid_qty = col("bid_qty")?.as_primitive::<Int64Type>();
            let ask = col("ask")?.as_primitive::<Float64Type>();
            let ask_qty = col("ask_qty")?.as_primitive::<Int64Type>();

            for i in 0..batch.num_rows() {
                if instrument.is_null(i) || pair.is_null(i) || received_at.is_null(i) {
                    continue;
                }
                let rx = received_at.value(i);

                // a hole in the recording: drop the books instead of carrying
                // quotes across it, the gap shows up as missing boundaries
                if let Some(l) = last_rx {
                    if rx - l > ts {
                        books.clear();
                        next = None;
                    }
                }
                last_rx = Some(last_rx.map_or(rx, |l| l.max(rx)));

                // close every boundary before this quote
                let t = next.get_or_insert((rx + ts - 1).div_euclid(ts) * ts);
                while rx > *t {
                    if *t > cutoff {
                        if let Some(s) = parquet_sample(*t, &books, spot_fee, fut_fee, spread_capture)
                        {
                            if tx.blocking_send(Arc::new(s)).is_err() {
                                return Ok(sent);
                            }
                            sent += 1;
                        }
                    }
                    *t += ts;
                }

                let leg = match instrument.value(i) {
                    s if s.starts_with("spot:") => 0,
                    s if s.starts_with("fut:") => 1,
                    _ => continue,
                };

                let (b, a) = (bid.value(i), ask.value(i));
                if observed_at.is_null(i) || bid.is_null(i) || ask.is_null(i) {
                    continue;
                }
                if !(b > 0.0 && a >= b && a.is_finite()) {
                    continue;
                }

                books.entry(Asset::from(pair.value(i))).or_default()[leg] = Some(ParquetLeg {
                    observed_at: observed_at.value(i),
                    bid: b,
                    bid_qty: if bid_qty.is_null(i) { 0 } else { bid_qty.value(i) },
                    ask: a,
                    ask_qty: if ask_qty.is_null(i) { 0 } else { ask_qty.value(i) },
                });
            }
        }
    }

    // the trailing partial interval is left to the live sampler
    Ok(sent)
}

fn parquet_sample(
    t: i64,
    books: &HashMap<Asset, [Option<ParquetLeg>; 2]>,
    spot_fee: Fee,
    fut_fee: Fee,
    spread_capture: f64,
) -> Option<Sample<Basis>> {
    let posted_at = DateTime::from_timestamp_millis(t)?;
    let basis = books
        .iter()
        .filter_map(|(a, [spot, fut])| {
            let spot = spot.as_ref()?.book()?;
            let fut = fut.as_ref()?.book()?;
            Some((*a, Basis::new(&spot, &fut, spot_fee, fut_fee, spread_capture)?))
        })
        .collect::<HashMap<_, _>>();

    (!basis.is_empty()).then_some(Sample { posted_at, sample: basis })
}
