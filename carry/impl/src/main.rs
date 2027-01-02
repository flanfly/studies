use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::io::Read;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use async_broadcast::{RecvError, broadcast};
use chrono::{DateTime, Utc};
use clap::{Parser, Subcommand};

use futures::StreamExt;
use futures::future::join_all;
use futures::stream::{self, BoxStream};

use log::{debug, error, info, warn};

use rust_decimal::Decimal;

use anyhow::Result;

use prost::Message;

use simba::simd::{SimdBool, SimdComplexField, SimdPartialOrd, SimdValue, f64x8};

use tokio::fs;
use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::sync::{Semaphore, mpsc, watch};
use tokio::task::{JoinHandle, JoinSet};
use tokio::time::{self, Instant, MissedTickBehavior};
use tokio::{select, spawn};
use tokio_util::sync::CancellationToken;

mod events;

mod adapters;
use adapters::kucoin::{subscribe_kucoin_bbo, subscribe_kucoin_market, subscribe_kucoin_network};
use adapters::mexc::{subscribe_mexc_bbo, subscribe_mexc_market, subscribe_mexc_network};

//mod trade;

mod orders;
use orders::OurOrder;

mod state;
use state::{Asset, Book, Fee, Instrument, Kind, Market, Pair, PairMode, Venue};

mod config;

mod loaders;
use config::Configuration;
use loaders::pq::load_parquet_samples;

pub struct Context {
    pub config: Configuration,
    pub client: reqwest::Client,
    pub cancel: CancellationToken,

    pub is_sync: AtomicBool,

    pub arma_sem: Arc<Semaphore>,
}

impl Context {
    fn new(config: Configuration) -> Self {
        let con = std::thread::available_parallelism().map_or(2, |n| n.get())
            * config.analysis.arma_concurrency;
        Context {
            config,
            client: reqwest::Client::default(),
            cancel: CancellationToken::default(),
            is_sync: AtomicBool::default(),
            arma_sem: Arc::new(Semaphore::new(con)),
        }
    }
}

pub type ContextRef = Arc<Context>;
#[derive(Parser)]
#[command(name = "app", version, about = "spot/futures carry backtester")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Trade live
    Live,
    /// Run the analysis on recorded data
    Test {
        /// Directory with the recordings [default: record.directory]
        dir: Option<PathBuf>,
    },
    /// Record events for backtesting
    #[command(alias = "rec")]
    Record,
    /// Convert legacy event recordings for testing
    #[command(alias = "conv")]
    Convert,
}

// Load the nearest `.env` walking up from the cwd (the repo root one).
// Values are read literally: dotenvy does `${VAR}` substitution and chokes on
// secrets that happen to contain `${`.
fn load_env() {
    let mut dir = std::env::current_dir().ok();
    while let Some(d) = dir {
        let path = d.join(".env");
        if path.is_file() {
            if let Ok(text) = std::fs::read_to_string(&path) {
                for line in text.lines() {
                    let line = line.trim();
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    let Some((key, value)) = line.split_once('=') else {
                        continue;
                    };
                    let key = key.trim();
                    let value = value.trim().trim_matches(|c| c == '"' || c == '\'');
                    if key.is_empty() || std::env::var_os(key).is_some() {
                        continue;
                    }
                    // SAFETY: called once at startup, before threads read the env
                    unsafe { std::env::set_var(key, value) };
                }
            }
            break;
        }
        dir = d.parent().map(std::path::Path::to_path_buf);
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    load_env();

    let config = Configuration::load(None)?;
    init_logger(&config.log)?;

    match Cli::parse().command {
        Command::Live => live(config).await,
        Command::Test { dir } => test(dir, config).await,
        Command::Record => record(config).await,
        Command::Convert => convert(config).await,
    }
}

/// Initializes `env_logger` from the `[log]` config section, keeping only
/// records whose target matches the `modules` regex at or below `level`.
fn init_logger(log: &config::Log) -> Result<()> {
    let target = match log.output.to_str() {
        Some("/dev/stdout") | Some("-") => env_logger::Target::Stdout,
        Some("/dev/stderr") => env_logger::Target::Stderr,
        _ => env_logger::Target::Pipe(Box::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log.output)?,
        )),
    };

    let inner = env_logger::Builder::new()
        .filter_level(log.level.to_level_filter())
        .target(target)
        .build();

    let max = inner.filter();
    log::set_boxed_logger(Box::new(ModuleLogger {
        inner,
        modules: regex::Regex::new(&log.modules)?,
    }))?;
    log::set_max_level(max);

    Ok(())
}

/// Wraps `env_logger` to drop records whose target does not match a regex, so
/// third-party crates (`hyper`, `reqwest`, `tungstenite`, ...) stay quiet.
struct ModuleLogger {
    inner: env_logger::Logger,
    modules: regex::Regex,
}

impl log::Log for ModuleLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        self.modules.is_match(metadata.target()) && self.inner.enabled(metadata)
    }

    fn log(&self, record: &log::Record) {
        if self.modules.is_match(record.target()) {
            self.inner.log(record);
        }
    }

    fn flush(&self) {
        self.inner.flush();
    }
}

fn derive_universe(
    ctx: ContextRef,
    mut kc_net: watch::Receiver<events::Network>,
    mut mc_net: watch::Receiver<events::Network>,
    mut kc_mkt: watch::Receiver<events::Market>,
    mut mc_mkt: watch::Receiver<events::Market>,
) -> watch::Receiver<HashMap<Asset, Pair>> {
    let (tx, rx) = watch::channel(Default::default());

    spawn(async move {
        loop {
            select! {
                _ = kc_net.changed() => {}
                _ = mc_net.changed() => {}
                _ = kc_mkt.changed() => {}
                _ = mc_mkt.changed() => {}
                _ = ctx.cancel.cancelled() => return,
            }

            let kc_net = kc_net.borrow();
            let mc_net = mc_net.borrow();
            let kc_mkt = kc_mkt.borrow();
            let mc_mkt = mc_mkt.borrow();

            let mc: HashSet<Asset> = mc_mkt
                .entries
                .iter()
                .map(|m| Asset::from(m.asset.as_str()))
                .collect();
            let a: HashSet<Asset> = kc_mkt
                .entries
                .iter()
                .map(|n| Asset::from(n.asset.as_str()))
                .collect::<HashSet<Asset>>()
                .intersection(&mc)
                .copied()
                .collect();
            let mut u = HashMap::<Asset, Pair>::with_capacity(a.len());

            for a in a.into_iter() {
                let Some(kc_net) = kc_net.entries.iter().find(|n| n.asset == a.as_str()) else {
                    continue;
                };
                let Some(mc_net) = mc_net.entries.iter().find(|n| n.asset == a.as_str()) else {
                    continue;
                };
                let Some(kc_mkt) = kc_mkt.entries.iter().find(|n| n.asset == a.as_str()) else {
                    continue;
                };
                let Some(mc_mkt) = mc_mkt.entries.iter().find(|n| n.asset == a.as_str()) else {
                    continue;
                };

                let Ok(spot) = Market::new(mc_mkt, mc_net) else {
                    error!("cannot construct market for {a}");
                    continue;
                };
                let Ok(fut) = Market::new(kc_mkt, kc_net) else {
                    error!("cannot construct market for {a}");
                    continue;
                };

                let p = Pair {
                    asset: a,
                    mode: PairMode::Active,
                    spot: spot,
                    futures: fut,
                };
                u.insert(a, p);
            }

            tx.send_if_modified(|e| {
                if *e != u {
                    *e = u;
                    true
                } else {
                    false
                }
            });
        }
    });

    rx
}

// asset -> (spot, futures)
fn derive_book(
    ctx: ContextRef,
    mut kc_bbo: mpsc::Receiver<events::Quote>,
    mut mc_bbo: mpsc::Receiver<events::Quote>,
) -> watch::Receiver<HashMap<Asset, (Book, Book)>> {
    let (tx, rx) = watch::channel(HashMap::<Asset, (Book, Book)>::default());

    spawn(async move {
        // asset -> (spot book, futures book), each filled as quotes arrive
        let mut books = HashMap::<Asset, (Option<Book>, Option<Book>)>::default();

        loop {
            let quote = select! {
                q = kc_bbo.recv() => q,
                q = mc_bbo.recv() => q,
                _ = ctx.cancel.cancelled() => return,
            };

            let Some(q) = quote else {
                debug!("derive_book: quote channel closed");
                return;
            };

            let a = Asset::from(q.asset.as_str());
            let kind = Instrument::from(q.instrument.as_str()).kind();
            let Ok(book) = Book::try_from(q) else {
                warn!("derive_book: quote -> book conversion failed");
                continue;
            };

            // ignore any top of book that is not fully populated
            if !(book.bid > Decimal::ZERO
                && book.ask > Decimal::ZERO
                && book.bid_qty > Decimal::ZERO
                && book.ask_qty > Decimal::ZERO)
            {
                continue;
            }

            let slot = books.entry(a).or_default();
            match kind {
                Kind::Spot => slot.0 = Some(book),
                Kind::Future => slot.1 = Some(book),
            }

            // only publish once both legs have a valid top of book
            tx.send_if_modified(|out| {
                let Some((Some(spot), Some(fut))) = books.get(&a) else {
                    return false;
                };
                out.insert(a, (spot.clone(), fut.clone()));
                true
            });
        }
    });

    rx
}

/*
// returns true if the channel is closed
fn maintain_book(q: Option<events::Quote>, books: &mut HashMap<Asset, Book>) -> bool {
    let Some(q) = q else {
        debug!("quote channel closed");
        return true;
    };
    let a = Asset::from(q.asset.as_str());
    let Ok(b) = q.try_into() else {
        warn!("derive_basis_signals: quote->book conv failed");
        return false;
    };

    let book = books.entry(a).or_insert_with(|| Book {
        bid: Decimal::ZERO,
        bid_qty: Decimal::ZERO,
        ask: Decimal::ZERO,
        ask_qty: Decimal::ZERO,
        last: Decimal::ZERO,
        last_qty: Decimal::ZERO,
    });
    *book = b;

    false
}
*/

struct Group<E: Estimator> {
    win: Box<[f64x8]>, // ring buffers, split at ptr % win_sz
    estimator: E,
}

#[derive(Default)]
struct ArmaEstimator {
    phi: f64x8,
    theta: f64x8,
    converged: <f64x8 as SimdValue>::SimdBool,
    samples: f64x8,
    warm: <f64x8 as SimdValue>::SimdBool,
    half_life_ms: f64x8,
}

#[derive(Clone)]
struct ArmaSignal {
    phi: f64,
    theta: f64,
    samples: usize,
    converged: bool,
    warm: bool,
    half_life: Option<Duration>,
}

impl Estimator for ArmaEstimator {
    type Signal = ArmaSignal;

    fn signals(&self) -> Box<[ArmaSignal]> {
        (0..8usize)
            .map(|l| {
                let hl = self.half_life_ms.extract(l);
                ArmaSignal {
                    phi: self.phi.extract(l),
                    theta: self.theta.extract(l),
                    samples: self.samples.extract(l) as usize,
                    converged: self.converged.extract(l),
                    warm: self.warm.extract(l),
                    half_life: if hl.is_finite() && hl > 1.0 {
                        Duration::from_millis(hl as u64).into()
                    } else {
                        None
                    },
                }
            })
            .collect()
    }

    fn copy_lane(&mut self, dst_lane: usize, src_est: &Self, src_lane: usize) {
        self.phi.replace(dst_lane, src_est.phi.extract(src_lane));
        self.theta
            .replace(dst_lane, src_est.theta.extract(src_lane));
        self.converged
            .replace(dst_lane, src_est.converged.extract(src_lane));
        self.samples
            .replace(dst_lane, src_est.samples.extract(src_lane));
        self.warm.replace(dst_lane, src_est.warm.extract(src_lane));
        self.half_life_ms
            .replace(dst_lane, src_est.half_life_ms.extract(src_lane));
    }

    async fn update(pos: usize, sz: usize, mut g: Group<Self>, ctx: ContextRef) -> Group<Self> {
        let permit = ctx
            .arma_sem
            .clone()
            .acquire_owned()
            .await
            .expect("semaphore open");

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let cfg = &ctx.config.analysis;
            let lambda = cfg.lambda;
            let iterations = cfg.iterations;
            let timescale = f64x8::splat(cfg.timescale.as_millis() as f64);
            let min_samples =
                f64x8::splat((cfg.arma_window.min.as_millis() / cfg.timescale.as_millis()) as f64);
            let y = &g.win[pos + 1..pos + 1 + sz];
            let e = &mut g.estimator;
            let one = f64x8::splat(1.0);
            let zero = f64x8::splat(0.0);
            let inf = f64x8::splat(f64::INFINITY);
            let ninf = f64x8::splat(f64::NEG_INFINITY);
            let warm_start =
                e.warm & e.phi.simd_abs().simd_lt(one) & e.theta.simd_abs().simd_lt(one);
            let (mut p, mut t) = (
                [warm_start.if_else(|| e.phi, || zero)],
                [warm_start.if_else(|| e.theta, || zero)],
            );

            match fast_arma::arma::<f64x8, 1, 1>(y, &mut p, &mut t, lambda, iterations) {
                Ok(fit) => {
                    // `fast_arma` only accepts steps that lower the SSE, so a
                    // non-converged fit is still better than the warm start;
                    // keep its parameters whenever they are finite.
                    let phi_finite = p[0].simd_gt(ninf) & p[0].simd_lt(inf);
                    let theta_finite = t[0].simd_gt(ninf) & t[0].simd_lt(inf);

                    e.phi = phi_finite.if_else(|| p[0], || e.phi);
                    e.theta = theta_finite.if_else(|| t[0], || e.theta);
                    e.converged = fit.converged;
                    e.samples = fit.num_residuals;
                    e.warm = fit.num_residuals.simd_ge(min_samples * f64x8::splat(0.99));
                    e.half_life_ms = timescale * f64x8::splat(-f64::ln(2.0)) / e.phi.simd_ln();
                }
                Err(e) => error!("fit failed: {e}"),
            }

            g
        })
        .await
        .expect("fit panicked")
    }
}

struct MeanEstimator {
    mean: f64x8,
    count: f64x8,
    warm: <f64x8 as SimdValue>::SimdBool,
}

impl Default for MeanEstimator {
    fn default() -> Self {
        MeanEstimator {
            mean: f64x8::splat(f64::NAN),
            count: f64x8::splat(0.0),
            warm: Default::default(),
        }
    }
}

#[derive(Clone)]
struct MeanSignal {
    mean: f64,
    count: usize,
    warm: bool,
}

impl Estimator for MeanEstimator {
    type Signal = MeanSignal;

    fn signals(&self) -> Box<[MeanSignal]> {
        (0..8usize)
            .map(|l| MeanSignal {
                mean: self.mean.extract(l),
                count: self.count.extract(l) as usize,
                warm: self.warm.extract(l),
            })
            .collect()
    }

    fn copy_lane(&mut self, dst_lane: usize, src_est: &Self, src_lane: usize) {
        self.mean.replace(dst_lane, src_est.mean.extract(src_lane));
        self.count
            .replace(dst_lane, src_est.count.extract(src_lane));
        self.warm.replace(dst_lane, src_est.warm.extract(src_lane));
    }

    async fn update(pos: usize, sz: usize, mut g: Group<Self>, ctx: ContextRef) -> Group<Self> {
        let cfg = &ctx.config.analysis;
        let min_samples =
            f64x8::splat((cfg.mean_window.as_millis() / cfg.timescale.as_millis()) as f64);

        let (mut s, mut n) = (f64x8::splat(0.0), f64x8::splat(0.0));
        let y = &g.win[pos + 1..pos + 1 + sz];
        for &v in y.iter() {
            let is_finite = v.simd_eq(v);
            s += is_finite.if_else(|| v, || f64x8::splat(0.0));
            n += is_finite.if_else(|| f64x8::splat(1.0), || f64x8::splat(0.0));
        }
        g.estimator.mean = s / n;
        g.estimator.count = n;
        g.estimator.warm = n.simd_ge(min_samples * f64x8::splat(0.99));
        g
    }
}

trait Estimator: Default + Sized + Send + 'static {
    type Signal: Clone + Send + Sync + 'static;

    fn update(
        pos: usize,
        sz: usize,
        g: Group<Self>,
        ctx: ContextRef,
    ) -> impl std::future::Future<Output = Group<Self>> + Send;
    fn copy_lane(&mut self, dst_lane: usize, src_est: &Self, src_lane: usize);
    fn signals(&self) -> Box<[Self::Signal]>;
}

#[derive(Default)]
struct Inference<E: Default + Estimator> {
    // asset -> (group index, lane)
    index: HashMap<Asset, (usize, usize)>,
    // groups.win.size()
    win_sz: usize,
    // incremented each Inference::advance()
    ptr: usize,
    groups: Vec<Group<E>>,
}

impl<E: Estimator + Default> Inference<E> {
    /// Advances one tick and writes `col[group]` into both halves of every ring.
    /// Expects col to follow the order defined by by_lane().
    fn advance(&mut self, col: &[f64x8]) {
        assert_eq!(col.len(), self.groups.len());

        self.ptr = (self.ptr + 1) % self.win_sz;
        for (g, &v) in self.groups.iter_mut().zip(col) {
            g.win[self.ptr] = v;
            g.win[self.ptr + self.win_sz] = v;
        }
    }

    fn skip(&mut self, steps: u64) {
        for _ in 0..steps.min(self.win_sz as u64) {
            self.ptr = (self.ptr + 1) % self.win_sz;
            for g in self.groups.iter_mut() {
                g.win[self.ptr] = f64x8::splat(f64::NAN);
                g.win[self.ptr + self.win_sz] = f64x8::splat(f64::NAN);
            }
        }
    }

    pub async fn fit(mut self, ctx: ContextRef) -> Self {
        let fits = self
            .groups
            .drain(..)
            .map(|g| E::update(self.ptr, self.win_sz, g, ctx.clone()));
        self.groups = join_all(fits).await;
        self
    }

    pub fn by_lane(&self) -> Vec<[Asset; 8]> {
        let mut ret = vec![[Asset::default(); 8]; self.groups.len()];

        for (a, (g, l)) in self.index.iter() {
            ret[*g][*l] = *a;
        }

        ret
    }

    pub fn new(winsz: usize, assets: &[Asset], infer: impl Into<Option<Self>>) -> Self {
        assert!(winsz > 0, "Inference window size must be >0");

        let infer = infer.into().unwrap_or_default();

        let num_groups = assets.len().div_ceil(8);
        let mut index = HashMap::<Asset, (usize, usize)>::with_capacity(assets.len());
        let mut groups = Vec::<Group<E>>::with_capacity(num_groups);

        for (grp, ch) in assets.chunks(8).enumerate() {
            let mut win = vec![f64x8::splat(f64::NAN); winsz * 2].into_boxed_slice();
            let mut est = E::default();

            for (l, &a) in ch.iter().enumerate() {
                index.insert(a, (grp, l));

                let Some((gg, ll)) = infer.index.get(&a) else {
                    continue;
                };

                // copy over one lane
                let srcgrp = &infer.groups[*gg];
                let srci = infer.ptr + 1..=infer.ptr + infer.win_sz;
                let dsti = 1..=winsz;

                for (dst, src) in dsti.map(|d| d % winsz).rev().zip(srci.rev()) {
                    win[dst].replace(l, srcgrp.win[src].extract(*ll));
                    win[dst + winsz] = win[dst];
                }
                est.copy_lane(l, &srcgrp.estimator, *ll);
            }

            groups.push(Group {
                win,
                estimator: est,
            });
        }

        Inference {
            index,
            win_sz: winsz,
            ptr: 0,
            groups,
        }
    }
}

/// Converts a fractional fee (e.g. `0.0006`) to basis points (`6.0`).
fn fee_bps(fee: Decimal) -> f64 {
    (fee * Decimal::from(10_000)).as_f64()
}

// factor out function from here and implement mean and arma sep. with diff window lengths and clocks

fn derive_windowed<E: Estimator>(
    ctx: ContextRef,
    refit: Duration,
    winsz: usize,
    mut samples: async_broadcast::Receiver<Arc<Sample<Basis>>>,
) -> async_broadcast::Receiver<Arc<Sample<E::Signal>>> {
    let (mut tx, rx) = broadcast(1);

    let scale = ctx.config.analysis.timescale.as_secs() as i64;

    spawn(async move {
        let mut infer: Option<Inference<E>> = Inference::<E>::new(winsz, &[], None).into();
        let mut js = JoinSet::default();
        let mut last_bucket = -1i64;
        let mut last_sample = None;
        let mut fit_at = DateTime::<Utc>::default();

        loop {
            select! {
                biased;

                _ = ctx.cancel.cancelled() => break,

                s = samples.recv_direct(), if infer.is_some() => {
                    let mut inf = infer.take().unwrap();

                    let samples = match s {
                        Ok(s) => s,
                        Err(RecvError::Overflowed(n)) => {
                            infer = inf.into();
                            continue;
                        },
                        Err(RecvError::Closed) => break,
                    };

                    let sample = samples.posted_at.timestamp() / scale;
                    if last_sample.is_some_and(|l| sample <= l) {
                        infer = inf.into();
                        continue;
                    }

                    inf.skip(last_sample.map_or(0, |l| sample - l - 1) as u64);
                    last_sample = sample.into();

                    let have = inf.index.keys().collect::<HashSet<_>>();
                    let want = samples.keys().collect::<HashSet<_>>();

                    if want.difference(&have).next().is_some() {
                        let assets = want.union(&have).copied().copied().collect::<Vec<_>>();
                        inf = Inference::new(winsz, &assets, inf);
                    }

                    let by_lane = inf.by_lane();

                    let mut yv = vec![f64x8::splat(f64::NAN); by_lane.len()];
                    let mut ts = None;

                    for (i, lanes) in by_lane.iter().enumerate() {
                        for (l, &a) in lanes.iter().enumerate() {
                            if a == Asset::default() {
                                continue;
                            }

                            if let Some(b) = samples.get(&a) {
                                yv[i].replace(l, b.basis);
                                ts = ts.unwrap_or(b.observed_at).max(b.observed_at).into();
                            }
                        }
                    }

                    inf.advance(&yv);

                    let bucket = samples.posted_at.timestamp() / refit.as_secs() as i64;
                    if bucket > last_bucket {
                        let posted_at = samples.posted_at;
                        fit_at = posted_at;
                        let ctx = ctx.clone();
                        js.spawn(async move { (posted_at, inf.fit(ctx).await) });
                        last_bucket=bucket;
                    } else {
                        infer = Some(inf);
                    }
                },

                Some(r) = js.join_next() => {
                    let Ok((posted_at, inf)) = r else {
                        error!("infer panicked");

                        infer = Inference::<E>::new(winsz, &[], None).into();

                        // derive_candidates waits for this signal, tell it there is none
                        let none = Sample { posted_at: fit_at, sample: HashMap::new() };
                        tx.set_overflow(!ctx.is_sync.load(Ordering::Relaxed));
                        let _ = tx.broadcast(Arc::new(none)).await;
                        continue;
                    };

                    let by_lane = inf.by_lane();

                    let mut out = HashMap::with_capacity(by_lane.len() * 8);
                    let signals = inf.groups.iter().map(|i| i.estimator.signals()).collect::<Vec<_>>();
                    for (a, (grp, l)) in inf.index.iter() {
                        if *a == Asset::default() {
                            continue;
                        }
                        out.insert(*a, signals[*grp][*l].clone());
                    }

                    tx.set_overflow(!ctx.is_sync.load(Ordering::Relaxed));
                    let _ = tx.broadcast(Arc::new(Sample { posted_at, sample: out })).await;
                    infer = Some(inf);
                }
            }
        }

        js.abort_all();
        js.join_all().await;
    });

    rx
}

/// One asset as seen by selection: its latest basis, the signals it was
/// judged with, whether it passes all filters and its score (basis deviation
/// from the mean net of round-trip cost, in bps; NaN without a mean).
#[derive(Clone)]
struct Candidate {
    basis: Basis,
    arma: Option<ArmaSignal>,
    mean: Option<MeanSignal>,

    is_eligible: bool,
    score: f64,
}

/// Scores every basis sample exactly once, after the signals have caught up
/// with it: the mean is refit on every sample, the ARMA on the first sample of
/// each refit interval.
fn derive_candidates(
    ctx: ContextRef,
    mut arma: async_broadcast::Receiver<Arc<Sample<ArmaSignal>>>,
    mut mean: async_broadcast::Receiver<Arc<Sample<MeanSignal>>>,
    mut samples: async_broadcast::Receiver<Arc<Sample<Basis>>>,
) -> async_broadcast::Receiver<Arc<Sample<Candidate>>> {
    let (mut tx, rx) = broadcast(1);

    spawn(async move {
        let cfg = &ctx.config.selection;
        let refit = ctx.config.analysis.arma_window.refit.as_secs() as i64;
        let bucket = |at: DateTime<Utc>| at.timestamp() / refit;

        let mut last_arma: Option<Arc<Sample<ArmaSignal>>> = None;
        let mut last_mean: Option<Arc<Sample<MeanSignal>>> = None;
        // the basis sample waiting for its signals
        let mut pending: Option<Arc<Sample<Basis>>> = None;

        let mut open = [true; 3];

        loop {
            let at = pending.as_ref().map(|s| s.posted_at);
            let has_arma = at.is_some_and(|at| {
                last_arma
                    .as_ref()
                    .is_some_and(|a| bucket(a.posted_at) == bucket(at))
            });
            let has_mean =
                at.is_some_and(|at| last_mean.as_ref().is_some_and(|m| m.posted_at == at));

            if !(has_arma && has_mean) {
                // end of a replay: nothing left that could complete a sample
                let is_done = match at {
                    None => !open[2],
                    Some(_) => (!has_arma && !open[0]) || (!has_mean && !open[1]),
                };
                if is_done {
                    return;
                }

                // A signal that has caught up is held, its successor belongs to
                // the next sample. Live, a newer sample replaces the pending
                // one; a replay waits instead.
                let is_sync = ctx.is_sync.load(Ordering::Relaxed);
                select! {
                    r = arma.recv_direct(), if open[0] && !has_arma => match r {
                        Ok(a) => last_arma = a.into(),
                        Err(RecvError::Closed) => open[0] = false,
                        Err(RecvError::Overflowed(_)) => {}
                    },
                    r = mean.recv_direct(), if open[1] && !has_mean => match r {
                        Ok(m) => last_mean = m.into(),
                        Err(RecvError::Closed) => open[1] = false,
                        Err(RecvError::Overflowed(_)) => {}
                    },
                    r = samples.recv_direct(), if open[2] && !(is_sync && at.is_some()) => match r {
                        Ok(s) => {
                            if let Some(at) = at {
                                warn!(
                                    "derive_candidates: skipped {at}, outdated signals (arma {}, mean {})",
                                    if has_arma { "ok" } else { "missing" },
                                    if has_mean { "ok" } else { "missing" },
                                );
                            }
                            pending = s.into();
                        }
                        Err(RecvError::Closed) => open[2] = false,
                        Err(RecvError::Overflowed(_)) => {}
                    },
                    _ = ctx.cancel.cancelled() => return,
                }
                continue;
            }

            let (Some(arma), Some(mean), Some(samples)) =
                (last_arma.as_ref(), last_mean.as_ref(), pending.take())
            else {
                continue;
            };

            let mut out = HashMap::with_capacity(samples.len());

            for (a, basis) in samples.iter() {
                let mut is_eligible = true;

                is_eligible &= basis.basis.abs() <= cfg.max_absolute_basis_bps;
                is_eligible &= basis.spot_spread <= cfg.max_spread_bps
                    && basis.fut_spread <= cfg.max_spread_bps;

                let arma = arma.get(a);
                is_eligible &= arma.is_some_and(|arma| {
                    let half_life_ok = arma.half_life.is_some_and(|hl| {
                        hl >= cfg.half_life.min
                            && hl <= ctx.config.effective_max_half_life(arma.samples)
                    });

                    arma.warm
                        && arma.converged
                        && (arma.phi + arma.theta).abs() >= cfg.min_carryover
                        && 0.0 < arma.phi
                        && arma.phi < 1.0
                        && half_life_ok
                });

                let mean = mean.get(a);
                // a pair whose usual basis is out of bounds is broken or in a
                // squeeze, even if the basis is passing through the band now
                is_eligible &= mean.is_some_and(|mean| {
                    mean.warm && mean.mean.abs() <= cfg.max_absolute_basis_bps
                });

                let score = mean.map_or(f64::NAN, |mean| {
                    (basis.basis - mean.mean) - 2.0 * basis.cost
                });
                is_eligible &= score > 0.0;

                out.insert(
                    *a,
                    Candidate {
                        basis: basis.clone(),
                        arma: arma.cloned(),
                        mean: mean.cloned(),
                        is_eligible,
                        score,
                    },
                );
            }

            let out = Sample {
                posted_at: samples.posted_at,
                sample: out,
            };

            tx.set_overflow(!ctx.is_sync.load(Ordering::Relaxed));
            let _ = tx.broadcast(Arc::new(out)).await;
        }
    });

    rx
}

fn sink_events(
    ctx: ContextRef,
    nets: Vec<watch::Receiver<events::Network>>,
    mkts: Vec<watch::Receiver<events::Market>>,
    bbo: Vec<mpsc::Receiver<events::Quote>>,
) -> JoinHandle<Result<()>> {
    fn from_watch<T>(rx: watch::Receiver<T>) -> BoxStream<'static, events::Event>
    where
        T: Clone + Into<events::Event> + Send + Sync + 'static,
    {
        stream::unfold(rx, |mut rx| async move {
            rx.changed().await.ok()?;
            let v = rx.borrow_and_update().clone();
            Some((v.into(), rx))
        })
        .boxed()
    }

    fn from_mpsc<T>(rx: mpsc::Receiver<T>) -> BoxStream<'static, events::Event>
    where
        T: Into<events::Event> + Send + 'static,
    {
        stream::unfold(rx, |mut rx| async move {
            let v = rx.recv().await?;
            Some((v.into(), rx))
        })
        .boxed()
    }

    let mut strms = stream::select_all(
        nets.into_iter()
            .map(from_watch)
            .chain(mkts.into_iter().map(from_watch))
            .chain(bbo.into_iter().map(from_mpsc)),
    );

    spawn(async move {
        let cfg = &ctx.config.record;
        fs::create_dir_all(&cfg.directory).await?;

        let mut flush = time::interval(cfg.flush_interval);
        flush.set_missed_tick_behavior(MissedTickBehavior::Skip);

        let mut buf = Vec::with_capacity(1024 * 64);

        'outer: loop {
            let (fnam, mut fd) = new_file(&cfg.directory).await?;
            let mut written = 0usize;

            debug!("writing to {}", fnam.display());

            loop {
                select! {
                    _ = ctx.cancel.cancelled() => {
                        fd.flush().await?;
                        break 'outer;
                    },

                    _ = flush.tick() => fd.flush().await?,

                    ev = strms.next() => {
                        let Some(ev) = ev else {
                            break;
                        };

                        buf.clear();
                        ev.encode_length_delimited(&mut buf)?;
                        fd.write_all(&buf).await?;
                        written += buf.len();

                        if written >= cfg.max_size {
                            break;
                        }
                    }
                }
            }

            fd.flush().await?;
        }

        Ok(())
    })
}

async fn new_file(directory: &Path) -> Result<(PathBuf, BufWriter<fs::File>)> {
    let ts = Utc::now();

    for seq in 0.. {
        let name = directory.join(format!(
            "events-{}{}.events.pb",
            ts.format("%Y-%m-%dT%H-%M-%S"),
            if seq > 0 {
                format!("-{seq}")
            } else {
                String::default()
            }
        ));

        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&name)
            .await
        {
            Ok(f) => return Ok((name, BufWriter::with_capacity(1024 * 60, f))),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }

    unreachable!()
}

#[derive(Clone)]
struct Basis {
    observed_at: DateTime<Utc>,
    basis: f64,
    cost: f64,
    spot_spread: f64,
    fut_spread: f64,
}

impl Basis {
    /// Basis, spreads and round-trip cost (all in bps) of one spot/futures
    /// book pair. `None` if either mid is not positive.
    fn new(
        spot: &Book,
        fut: &Book,
        spot_fee: Fee,
        fut_fee: Fee,
        spread_capture: f64,
    ) -> Option<Self> {
        let bps = Decimal::from(10_000);
        let two = Decimal::from(2);

        let spot_mid = (spot.bid + spot.ask) / two;
        let fut_mid = (fut.bid + fut.ask) / two;
        if spot_mid <= Decimal::ZERO || fut_mid <= Decimal::ZERO {
            return None;
        }

        let spot_spread = ((spot.ask - spot.bid) / spot_mid * bps).as_f64();
        let fut_spread = ((fut.ask - fut.bid) / fut_mid * bps).as_f64();
        let basis = ((fut_mid - spot_mid) / spot_mid * bps).as_f64();

        // the maker leg prices at mid + spread * (capture - 0.5),
        // so its cost is spread / 2 * (1 - 2 * capture)
        let cost = if spot_spread > fut_spread {
            fut_spread / 2.0 + fee_bps(fut_fee.taker)
                - spot_spread / 2.0 * (1.0 - 2.0 * spread_capture)
                + fee_bps(spot_fee.maker)
        } else {
            spot_spread / 2.0 + fee_bps(spot_fee.taker)
                - fut_spread / 2.0 * (1.0 - 2.0 * spread_capture)
                + fee_bps(fut_fee.maker)
        };

        Some(Basis {
            observed_at: spot.observed_at.max(fut.observed_at),
            basis,
            cost,
            spot_spread,
            fut_spread,
        })
    }
}

struct Sample<T> {
    posted_at: DateTime<Utc>,
    sample: HashMap<Asset, T>,
}

impl<T> Deref for Sample<T> {
    type Target = HashMap<Asset, T>;

    fn deref(&self) -> &Self::Target {
        &self.sample
    }
}

fn derive_basis_samples(
    ctx: ContextRef,
    timescale: Duration,
    mut univ: watch::Receiver<HashMap<Asset, Pair>>,
    mut bbo: watch::Receiver<HashMap<Asset, (Book, Book)>>,
) -> async_broadcast::Receiver<Arc<Sample<Basis>>> {
    let (tx, rx) = broadcast(1);

    // tick on the timescale grid, so the sample stamped `t` holds the books as
    // of `t`, the same as the recorded samples
    let ts = timescale.as_millis() as i64;
    let now = Utc::now().timestamp_millis();
    let next = (now.div_euclid(ts) + 1) * ts;
    let mut clock = time::interval_at(
        Instant::now() + Duration::from_millis((next - now) as u64),
        timescale,
    );
    clock.set_missed_tick_behavior(MissedTickBehavior::Skip);

    spawn(async move {
        let spread_capture = ctx.config.execution.spread_capture;

        loop {
            select! {
                Err(_) = univ.changed() => return,
                Err(_) = bbo.changed() => return,
                _ = ctx.cancel.cancelled() => return,

                _ = clock.tick() => {
                    // the tick fires at (or just after) a boundary, snap to it
                    let now = Utc::now().timestamp_millis();
                    let Some(posted_at) =
                        DateTime::from_timestamp_millis((now + ts / 2).div_euclid(ts) * ts)
                    else {
                        continue;
                    };

                    let basis = {
                        let bbo = bbo.borrow();
                        let univ = univ.borrow();

                        univ.iter()
                            .filter_map(|(a, pair)| {
                                let (spot, fut) = bbo.get(a)?;
                                let (sf, ff) = (pair.spot.fee, pair.futures.fee);
                                Some((*a, Basis::new(spot, fut, sf, ff, spread_capture)?))
                            })
                            .collect::<HashMap<_, _>>()
                    };

                    let _ = tx.broadcast(Arc::new(Sample { posted_at, sample: basis })).await;
                },
            }
        }
    });

    rx
}

async fn convert_events_v1() -> (
    mpsc::Receiver<()>,
    async_broadcast::Receiver<HashMap<Asset, Basis>>,
) {
    unimplemented!()
}

async fn convert(config: Configuration) -> Result<()> {
    let ctx: ContextRef = Context::new(config).into();

    let fd = std::fs::File::open("events/2026-11-12T14:22:02.494+00:00-200020761.events.pb")?;
    let mut rd = std::io::BufReader::new(fd);
    let mut buf = prost::bytes::BytesMut::with_capacity(1 << 16);
    let mut tmp = [0u8; 1 << 16];

    'outer: loop {
        // Keep at least a full delimiter (max 10 bytes) buffered.
        while buf.len() < 10 {
            let n = rd.read(&mut tmp)?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        if buf.is_empty() {
            break;
        }

        let len = prost::decode_length_delimiter(&mut buf)?;

        while buf.len() < len {
            let n = rd.read(&mut tmp)?;
            if n == 0 {
                error!("truncated record");
                break 'outer;
            }
            buf.extend_from_slice(&tmp[..n]);
        }

        match events::v1::Event::decode(buf.split_to(len)) {
            Ok(ev) => match &ev.payload {
                Some(
                    events::v1::event::Payload::Quote(_) | events::v1::event::Payload::Universe(_),
                ) => {
                    debug!("{:?}", ev)
                }
                _ => {}
            },
            Err(err) => {
                error!("decode: {err}");
                break;
            }
        }
    }

    Ok(())
}

async fn record(config: Configuration) -> Result<()> {
    let ctx: ContextRef = Context::new(config).into();

    // trading universe
    let kc = &ctx.config.kucoin;
    let mc = &ctx.config.mexc;

    let kc_net = subscribe_kucoin_network(ctx.clone(), time::interval(kc.networks_poll_interval));
    let mc_net = subscribe_mexc_network(ctx.clone(), time::interval(mc.networks_poll_interval));

    let kc_mkt = subscribe_kucoin_market(ctx.clone(), time::interval(kc.markets_poll_interval));
    let mc_mkt = subscribe_mexc_market(ctx.clone(), time::interval(mc.markets_poll_interval));

    let univ = derive_universe(
        ctx.clone(),
        kc_net.clone(),
        mc_net.clone(),
        kc_mkt.clone(),
        mc_mkt.clone(),
    );

    // market updates
    let kc_bbo = subscribe_kucoin_bbo(ctx.clone(), kc_mkt.clone(), univ.clone());
    let mc_bbo = subscribe_mexc_bbo(ctx.clone(), mc_mkt.clone(), univ.clone());

    let sink = sink_events(
        ctx.clone(),
        vec![kc_net, mc_net],
        vec![kc_mkt, mc_mkt],
        vec![kc_bbo, mc_bbo],
    );

    // Keep the runtime alive so the subscription tasks keep running until
    // interrupted. Downstream stages finalize when `cancel` fires.
    tokio::signal::ctrl_c().await?;
    ctx.cancel.cancel();

    // Drain the sink so the last write and flush complete before the runtime
    // shuts down.
    sink.await??;

    Ok(())
}

fn derive_combined_samples(
    ctx: ContextRef,
    mut history: mpsc::Receiver<Arc<Sample<Basis>>>,
    mut live: async_broadcast::Receiver<Arc<Sample<Basis>>>,
) -> async_broadcast::Receiver<Arc<Sample<Basis>>> {
    let (mut tx, rx) = broadcast(1);
    let (ltx, mut lrx) = mpsc::unbounded_channel();

    // drain live into an unbounded buffer so the sampler never blocks while
    // history is being pushed downstream with backpressure
    let fwd_ctx = ctx.clone();
    spawn(async move {
        loop {
            select! {
                r = live.recv_direct() => match r {
                    Ok(r) => {
                        if ltx.send(r).is_err() {
                            return;
                        }
                    }
                    Err(RecvError::Overflowed(_)) => continue,
                    Err(RecvError::Closed) => return,
                },
                _ = fwd_ctx.cancel.cancelled() => return,
            }
        }
    });

    spawn(async move {
        let Some(first) = lrx.recv().await else {
            return;
        };

        // prefill: every stage downstream applies backpressure
        ctx.is_sync.store(true, Ordering::Relaxed);
        tx.set_overflow(false);
        loop {
            select! {
                h = history.recv() => {
                    let Some(h) = h else { break; };
                    if h.posted_at >= first.posted_at { break; }

                    if tx.broadcast(h).await.is_err() {
                        return;
                    }
                },
                _ = ctx.cancel.cancelled() => return,
            }
        }

        ctx.is_sync.store(false, Ordering::Relaxed);
        tx.set_overflow(true);
        if tx.broadcast(first).await.is_err() {
            return;
        }

        loop {
            select! {
                l = lrx.recv() => {
                    let Some(l) = l else { return };
                    if tx.broadcast(l).await.is_err() {
                        return;
                    }
                },
                _ = ctx.cancel.cancelled() => return,
            }
        }
    });

    rx
}

async fn live(config: Configuration) -> Result<()> {
    let ctx: ContextRef = Context::new(config).into();

    // trading universe
    let kc = &ctx.config.kucoin;
    let mc = &ctx.config.mexc;

    let kc_net = subscribe_kucoin_network(ctx.clone(), time::interval(kc.networks_poll_interval));
    let mc_net = subscribe_mexc_network(ctx.clone(), time::interval(mc.networks_poll_interval));

    let kc_mkt = subscribe_kucoin_market(ctx.clone(), time::interval(kc.markets_poll_interval));
    let mc_mkt = subscribe_mexc_market(ctx.clone(), time::interval(mc.markets_poll_interval));

    let univ = derive_universe(ctx.clone(), kc_net, mc_net, kc_mkt.clone(), mc_mkt.clone());

    // market updates
    let kc_bbo = subscribe_kucoin_bbo(ctx.clone(), kc_mkt, univ.clone());
    let mc_bbo = subscribe_mexc_bbo(ctx.clone(), mc_mkt, univ.clone());

    let bbo = derive_book(ctx.clone(), kc_bbo, mc_bbo);

    // core data
    let cfg = &ctx.config.analysis;

    let live = derive_basis_samples(ctx.clone(), cfg.timescale, univ.clone(), bbo.clone());
    let history = load_parquet_samples(
        ctx.clone(),
        "pq/",
        cfg.timescale,
        cfg.arma_window.max.max(cfg.mean_window),
        None,
        None,
    );
    let samples = derive_combined_samples(ctx.clone(), history, live);

    let candidates = analysis(ctx.clone(), samples);
    drain_candidates(candidates);

    tokio::signal::ctrl_c().await?;
    ctx.cancel.cancel();

    Ok(())
}

async fn test(dir: Option<PathBuf>, config: Configuration) -> Result<()> {
    let dir = dir.unwrap_or_else(|| config.record.directory.clone());
    let ctx: ContextRef = Context::new(config).into();
    let cfg = &ctx.config.analysis;

    let mut history = load_parquet_samples(
        ctx.clone(),
        dir,
        cfg.timescale,
        None,
        ctx.config.test.spot_fee(),
        ctx.config.test.future_fee(),
    );

    // replay only: every stage applies backpressure, nothing is dropped
    ctx.is_sync.store(true, Ordering::Relaxed);
    let (mut tx, samples) = broadcast(1);
    tx.set_overflow(false);
    spawn(async move {
        while let Some(s) = history.recv().await {
            if tx.broadcast(s).await.is_err() {
                return;
            }
        }
    });

    let mut candidates = analysis(ctx.clone(), samples);
    let max_open = ctx.config.risk.max_open_positions;
    let holding = ctx.config.risk.holding_period;

    // long spot, short futures: earns the fall in basis, pays cost both ways
    let profit = |entry: &Basis, exit: &Basis| entry.basis - exit.basis - entry.cost - exit.cost;

    let mut open = HashMap::<Asset, (DateTime<Utc>, Basis)>::default();
    let mut last: Option<Arc<Sample<Candidate>>> = None;
    let mut pnl = 0.0;
    let mut closed = 0;
    let mut wins = 0;

    loop {
        // each candidate carries the basis it was scored with
        let candidates = select! {
            c = candidates.recv_direct() => match c {
                Ok(c) => c,
                Err(RecvError::Overflowed(_)) => continue,
                Err(RecvError::Closed) => break,
            },
            r = tokio::signal::ctrl_c() => {
                r?;
                break;
            }
        };

        let now = candidates.posted_at;

        // exit after the holding period, whatever the basis has done. Over a
        // gap in the data that is the first sample after it.
        open.retain(|a, (at, entry)| {
            if (now - *at).to_std().is_ok_and(|held| held < holding) {
                return true;
            }
            let Some(c) = candidates.get(a) else {
                warn!("close position: no price data for {a}");
                return true;
            };
            let p = profit(entry, &c.basis);

            info!("{now}: close {a} with {p:.1} bps, opened {at}");
            pnl += p;
            closed += 1;
            wins += (p > 0.0) as usize;
            false
        });

        // enter the top candidates, only on the holding period grid. An asset
        // that was just closed is a new trade and pays its cost again.
        if now.timestamp() % holding.as_secs() as i64 == 0 {
            let mut want = candidates
                .iter()
                .filter(|(a, c)| c.is_eligible && !open.contains_key(*a))
                .collect::<Vec<_>>();
            want.sort_by(|(_, x), (_, y)| y.score.total_cmp(&x.score));
            // positions that could not be closed still take up a slot
            want.truncate(max_open.saturating_sub(open.len()));

            for (a, c) in want {
                info!(
                    "{now}: open {a} at {:.1} bps, score {:.1}",
                    c.basis.basis, c.score
                );
                open.insert(*a, (now, c.basis.clone()));
            }
        }

        last = Some(candidates);
    }

    let unrealized = last.map_or(0.0, |l| {
        open.iter()
            .filter_map(|(a, (_, e))| Some(profit(e, &l.get(a)?.basis)))
            .sum::<f64>()
    });
    info!(
        "backtest: {closed} closed with {pnl:.1} bps ({:.1} bps per trade, {wins} wins), {} open with {unrealized:.1} bps",
        pnl / closed.max(1) as f64,
        open.len()
    );

    ctx.cancel.cancel();

    Ok(())
}

// placeholder consumer until the order FSM exists: during prefill
// derive_candidates blocks on a full channel otherwise
fn drain_candidates(
    mut candidates: async_broadcast::Receiver<Arc<Sample<Candidate>>>,
) -> JoinHandle<()> {
    spawn(async move {
        while let Ok(c) = candidates.recv_direct().await {
            // by score descending, NaN scores last
            let mut all = c.iter().collect::<Vec<_>>();
            all.sort_by(|(_, x), (_, y)| {
                x.score
                    .is_nan()
                    .cmp(&y.score.is_nan())
                    .then(y.score.total_cmp(&x.score))
            });

            let list = |is_eligible: bool| {
                all.iter()
                    .filter(|(_, c)| c.is_eligible == is_eligible)
                    .map(|(a, c)| format!("{a}:{:.1}", c.score))
                    .collect::<Vec<_>>()
            };
            let (eligible, rejected) = (list(true), list(false));

            info!(
                "eligible at {}: {}/{}: {}",
                c.posted_at,
                eligible.len(),
                all.len(),
                eligible.join(" ")
            );
            debug!(
                "not eligible at {}: {}/{}: {}",
                c.posted_at,
                rejected.len(),
                all.len(),
                rejected.join(" ")
            );
        }
    })
}

fn analysis(
    ctx: ContextRef,
    samples: async_broadcast::Receiver<Arc<Sample<Basis>>>,
) -> async_broadcast::Receiver<Arc<Sample<Candidate>>> {
    let cfg = &ctx.config.analysis;
    // signal derivation
    let dev = derive_windowed::<ArmaEstimator>(
        ctx.clone(),
        cfg.arma_window.refit,
        (cfg.arma_window.max.as_secs() / cfg.timescale.as_secs()) as usize,
        samples.clone(),
    );
    let avg = derive_windowed::<MeanEstimator>(
        ctx.clone(),
        cfg.timescale,
        (cfg.mean_window.as_secs() / cfg.timescale.as_secs()) as usize,
        samples.clone(),
    );

    // kucoin, mexc
    derive_candidates(ctx.clone(), dev, avg, samples)
}
/*
let kc_exec: mpsc::Receiver<Event> = subscribe_kucoin_execution(tickers, cancel);
let mc_exec: mpsc::Receiver<Event> = subscribe_mexc_execution(tickers, cancel);

let order_clock = clock(StdDuration::from_millis(500));
// kucoin, mexc
let orders: watch::Receiver<HashMap<Pair, (Vec<Order>, Vec<Order>)>> =
    derive_orders(kc_exec, mc_exec, order_clock);
*/

/*

let (kucoin, mexc): (mpsc::Receiver<Command>, mpsc::Receiver<Command>) =
    derive_commands(target, orders);

send_kucoin_commands(kucoin);
send_mexc_commands(kucoin);

let updates = derive_frontend_updates(bbo, basis, target, orders);

send_updates(updates);

// An empty source that is closed when Ctrl-C is received. Ending it
// finalizes every downstream stage, so `live` can return.
let strm = stream::pending().take_until(tokio::signal::ctrl_c());
let strm = subscribe_exchange_state(exchange_update, strm);
let strm = filter_pairs(strm);
let strm = subscribe_bbo(strm);
let strm = aggregate_quotes(timescale, strm);
let strm = basis(strm);
let strm = arma::<2, _>(timescale, strm);
let strm = filter_signals(200.0, strm);
let strm = simulate(holding, strm);
let (strm, app) = serve(strm.boxed_local());
let strm = persist("events/", 10_000_000, strm);

let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await?;
let j = tokio::spawn(async move {
    if let Err(e) = axum::serve(listener, app).await {
        error!("serve failed: {e}");
    }
});

let mut strm = pin!(strm);
let mut clock = tokio::time::interval(StdDuration::from_secs(1));
let mut events = 0;
loop {
    select! {
        _ = clock.tick() => {
            println!("{events} events/s");
            events = 0;
        }

        ev = strm.next() => {
            match ev {
                Some(Ok(_)) => events += 1,
                Some(Err(err)) => error!("stream error: {err}"),
                None => {
                    info!("interrupted, streams finalized");
                    break;
                }
            }
        }
    }
}

j.abort();*/

// Keep the runtime alive so the subscription tasks keep running until
// interrupted. Downstream stages finalize when `cancel` fires.

fn mkid() -> String {
    static ID: AtomicU64 = AtomicU64::new(1);
    ID.fetch_add(1, Ordering::Relaxed).to_string()
}
/*
fn subscribe_exchange_state<S>(interval: StdDuration, strm: S) -> impl Stream<Item = Result<Event>>
where
    S: Stream<Item = Result<Event>>,
{
    try_stream! {
        let mut strm = pin!(strm);
        let mut clock = tokio::time::interval(interval);
        let mut fail: Option<anyhow::Error> = None;

        loop {
            select!{
                ev = strm.next() => {
                    match ev {
                        Some(Ok(ev)) => yield ev,
                        Some(Err(e)) => fail = Some(e),
                        None => break,
                    }
                }

                _ = clock.tick() => {
                    let joined = try_join!(
                        kucoin_exchange_state(),
                        mexc_exchange_state(),
                        kucoin_withdrawl_state(),
                        mexc_withdrawl_state(),
                    );
                    let Ok((
                        kucoin_assets,
                        (mexc_assets, mexc_rate_limit),
                        kucoin_withdrawals,
                        mexc_withdrawals,
                    )) = joined else {
                        error!("exchange state failed");
                        continue;
                    };

                    let mut withdrawals = HashMap::<String, WithdrawalsState>::default();
                    for w in kucoin_withdrawals.into_iter().chain(mexc_withdrawals) {
                        let state = WithdrawalsState::try_from(w.state)
                            .unwrap_or(WithdrawalsState::Unspecified);
                        withdrawals
                            .entry(w.pair)
                            .and_modify(|s| *s = s.join(&state))
                            .or_insert(state);
                    }

                    let kucoin_mkt = Market{
                        exchange: "kucoin".to_string(),
                        kind: Kind::Future.to_str().to_string(),
                        messages_per_second: 10,
                        subscriptions_per_connection: 25,
                        assets: kucoin_assets,
                    };
                    let mexc_mkt = Market{
                        exchange: "mexc".to_string(),
                        kind: Kind::Spot.to_str().to_string(),
                        messages_per_second: mexc_rate_limit,
                        subscriptions_per_connection: 30,
                        assets: mexc_assets,
                    };

                    yield Event{
                        id: mkid(),
                        timestamp: Timestamp::now().unwrap_or_default().ms(),
                        payload: Some(Payload::Universe(Universe{
                            markets: vec![kucoin_mkt, mexc_mkt],
                            withdrawals: withdrawals
                                .into_iter()
                                .map(|(pair, state)| Withdrawals { pair, state: state as i32 })
                                .collect(),
                        })),
                    };
                }
            }

            if let Some(e) = fail.take() {
                Err(e)?;
            }
        }
    }
}

fn subscribe_bbo<S>(strm: S) -> impl Stream<Item = Result<Event>>
where
    S: Stream<Item = Result<Event>>,
{
    try_stream! {
        let mut strm = pin!(strm);
        // exchange -> (current pairs, cancel token for its bbo streams)
        let mut subs = HashMap::<String, (HashSet<Pair>, CancellationToken)>::default();
        let mut bbos = SelectAll::<BoxStream<'static, Result<Event>>>::new();
        let mut fail: Option<anyhow::Error> = None;

        loop {
            select!{
                ev = strm.next() => {
                    match ev {
                        Some(Ok(ev)) => {
                            if let Some(Payload::Universe(u)) = &ev.payload {
                                for m in &u.markets {
                                    let new: HashSet<Pair> = m
                                        .assets
                                        .iter()
                                        .map(|a| Pair(a.pair.clone().into()))
                                        .collect();
                                    let changed = subs
                                        .get(&m.exchange)
                                        .map(|(p, _)| p != &new)
                                        .unwrap_or(true);

                                    if changed {
                                        if let Some((_, c)) = subs.remove(&m.exchange) {
                                            c.cancel();
                                        }

                                        let cancel = CancellationToken::new();
                                        let per_conn = m.subscriptions_per_connection.max(1) as usize;
                                        for chunk in m.assets.chunks(per_conn) {
                                            let tickers = chunk
                                                .iter()
                                                .map(|a| {
                                                    (
                                                        Pair(a.pair.clone().into()),
                                                        Instrument(a.instrument.clone().into()),
                                                    )
                                                })
                                                .collect::<Vec<_>>();

                                            let s: BoxStream<'static, Result<Event>> = match m.exchange.as_str() {
                                                "kucoin" => subscribe_kucoin_bbo(tickers, cancel.clone()).boxed(),
                                                "mexc" => subscribe_mexc_bbo(tickers, m.messages_per_second, cancel.clone()).boxed(),
                                                other => panic!("unknown exchange {other}"),
                                            };
                                            bbos.push(s);
                                        }

                                        info!(
                                            "subscribed to {} {} symbols across {} connections",
                                            new.len(),
                                            m.exchange,
                                            bbos.len(),
                                        );
                                        subs.insert(m.exchange.clone(), (new, cancel));
                                    }
                                }
                            }
                            yield ev;
                        }
                        Some(Err(e)) => fail = Some(e),
                        None => break,
                    }
                }

                Some(q) = bbos.next() => {
                    match q {
                        Ok(q) => yield q,
                        Err(e) => fail = Some(e),
                    }
                }
            }

            if let Some(e) = fail.take() {
                Err(e)?;
            }
        }
    }
}

fn persist<S>(
    base: impl Into<String>,
    batch_size: usize,
    strm: S,
) -> impl Stream<Item = Result<Event>>
where
    S: Stream<Item = Result<Event>>,
{
    let base = base.into();

    try_stream! {
        let mut strm = pin!(strm);

        let mut fname = String::new();
        let mut raw = Vec::<u8>::default();
        let mut batch = 0usize;

        let flush = |fname: &str, raw: &mut Vec<u8>| -> Result<()> {
            if let Some(dir) = Path::new(fname).parent() {
                if !dir.as_os_str().is_empty() {
                    fs::create_dir_all(dir)?;
                }
            }
            let mut file = File::create(fname)?;
            file.write_all(raw)?;
            raw.clear();
            info!("{fname} written");
            Ok(())
        };

        while let Some(ev) = strm.next().await {
            let ev = ev?;

            // name the file after the first event of the batch
            if batch == 0 {
                let ts = DateTime::from_timestamp_millis(ev.timestamp as i64)
                    .map(|d| d.to_rfc3339())
                    .unwrap_or_default();
                fname = format!("{base}{ts}-{}.events.pb", mkid());
            }

            ev.encode_length_delimited(&mut raw)?;
            batch += 1;

            if batch >= batch_size {
                flush(&fname, &mut raw)?;
                batch = 0;
            }

            yield ev;
        }

        if batch > 0 {
            flush(&fname, &mut raw)?;
        }
    }
}

/*
fn quotes() -> impl Stream<Item = Result<Quote>> {
    // mexc silently drops every subscription beyond 30 channels on one connection
    let mexc_subscriptions_count = 30;
    let kucoin_subscriptions_count = 25;
    let poll_interval = StdDuration::from_secs(3600);

    stream! {
        let mut pairs = HashSet::<Pair>::default();
        let mut strms: Vec<BoxStream<'static, Quote>> = Vec::new();

        loop {
            let (Ok((mut mexc, rate_limit)), Ok(mut kucoin)) = join!(mexc_exchange_state(), kucoin_exchange_state()) else {
                error!("symbol update failed");
                sleep(poll_interval).await;
                continue;
            };

            // pairs listed on both venues
            let common: Vec<Pair> = mexc
                .keys()
                .filter(|p| kucoin.contains_key(*p))
                .cloned()
                .collect();
            let s = common.iter().cloned().collect::<HashSet<_>>();
            if strms.is_empty() || pairs != s {
                pairs = s;
                strms = common
                    .chunks(mexc_subscriptions_count)
                    .map(|chunk| {
                        let tickers = chunk.iter().map(|p| (p.clone(), mexc.remove(p).unwrap())).collect::<Vec<_>>();
                        subscribe_mexc_bbo(tickers, rate_limit, CancellationToken::new()).boxed()
                    })
                    .chain(
                        common
                        .chunks(kucoin_subscriptions_count)
                        .map(|chunk| {
                            let tickers = chunk.iter().map(|p| (p.clone(), kucoin.remove(p).unwrap())).collect::<Vec<_>>();
                            subscribe_kucoin_bbo(tickers, CancellationToken::new()).boxed()
                        })
                    )
                    .collect();
            }

            info!(
                "subscribe to {} pairs over {} connections",
                pairs.len(),
                strms.len()
            );

            let mut quotes = select_all(strms.iter_mut());
            let deadline = sleep(poll_interval);
            tokio::pin!(deadline);
            loop {
                select!{
                    _ = &mut deadline => break,
                    q = quotes.next() => {
                        if let Some(q) = q {
                            yield Ok(q);
                        }
                    }
                }
            }
        }
    }
}

fn resample<S>(interval: StdDuration, strm: S) -> impl Stream<Item = Result<Quote>>
where
    S: Stream<Item = Result<Quote>>,
{
    try_stream! {
        let mut strm = pin!(strm);
        let mut quotes = HashMap::<Instrument, Quote>::default();

        loop {
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
            let phase = StdDuration::from_nanos((now.as_nanos() % interval.as_nanos()) as u64);
            let delay = interval - phase;
            let next = Timestamp((now + delay).as_millis() as u64);
            let mut fail = None;

            select!{
                _ = sleep(delay) => {
                    for (_, q) in quotes.iter() {
                        let mut q = q.clone();
                        q.observed_at = next;
                        q.received_at = Timestamp::now().unwrap();
                        q.is_aggregation =true;
                        yield q;
                    }
                }

                q = strm.next() => {
                    match q {
                        Some(Ok(q)) => {
                            quotes.insert(q.instrument.clone(), q.clone());
                            yield q;
                        }
                        Some(Err(e)) => fail = Some(e),
                        None => {}
                    }
                }
            }

            if let Some(e) = fail {
                Err(e)?;
            }
        }
    }
}

*/
/*
async fn history(spot: PathBuf, futures: PathBuf) -> Result<()> {
    let strm = simulate(arma(basis(join_causality(
        from_parquet("mexc", Kind::Spot, Duration::parse("10m"), spot)?,
        from_parquet("kucoin", Kind::Future, Duration::parse("10m"), futures)?,
    ))));
    let mut strm = pin!(strm);

    let mut pnl_bps = 0.0;
    let mut book = HashMap::<Pair, f64>::default();
    while let Some(ev) = strm.next().await {
        let ev = ev?;
        let ts = match ev {
            Position::Open {
                created_at,
                pair,
                basis,
                cost,
                ..
            } => {
                println!("[{}] open position on {}", created_at, pair.0);
                book.insert(pair, basis - cost);
                created_at
            }
            Position::Update { created_at, .. } => created_at,
            Position::Close {
                created_at,
                pair,
                entry_basis,
                basis,
                ..
            } => {
                book.remove(&pair);
                pnl_bps += entry_basis - basis;
                println!("[{}] close position on {}", created_at, pair.0);
                created_at
            }
        };
        println!(
            "[{}] PnL {:.2}% ({:.2}% unrealized)",
            ts,
            pnl_bps / 10e4,
            book.values().sum::<f64>() / 10e4
        );
    }

    Ok(())
}

fn join_causality<S>(strm1: S, strm2: S) -> impl Stream<Item = Result<Quote>>
where
    S: Stream<Item = Result<Quote>>,
{
    try_stream! {
        let mut s1 = pin!(strm1);
        let mut s2 = pin!(strm2);

        let mut left = s1.next().await;
        let mut right = s2.next().await;

        loop {
            let take_left = match (&left, &right) {
                (Some(Ok(l)), Some(Ok(r))) => l.observed_at <= r.observed_at,
                (Some(_), _) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };

            if take_left {
                yield left.take().unwrap()?;
                left = s1.next().await;
            } else {
                yield right.take().unwrap()?;
                right = s2.next().await;
            }
        }
    }
}

fn from_parquet(
    venue: impl AsRef<str>,
    kind: Kind,
    every: Duration,
    path: impl AsRef<std::path::Path>,
) -> Result<impl Stream<Item = Result<Quote>>> {
    // Fallible setup happens eagerly so scan errors surface as a normal Err.
    let path = path.as_ref().to_string_lossy().into_owned();
    let lf = LazyFrame::scan_parquet(PlRefPath::from(path.as_str()), ScanArgsParquet::default())?;
    let strm = try_stream! {
    let venue = venue.as_ref().to_lowercase();
    let agg = lf
        .sort(["ts"], SortMultipleOptions::default())
        .filter(col("ts").dt().year().gt_eq(lit(2026)))
        .group_by_dynamic(
            col("ts"),
            [col("symbol")],
            DynamicGroupOptions {
                every,
                period: every,
                offset: Duration::parse("0s"),
                label: Label::Right,
                closed_window: ClosedWindow::Left,
                start_by: StartBy::WindowBound,
                include_boundaries: false,
                ..Default::default()
            },
        )
        // bug in the python script
        .agg([
            col("bid_price").last().alias("ask"),
            col("bid_qty").last().alias("ask_qty"),
            col("ask_price").last().alias("bid"),
            col("ask_qty").last().alias("bid_qty"),
         ])
        .with_columns([((col("bid") + col("ask")) / lit(2.0)).alias("mid"), ]) ;

    let grid = agg
        .clone()
        .select([col("symbol").unique()])
        .cross_join(
            agg
            .clone()
            .select([
                datetime_range(
                    Some(col("ts").min()),
                    Some(col("ts").max()),
                    Some(every),
                    None,
                    ClosedWindow::Both,
                    None,
                    None,
                )?.alias("ts")
            ]),
            None);

    let keys = [col("symbol"), col("ts")];
    let mut bi = grid
        .join(agg, keys.clone(), keys, JoinArgs::new(JoinType::Left))
        .sort(["symbol", "ts"], SortMultipleOptions::default())
        .with_columns([
            col("ask").fill_null_with_strategy(FillNullStrategy::Forward(None)).over([col("symbol")])?,
            col("ask_qty").fill_null_with_strategy(FillNullStrategy::Forward(None)).over([col("symbol")])?,
            col("bid").fill_null_with_strategy(FillNullStrategy::Forward(None)).over([col("symbol")])?,
            col("bid_qty").fill_null_with_strategy(FillNullStrategy::Forward(None)).over([col("symbol")])?,
        ])
        .filter(col("ask").is_not_null())
        .sort(["ts", "symbol"], SortMultipleOptions::default())
        .collect_batches(Engine::Auto, true, None, true)?;

        while let Some(b) = bi.next() {
            let b = b?;

            let now = Timestamp::now()?;
            let symbol = b.column("symbol")?.str()?;
            let ts = b.column("ts")?.datetime()?;

            let bid = b.column("bid")?.f64()?;
            let bid_qty = b.column("bid_qty")?.i64()?;
            let ask = b.column("ask")?.f64()?;
            let ask_qty = b.column("ask_qty")?.i64()?;

            // normalize the physical timestamp to ms
            let to_ms = match ts.time_unit() {
                TimeUnit::Milliseconds => 1,
                TimeUnit::Microseconds => 1_000,
                TimeUnit::Nanoseconds => 1_000_000,
            };

            let i = symbol
                .iter()
                .zip(ts.physical().iter())
                .zip(bid.iter())
                .zip(bid_qty.iter())
                .zip(ask.iter())
                .zip(ask_qty.iter());

            for (((((sym, ts), bid), bid_qty), ask), ask_qty) in i {
                let sym = sym.ok_or(anyhow!("missing symbol col"))?;
                let ts = ts.ok_or(anyhow!("missing ts col"))?;

                // drop sentinel rows: src_ts epoch-zero leaks into ts as 1970
                // dates and would create absurd multi-year "gaps"
                if ts <= 0 || (ts as u64) / to_ms < 1_000_000_000_000 {
                    continue;
                }
                let bid = bid.ok_or(anyhow!("missing bid col"))?;
                let bid_qty = bid_qty.ok_or(anyhow!("missing bid_qty col"))?.max(0) as u64;
                let ask = ask.ok_or(anyhow!("missing ask col"))?;
                let ask_qty = ask_qty.ok_or(anyhow!("missing ask_qty col"))?.max(0) as u64;

                let (instrument, pair) = instrument_and_pair(&venue,kind,sym,sym);

                yield Quote {
                    is_aggregation: false,
                    instrument,
                    pair,
                    received_at: now,
                    observed_at: Timestamp((ts as u64) / to_ms),
                    bid,
                    ask,
                    bid_qty,
                    ask_qty,
                };
            }
        }
    };

    Ok(strm)
}

*/
fn aggregate_quotes<S>(interval: StdDuration, strm: S) -> impl Stream<Item = Result<Event>>
where
    S: Stream<Item = Result<Event>>,
{
    try_stream! {
        let mut strm = pin!(strm);
        // instrument -> most recent live (non-aggregated) quote event
        let mut quotes = HashMap::<String, Event>::default();

        loop {
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
            let phase = StdDuration::from_nanos((now.as_nanos() % interval.as_nanos()) as u64);
            let delay = interval - phase;
            let next = Timestamp((now + delay).as_millis() as u64);
            let mut fail = None;

            select!{
                _ = tokio::time::sleep(delay) => {
                    for (_, q) in quotes.iter() {
                        let mut q = q.clone();
                        q.id = mkid();
                        q.timestamp = Timestamp::now().unwrap_or_default().ms();
                        if let Some(Payload::Quote(pq)) = q.payload.as_mut() {
                            pq.observed_at = next.ms();
                            pq.is_aggregation = true;
                        }
                        yield q;
                    }
                }

                ev = strm.next() => {
                    match ev {
                        Some(Ok(ev)) => {
                            if let Some(Payload::Quote(pq)) = &ev.payload {
                                if !pq.is_aggregation {
                                    quotes.insert(pq.instrument.clone(), ev.clone());
                                }
                            }
                            yield ev;
                        }
                        Some(Err(e)) => fail = Some(e),
                        None => break,
                    }
                }
            }

            if let Some(e) = fail {
                Err(e)?;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Row {
    pub ts: Timestamp,
    pub spot_bid: f64,
    pub spot_ask: f64,
    pub fut_bid: f64,
    pub fut_ask: f64,

    // derived
    pub spot_mid: f64,
    pub fut_mid: f64,

    // bps
    pub spot_spread: f64,
    pub fut_spread: f64,

    // rel to spot
    pub basis: f64,

    // bps
    pub cost: f64,
}

impl Default for Row {
    fn default() -> Self {
        Self {
            ts: Default::default(),
            basis: f64::NAN,
            spot_bid: f64::NAN,
            spot_ask: f64::NAN,
            fut_bid: f64::NAN,
            fut_ask: f64::NAN,
            spot_mid: f64::NAN,
            fut_mid: f64::NAN,
            spot_spread: f64::NAN,
            fut_spread: f64::NAN,
            cost: f64::NAN,
        }
    }
}

/*
#[derive(Debug, Clone, Serialize)]
struct Basis {
    pub is_aggregation: bool,
    // latest input bar's closing ts
    pub observed_at: Timestamp,
    // inference ts
    pub created_at: Timestamp,
    pub pair: Pair,
    pub basis: f64,
    pub cost: f64,

    pub spot_bid: f64,
    pub spot_ask: f64,
    pub spot_mid: f64,
    pub spot_spread: f64,

    pub fut_bid: f64,
    pub fut_ask: f64,
    pub fut_mid: f64,
    pub fut_spread: f64,
}
*/

fn basis<S>(strm: S) -> impl Stream<Item = Result<Event>>
where
    S: Stream<Item = Result<Event>>,
{
    let half_spread_capture = 0.0;
    let fut_taker_bps = 6.0;
    let fut_maker_bps = 2.0;
    let spot_taker_bps = 0.0;
    let spot_maker_bps = 0.0;

    try_stream! {
        let mut live = HashMap::<Pair, Row>::default();
        let mut agg = HashMap::<Pair, Row>::default();
        let mut strm = pin!(strm);

        while let Some(r) = strm.next().await {
            let ev = r?;

            let Some(Payload::Quote(q)) = &ev.payload else {
                yield ev;
                continue
            };

            let pair = Pair(q.pair.clone().into());
            let observed_at = Timestamp(q.observed_at);

            let rows = if q.is_aggregation { &mut agg } else { &mut live };
            let row = rows.entry(pair.clone()).or_insert_with(Row::default);
            let ts = observed_at.masked_min();

            if row.ts > ts && q.is_aggregation {
                warn!("stale aggregation recv {:?}", q);
            }

            row.ts = ts;

            match Instrument(q.instrument.clone().into()).kind() {
                Kind::Spot => {
                    row.spot_bid = q.bid;
                    row.spot_ask = q.ask;
                }
                Kind::Future => {
                    row.fut_bid = q.bid;
                    row.fut_ask = q.ask;
                }
            }

            row.spot_mid = (row.spot_bid + row.spot_ask) / 2.0;
            row.spot_spread = (row.spot_ask - row.spot_bid) / row.spot_mid * 1e4;

            row.fut_mid = (row.fut_bid + row.fut_ask) / 2.0;
            row.fut_spread = (row.fut_ask - row.fut_bid) / row.fut_mid * 1e4;

            row.basis = (row.fut_mid - row.spot_mid) / row.spot_mid * 1e4;

            if row.spot_spread > row.fut_spread {
                row.cost = row.fut_spread / 2.0 + fut_taker_bps
                    - row.spot_spread / 2.0 * half_spread_capture
                    + spot_maker_bps;
            } else {
                row.cost = row.spot_spread / 2.0 + spot_taker_bps
                    - row.fut_spread / 2.0 * half_spread_capture
                    + fut_maker_bps;
            }

            yield Event{
                id: mkid(),
                timestamp: Timestamp::now().unwrap_or_default().ms(),
                payload: Some(Payload::Basis(Basis{
                    is_aggregation: q.is_aggregation,
                    withdrawals_suspended: false,
                    observed_at: row.ts.ms(),
                    pair: pair.to_string(),
                    basis: row.basis,
                    cost: row.cost,
                    spot_bid: row.spot_bid,
                    spot_ask: row.spot_ask,
                    spot_mid: row.spot_mid,
                    spot_spread: row.spot_spread,
                    fut_bid: row.fut_bid,
                    fut_ask: row.fut_ask,
                    fut_mid: row.fut_mid,
                    fut_spread: row.fut_spread,
                })),
            };
        }
    }
}

/*
#[derive(Debug, Clone, Serialize)]
struct Signal {
    // latest input bar's closing ts
    pub observed_at: Timestamp,
    // inference ts
    pub created_at: Timestamp,
    pub pair: Pair,
    pub deviation: f64,
    pub cost: f64,
    pub basis: f64,
}
*/

#[derive(Clone)]
struct InferenceAux {
    pub observed_at: Timestamp,
    pub pair: Pair,
    // basis net of round-trip cost, the series the ARMA is fitted on
    pub basis: f64,
    pub cost: f64,
}

fn arma<const W: usize, S>(interval: StdDuration, strm: S) -> impl Stream<Item = Result<Event>>
where
    S: Stream<Item = Result<Event>>,
{
    let max_iter = 100;
    let lambda = 10e-3;
    let delta_bic_threshold = 1.0;
    let bar_ms = interval.as_millis() as u64;

    // pairs co-fitted in a single SIMD ARMA call
    const LANES: usize = 8;

    try_stream! {
        // per-pair rolling window of basis minus two times entry cost (assumes entry = exit cost)
        let mut y = HashMap::<Pair, Box<[f64; W]>>::default();
        // last fitted ARMA params, used to warm-start the next window
        let mut phi = HashMap::<Pair, f64>::default();
        let mut theta = HashMap::<Pair, f64>::default();
        let mut aux = HashMap::<Pair, InferenceAux>::default();

        let mut ts: Option<Timestamp> = None;

        let mut res_strm = FuturesUnordered::new();
        let mut b_strm = pin!(strm);

        let sem = Arc::new(Semaphore::new(
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2),
        ));

        // tokio::select! evaluates each handler as plain code inside the
        // generated async block, so `?` cannot be used there; stash the error
        // and propagate it after the select.
        let mut fail: Option<anyhow::Error> = None;

        loop {
            select!{
                Some(r) = b_strm.next() => {
                    match r {
                        Err(e) => fail = Some(e),
                        Ok(ev) => {
                            if let Some(Payload::Basis(b)) = &ev.payload {
                                if !b.is_aggregation {
                                    yield ev;
                                    continue;
                                }

                                let bar = Timestamp(b.observed_at);

                                match ts {
                                    None => ts = Some(bar),
                                    Some(prev) if bar < prev => warn!("late quote: {:?}", b),
                                    Some(prev) if bar > prev => {
                                        let win = ((prev.ms() / bar_ms) % W as u64) as usize;
                                        let entries: Vec<(&Pair, &Box<[f64; W]>)> = y
                                            .iter()
                                            .filter(|(_, yw)| yw.iter().cloned().all(f64::is_finite))
                                            .collect();

                                        for chunk in entries.chunks(LANES) {
                                            // oldest -> newest for the window ending at `ts`
                                            let yv = (0..W)
                                                .map(|k| {
                                                    let idx = (win + 1 + k) % W;
                                                    f64x8::from(from_fn(|l| {
                                                        chunk
                                                            .get(l)
                                                            .map(|(_, yw)| yw[idx])
                                                            .unwrap_or(f64::NAN)
                                                    }))
                                                })
                                                .collect::<Vec<_>>();
                                            let mut phiv = [f64x8::from(from_fn(|l| {
                                                chunk
                                                    .get(l)
                                                    .and_then(|(p, _)| phi.get(*p).copied())
                                                    .filter(|v| v.is_finite())
                                                    .unwrap_or(0.0)
                                            }))];
                                            let mut thetav = [f64x8::from(from_fn(|l| {
                                                chunk
                                                    .get(l)
                                                    .and_then(|(p, _)| theta.get(*p).copied())
                                                    .filter(|v| v.is_finite())
                                                    .unwrap_or(0.0)
                                            }))];
                                            let auxv: Box<[Option<InferenceAux>]> = (0..LANES)
                                                .map(|l| {
                                                    chunk
                                                        .get(l)
                                                        .and_then(|(p, _)| aux.get(*p))
                                                        .cloned()
                                                })
                                                .collect();

                                            info!("flush ARMA buffer");
                                            let permit = sem
                                                .clone()
                                                .acquire_owned()
                                                .await
                                                .expect("semaphore not closed");
                                            res_strm.push(spawn_blocking(move || {
                                                let _permit = permit;
                                                fast_arma::arma::<f64x8, 1, 1>(
                                                    &yv,
                                                    &mut phiv,
                                                    &mut thetav,
                                                    lambda,
                                                    max_iter,
                                                )
                                                .map(|fit| (auxv, fit, phiv, thetav))
                                            }));
                                        }

                                        ts = Some(bar);
                                    }
                                    Some(_) => {
                                        let i = ((bar.ms() / bar_ms) % W as u64) as usize;
                                        let pair = Pair(b.pair.clone().into());
                                        let wy = y
                                            .entry(pair.clone())
                                            .or_insert_with(|| Box::new([f64::NAN; W]));
                                        wy[i] = b.basis - b.cost;

                                        aux.insert(pair.clone(), InferenceAux {
                                            observed_at: bar,
                                            pair,
                                            basis: b.basis,
                                            cost: b.cost,
                                        });
                                    }
                                }
                            }

                            // pass every event through unchanged
                            yield ev;
                        }
                    }
                }

                Some(r) = res_strm.next() => {
                    match r {
                        Err(e) => fail = Some(e.into()),
                        Ok(Err(e)) => fail = Some(e),
                        Ok(Ok((auxv, fit, phiv, thetav))) => {
                            let now = Timestamp::now().unwrap_or_default();
                            let dbic = fit.delta_bic();

                            for (l, aux) in auxv.iter().enumerate() {
                                let Some(aux) = aux else { continue };

                                phi.insert(aux.pair.clone(), phiv[0].extract(l));
                                theta.insert(aux.pair.clone(), thetav[0].extract(l));

                                if dbic.extract(l) > delta_bic_threshold {
                                    let net_dev = aux.basis - 2.0*aux.cost - thetav[0].extract(l);
                                    yield Event{
                                        id: mkid(),
                                        timestamp: now.ms(),
                                        payload: Some(Payload::Signal(Signal{
                                            window_start: aux.observed_at.ms().saturating_sub((W as u64 - 1) * bar_ms),
                                            window_end: aux.observed_at.ms(),
                                            deviation: net_dev,
                                            basis: aux.basis,
                                            cost: aux.cost,
                                            pair: aux.pair.to_string(),
                                        })),
                                    };
                                }
                            }
                        }
                    }
                }

                else => break,
            }

            if let Some(e) = fail.take() {
                Err(e)?;
            }
        }
    }
}

fn filter_pairs<S>(strm: S) -> impl Stream<Item = Result<Event>>
where
    S: Stream<Item = Result<Event>>,
{
    try_stream! {
        let mut strm = pin!(strm);

        let mut has_futures = HashSet::<String>::default();
        let mut has_spot = HashSet::<String>::default();

        while let Some(r) = strm.next().await {
            let mut ev = r?;

            if let Some(Payload::Universe(u)) = &mut ev.payload {
                // XXX: delisted/halted handling?
                for mkt in &u.markets {
                    let pp = mkt.assets.iter().map(|a| a.pair.clone());
                    match mkt.kind.as_ref() {
                        "spot" => has_spot.extend(pp),
                        "fut" => has_futures.extend(pp),
                        k => warn!("unknown market kind {k}"),
                    }
                }

                for mkt in &mut u.markets {
                    mkt.assets.retain(|a| {
                        has_spot.contains(&a.pair) && has_futures.contains(&a.pair)
                    });
                }
            }

            yield ev;
        }
    }
}

fn filter_signals<S>(min_deviation: f64, strm: S) -> impl Stream<Item = Result<Event>>
where
    S: Stream<Item = Result<Event>>,
{
    try_stream! {
        let mut strm = pin!(strm);

        while let Some(r) = strm.next().await {
            let ev = r?;

            // drop signals below the entry threshold, pass everything else through
            if let Some(Payload::Signal(s)) = &ev.payload {
                if s.deviation <= min_deviation {
                    continue;
                }
            }

            yield ev;
        }
    }
}

struct ServeState {
    cancel: CancellationToken,
    latest: Mutex<HashMap<String, Basis>>,
    open: Mutex<HashMap<String, Open>>,
    closed: Mutex<Vec<Close>>,
    // market state per pair (proto `MarketState`), joined across venues
    markets: Mutex<HashMap<String, String>>,
    // withdrawal state per pair (proto `WithdrawalsState`)
    withdrawals: Mutex<HashMap<String, String>>,
}

fn serve<S>(strm: S) -> (impl Stream<Item = Result<Event>>, Router)
where
    S: Stream<Item = Result<Event>>,
{
    let push_interval = StdDuration::from_millis(500);

    let cancel = CancellationToken::new();
    let state = Arc::new(ServeState {
        cancel: cancel.clone(),
        latest: Mutex::new(HashMap::new()),
        open: Mutex::new(HashMap::new()),
        closed: Mutex::new(Vec::new()),
        markets: Mutex::new(HashMap::new()),
        withdrawals: Mutex::new(HashMap::new()),
    });
    let ws_handler = move |ws: WebSocketUpgrade, State(state): State<Arc<ServeState>>| async move {
        ws.on_upgrade(move |mut socket| async move {
            loop {
                let payload = {
                    let latest = state.latest.lock().unwrap();
                    let open = state.open.lock().unwrap();
                    let closed = state.closed.lock().unwrap();
                    let markets = state.markets.lock().unwrap();
                    let withdrawals = state.withdrawals.lock().unwrap();

                    json!({
                        "latest": &*latest,
                        "open": &*open,
                        "closed": &*closed,
                        "markets": &*markets,
                        "withdrawals": &*withdrawals,
                    })
                    .to_string()
                };
                if socket.send(WsMessage::Text(payload.into())).await.is_err() {
                    break;
                }
                select! {
                    _ = sleep(push_interval) => {}
                    _ = state.cancel.cancelled() => {
                        let _ = socket.send(WsMessage::Close(None)).await;
                        break;
                    }
                }
            }
        })
    };
    let app = Router::new()
        .route("/ws", get(ws_handler))
        .with_state(state.clone());

    let strm = try_stream! {
        let mut strm = pin!(strm);

        while let Some(ev) = strm.next().await {
            let ev = ev?;

            match &ev.payload {
                Some(Payload::OpenPosition(o)) => {
                    state.open.lock().unwrap().insert(o.pair.clone(), o.clone());
                }
                Some(Payload::ClosePosition(c)) => {
                    state.open.lock().unwrap().remove(&c.pair);
                    state.closed.lock().unwrap().push(c.clone());
                }
                Some(Payload::Basis(b)) if !b.is_aggregation => {
                    state.latest.lock().unwrap().insert(b.pair.clone(), b.clone());
                }
                Some(Payload::Universe(u)) => {
                    // join market states across venues, keyed by pair
                    let mut markets = HashMap::<String, MarketState>::default();
                    for m in &u.markets {
                        for a in &m.assets {
                            let state =
                                MarketState::try_from(a.state).unwrap_or(MarketState::Unspecified);
                            markets
                                .entry(a.pair.clone())
                                .and_modify(|s| *s = s.join(&state))
                                .or_insert(state);
                        }
                    }
                    let mut served = state.markets.lock().unwrap();
                    served.clear();
                    served.extend(markets.into_iter().map(|(pair, s)| (pair, s.as_snake().to_string())));

                    let mut withdrawals = state.withdrawals.lock().unwrap();
                    withdrawals.clear();
                    for w in &u.withdrawals {
                        let state = WithdrawalsState::try_from(w.state)
                            .unwrap_or(WithdrawalsState::Unspecified);
                        withdrawals.insert(w.pair.clone(), state.as_snake().to_string());
                    }
                }
                _ => {}
            }

            yield ev;
        }

        cancel.cancel();
    };

    (strm, app)
}

/*
fn persist_signals<S>(base: impl Into<String>, strm: S) -> impl Stream<Item = Result<Signal>>
where
    S: Stream<Item = Result<Signal>>,
{
    let batch_size = 10;
    let base = base.into();

    try_stream! {
        let mut strm = pin!(strm);

        let mut pair = Vec::<String>::with_capacity(batch_size);
        let mut observed_at = Vec::<i64>::with_capacity(batch_size);
        let mut created_at = Vec::<i64>::with_capacity(batch_size);
        let mut deviation = Vec::<f64>::with_capacity(batch_size);
        let mut cost = Vec::<f64>::with_capacity(batch_size);
        let mut basis = Vec::<f64>::with_capacity(batch_size);

        let mut batch_ts: Option<Timestamp> = None;

        let flush = |ts: Timestamp, mut df: DataFrame| -> Result<()> {
            if let Some(dir) = Path::new(&base).parent() {
                if !dir.as_os_str().is_empty() {
                    fs::create_dir_all(dir)?;
                }
            }
            let fname = format!("{base}-{ts}-{}.parquet", mkid());
            let file = File::create(&fname)?;
            ParquetWriter::new(file)
                .with_compression(ParquetCompression::Zstd(None))
                .with_row_group_size(Some(batch_size.max(64 * 1024)))
                .finish(&mut df)?;
            info!("{fname} written");
            Ok(())
        };

        while let Some(s) = strm.next().await {
            let s = s?;

            pair.push(s.pair.0.to_string());
            observed_at.push(s.observed_at.ms() as i64);
            created_at.push(s.created_at.ms() as i64);
            deviation.push(s.deviation);
            cost.push(s.cost);
            basis.push(s.basis);

            batch_ts = Some(batch_ts.map(|t| t.min(s.observed_at)).unwrap_or(s.observed_at));

            if pair.len() >= batch_size {
                let df = df! {
                    "pair" => mem::take(&mut pair),
                    "observed_at" => mem::take(&mut observed_at),
                    "created_at" => mem::take(&mut created_at),
                    "deviation" => mem::take(&mut deviation),
                    "cost" => mem::take(&mut cost),
                    "basis" => mem::take(&mut basis),
                }?;
                flush(batch_ts.unwrap_or_default(), df)?;
                batch_ts = None;
            }

            yield s;
        }

        if !pair.is_empty() {
            let df = df! {
                "pair" => mem::take(&mut pair),
                "observed_at" => mem::take(&mut observed_at),
                "created_at" => mem::take(&mut created_at),
                "deviation" => mem::take(&mut deviation),
                "cost" => mem::take(&mut cost),
                "basis" => mem::take(&mut basis),
            }?;
            flush(batch_ts.unwrap_or_default(), df)?;
        }
    }
}

*/
struct SimPosition {
    entry_basis: f64,
    entry_ts: Timestamp,
    entry_cost: f64,
    entry_deviation: f64,
    last_basis: f64,
    last_deviation: f64,
    last_cost: f64,
    last_ts: Timestamp,
}

/*
#[derive(Debug, Serialize)]
enum Position {
    Open {
        created_at: Timestamp,
        pair: Pair,
        basis: f64,
        cost: f64,
        deviation: f64,
    },
    Update {
        created_at: Timestamp,
        pair: Pair,
        entry_at: Timestamp,
        entry_basis: f64,
        basis: f64,
        cost: f64,
        deviation: f64,
    },
    Close {
        created_at: Timestamp,
        pair: Pair,
        entry_at: Timestamp,
        entry_basis: f64,
        basis: f64,
        cost: f64,
        deviation: f64,
    },
}
*/

struct SimPrice {
    spot_bid: f64,
    spot_ask: f64,
    fut_bid: f64,
    fut_ask: f64,
}

fn simulate<S>(holding: StdDuration, strm: S) -> impl Stream<Item = Result<Event>>
where
    S: Stream<Item = Result<Event>>,
{
    try_stream! {
        let holding_ms = holding.as_millis() as u64;
        let mut strm = pin!(strm);
        let mut book = HashMap::<Pair,SimPosition>::default();
        let mut prices = HashMap::<Pair,SimPrice>::default();

        while let Some(r) = strm.next().await {
            let ev = r?;

            match &ev.payload {
                Some(Payload::Basis(_sig)) => {}
                Some(Payload::Signal(sig)) => {
                    let pair = Pair(sig.pair.clone().into());
                    let now = Timestamp(sig.window_end);
                    let pos = book.keys().cloned().collect::<Box<[_]>>();

                    // close positions held past the holding period
                    for pair in pos {
                        if now.ms() <= book[&pair].entry_ts.ms() + holding_ms {
                            continue;
                        }

                        let pos = book.remove(&pair).unwrap();
                        yield Event{
                            id: mkid(),
                            timestamp: now.ms(),
                            payload: Some(Payload::ClosePosition(Close{
                                pair: pair.to_string(),
                                entry_at: pos.entry_ts.ms(),
                                entry_basis: pos.entry_basis,
                                entry_deviation: pos.entry_deviation,
                                entry_cost: pos.entry_cost,
                                exit_at: now.ms(),
                                exit_basis: pos.last_basis,
                                exit_cost: pos.last_cost,
                                exit_deviation: pos.last_deviation,
                                ..Default::default()
                            })),
                        };
                    }

                    // open
                    if !book.contains_key(&pair) {
                        let pos = SimPosition{
                            entry_basis: sig.basis,
                            entry_ts: now,
                            entry_cost: sig.cost,
                            entry_deviation: sig.deviation,
                            last_basis: sig.basis,
                            last_ts: now,
                            last_cost: sig.cost,
                            last_deviation: sig.deviation,
                        };
                        book.insert(pair.clone(), pos);

                        yield Event{
                            id: mkid(),
                            timestamp: now.ms(),
                            payload: Some(Payload::OpenPosition(Open{
                                pair: pair.to_string(),
                                basis: sig.basis,
                                cost: sig.cost,
                                deviation: sig.deviation,
                                ..Default::default()
                            })),
                        };
                    }

                    // update running position
                    if let Some(pos) = book.get_mut(&pair) {
                        pos.last_ts = now;
                        pos.last_basis = sig.basis;
                        pos.last_deviation = sig.deviation;
                        pos.last_cost = sig.cost;
                    }
                }
                _ => {}
            }

            // pass every event through unchanged
            yield ev;
        }
    }
}

/*
struct ServePositionsState {
    cancel: CancellationToken,
    open: Mutex<HashMap<Pair, ServePosition>>,
    closed: Mutex<Vec<ServePosition>>,
}

#[derive(Debug, Serialize)]
struct ServePosition {
    pair: Pair,
    entry_basis: f64,
    entry_ts: Timestamp,
    entry_cost: f64,
    last_basis: f64,
    last_deviation: f64,
    last_cost: f64,
    last_ts: Timestamp,
    close_basis: Option<f64>,
    close_deviation: Option<f64>,
    close_cost: Option<f64>,
    close_ts: Option<Timestamp>,
}

fn serve_positions<S>(strm: S) -> (impl Stream<Item = Result<Position>>, Router)
where
    S: Stream<Item = Result<Position>>,
{
    let push_interval = StdDuration::from_millis(500);

    let cancel = CancellationToken::new();
    let state = Arc::new(ServePositionsState {
        cancel: cancel.clone(),
        open: Mutex::new(HashMap::<Pair, ServePosition>::new()),
        closed: Mutex::new(vec![]),
    });
    let ws_handler = move |ws: WebSocketUpgrade, State(state): State<Arc<ServePositionsState>>| async move {
        ws.on_upgrade(move |mut socket| async move {
            loop {
                let payload = {
                    let open = state.open.lock().unwrap();
                    let closed = state.closed.lock().unwrap();
                    json!({ "open": &*open, "closed": &*closed }).to_string()
                };
                if socket.send(WsMessage::Text(payload.into())).await.is_err() {
                    break;
                }
                select! {
                    _ = sleep(push_interval) => {}
                    _ = state.cancel.cancelled() => {
                        let _ = socket.send(WsMessage::Close(None)).await;
                        break;
                    }
                }
            }
        })
    };
    let app = Router::new()
        .route("/p", get(ws_handler))
        .with_state(state.clone());

    let strm = try_stream! {
        let mut strm = pin!(strm);


        while let Some(e) = strm.next().await {
            let e = e?;

            match &e {
                Position::Open { created_at, pair, basis, cost, deviation } => {
                    let pos = ServePosition {
                        pair: pair.clone(),
                        entry_basis: *basis,
                        entry_ts: created_at.clone(),
                        entry_cost: *cost,
                        last_basis: *basis,
                        last_deviation: *deviation,
                        last_cost: *cost,
                        last_ts: created_at.clone(),
                        close_basis: None,
                        close_deviation: None,
                        close_cost: None,
                        close_ts: None,
                    };
                    state.open.lock().unwrap().insert(pair.clone(), pos);
                }
                Position::Update { created_at, pair, basis, cost, deviation, .. } => {
                    let mut open = state.open.lock().unwrap();
                    if let Some(pos) = open.get_mut(pair) {
                        pos.last_basis = *basis;
                        pos.last_deviation = *deviation;
                        pos.last_cost = *cost;
                        pos.last_ts = created_at.clone();
                    }
                }
                Position::Close { created_at, pair, basis, cost, deviation, .. } => {
                    let mut pos = state.open.lock().unwrap().remove(pair);
                    if let Some(pos) = pos.as_mut() {
                        pos.last_basis = *basis;
                        pos.last_deviation = *deviation;
                        pos.last_ts = created_at.clone();
                        pos.close_basis = Some(*basis);
                        pos.close_deviation = Some(*deviation);
                        pos.close_cost = Some(*cost);
                        pos.close_ts = Some(created_at.clone());
                    }
                    if let Some(pos) = pos {
                        state.closed.lock().unwrap().push(pos);
                    }
                }
            }

            yield e;
        }

        cancel.cancel();
    };

    (strm, app)
}
*/
*/
