//! Runtime configuration, loaded from `config.toml` and overlaid with
//! `CARRY_*` environment variables.

use std::{collections::HashMap, path::PathBuf, time::Duration};

use anyhow::{Result, ensure};
use figment::{
    Figment,
    providers::{Env, Format, Toml},
};
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer};

use crate::state::{Asset, Fee, Venue};

#[derive(Debug, Default, Deserialize)]
pub struct Configuration {
    #[serde(default)]
    pub mexc: Mexc,
    #[serde(default)]
    pub kucoin: Kucoin,
    #[serde(default)]
    pub log: Log,
    #[serde(default)]
    pub execution: Execution,
    #[serde(default)]
    pub analysis: Analysis,
    #[serde(default)]
    pub selection: Selection,
    #[serde(default)]
    pub record: Record,
    #[serde(default)]
    pub test: Test,
    #[serde(default)]
    pub risk: Risk,
    /// Venue-specific symbol quirks, parsed from `"<venue>_<base>"` keys into
    /// `(venue, base)` lookups. See [`parse_overrides`].
    #[serde(default, deserialize_with = "parse_overrides")]
    pub overrides: HashMap<(Venue, String), Asset>,
}

/// MEXC credentials and polling cadence.
#[derive(Debug, Deserialize)]
pub struct Mexc {
    pub access_key: String,
    pub secret_key: String,
    /// How often to refresh market metadata.
    #[serde(default = "default_poll_interval", deserialize_with = "human_duration")]
    pub markets_poll_interval: Duration,
    /// How often to refresh network metadata.
    #[serde(default = "default_poll_interval", deserialize_with = "human_duration")]
    pub networks_poll_interval: Duration,
}

impl Default for Mexc {
    fn default() -> Self {
        Self {
            access_key: String::new(),
            secret_key: String::new(),
            markets_poll_interval: default_poll_interval(),
            networks_poll_interval: default_poll_interval(),
        }
    }
}

/// KuCoin handshake timing and polling cadence.
#[derive(Debug, Deserialize)]
pub struct Kucoin {
    /// How long to wait for the WS hello message, e.g. `"10s"`.
    #[serde(default = "default_handshake_timeout", deserialize_with = "human_duration")]
    pub handshake_timeout: Duration,
    /// How often to refresh market metadata.
    #[serde(default = "default_poll_interval", deserialize_with = "human_duration")]
    pub markets_poll_interval: Duration,
    /// How often to refresh network metadata.
    #[serde(default = "default_poll_interval", deserialize_with = "human_duration")]
    pub networks_poll_interval: Duration,
}

impl Default for Kucoin {
    fn default() -> Self {
        Self {
            handshake_timeout: default_handshake_timeout(),
            markets_poll_interval: default_poll_interval(),
            networks_poll_interval: default_poll_interval(),
        }
    }
}

/// Logging destination and verbosity.
#[derive(Debug, Deserialize)]
pub struct Log {
    /// Maximum level that is logged, e.g. `"debug"` or `"info"`.
    #[serde(default = "default_log_level")]
    pub level: log::Level,
    /// Where logs are written: a file path, or `/dev/stdout` / `/dev/stderr`.
    #[serde(default = "default_log_output")]
    pub output: PathBuf,
    /// Regex the log target must match, e.g. `"^app"` for this crate only.
    #[serde(default = "default_log_modules")]
    pub modules: String,
    #[serde(default)]
    pub exchange_log_directory: PathBuf,
}

impl Default for Log {
    fn default() -> Self {
        Self {
            level: default_log_level(),
            output: default_log_output(),
            modules: default_log_modules(),
            exchange_log_directory: PathBuf::new(),
        }
    }
}

/// Fees (bps) assumed for every asset in a backtest.
#[derive(Debug, Deserialize)]
#[serde(default)]
pub struct Test {
    pub spot_maker_bps: Decimal,
    pub spot_taker_bps: Decimal,
    pub future_maker_bps: Decimal,
    pub future_taker_bps: Decimal,
}

impl Test {
    pub fn spot_fee(&self) -> Fee {
        Fee {
            maker: self.spot_maker_bps / Decimal::from(10_000),
            taker: self.spot_taker_bps / Decimal::from(10_000),
            ..Default::default()
        }
    }

    pub fn future_fee(&self) -> Fee {
        Fee {
            maker: self.future_maker_bps / Decimal::from(10_000),
            taker: self.future_taker_bps / Decimal::from(10_000),
            ..Default::default()
        }
    }
}

impl Default for Test {
    fn default() -> Self {
        Self {
            spot_maker_bps: Decimal::ZERO,
            spot_taker_bps: Decimal::ZERO,
            future_maker_bps: Decimal::from(2),
            future_taker_bps: Decimal::from(6),
        }
    }
}

/// Portfolio limits.
#[derive(Debug, Deserialize)]
#[serde(default)]
pub struct Risk {
    /// Most pairs held at the same time.
    pub max_open_positions: usize,
    /// How long a position is held; also the time between rebalances.
    #[serde(deserialize_with = "human_duration")]
    pub holding_period: Duration,
}

impl Default for Risk {
    fn default() -> Self {
        Self {
            max_open_positions: 2,
            holding_period: Duration::from_secs(10 * 60 * 60),
        }
    }
}

/// Event recording for backtests.
#[derive(Debug, Deserialize)]
pub struct Record {
    /// Directory the event files are written to.
    #[serde(default = "default_record_directory")]
    pub directory: PathBuf,
    /// How often buffered events are flushed to disk, e.g. `"1s"`.
    #[serde(default = "default_flush_interval", deserialize_with = "human_duration")]
    pub flush_interval: Duration,
    /// Size at which a new file is started, e.g. `"1gb"`.
    #[serde(default = "default_max_size", deserialize_with = "human_size")]
    pub max_size: usize,
}

impl Default for Record {
    fn default() -> Self {
        Self {
            directory: default_record_directory(),
            flush_interval: default_flush_interval(),
            max_size: default_max_size(),
        }
    }
}

/// Execution knobs shared by every venue.
#[derive(Debug, Deserialize)]
pub struct Execution {
    /// Resend attempts for WS messages.
    #[serde(default = "default_max_attempts")]
    pub max_attempts: usize,
    /// How much to improve vs. the top of book. 0.0 is bid/ask, 1.0 is
    /// crossing the spread.
    #[serde(default = "default_spread_capture")]
    pub spread_capture: f64,
    /// Number of ticks our limit price can be away from the bid/ask before we
    /// improve it.
    #[serde(default = "default_price_tol")]
    pub price_tol: usize,
}

impl Default for Execution {
    fn default() -> Self {
        Self {
            max_attempts: default_max_attempts(),
            spread_capture: default_spread_capture(),
            price_tol: default_price_tol(),
        }
    }
}

/// ARMA fit parameters and the analysis clock.
#[derive(Debug, Deserialize)]
pub struct Analysis {
    /// Regularization strength passed to the fitter.
    #[serde(default = "default_lambda")]
    pub lambda: f64,
    /// Maximum number of optimizer steps.
    #[serde(default = "default_iterations")]
    pub iterations: usize,
    /// Tick length the signal stage samples at, e.g. `"10min"`.
    #[serde(default = "default_timescale", deserialize_with = "human_duration")]
    pub timescale: Duration,
    /// Window used for the signal's mean level, e.g. `"24h"`.
    #[serde(default = "default_mean_window", deserialize_with = "human_duration")]
    pub mean_window: Duration,
    /// Window used to fit the ARMA(1,1) filter. `min` doubles as the warm-up
    /// threshold, `max` sets the ring-buffer capacity, and `refit` is how often
    /// the fit is refreshed.
    #[serde(default = "default_arma_window")]
    pub arma_window: ArmaWindow,
    /// In-flight ARMA fits allowed per CPU, e.g. `2`.
    #[serde(default = "default_arma_concurrency")]
    pub arma_concurrency: usize,
}

impl Default for Analysis {
    fn default() -> Self {
        Self {
            lambda: default_lambda(),
            iterations: default_iterations(),
            timescale: default_timescale(),
            mean_window: default_mean_window(),
            arma_window: default_arma_window(),
            arma_concurrency: default_arma_concurrency(),
        }
    }
}

/// Selection policy, consumed by the trading-decision component.
#[derive(Debug, Deserialize)]
pub struct Selection {
    /// Largest absolute basis (bps) allowed to enter, for both the current
    /// basis and its mean over `mean_window`.
    #[serde(default = "default_max_absolute_basis_bps")]
    pub max_absolute_basis_bps: f64,
    /// Largest bid/ask spread (bps) allowed on either leg.
    #[serde(default = "default_max_spread_bps")]
    pub max_spread_bps: f64,
    /// Smallest |φ+θ|: share of a one-bar shock that survives into the slow,
    /// mean-reverting component. Near 0 the AR and MA roots cancel (white
    /// noise) and φ is unidentified.
    #[serde(default = "default_min_carryover")]
    pub min_carryover: f64,
    /// Acceptable half-life band for the ARMA filter.
    #[serde(default = "default_half_life")]
    pub half_life: DurationRange,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            max_absolute_basis_bps: default_max_absolute_basis_bps(),
            max_spread_bps: default_max_spread_bps(),
            min_carryover: default_min_carryover(),
            half_life: default_half_life(),
        }
    }
}

/// ARMA fit window and refit cadence, e.g.
/// `{ refit = "1h", min = "24h", max = "2wk" }`.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct ArmaWindow {
    /// How often the fit is refreshed.
    #[serde(default = "default_arma_refit", deserialize_with = "human_duration")]
    pub refit: Duration,
    /// Smallest window; also the warm-up threshold.
    #[serde(deserialize_with = "human_duration")]
    pub min: Duration,
    /// Largest window; also the ring-buffer capacity.
    #[serde(deserialize_with = "human_duration")]
    pub max: Duration,
}

/// An inclusive `[min, max]` duration range, e.g. `{ min = "24h", max = "2wk" }`.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct DurationRange {
    #[serde(deserialize_with = "human_duration")]
    pub min: Duration,
    #[serde(deserialize_with = "human_duration")]
    pub max: Duration,
}

impl Configuration {
    /// Loads the configuration from `config_file`, else the path named by
    /// `CARRY_CONFIG_FILE`, else `config.toml`, then overlays `CARRY_*`
    /// environment variables. Environment keys use `__` as the nesting
    /// separator, e.g. `CARRY_MEXC__ACCESS_KEY`.
    pub fn load(config_file: Option<PathBuf>) -> Result<Self> {
        let path = config_file
            .or_else(|| std::env::var("CARRY_CONFIG_FILE").ok().map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("config.toml"));

        let config: Self = Figment::new()
            .merge(Toml::file_exact(path))
            .merge(Env::prefixed("CARRY_").split("__"))
            .extract()?;

        config.validate()?;
        Ok(config)
    }

    /// Rejects configurations whose analysis windows are inconsistent: the
    /// mean window must fit inside the ARMA window, and every window must be a
    /// whole number of `timescale` ticks.
    pub fn validate(&self) -> Result<()> {
        let ts = self.analysis.timescale;
        let mean = self.analysis.mean_window;
        let arma = self.analysis.arma_window;

        ensure!(!ts.is_zero(), "timescale must be positive");
        ensure!(!arma.refit.is_zero(), "arma_window.refit must be positive");
        ensure!(
            !self.risk.holding_period.is_zero(),
            "holding_period must be positive"
        );
        ensure!(
            mean <= arma.min,
            "mean_window ({}) must not exceed arma_window.min ({})",
            fmt(mean),
            fmt(arma.min)
        );
        ensure!(
            arma.min <= arma.max,
            "arma_window.min ({}) must not exceed arma_window.max ({})",
            fmt(arma.min),
            fmt(arma.max)
        );
        for (name, w) in [
            ("mean_window", mean),
            ("arma_window.min", arma.min),
            ("arma_window.max", arma.max),
            ("arma_window.refit", arma.refit),
            ("holding_period", self.risk.holding_period),
        ] {
            ensure!(
                w.as_nanos() % ts.as_nanos() == 0,
                "{name} ({}) must be a whole number of timescale ticks ({})",
                fmt(w),
                fmt(ts)
            );
        }

        Ok(())
    }

    /// Largest half-life the ARMA window can resolve: reversion needs to happen
    /// a few times inside the window, so `samples` ticks support at most
    /// `samples * timescale / 3`.
    pub fn effective_max_half_life(&self, samples: usize) -> Duration {
        let resolvable = self.analysis.timescale * samples as u32 / 3;
        self.selection.half_life.max.min(resolvable)
    }
}

/// Formats a [`Duration`] the way it is written in `config.toml`.
fn fmt(d: Duration) -> String {
    humantime::format_duration(d).to_string()
}

fn default_handshake_timeout() -> Duration {
    Duration::from_secs(10)
}

fn default_poll_interval() -> Duration {
    Duration::from_mins(10)
}

fn default_log_level() -> log::Level {
    log::Level::Info
}

fn default_log_output() -> PathBuf {
    PathBuf::from("/dev/stderr")
}

fn default_log_modules() -> String {
    "^app".to_string()
}

fn default_max_attempts() -> usize {
    3
}

fn default_spread_capture() -> f64 {
    0.5
}

fn default_price_tol() -> usize {
    3
}

fn default_lambda() -> f64 {
    10e-3
}

fn default_iterations() -> usize {
    100
}

fn default_timescale() -> Duration {
    Duration::from_mins(10)
}

fn default_mean_window() -> Duration {
    Duration::from_hours(24)
}

fn default_arma_refit() -> Duration {
    Duration::from_hours(1)
}

fn default_arma_window() -> ArmaWindow {
    ArmaWindow {
        refit: default_arma_refit(),
        min: Duration::from_hours(24),
        max: Duration::from_hours(24 * 14),
    }
}

fn default_arma_concurrency() -> usize {
    1
}

fn default_max_absolute_basis_bps() -> f64 {
    500.0
}

fn default_max_spread_bps() -> f64 {
    100.0
}

fn default_min_carryover() -> f64 {
    0.1
}

fn default_half_life() -> DurationRange {
    DurationRange {
        min: Duration::from_mins(30),
        max: Duration::from_hours(30),
    }
}

/// Deserializes a human-readable duration such as `"200ms"` or `"2s"`.
fn human_duration<'de, D>(deserializer: D) -> Result<Duration, D::Error>
where
    D: Deserializer<'de>,
{
    let text = String::deserialize(deserializer)?;
    humantime::parse_duration(&text).map_err(serde::de::Error::custom)
}

fn default_record_directory() -> PathBuf {
    PathBuf::from("events")
}

fn default_flush_interval() -> Duration {
    Duration::from_secs(1)
}

fn default_max_size() -> usize {
    1_000_000_000
}

/// Deserializes a human-readable size such as `"512kb"`, `"1gb"` or `"1gib"`
/// via [`human_size`], returning the byte count. `k`/`m`/`g` are powers of 1000,
/// `ki`/`mi`/`gi` powers of 1024; the trailing `b` is optional.
fn human_size<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    let size = human_size::SpecificSize::<human_size::Any>::deserialize(deserializer)?;
    Ok(size.to_bytes() as usize)
}

/// Parses the `[overrides]` table into `(venue, base) -> asset` lookups.
///
/// Keys are `"<venue>_<lower-case base asset>"`, e.g. `mexc_gme = "gmememe"`.
fn parse_overrides<'de, D>(deserializer: D) -> Result<HashMap<(Venue, String), Asset>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = HashMap::<String, String>::deserialize(deserializer)?;
    let mut overrides = HashMap::with_capacity(raw.len());

    for (key, value) in raw {
        let (venue, base) = key.split_once('_').ok_or_else(|| {
            serde::de::Error::custom(format!(
                "invalid override key `{key}`: expected `<venue>_<base>`"
            ))
        })?;
        let venue = match venue.to_ascii_lowercase().as_str() {
            "mexc" => Venue::MEXC,
            "kucoin" => Venue::KuCoin,
            other => {
                return Err(serde::de::Error::custom(format!(
                    "invalid venue `{other}` in override key `{key}`"
                )));
            }
        };
        overrides.insert(
            (venue, base.to_ascii_lowercase()),
            Asset::from(value.as_str()),
        );
    }

    Ok(overrides)
}
