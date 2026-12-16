use std::ops::Deref;

use crate::{Instrument, Pair};
use anyhow::{Result, anyhow, bail};
use chrono::{DateTime, Utc};
use events::Event;
use log::{error, warn};
use rust_decimal::Decimal;

fn allocate(
    bankroll: f64, // USD
    targets: &Vec<Target>,
    sig: Option<&Signal>, // called w/ None every 1s
    now: &Instant,
    config: &Config,
) -> Result<Vec<Target>> {
    let mut new_targets = targets.clone();

    if let Some(sig) = maybe_sig {
        if sig.net_deviation >= config.min_net_deviation {
            if new_targets.len() < config.max_targets {
                if !new_targets.iter().any(|t| t.pair == sig.pair) {
                    new_targets.push(Target::from(sig, now + config.hold_duration));
                }
            }
        }
    }

    new_targets.retain(|t| target.expires_at > now);

    let n = new_targets.len();
    for t in new_targets.iter_mut() {
        t.allocation = min(bankroll / n, config.max_per_position);
    }

    return Ok(new_targets);
}

struct Target {
    pair: Pair,
    exposure_usd: Decimal,
}

struct DeltaOrder {
    instrument: Instrument,
    price: Decimal,
    qty: u64,
}

enum Delta {
    Buy(DeltaOrder),
    Sell(DeltaOrder),
    Cancel { our_order_id: String },
}

struct OurPosition {
    instrument: Instrument,

    source: Option<OurOrder>,
    exchange_order: Option<ExchangeOrder>,
}

enum Restriction {
    Halted,
    ReduceOnly,
}

struct InstrumentRules {
    instrument: Instrument,
    restriction: Option<Restriction>,

    // in base asset
    min_lot: u64,
    max_lot: u64,
    min_increment: u64, // in lots, includes contract size

    // in quote asset
    tick_size: Decimal,
}

fn reconcile(
    pair: &Pair,
    spot: &Book,
    futures: &Book,
    target: &Option<Target>,
    orders: &Vec<OurOrder>,
    baseline: Decimal,
) -> Result<Vec<Delta>> {
    // input: open, in-flight and working positions
    // compare to the confirmed and believed in flight posistions
    // subtract minimum tracking error
    // check hedge imbalance
    // issue per instrument delta
    unimplemented!()
}

fn execute(deltas: Vec<Delta>, orders: Vec<OurOrder>) -> Result<Vec<Action>> {
    unimplemented!()
}
