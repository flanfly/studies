use std::{cmp, fmt};
use std::{convert::From, str::FromStr};

use chrono::{DateTime, Utc};

use anyhow::{Result, bail};
use rust_decimal::Decimal;
use rust_decimal::prelude::FromPrimitive;
use ustr::Ustr;

use crate::{
    Configuration, events,
    orders::{OurOrder, OurOrderState},
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    Long,  // spot
    Short, // futures
}

impl From<Kind> for Direction {
    fn from(value: Kind) -> Self {
        match value {
            Kind::Spot => Direction::Long,
            Kind::Future => Direction::Short,
        }
    }
}

impl Direction {
    pub fn polarity<T: From<i8>>(&self) -> T {
        match self {
            Direction::Long => T::from(1),
            Direction::Short => T::from(-1),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Direction::Long => "long",
            Direction::Short => "short",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Spot,
    Future,
}

impl Kind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Kind::Spot => "spot",
            Kind::Future => "fut",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Venue {
    MEXC,
    KuCoin,
}

impl Venue {
    pub fn as_str(&self) -> &'static str {
        match self {
            Venue::MEXC => "mexc",
            Venue::KuCoin => "kucoin",
        }
    }
}

// venue-specific identifer
#[derive(Debug, Clone, Hash, PartialEq, Eq, Copy)]
pub struct Instrument(Ustr);

impl Instrument {
    pub fn new(
        kind: Kind,
        venue: Venue,
        symbol: impl AsRef<str>,
        dir: impl Into<Option<Direction>>,
    ) -> Self {
        let dir = dir.into().unwrap_or(Direction::Long);
        Self(
            format!(
                "{}:{}:{}:{}",
                kind.as_str(),
                venue.as_str(),
                symbol.as_ref(),
                dir.as_str(),
            )
            .into(),
        )
    }

    pub fn symbol(&self) -> &str {
        self.0.as_str().split(':').nth(2).unwrap_or("")
    }

    pub fn kind(&self) -> Kind {
        let k = self.0.as_str().split(':').next().unwrap_or("");
        if k == Kind::Spot.as_str() {
            Kind::Spot
        } else {
            Kind::Future
        }
    }
}

impl From<&str> for Instrument {
    fn from(s: &str) -> Self {
        Self(Ustr::from(s))
    }
}

impl ToString for Instrument {
    fn to_string(&self) -> String {
        self.0.as_str().to_string()
    }
}

// venue-independent
#[derive(Debug, Clone, Hash, PartialEq, Eq, Copy, Default)]
pub struct Asset(Ustr);

impl From<&str> for Asset {
    fn from(s: &str) -> Self {
        Self(Ustr::from(s))
    }
}

impl fmt::Display for Asset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0.as_str())
    }
}

impl Asset {
    pub fn as_str(&self) -> &'static str {
        self.0.as_str()
    }
}

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
pub struct Pair {
    pub asset: Asset,
    pub mode: PairMode,
    pub spot: Market,
    pub futures: Market,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
pub enum PairMode {
    Active,
    ReduceOnly,
    Halted,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
pub enum NetworkMode {
    Active,
    PartialSuspended,
    Suspended,
}

impl From<i32> for NetworkMode {
    fn from(value: i32) -> Self {
        use events::network::entry::State;

        match State::try_from(value).ok() {
            Some(State::Unspecified) | None => NetworkMode::Suspended,
            Some(State::Open) => NetworkMode::Active,
            Some(State::PartialSuspended) => NetworkMode::PartialSuspended,
            Some(State::Suspended) => NetworkMode::Suspended,
        }
    }
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
pub enum MarketMode {
    Active,
    Halted,
    ReduceOnly,
}

impl From<i32> for MarketMode {
    fn from(value: i32) -> Self {
        use events::market::entry::State;

        match State::try_from(value).ok() {
            Some(State::Open) => MarketMode::Active,
            Some(State::Halted) => MarketMode::Halted,
            Some(State::ReduceOnly) => MarketMode::ReduceOnly,
            Some(State::Unspecified) | None => MarketMode::Halted,
        }
    }
}

/// Currency a fee is charged in.
#[derive(Debug, Default, PartialEq, Eq, Hash, Clone, Copy)]
pub enum FeeCurrency {
    Received,
    #[default]
    Quote,
    ItchyAndScratchyMoney, // MX, KCS
}

impl From<i32> for FeeCurrency {
    fn from(value: i32) -> Self {
        use events::market::entry::Fee as Fee_;

        match Fee_::try_from(value).ok() {
            Some(Fee_::UnspecifiedFee) | None => FeeCurrency::Received,
            Some(Fee_::Base) => FeeCurrency::Received,
            Some(Fee_::Quote) => FeeCurrency::Quote,
            Some(Fee_::ItchyAndScratchyMoney) => FeeCurrency::ItchyAndScratchyMoney,
        }
    }
}

/// Maker/taker rates as fractions of the notional. Defaults to no fees.
#[derive(Debug, Default, PartialEq, Eq, Hash, Clone, Copy)]
pub struct Fee {
    pub currency: FeeCurrency,
    pub maker: Decimal,
    pub taker: Decimal,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
pub struct Market {
    pub instrument: Instrument,
    pub mode: MarketMode,
    pub network: NetworkMode,

    pub fee: Fee,

    // trade size
    pub min_lot: Decimal,        // in base units (multiplier applied)
    pub lot_increment: Decimal,  // in base units (multiplier applied)
    pub min_notational: Decimal, // in quote units
    pub tick_size: Decimal,      // in quote units per one base unit
}

impl Market {
    pub fn new(mkt: &events::market::Entry, net: &events::network::Entry) -> Result<Self> {
        Ok(Market {
            instrument: mkt.instrument.as_str().into(),
            mode: mkt.state.into(),
            network: net.state.into(),
            fee: Fee {
                currency: mkt.fee.into(),
                maker: Decimal::from_str(&mkt.maker_fee)?,
                taker: Decimal::from_str(&mkt.taker_fee)?,
            },
            min_lot: Decimal::from_str(&mkt.minimum_lot)?,
            lot_increment: Decimal::from_str(&mkt.lot_increment)?,
            min_notational: Decimal::from_str(&mkt.minimum_notational)?,
            tick_size: Decimal::from_str(&mkt.tick_size)?,
        })
    }
}

struct Leg {
    book: Book,
    market: Market,
    baseline: Decimal, // base units (multiplier applied)
    orders: Vec<OurOrder>,
}

impl Leg {
    pub fn working_orders(&self) -> Box<[OurOrder]> {
        use crate::OurOrder::*;

        self.orders
            .iter()
            .filter(|o| match o {
                Posted(_) | UnknownPosted(_) | Working(_) | Cancelling(_)
                | UnknownCancelling(_) => true,
                Filled(_) | Cancelled(_) | Rejected(_) => false,
            })
            .cloned()
            .collect()
    }
    pub fn has_cancelling_orders(&self) -> bool {
        use crate::OurOrder::*;

        self.orders.iter().any(|o| match o {
            Posted(_) | UnknownPosted(_) | Working(_) | Filled(_) | Cancelled(_) | Rejected(_) => {
                false
            }
            Cancelling(_) | UnknownCancelling(_) => true,
        })
    }

    /// Returns net qty in base units of all executed trades plus baseline.
    pub fn position(&self) -> Decimal {
        let d: Direction = self.market.instrument.kind().into();
        let o = Decimal::from(
            self.orders
                .iter()
                .flat_map(|o| o.trades.iter())
                .map(|t| t.qty as i64 * if t.is_buy { 1 } else { -1 })
                .sum::<i64>()
                * d.polarity::<i64>(),
        );

        o + self.baseline
    }

    pub fn in_flight(&self) -> Decimal {
        use crate::OurOrder::*;

        let d: Direction = self.market.instrument.kind().into();

        Decimal::from(
            self.orders
                .iter()
                .map(|o| match o {
                    Posted(o) | UnknownPosted(o) => o.qty as i64 * if o.is_buy { 1 } else { -1 },
                    Working(_) | Filled(_) | Cancelling(_) | UnknownCancelling(_)
                    | Cancelled(_) | Rejected(_) => 0,
                })
                .sum::<i64>()
                * d.polarity::<i64>(),
        )
    }

    pub fn mid(&self) -> Decimal {
        (self.book.bid + self.book.ask) / Decimal::from(2)
    }

    pub fn spread(&self) -> Decimal {
        self.book.ask - self.book.bid
    }
}

#[derive(PartialEq, Eq, Clone)]
pub struct Book {
    pub observed_at: DateTime<Utc>,
    pub bid: Decimal,
    pub bid_qty: Decimal, // base units
    pub ask: Decimal,
    pub ask_qty: Decimal, // base units

    // last trade
    pub last: Decimal,
    pub last_ts: Option<DateTime<Utc>>,
    pub last_qty: Decimal, // base units
}

impl TryFrom<events::Quote> for Book {
    type Error = anyhow::Error;
    fn try_from(q: events::Quote) -> Result<Self> {
        let Some(observed_at) = DateTime::from_timestamp_millis(q.sent_at as i64) else {
            bail!("quote sent_at out of range: {}", q.sent_at);
        };
        Ok(Book {
            observed_at,
            bid: q.bid.parse()?,
            bid_qty: q.bid_qty.parse()?,
            ask: q.ask.parse()?,
            ask_qty: q.ask_qty.parse()?,
            last: Decimal::ZERO,
            last_ts: None,
            last_qty: Decimal::ZERO,
        })
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Change {
    Add,
    Reduce,
}

struct Delta {
    change: Change,
    direction: Direction,
    instrument: Instrument,
    qty: Decimal,          // always positive
    tick: Option<Decimal>, // some: Limit, post only, none market order
}

struct Cancel {
    instrument: Instrument,
    our_order_id: String,
}

impl From<OurOrder> for Cancel {
    fn from(o: OurOrder) -> Cancel {
        Cancel::from(o.state())
    }
}

impl From<&OurOrderState> for Cancel {
    fn from(o: &OurOrderState) -> Cancel {
        Cancel {
            instrument: o.instrument,
            our_order_id: o.our_order_id.clone(),
        }
    }
}

impl Into<Box<[Cancel]>> for Cancel {
    fn into(self) -> Box<[Cancel]> {
        vec![self].into_boxed_slice()
    }
}

enum Command {
    Delta(Delta),
    Cancel(Box<[Cancel]>),
}

impl From<Delta> for Command {
    fn from(value: Delta) -> Self {
        Command::Delta(value)
    }
}

impl From<Cancel> for Command {
    fn from(value: Cancel) -> Self {
        Command::Cancel(vec![value].into_boxed_slice())
    }
}

impl From<Box<[Cancel]>> for Command {
    fn from(value: Box<[Cancel]>) -> Self {
        Command::Cancel(value)
    }
}

fn reconcile_passive(
    leg: &Leg,     // leg to adjust
    gap: &Decimal, // in units, not notational. can be negative
    config: &Configuration,
) -> Option<Delta> {
    let dir: Direction = leg.market.instrument.kind().into();
    let pol = match dir {
        Direction::Long if gap.is_sign_negative() => -1,
        Direction::Long => 1,
        Direction::Short if gap.is_sign_negative() => 1,
        Direction::Short => -1,
    };
    let price = leg.mid()
        + Decimal::from(pol)
            * leg.spread()
            * Decimal::from_f64(config.execution.spread_capture - 0.5).unwrap_or_default();
    let ticksz = leg.market.tick_size;
    let tick = if pol > 0 {
        (price / ticksz).floor() * ticksz
    } else {
        (price / ticksz).ceil() * ticksz
    };
    let lotinc = leg.market.lot_increment;
    let qty = (gap / lotinc).trunc() * lotinc;

    let min_qty = cmp::max(
        leg.market.min_lot,
        cmp::max(leg.market.min_notational / tick, Decimal::ZERO),
    );
    if qty.abs() < min_qty {
        return None;
    }

    Delta {
        change: if qty > Decimal::ZERO {
            Change::Add
        } else {
            Change::Reduce
        },
        direction: dir,
        instrument: leg.market.instrument,
        qty: qty.abs(),
        tick: Some(tick),
    }
    .into()
}

fn reconcile_aggressive(
    leg: &Leg,
    gap: Decimal, // in units, not notational. can be negative
) -> Option<Delta> {
    let dir: Direction = leg.market.instrument.kind().into();
    let qty = (gap / leg.market.lot_increment).trunc() * leg.market.lot_increment;

    let min_qty = cmp::max(
        leg.market.min_lot,
        cmp::max(leg.market.min_notational / leg.mid(), Decimal::ZERO),
    );
    if qty.abs() < min_qty {
        return None;
    }

    Delta {
        change: if qty > Decimal::ZERO {
            Change::Add
        } else {
            Change::Reduce
        },
        direction: dir,
        instrument: leg.market.instrument,
        qty: qty.abs(),
        tick: None,
    }
    .into()
}

/// caller must monitor mid now vs. when the signal fired
fn reconcile(
    pair: &Pair,
    agg: &Leg,
    pas: &Leg,
    target: Decimal, // in units, not notational
    config: &Configuration,
) -> Result<Option<Command>> {
    // make sure we're hedged
    let max_hedge_err = cmp::max(
        agg.market.min_notational / agg.mid(),
        cmp::max(agg.market.min_lot, Decimal::ZERO),
    );

    let unhedged = agg.position() + agg.in_flight() - pas.position();
    if unhedged.abs() >= max_hedge_err {
        let d = match pair.mode {
            PairMode::ReduceOnly if unhedged < Decimal::ZERO => reconcile_aggressive(pas, unhedged),
            PairMode::Active | PairMode::ReduceOnly => reconcile_aggressive(agg, -unhedged),
            PairMode::Halted => None,
        };
        return Ok(d.map(Command::from));
    }

    // all orders are cancelling
    if pas.has_cancelling_orders() {
        return Ok(None);
    }

    // make sure only one resting order is working
    let wo = match pas.working_orders() {
        v if v.is_empty() => None,
        v if v.len() == 1 => v.into_iter().next(),
        v => {
            let c: Box<[_]> = v.into_iter().map(Cancel::from).collect();
            return Ok(Command::Cancel(c).into());
        }
    };
    let gap = target - pas.position();
    let exp = reconcile_passive(pas, &gap, config);

    let price_tol = pas.market.tick_size * Decimal::from(config.execution.price_tol);
    let qty_tol = cmp::max(pas.market.lot_increment, agg.market.lot_increment);

    match (wo, exp) {
        // consistent
        (None, None) => Ok(None),

        // nothing in flight
        (None, Some(exp)) => Ok(Some(exp.into())),

        // cancel working orders
        (Some(o), None) => Ok(Some(Cancel::from(o).into())),

        // check if still consistent
        (Some(o), Some(d)) if is_consistent(&o, &d, &pas.book, price_tol, qty_tol)? => Ok(None),

        (Some(o), Some(_)) => Ok(Some(Cancel::from(o).into())),
    }
}

fn is_consistent(
    order: &OurOrderState,
    delta: &Delta,
    book: &Book,
    price_tol: Decimal,
    qty_tol: Decimal,
) -> Result<bool> {
    let OurOrderState {
        is_buy,
        price: p_got,
        instrument: i_got,
        ..
    } = order;
    let q_left = Decimal::from(order.qty - order.filled_qty());
    let Delta {
        change,
        direction,
        instrument: i_want,
        qty: q_want,
        tick: p_want,
        ..
    } = delta;

    let should_be_buy = (*change == Change::Add && *direction == Direction::Long)
        || (*change == Change::Reduce && *direction == Direction::Short);
    if *is_buy != should_be_buy {
        return Ok(false);
    }
    if i_got != i_want {
        bail!("internal error")
    }
    match (p_got, p_want) {
        (Some(_), None) | (None, Some(_)) => {
            return Ok(false);
        }
        (Some(p_got), Some(_)) => {
            let bbo = if *is_buy { book.bid } else { book.ask };
            let d = (bbo - p_got) * Decimal::from(if *is_buy { 1 } else { -1 });
            if d > price_tol {
                return Ok(false);
            }
        }
        _ => {}
    }
    if (q_want - q_left).abs() > qty_tol {
        return Ok(false);
    }

    Ok(true)
}
