pub mod v1 {
    include!(concat!(env!("OUT_DIR"), "/events.v1.rs"));
}
pub mod v2 {
    include!(concat!(env!("OUT_DIR"), "/events.v2.rs"));
}

pub use v2::*;

use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Utc};
use rust_decimal::Decimal;

use crate::adapters::kucoin::KuCoinBboEvent;
use crate::adapters::mexc::PushDataV3ApiWrapper;
use crate::adapters::mexc::mexcpb::push_data_v3_api_wrapper::Body;
use crate::{Instrument, Pair, mkid};

fn mkts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock before 1970")
        .as_millis() as u64
}

impl Into<Event> for Market {
    fn into(self) -> Event {
        Event {
            id: mkid(),
            timestamp: mkts(),
            inner: Some(event::Inner::Market(self)),
        }
    }
}

impl Into<Event> for Network {
    fn into(self) -> Event {
        Event {
            id: mkid(),
            timestamp: mkts(),
            inner: Some(event::Inner::Network(self)),
        }
    }
}

impl Into<Event> for Quote {
    fn into(self) -> Event {
        Event {
            id: mkid(),
            timestamp: mkts(),
            inner: Some(event::Inner::Quote(self)),
        }
    }
}

impl Quote {
    pub(crate) fn from_kucoin(
        now: DateTime<Utc>,
        p: Pair,
        i: Instrument,
        ev: KuCoinBboEvent,
    ) -> Quote {
        let (bid, bid_qty) = &ev.data.bid[0];
        let (ask, ask_qty) = &ev.data.ask[0];
        Quote {
            received_at: now.timestamp_millis() as u64,
            // M is nanoseconds
            sent_at: ev.data.timestamp / 1_000_000,
            asset: p.asset.to_string(),
            instrument: i.to_string(),
            bid: bid.parse::<Decimal>().unwrap_or_default().to_string(),
            bid_qty: bid_qty.parse::<Decimal>().unwrap_or_default().to_string(),
            ask: ask.parse::<Decimal>().unwrap_or_default().to_string(),
            ask_qty: ask_qty.parse::<Decimal>().unwrap_or_default().to_string(),
        }
        .into()
    }

    pub(crate) fn from_mexc(
        now: DateTime<Utc>,
        p: Pair,
        i: Instrument,
        ev: PushDataV3ApiWrapper,
    ) -> Quote {
        let mut q = Quote {
            received_at: now.timestamp_millis() as u64,
            // sendTime is milliseconds
            sent_at: ev.send_time.unwrap_or_default() as u64,
            asset: p.asset.to_string(),
            instrument: i.to_string(),
            bid: Decimal::ZERO.to_string(),
            ask: Decimal::ZERO.to_string(),
            bid_qty: Decimal::ZERO.to_string(),
            ask_qty: Decimal::ZERO.to_string(),
        };
        if let Some(Body::PublicAggreBookTicker(b)) = ev.body {
            q.bid = b
                .bid_price
                .parse::<Decimal>()
                .unwrap_or_default()
                .to_string();
            q.bid_qty = b
                .bid_quantity
                .parse::<Decimal>()
                .unwrap_or_default()
                .to_string();
            q.ask = b
                .ask_price
                .parse::<Decimal>()
                .unwrap_or_default()
                .to_string();
            q.ask_qty = b
                .ask_quantity
                .parse::<Decimal>()
                .unwrap_or_default()
                .to_string();
        }
        q.into()
    }
}
/*
impl MarketState {
    /// Most severe wins; `Unspecified` is treated as the most severe.
    pub fn join(&self, other: &Self) -> Self {
        use crate::events::MarketState::*;
        match (self, other) {
            (Unspecified, _) | (_, Unspecified) => Unspecified,
            (Delisted, _) | (_, Delisted) => Delisted,
            (Halted, _) | (_, Halted) => Halted,
            (Open, Open) => Open,
        }
    }

    /// Lowercase snake-case name, e.g. `market_state_halted`.
    pub fn as_snake(&self) -> String {
        self.as_str_name().to_lowercase()
    }
}

impl WithdrawalsState {
    /// Most severe wins; `Unspecified` is treated as the most severe.
    pub fn join(&self, other: &Self) -> Self {
        use crate::events::WithdrawalsState::*;
        match (self, other) {
            (Unspecified, _) | (_, Unspecified) => Unspecified,
            (Suspended, _) | (_, Suspended) => Suspended,
            (PartialSuspended, _) | (_, PartialSuspended) => PartialSuspended,
            (Open, Open) => Open,
        }
    }

    /// Lowercase snake-case name, e.g. `withdrawals_state_partial_suspended`.
    pub fn as_snake(&self) -> String {
        self.as_str_name().to_lowercase()
    }
}
*/
