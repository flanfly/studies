use std::fmt;
use std::ops;

use anyhow::{Result, bail};
use chrono::{DateTime, Utc};
use log::{error, warn};
use rust_decimal::Decimal;

use crate::{Instrument, Pair};

/*
InFlight, PendingCancel -[timeout]-> Unknown

   (any) -[cancel]-> PendingCancel -[ack]-> Cancelled (end)
      +---------------[fill]----------+----------------
      |                               v
InFlight -[ack]-> Working -[fill]-> Partial -[fill]-> Filled (end)
      |                             |      ^
      +-[reject]-> Rejected         +[fill]+
*/

/// Single trade in an order
#[derive(Clone, Debug)]
pub struct OurTrade {
    pub pair: Pair,
    pub instrument: Instrument,
    pub is_buy: bool,
    pub qty: u64, // in base units (multiplier applied)
    pub price: Decimal,
    pub executed_at: DateTime<Utc>,
    pub fee: Decimal,

    pub exchange_view: ExchangeTrade,
}

#[derive(Clone, Debug)]
pub enum Origin {
    Ours,
    Liquidation,
    AutoDeleverage,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct OurOrderState {
    pub our_order_id: String,
    pub origin: Origin,

    // >=Working
    pub their_order_id: Option<String>,

    pub pair: Pair,
    pub instrument: Instrument,

    pub is_buy: bool,
    pub qty: u64,               // in base units
    pub price: Option<Decimal>, // None == Market order

    pub trades: Vec<OurTrade>,
    pub exchange_view: Option<ExchangeOrder>,

    pub posted_at: DateTime<Utc>,
    // Working, from created_at
    pub accepted_at: Option<DateTime<Utc>>,
    // Filled, from sent_at
    pub filled_at: Option<DateTime<Utc>>,
    // Cancelling, from sent_at
    pub posted_cancel_at: Option<DateTime<Utc>>,
    // Cancelled, from sent_at
    pub cancelled_at: Option<DateTime<Utc>>,
    // Rejected, from sent_at
    pub rejected_at: Option<DateTime<Utc>>,
}

impl OurOrderState {
    pub fn filled_qty(&self) -> u64 {
        self.trades.iter().map(|t| t.qty).sum()
    }
}

#[derive(Clone, Debug)]
pub enum OurOrder {
    Posted(OurOrderState),
    UnknownPosted(OurOrderState),
    Working(OurOrderState),
    Filled(OurOrderState),
    Cancelling(OurOrderState),
    UnknownCancelling(OurOrderState),
    Cancelled(OurOrderState),
    Rejected(OurOrderState),
}

impl OurOrder {
    pub fn state(&self) -> &OurOrderState {
        match self {
            OurOrder::Posted(o) => o,
            OurOrder::UnknownPosted(o) => o,
            OurOrder::Working(o) => o,
            OurOrder::Filled(o) => o,
            OurOrder::Cancelling(o) => o,
            OurOrder::UnknownCancelling(o) => o,
            OurOrder::Cancelled(o) => o,
            OurOrder::Rejected(o) => o,
        }
    }
}

/*
kucoin

0	notTriggered	Conditional order only; not triggered. Supported by FUTURES only.
1	triggered	Conditional order triggered. Classic Account: intermediate state between trigger and live. Unified Account: final state after trigger.
2	live	Not filled.
3	filled	Fully filled.
4	partial filled	Partially filled, still active.
5	canceled	No fills, fully canceled.
6	partial canceled	Partially filled, remainder canceled.

mexc

status	int	Order status: 1: Not traded, 2: Fully traded, 3: Partially traded, 4: Canceled, 5: Partially canceled
*/

#[derive(Clone, Debug)]
pub struct ExchangeOrderState {
    pub our_order_id: String,
    pub their_order_id: String,
    pub instrument: Instrument,
    pub is_buy: bool,
    pub qty: u64,
    pub price: Option<Decimal>, // None == Market order

    pub filled_qty: u64,

    pub sent_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

#[derive(Clone, Debug)]
pub enum ExchangeOrder {
    Working(ExchangeOrderState),   // KuCoin: 0, 1, 2, 4; MEXC: 1, 3
    Filled(ExchangeOrderState),    // KuCoin: 3; MEXC: 2
    Cancelled(ExchangeOrderState), // KuCoin: 5, 6; MEXC: 4, 5
}

impl fmt::Display for ExchangeOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            ExchangeOrder::Working(_) => "working",
            ExchangeOrder::Filled(_) => "filled",
            ExchangeOrder::Cancelled(_) => "cancelled",
        };
        f.write_str(s)
    }
}

impl ops::Deref for ExchangeOrder {
    type Target = ExchangeOrderState;

    fn deref(&self) -> &ExchangeOrderState {
        match self {
            ExchangeOrder::Working(s) => s,
            ExchangeOrder::Filled(s) => s,
            ExchangeOrder::Cancelled(s) => s,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Role {
    Taker,
    Maker,
}

#[derive(Clone, Debug)]
pub struct ExchangeTrade {
    pub our_order_id: String,
    pub their_order_id: String,
    pub trade_id: String,

    pub instrument: Instrument,
    pub price: u64,
    pub qty: u64,

    pub is_buy: bool,
    pub role: Role,

    pub send_at: DateTime<Utc>,
    pub executed_at: DateTime<Utc>,
}

//fn apply_trade(state: &OurOrderState, event: TradeEvent) -> Result<(OurOrderState, Event)> {
//    unimplemented!()
//}

impl fmt::Display for OurOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            OurOrder::Posted(_) => "posted",
            OurOrder::UnknownPosted(_) => "unknown_posted",
            OurOrder::Working(_) => "working",
            OurOrder::Filled(_) => "filled",
            OurOrder::Cancelling(_) => "cancelling",
            OurOrder::UnknownCancelling(_) => "unknown_cancelling",
            OurOrder::Cancelled(_) => "cancelled",
            OurOrder::Rejected(_) => "rejected",
        };
        f.write_str(s)
    }
}

impl ops::Deref for OurOrder {
    type Target = OurOrderState;

    fn deref(&self) -> &OurOrderState {
        match self {
            OurOrder::Posted(s)
            | OurOrder::UnknownPosted(s)
            | OurOrder::Working(s)
            | OurOrder::Filled(s)
            | OurOrder::Cancelling(s)
            | OurOrder::UnknownCancelling(s)
            | OurOrder::Cancelled(s)
            | OurOrder::Rejected(s) => s,
        }
    }
}

pub enum Action {
    Cancel,
}

impl OurOrder {
    pub fn apply(&self, snapshot: &ExchangeOrder) -> Result<(OurOrder, Option<Action>)> {
        if self.our_order_id != snapshot.our_order_id {
            bail!(
                "our order ID mismatch {} != {}",
                self.our_order_id,
                snapshot.our_order_id
            );
        }
        if let Some(id) = self.their_order_id.as_ref()
            && *id != snapshot.their_order_id
        {
            bail!(
                "their order ID mismatch {} != {}",
                id,
                snapshot.their_order_id
            );
        }
        if self.instrument != snapshot.instrument {
            bail!(
                "instrument mismatch {} != {}",
                self.instrument.to_string(),
                snapshot.instrument.to_string()
            );
        }
        if self.is_buy != snapshot.is_buy {
            bail!(
                "side mismatch buy={} != buy={}",
                self.is_buy,
                snapshot.is_buy
            );
        }
        if self.qty != snapshot.qty {
            bail!("qty mismatch {} != {}", self.qty, snapshot.qty);
        }
        if self.price != snapshot.price {
            bail!("price mismatch {:?} != {:?}", self.price, snapshot.price);
        }

        let ret = match (self, snapshot) {
            (OurOrder::Posted(s), ExchangeOrder::Working(e))
            | (OurOrder::UnknownPosted(s), ExchangeOrder::Working(e)) => {
                let mut ss = s.clone();
                ss.their_order_id = Some(e.their_order_id.clone());
                ss.exchange_view = Some(snapshot.clone());
                ss.accepted_at = Some(e.sent_at);
                (OurOrder::Working(ss), None)
            }
            (OurOrder::Working(s), ExchangeOrder::Working(_)) => {
                let mut ss = s.clone();
                let exvts = ss.exchange_view.as_ref().map(|exv| exv.sent_at);
                if exvts.is_none() || exvts.unwrap() < snapshot.sent_at {
                    ss.exchange_view = Some(snapshot.clone());
                }
                (OurOrder::Working(ss), None)
            }

            (OurOrder::Rejected(s), ExchangeOrder::Working(_)) => {
                let mut ss = s.clone();
                let exvts = ss.exchange_view.as_ref().map(|exv| exv.sent_at);
                if exvts.is_none() || exvts.unwrap() < snapshot.sent_at {
                    ss.exchange_view = Some(snapshot.clone());
                }
                (OurOrder::Cancelling(ss), Some(Action::Cancel))
            }

            (OurOrder::Cancelled(s), ExchangeOrder::Filled(e))
            | (OurOrder::Cancelled(s), ExchangeOrder::Working(e))
            | (OurOrder::Filled(s), ExchangeOrder::Cancelled(e))
            | (OurOrder::Filled(s), ExchangeOrder::Working(e)) => {
                let Some(exv) = s.exchange_view.as_ref() else {
                    bail!(
                        "missing exchange view for order {}/{:?}",
                        s.our_order_id,
                        s.their_order_id
                    );
                };
                if exv.sent_at < e.sent_at {
                    bail!(
                        "illegal state transition {} -> {} for order {}/{:?}",
                        self.to_string(),
                        snapshot.to_string(),
                        s.our_order_id,
                        s.their_order_id
                    );
                }

                warn!(
                    "late order update {}/{:?}",
                    s.our_order_id, s.their_order_id
                );
                (self.clone(), None)
            }
            (OurOrder::Cancelling(s), ExchangeOrder::Working(e)) => {
                let mut ss = s.clone();
                ss.their_order_id
                    .get_or_insert_with(|| e.their_order_id.clone());
                let exvts = ss.exchange_view.as_ref().map(|exv| exv.sent_at);
                if exvts.is_none() || exvts.unwrap() < snapshot.sent_at {
                    ss.exchange_view = Some(snapshot.clone());
                }
                ss.accepted_at = ss.accepted_at.or(Some(e.created_at));
                (OurOrder::Cancelling(ss), None)
            }
            (OurOrder::UnknownCancelling(s), ExchangeOrder::Working(e)) => {
                let mut ss = s.clone();
                ss.their_order_id
                    .get_or_insert_with(|| e.their_order_id.clone());
                let exvts = ss.exchange_view.as_ref().map(|exv| exv.sent_at);
                if exvts.is_none() || exvts.unwrap() < snapshot.sent_at {
                    ss.exchange_view = Some(snapshot.clone());
                }
                ss.accepted_at = ss.accepted_at.or(Some(e.created_at));
                (OurOrder::Cancelling(ss), Some(Action::Cancel))
            }

            (OurOrder::Posted(s), ExchangeOrder::Filled(e))
            | (OurOrder::UnknownPosted(s), ExchangeOrder::Filled(e))
            | (OurOrder::Working(s), ExchangeOrder::Filled(e))
            | (OurOrder::Rejected(s), ExchangeOrder::Filled(e)) => {
                let mut ss = s.clone();
                ss.their_order_id
                    .get_or_insert_with(|| e.their_order_id.clone());
                let exvts = ss.exchange_view.as_ref().map(|exv| exv.sent_at);
                if exvts.is_none() || exvts.unwrap() < snapshot.sent_at {
                    ss.exchange_view = Some(snapshot.clone());
                }
                ss.filled_at = ss.filled_at.or(Some(e.sent_at));
                (OurOrder::Filled(ss), None)
            }

            (OurOrder::Filled(s), ExchangeOrder::Filled(_))
            | (OurOrder::Cancelled(s), ExchangeOrder::Cancelled(_)) => {
                warn!(
                    "dup update to {} for order {}/{:?}",
                    snapshot.to_string(),
                    s.our_order_id,
                    s.their_order_id
                );
                (self.clone(), None)
            }

            (OurOrder::Cancelling(s), ExchangeOrder::Filled(e))
            | (OurOrder::UnknownCancelling(s), ExchangeOrder::Filled(e)) => {
                let mut ss = s.clone();
                ss.their_order_id
                    .get_or_insert_with(|| e.their_order_id.clone());
                let exvts = ss.exchange_view.as_ref().map(|exv| exv.sent_at);
                if exvts.is_none() || exvts.unwrap() < snapshot.sent_at {
                    ss.exchange_view = Some(snapshot.clone());
                }
                ss.filled_at = Some(e.sent_at.clone());
                (OurOrder::Filled(ss), None)
            }

            (OurOrder::Cancelling(s), ExchangeOrder::Cancelled(e))
            | (OurOrder::Rejected(s), ExchangeOrder::Cancelled(e))
            | (OurOrder::UnknownCancelling(s), ExchangeOrder::Cancelled(e)) => {
                let mut ss = s.clone();
                ss.their_order_id
                    .get_or_insert_with(|| e.their_order_id.clone());
                let exvts = ss.exchange_view.as_ref().map(|exv| exv.sent_at);
                if exvts.is_none() || exvts.unwrap() < snapshot.sent_at {
                    ss.exchange_view = Some(snapshot.clone());
                }
                ss.cancelled_at = Some(e.sent_at.clone());
                (OurOrder::Cancelled(ss), None)
            }

            (OurOrder::Posted(s), ExchangeOrder::Cancelled(e))
            | (OurOrder::Working(s), ExchangeOrder::Cancelled(e))
            | (OurOrder::UnknownPosted(s), ExchangeOrder::Cancelled(e)) => {
                let mut ss = s.clone();
                ss.their_order_id
                    .get_or_insert_with(|| e.their_order_id.clone());
                let qty = ss.exchange_view.as_ref().map(|exv| exv.filled_qty);
                let exvts = ss.exchange_view.as_ref().map(|exv| exv.sent_at);
                if qty.is_none() || qty.unwrap() < snapshot.filled_qty {
                    ss.exchange_view = Some(snapshot.clone());
                } else if let (Some(qty), Some(exvts)) = (qty, exvts)
                    && exvts == snapshot.sent_at
                    && qty < snapshot.qty
                {
                    ss.exchange_view = Some(snapshot.clone());
                }

                ss.cancelled_at = Some(e.sent_at.clone());
                error!(
                    "unexpected cancellation for order {}/{:?}",
                    s.our_order_id, s.their_order_id
                );
                (OurOrder::Cancelled(ss), None)
            }
        };

        Ok(ret)
    }
}
