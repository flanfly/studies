use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use chrono::Utc;
use futures::{SinkExt, StreamExt};
use governor::{Quota, RateLimiter};
use log::{debug, error, warn};
use nonzero_ext::nonzero;
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use tokio::sync::{mpsc, watch};
use tokio::task;
use tokio::time::{Interval, MissedTickBehavior, interval, sleep, timeout};
use tokio::{select, spawn};

use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

use super::map_venue_symbol;
use crate::events::Quote;
use crate::{Asset, ContextRef, Kind, Pair, Venue, events, mkid};

/// kucoin sends price/qty as strings, e.g. `[["246.72", "40"]]`
fn de_levels<'de, D>(de: D) -> std::result::Result<Vec<(String, String)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Vec::<(String, String)>::deserialize(de)
}

#[derive(Deserialize)]
pub(crate) struct KuCoinBboEvent {
    #[serde(rename = "d")]
    pub(crate) data: KuCoinOrderBook,
}

#[derive(Deserialize)]
pub(crate) struct KuCoinOrderBook {
    #[serde(rename = "a", deserialize_with = "de_levels")]
    pub(crate) ask: Vec<(String, String)>,
    #[serde(rename = "b", deserialize_with = "de_levels")]
    pub(crate) bid: Vec<(String, String)>,
    #[serde(rename = "s")]
    pub(crate) symbol: String,
    #[serde(rename = "M")]
    pub(crate) timestamp: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct KuCoinSubscribe {
    id: String,
    action: String,
    channel: String,
    trade_type: String,
    symbol: String,
    depth: String,
    rpi_filter: usize,
}

async fn subscribe_kucoin_bbo_batch(
    ctx: ContextRef,
    qtx: mpsc::Sender<Quote>,
    tickers: HashMap<String, Pair>,
) -> Result<()> {
    let (conn, _) = connect_async("wss://x-push-futures.kucoin.com").await?;
    let (mut tx, mut rx) = conn.split();
    let cfg = &ctx.config;

    // read welcome
    let welmsg = timeout(cfg.kucoin.handshake_timeout, rx.next())
        .await?
        .ok_or_else(|| anyhow!("kucoin handshake failed"))?;
    let wel = serde_json::from_str::<Value>(welmsg?.into_text()?.as_str())?;

    let mut keep_alive = interval(Duration::from_millis(
        wel.get("pingInterval")
            .and_then(|v| v.as_u64())
            .unwrap_or(18_000),
    ));
    keep_alive.set_missed_tick_behavior(MissedTickBehavior::Delay);

    // no burst: a 30-message burst makes kucoin reject some subscriptions
    let sub_limit =
        RateLimiter::direct(Quota::per_second(nonzero!(30u32)).allow_burst(nonzero!(1u32)));
    // (attempts, msg)
    let mut out_queue = VecDeque::<(usize, KuCoinSubscribe)>::default();
    // id -> (deadline, attempts, msg)
    let mut ack_queue = HashMap::<String, (Instant, usize, KuCoinSubscribe)>::default();

    // fill out queue with subscription msgs
    out_queue.extend(tickers.iter().map(|(i, _)| {
        (
            0,
            KuCoinSubscribe {
                id: mkid(),
                action: "subscribe".to_string(),
                channel: "obu".to_string(),
                trade_type: "FUTURES".to_string(),
                symbol: i.to_uppercase(),
                depth: "1".to_string(),
                rpi_filter: 0,
            },
        )
    }));

    loop {
        let next_resend = ack_queue
            .iter()
            .map(|(_, (to, _, _))| to)
            .min()
            .map(|t| t.saturating_duration_since(Instant::now()));

        select! {
            _ = sleep(next_resend.unwrap_or_default()), if next_resend.is_some() => {
                let now = Instant::now();
                let expired: Vec<String> = ack_queue.iter()
                    .filter(|(_, (deadline, _, _))| *deadline <= now)
                    .map(|(id, _)| id.clone())
                    .collect();
                for id in expired {
                    let (_, attempts, msg) = ack_queue.remove(&id).unwrap();
                    if attempts >= cfg.execution.max_attempts {
                        bail!("kucoin: no ack for {} after {attempts} attempts", msg.symbol);
                    }
                    out_queue.push_back((attempts, msg));
                }
            }

            _ = qtx.closed() => return Ok(()),

            _ = keep_alive.tick() => {
                let msg = json!({"id": mkid(), "op": "ping"}).to_string();
                let _ = tx.send(Message::Text(msg.into())).await;
            }

            _ = sub_limit.until_ready(), if !out_queue.is_empty() => {
                let (attempts, msg) = out_queue.pop_front().unwrap();
                let Ok(msgstr) = serde_json::to_string(&msg) else {
                    error!("kucoin encode failed");
                    continue;
                };
                tx.send(Message::Text(msgstr.into())).await?;

                let to = Instant::now() + Duration::from_secs(5);
                ack_queue.insert(msg.id.clone(), (to, attempts + 1, msg));
            }

            m = rx.next() => {
                let s = match m {
                    Some(Ok(Message::Text(s))) => s,
                    // kucoin pushes its JSON payloads as binary frames
                    Some(Ok(Message::Binary(payload))) => match String::from_utf8(payload.to_vec()) {
                        Ok(s) => s.into(),
                        Err(e) => {
                            error!("kucoin ill-formed binary: {e}");
                            continue
                        }
                    },
                    Some(Ok(Message::Ping(_))) | Some(Ok(Message::Pong(_))) => continue,
                    Some(Ok(Message::Frame(_))) => {
                        warn!("kucoin frame");
                        continue
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        bail!("kucoin disconnected");
                    }
                    Some(Err(err)) => {
                        bail!("kucoin recv failed: {}", err);
                    }
                };

                let Ok(m) = serde_json::from_str::<Value>(s.as_str()) else {
                    error!("kucoin ill-formed message {s}");
                    continue;
                };

                if m.get("T").and_then(|v| v.as_str()) == Some("obu.FUTURES") {
                    let Ok(ev) = serde_json::from_value::<KuCoinBboEvent>(m) else {
                        error!("kucoin ill-formed obu message");
                        continue;
                    };
                    if ev.data.bid.is_empty() || ev.data.ask.is_empty() {
                        continue;
                    }
                    let key = ev.data.symbol.to_lowercase();
                    let Some(p) = tickers.get(&key) else {
                        error!("kucoin unknown symbol {}", ev.data.symbol);
                        continue;
                    };

                    let now = Utc::now();
                    let q = Quote::from_kucoin(now, p.clone(), p.futures.instrument, ev);
                    if qtx.send(q).await.is_err() {
                        return Ok(());
                    }
                } else if let Some(r) = m.get("result") {
                    // remove from ack
                    let id = m.get("id").and_then(|v| v.as_str()).unwrap_or_default();
                    let Some((_, attempts, sub)) = ack_queue.remove(id) else {
                        error!("kucoin ack for unknown msg");
                        continue;
                    };

                    if r.as_bool() == Some(true) {
                        // subscribed
                    } else if attempts < cfg.execution.max_attempts {
                        error!("kucoin subscription failed, retrying: {}", sub.symbol);
                        out_queue.push_back((attempts, sub));
                    } else {
                        bail!("kucoin subscription failed, giving up: {}", sub.symbol);
                    }
                } else if m.get("op").and_then(|v| v.as_str()) == Some("pong") {
                    // do nothing
                } else {
                    error!("kucoin unknown msg shape {m:?}");
                }
            }
        }
    }
}

pub(crate) fn subscribe_kucoin_bbo(
    ctx: ContextRef,
    mut mkt: watch::Receiver<events::Market>,
    mut univ: watch::Receiver<HashMap<Asset, Pair>>,
) -> mpsc::Receiver<Quote> {
    let conn_limit = RateLimiter::direct(Quota::per_second(nonzero!(1u32)));
    let (tx, rx) = mpsc::channel(128);

    task::spawn(async move {
        'outer: loop {
            let mut js = task::JoinSet::default();
            let mut batches = HashMap::<task::Id, Vec<Pair>>::default();
            let mut queue = univ
                .borrow_and_update()
                .values()
                .cloned()
                .collect::<Vec<_>>();
            let mut rules = mkt
                .wait_for(|mkt| mkt.rules.is_some())
                .await
                .unwrap()
                .rules
                .clone()
                .unwrap();

            loop {
                debug!("kucoin: subscribe to {} order books", queue.len());

                for b in queue.chunks(rules.subscriptions_per_connection as usize) {
                    let b = b
                        .iter()
                        .map(|p| (p.futures.instrument.symbol().to_owned(), p.clone()))
                        .collect::<Vec<_>>();

                    conn_limit.until_ready().await;

                    let h = js.spawn(subscribe_kucoin_bbo_batch(
                        ctx.clone(),
                        tx.clone(),
                        b.iter().cloned().collect(),
                    ));
                    batches.insert(h.id(), b.into_iter().map(|(_, p)| p).collect());
                }
                queue.clear();

                select! {
                    _ = ctx.cancel.cancelled() => return,
                    _ = tx.closed() => return,

                    res = js.join_next_with_id(), if !js.is_empty() => {
                        let id = match res {
                            Some(Ok((id, _))) => id,
                            Some(Err(je)) => je.id(),
                            None => continue,
                        };
                        queue.extend(batches.remove(&id).unwrap_or_default());
                    },

                    res = univ.changed() => match res {
                        // restart
                        Ok(()) => {
                            debug!("kucoin: universe changed, restart subscriptions");
                            js.shutdown().await;
                            continue 'outer;
                        }

                        Err(_) => return,
                    },

                    res = mkt.changed() => match res {
                        Ok(()) => {
                            debug!("kucoin: exchange rules changed, restart subscriptions");
                            rules = mkt.borrow().rules.clone().unwrap();
                            js.shutdown().await;
                            continue 'outer;
                        }

                        Err(_) => return,
                    }
                }
            }
        }
    });

    rx
}

/// Generic KuCoin API envelope: `{ "code": "200000", "data": ... }`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct KucoinResponse<T> {
    code: String,
    data: T,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct KucoinFutureSymbol {
    pub symbol: String,
    pub display_symbol: String,
    pub root_symbol: String,
    #[serde(rename = "type")]
    pub typ: String,
    pub is_inverse: bool,
    pub market_stage: String,
    pub asset_class: String,
    pub base_currency: String,
    pub display_base_currency: String,
    pub quote_currency: String,
    pub settle_currency: String,
    pub lot_size: u64,
    pub tick_size: f64,
    pub multiplier: f64,
    pub maker_fee_rate: f64,
    pub taker_fee_rate: f64,
    pub taker_fix_fee: f64,
    pub maker_fix_fee: f64,
    pub status: String,
}

pub fn subscribe_kucoin_market(
    ctx: ContextRef,
    mut clock: Interval,
) -> watch::Receiver<events::Market> {
    let (tx, rx) = tokio::sync::watch::channel(Default::default());

    spawn(async move {
        loop {
            match fetch_kucoin_market(ctx.clone()).await {
                Ok(mut v) => {
                    v.sort_by_cached_key(|e| e.instrument.clone());

                    let ev = events::Market {
                        entries: v,
                        rules: Some(events::market::Rules {
                            messages_per_second: 10,
                            subscriptions_per_connection: 25,
                        }),
                    };
                    let ch = tx.send_if_modified(|prev| {
                        if *prev != ev {
                            *prev = ev;
                            true
                        } else {
                            false
                        }
                    });
                    if ch {
                        debug!("kucoin: market updated");
                    }
                }
                Err(err) => error!("subscribe_kucoin_market(): {err:#}"),
            }

            select! {
                _ = ctx.cancel.cancelled() => return,
                _ = clock.tick() => {}
            }
        }
    });

    rx
}

pub async fn fetch_kucoin_market(ctx: ContextRef) -> Result<Vec<events::market::Entry>> {
    use events::market::{
        Entry,
        entry::{Fee, State},
    };

    let res = ctx
        .client
        .get("https://api-futures.kucoin.com/api/v1/contracts/active")
        .send()
        .await?
        .json::<KucoinResponse<Vec<KucoinFutureSymbol>>>()
        .await?;

    let mut entries = Vec::new();

    for s in res.data {
        if s.quote_currency.to_lowercase() != "usdt" {
            continue;
        }
        if s.typ != "FFWCSX" {
            continue;
        }
        if s.is_inverse {
            continue;
        }
        if s.settle_currency.to_lowercase() != "usdt" {
            continue;
        }
        if s.market_stage != "NORMAL" {
            continue;
        }
        if s.asset_class != "CRYPTO" {
            continue;
        }

        let (i, a) = map_venue_symbol(
            &ctx.config.overrides,
            Venue::KuCoin,
            Kind::Future,
            &s.base_currency,
            &s.symbol,
        );
        let state = match s.status.as_ref() {
            "Init" => State::Halted,
            "Open" => State::Open,
            "BeingSettled" => State::Halted,
            "Settled" => State::Halted,
            "Paused" => State::Halted,
            "Closed" => State::Halted,
            "CancelOnly" => State::Halted,
            _ => State::Unspecified,
        };

        let lot_size = Decimal::from(s.lot_size);
        let multiplier = Decimal::try_from(s.multiplier)
            .with_context(|| format!("bad multiplier for {}", s.symbol))?;
        let lot_increment = lot_size * multiplier;
        let min_lot = lot_increment;
        let tick_size = Decimal::try_from(s.tick_size)
            .with_context(|| format!("bad tick_size for {}", s.symbol))?;
        let min_notational = Decimal::ZERO;
        let taker_fee = Decimal::try_from(s.taker_fee_rate)
            .with_context(|| format!("bad taker_fee for {}", s.symbol))?;
        let maker_fee = Decimal::try_from(s.maker_fee_rate)
            .with_context(|| format!("bad maker_fee for {}", s.symbol))?;

        entries.push(Entry {
            asset: a.as_str().to_string(),
            instrument: i.to_string(),
            state: state as i32,
            minimum_lot: min_lot.to_string(),
            lot_increment: lot_increment.to_string(),
            tick_size: tick_size.to_string(),
            minimum_notational: min_notational.to_string(),
            maker_fee: maker_fee.to_string(),
            taker_fee: taker_fee.to_string(),
            fee: Fee::Quote as i32,
            multiplier: multiplier.to_string(),
        });
    }

    Ok(entries)
}

fn null_as_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Currency {
    pub currency: String,
    pub name: String,
    pub full_name: String,
    pub precision: u32,
    pub confirms: Option<u32>,
    pub contract_address: Option<String>,
    pub is_margin_enabled: bool,
    pub is_debit_enabled: bool,
    /// Can be `null` for some currencies; read as an empty Vec.
    #[serde(default, deserialize_with = "null_as_default")]
    pub chains: Vec<Chain>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Chain {
    pub chain_name: String,
    pub chain_id: String,
    pub is_withdraw_enabled: bool,
    pub is_deposit_enabled: bool,
    pub confirms: Option<u32>,
    pub pre_confirms: Option<u32>,
    /// Empty string when the chain has no contract.
    #[serde(default)]
    pub contract_address: Option<String>,
    pub withdraw_precision: Option<u32>,
    #[serde(default)]
    pub need_tag: bool,
}

pub fn subscribe_kucoin_network(
    ctx: ContextRef,
    mut clock: Interval,
) -> watch::Receiver<events::Network> {
    let (tx, rx) = tokio::sync::watch::channel(Default::default());

    spawn(async move {
        loop {
            match fetch_kucoin_network(ctx.clone()).await {
                Ok(v) => {
                    let ev = events::Network { entries: v };
                    let ch = tx.send_if_modified(|prev| {
                        if *prev != ev {
                            *prev = ev;
                            true
                        } else {
                            false
                        }
                    });
                    if ch {
                        debug!("kucoin: network updated");
                    }
                }
                Err(err) => error!("subscribe_kucoin_network(): {err:#}"),
            }

            select! {
                _ = ctx.cancel.cancelled() => return,
                _ = clock.tick() => {}
            }
        }
    });

    rx
}

async fn fetch_kucoin_network(ctx: ContextRef) -> Result<Vec<events::network::Entry>> {
    use events::network::entry::State;

    let res = ctx
        .client
        .get("https://api.kucoin.com/api/v3/currencies")
        .send()
        .await?
        .json::<KucoinResponse<Vec<Currency>>>()
        .await?;

    let s = res
        .data
        .into_iter()
        .map(|c| {
            let w = c.chains.iter().filter(|ch| ch.is_withdraw_enabled).count();
            let d = c.chains.iter().filter(|ch| ch.is_deposit_enabled).count();
            let s = if w == 0 || d == 0 {
                State::Suspended
            } else if w == c.chains.len() && d == c.chains.len() {
                State::Open
            } else {
                State::PartialSuspended
            };
            let (_, a) = map_venue_symbol(
                &ctx.config.overrides,
                Venue::KuCoin,
                Kind::Future,
                &c.currency,
                &c.currency,
            );
            events::network::Entry {
                asset: a.as_str().to_string(),
                state: s as i32,
            }
        })
        .collect();

    Ok(s)
}
