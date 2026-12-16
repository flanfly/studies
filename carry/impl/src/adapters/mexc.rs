use std::collections::{HashMap, VecDeque};
use std::str::FromStr;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use chrono::{DateTime, Utc};
use futures::{SinkExt, StreamExt};
use governor::{Quota, RateLimiter};
use hmac::{Hmac, Mac};
use log::{error, warn};
use nonzero_ext::nonzero;
use prost::Message as _;
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use sha2::Sha256;

use tokio::sync::{mpsc, watch};
use tokio::task;
use tokio::time::{Interval, MissedTickBehavior, interval, sleep};
use tokio::{select, spawn};

use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

use super::map_venue_symbol;
use crate::events::Quote;
use crate::{Asset, ContextRef, Kind, Pair, Venue, events, mkid};

pub(crate) mod mexcpb {
    include!(concat!(env!("OUT_DIR"), "/mexc_proto.rs"));
}
pub(crate) use mexcpb::PushDataV3ApiWrapper;

#[derive(Serialize)]
struct MexcSubscribe {
    method: String,
    params: Vec<String>,
    id: String,
}

async fn subscribe_mexc_bbo_batch(
    ctx: ContextRef,
    qtx: mpsc::Sender<Quote>,
    tickers: HashMap<String, Pair>,
) -> Result<()> {
    let (conn, _) = connect_async("wss://wbs-api.mexc.com/ws").await?;
    let (mut tx, mut rx) = conn.split();
    let cfg = &ctx.config;

    // mexc sends no welcome frame; it just drops the connection if it sees no PING within 30s
    let mut keep_alive = interval(Duration::from_secs(30));
    keep_alive.set_missed_tick_behavior(MissedTickBehavior::Delay);

    // no burst: a 30-message burst makes mexc reject some subscriptions
    let sub_limit =
        RateLimiter::direct(Quota::per_second(nonzero!(30u32)).allow_burst(nonzero!(1u32)));
    // (attempts, msg)
    let mut out_queue = VecDeque::<(usize, MexcSubscribe)>::default();
    // id -> (deadline, attempts, msg)
    let mut ack_queue = HashMap::<String, (Instant, usize, MexcSubscribe)>::default();

    // fill out queue with subscription msgs
    out_queue.extend(tickers.iter().map(|(i, _)| {
        (
            0,
            MexcSubscribe {
                method: "SUBSCRIPTION".to_string(),
                params: vec![format!(
                    "spot@public.aggre.bookTicker.v3.api.pb@100ms@{}",
                    i.to_uppercase()
                )],
                id: mkid(),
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
                        bail!("mexc: no ack for {} after {attempts} attempts", msg.params[0]);
                    }
                    out_queue.push_back((attempts, msg));
                }
            }

            _ = qtx.closed() => return Ok(()),

            _ = keep_alive.tick() => {
                let msg = json!({"method": "PING"}).to_string();
                let _ = tx.send(Message::Text(msg.into())).await;
            }

            _ = sub_limit.until_ready(), if !out_queue.is_empty() => {
                let (attempts, msg) = out_queue.pop_front().unwrap();
                let Ok(msgstr) = serde_json::to_string(&msg) else {
                    error!("mexc encode failed");
                    continue;
                };
                tx.send(Message::Text(msgstr.into())).await?;

                let to = Instant::now() + Duration::from_secs(5);
                ack_queue.insert(msg.id.clone(), (to, attempts + 1, msg));
            }

            m = rx.next() => {
                let m = match m {
                    Some(Ok(m)) => m,
                    Some(Err(err)) => {
                        bail!("mexc recv failed: {}", err);
                    }
                    None => {
                        bail!("mexc disconnected");
                    }
                };

                match m {
                    Message::Binary(payload) => {
                        let Ok(ev) = PushDataV3ApiWrapper::decode(&payload[..]) else {
                            error!("mexc ill-formed push");
                            continue;
                        };
                        let key = ev.symbol.as_deref().unwrap_or_default().to_lowercase();
                        let Some(p) = tickers.get(&key) else {
                            error!("mexc unknown symbol {:?}", ev.symbol);
                            continue;
                        };

                        let now = Utc::now();
                        let q = Quote::from_mexc(now, p.clone(), key.as_str().into(), ev);
                        if qtx.send(q).await.is_err() {
                            return Ok(());
                        }
                    }

                    Message::Text(s) => {
                        let Ok(m) = serde_json::from_str::<Value>(s.as_str()) else {
                            error!("mexc ill-formed message {s}");
                            continue;
                        };

                        if m.get("msg").and_then(|v| v.as_str()) == Some("PONG") {
                            // do nothing
                        } else if let Some(code) = m.get("code") {
                            // remove from ack
                            let id = m.get("id").and_then(|v| v.as_str()).unwrap_or_default();
                            let Some((_, attempts, sub)) = ack_queue.remove(id) else {
                                error!("mexc ack for unknown msg");
                                continue;
                            };

                            if code.as_i64() == Some(0) {
                                // subscribed
                            } else if attempts < cfg.execution.max_attempts {
                                error!("mexc subscription failed, retrying: {}", sub.params[0]);
                                out_queue.push_back((attempts, sub));
                            } else {
                                bail!("mexc subscription failed, giving up: {}", sub.params[0]);
                            }
                        } else {
                            error!("mexc unknown msg shape {m:?}");
                        }
                    }

                    Message::Ping(_) | Message::Pong(_) => continue,
                    Message::Frame(_) => {
                        warn!("mexc frame");
                        continue;
                    }
                    Message::Close(_) => {
                        bail!("mexc disconnected");
                    }
                }
            }
        }
    }
}

pub(crate) fn subscribe_mexc_bbo(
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
            let mut queue = univ.borrow_and_update().values().cloned().collect::<Vec<_>>();
            let mut rules = mkt
                .wait_for(|mkt| mkt.rules.is_some())
                .await
                .unwrap()
                .rules
                .clone()
                .unwrap();

            loop {
                log::debug!("mexc: subscribe to {} order books", queue.len());

                for b in queue.chunks(rules.subscriptions_per_connection as usize) {
                    let b = b
                        .iter()
                        .map(|p| (p.spot.instrument.symbol().to_owned(), p.clone()))
                        .collect::<Vec<_>>();

                    conn_limit.until_ready().await;

                    let h = js.spawn(subscribe_mexc_bbo_batch(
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
                            log::debug!("mexc: universe changed, restart subscriptions");
                            js.shutdown().await;
                            continue 'outer;
                        }

                        Err(err) => return,
                    },

                    res = mkt.changed() => match res {
                        Ok(()) => {
                            log::debug!("mexc: exchange rules changed, restart subscriptions");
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

/// MEXC documents some scalar fields as strings (e.g. `st: "false"`,
/// `tradeSideType: "1"`) but the live endpoint returns real JSON scalars.
/// Accept either representation so a change of form does not fail the whole
/// response.
fn de_bool<'de, D>(de: D) -> std::result::Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum BoolOrString {
        Bool(bool),
        String(String),
    }
    match BoolOrString::deserialize(de)? {
        BoolOrString::Bool(b) => Ok(b),
        BoolOrString::String(s) => s.parse().map_err(serde::de::Error::custom),
    }
}

fn de_u32<'de, D>(de: D) -> std::result::Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum U32OrString {
        U32(u32),
        String(String),
    }
    match U32OrString::deserialize(de)? {
        U32OrString::U32(n) => Ok(n),
        U32OrString::String(s) => s.parse().map_err(serde::de::Error::custom),
    }
}

/// `GET /api/v3/exchangeInfo` -- the exchange's trading rules.
///
/// Only the fields we consume are modelled; serde ignores the rest
/// (`orderTypes`, `permissions`, `conceptPlates`, ...) so the struct keeps
/// working as MEXC adds fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MexcExchangeInfo {
    #[serde(default)]
    timezone: String,
    #[serde(default)]
    server_time: u64,
    #[serde(default)]
    rate_limits: Vec<MexcRateLimit>,
    symbols: Vec<MexcSymbol>,
}

/// A rate-limit rule from `exchangeInfo.rateLimits`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MexcRateLimit {
    #[serde(default)]
    rate_limit_type: String,
    interval: String,
    #[serde(default)]
    interval_num: u32,
    limit: u32,
}

/// A single tradable pair from `exchangeInfo`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MexcSymbol {
    symbol: String,
    status: String,
    #[serde(deserialize_with = "de_bool")]
    st: bool,
    #[serde(deserialize_with = "de_u32")]
    trade_side_type: u32,
    base_asset: String,
    base_asset_precision: u32,
    quote_asset: String,
    #[serde(default)]
    quote_asset_precision: u32,
    is_spot_trading_allowed: bool,
    #[serde(default)]
    is_margin_trading_allowed: bool,
    base_size_precision: String,
    quote_amount_precision: String,
    #[serde(default)]
    max_quote_amount: String,
    maker_commission: String,
    taker_commission: String,
    #[serde(default)]
    full_name: String,
    #[serde(default)]
    filters: Vec<MexcFilter>,
    quote_precision: u32,
}

/// A trading rule attached to a symbol. MEXC emits different filter
/// types (`PRICE_FILTER`, `LOT_SIZE`, `MIN_NOTIONAL`, ...) in the same
/// array, so every field is optional and we key off `filter_type`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MexcFilter {
    #[serde(default)]
    filter_type: String,
    #[serde(default)]
    min_price: Option<String>,
    #[serde(default)]
    max_price: Option<String>,
    #[serde(default)]
    tick_size: Option<String>,
    #[serde(default)]
    min_qty: Option<String>,
    #[serde(default)]
    max_qty: Option<String>,
    #[serde(default)]
    step_size: Option<String>,
    #[serde(default)]
    min_notional: Option<String>,
    #[serde(default)]
    bid_multiplier_up: Option<String>,
    #[serde(default)]
    ask_multiplier_down: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MexcCurrency {
    coin: String,
    #[serde(default)]
    network_list: Vec<MexcNetwork>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MexcNetwork {
    #[serde(default)]
    deposit_enable: bool,
    #[serde(default)]
    withdraw_enable: bool,
}

pub fn subscribe_mexc_market(
    ctx: ContextRef,
    mut clock: Interval,
) -> watch::Receiver<events::Market> {
    let (tx, rx) = tokio::sync::watch::channel(Default::default());

    spawn(async move {
        loop {
            match fetch_mexc_market(ctx.clone()).await {
                Ok((v, rl)) => {
                    let ev = events::Market {
                        entries: v,
                        rules: Some(events::market::Rules {
                            messages_per_second: rl,
                            subscriptions_per_connection: 30,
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
                        log::debug!("mexc: market updated");
                    }
                }
                Err(err) => error!("subscribe_mexc_market(): {err}"),
            }

            select! {
                _ = ctx.cancel.cancelled() => return,
                _ = clock.tick() => {}
            }
        }
    });

    rx
}

pub async fn fetch_mexc_market(ctx: ContextRef) -> Result<(Vec<events::market::Entry>, u32)> {
    use events::market::{
        Entry,
        entry::{Fee, State},
    };

    let res = ctx
        .client
        .get("https://api.mexc.com/api/v3/exchangeInfo")
        .send()
        .await?
        .json::<MexcExchangeInfo>()
        .await?;

    let rate_limit = res
        .rate_limits
        .iter()
        .find(|r| r.interval.eq_ignore_ascii_case("second"))
        .map(|r| r.limit)
        .unwrap_or(30);

    let mut entries = Vec::new();

    for s in res.symbols {
        if s.quote_asset.to_lowercase() != "usdt" {
            continue;
        }

        let (i, a) = map_venue_symbol(
            &ctx.config.overrides,
            Venue::MEXC,
            Kind::Spot,
            &s.base_asset,
            &s.symbol,
        );
        let state = match (
            s.st,
            s.trade_side_type,
            s.status.as_str(),
            s.is_spot_trading_allowed,
        ) {
            (_, _, _, false) => State::Halted,
            (_, _, "2" | "3", _) => State::Halted,
            (_, 2, _, _) => State::Halted, // buy only: cannot reduce a long
            (_, 3 | 4, _, _) => State::ReduceOnly, // sell only, close only
            (true, 1, "1", true) => State::ReduceOnly,
            (false, 1, "1", true) => State::Open,
            _ => {
                error!(
                    "mexc {}: unknown state ({}, {}, {})",
                    s.symbol, s.status, s.trade_side_type, s.st
                );
                State::Halted
            }
        };

        // `Decimal::new` panics when the scale exceeds 28.
        if s.base_asset_precision > 28 || s.quote_precision > 28 {
            error!(
                "mexc {} precision out of range (base={}, quote={}), skipping",
                s.symbol, s.base_asset_precision, s.quote_precision
            );
            continue;
        }

        let lot_increment = Decimal::new(1, s.base_asset_precision);
        let tick_size = Decimal::new(1, s.quote_precision);
        let Ok(min_lot) = Decimal::from_str(&s.base_size_precision) else {
            error!("{}: invalid base_size_precision", s.symbol);
            continue;
        };
        let Ok(min_notional) = Decimal::from_str(&s.quote_amount_precision) else {
            error!("{}: invalid quote_amount_precision", s.symbol);
            continue;
        };
        let Ok(taker_fee) = Decimal::from_str(&s.taker_commission) else {
            error!("{}: invalid taker_commission", s.symbol);
            continue;
        };
        let Ok(maker_fee) = Decimal::from_str(&s.maker_commission) else {
            error!("{}: invalid maker_commission", s.symbol);
            continue;
        };
        let min_lot = ((min_lot / lot_increment).ceil() * lot_increment).max(lot_increment);

        entries.push(Entry {
            asset: a.as_str().to_string(),
            instrument: i.to_string(),
            state: state as i32,
            minimum_lot: min_lot.to_string(),
            lot_increment: lot_increment.to_string(),
            tick_size: tick_size.to_string(),
            minimum_notational: min_notional.to_string(),
            maker_fee: maker_fee.to_string(),
            taker_fee: taker_fee.to_string(),
            fee: Fee::Quote as i32,
            multiplier: Decimal::ONE.to_string(),
        });
    }

    Ok((entries, rate_limit))
}

pub fn subscribe_mexc_network(
    ctx: ContextRef,
    mut clock: Interval,
) -> watch::Receiver<events::Network> {
    let (tx, rx) = tokio::sync::watch::channel(Default::default());

    spawn(async move {
        loop {
            match fetch_mexc_network(ctx.clone()).await {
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
                        log::debug!("mexc: network updated");
                    }
                }
                Err(err) => error!("subscribe_mexc_network(): {err}"),
            }

            select! {
                _ = ctx.cancel.cancelled() => return,
                _ = clock.tick() => {}
            }
        }
    });

    rx
}

// `/capital/config/getall` is a signed endpoint, so we need the
// `MEXC_ACCESS_KEY` / `MEXC_SECRET_KEY` from the configuration.
async fn fetch_mexc_network(ctx: ContextRef) -> Result<Vec<events::network::Entry>> {
    use events::network::entry::State;

    let query = format!(
        "timestamp={}",
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis()
    );
    let mut mac = Hmac::<Sha256>::new_from_slice(ctx.config.mexc.secret_key.as_bytes())?;
    mac.update(query.as_bytes());
    let signature: String = mac
        .finalize()
        .into_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();

    let res = ctx
        .client
        .get(format!(
            "https://api.mexc.com/api/v3/capital/config/getall?{query}&signature={signature}"
        ))
        .header("X-MEXC-APIKEY", &ctx.config.mexc.access_key)
        .send()
        .await?
        .json::<Vec<MexcCurrency>>()
        .await?;

    let s = res
        .into_iter()
        .map(|c| {
            let w = c.network_list.iter().filter(|n| n.withdraw_enable).count();
            let d = c.network_list.iter().filter(|n| n.deposit_enable).count();
            let s = if w == 0 || d == 0 {
                State::Suspended
            } else if w == c.network_list.len() && d == c.network_list.len() {
                State::Open
            } else {
                State::PartialSuspended
            };
            let (_, a) =
                map_venue_symbol(&ctx.config.overrides, Venue::MEXC, Kind::Spot, &c.coin, &c.coin);
            events::network::Entry {
                asset: a.as_str().to_string(),
                state: s as i32,
            }
        })
        .collect();

    Ok(s)
}
