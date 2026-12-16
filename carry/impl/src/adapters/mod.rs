use std::collections::HashMap;

use crate::state::{Asset, Direction, Instrument, Kind, Venue};

pub(crate) mod kucoin;
pub(crate) mod mexc;

pub fn map_venue_symbol(
    overrides: &HashMap<(Venue, String), Asset>,
    venue: Venue,
    kind: Kind,
    base: impl AsRef<str>,
    symbol: impl AsRef<str>,
) -> (Instrument, Asset) {
    let symbol = symbol.as_ref().to_lowercase();
    let base = base.as_ref().to_lowercase();
    let dir = match kind {
        Kind::Spot => Direction::Long,
        Kind::Future => Direction::Short,
    };

    match overrides.get(&(venue, base.clone())) {
        Some(a) => (Instrument::new(kind, venue, symbol, dir), *a),
        None => (
            Instrument::new(kind, venue, symbol, dir),
            Asset::from(base.as_str()),
        ),
    }
}
