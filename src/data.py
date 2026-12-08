"""Turn Binance aggregated trades into market-order events in one-hour windows."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("HOF_RAW", ROOT / "data" / "raw"))
CFG = json.load(open(ROOT / "data" / "config.json"))
DAY_US = 86_400_000_000
HOUR_US = 3_600_000_000


def load_day(symbol: str, day: str) -> dict:
    z = np.load(RAW / f"{symbol}_{day}.npz")
    return {k: z[k] for k in z.files}


def market_orders(raw: dict, seed: int = 0) -> dict:
    """One event per taker order.

    aggTrades already merge the fills of one taker order at one price. A taker order that walks several price
    levels shows up as several aggTrades with the same timestamp and side; those are merged into one event.
    Events that still share a timestamp (a buy and a sell in the same microsecond) get a uniform offset inside
    that microsecond, from a fixed seed, so event times are strictly increasing as the likelihood requires.
    """
    t, buy, qty = raw["t_us"].astype(np.int64), raw["buy"].astype(bool), raw["qty"].astype(np.float64)
    o = np.lexsort((buy, t))
    t, buy, qty = t[o], buy[o], qty[o]
    new = np.ones(len(t), bool)
    new[1:] = (t[1:] != t[:-1]) | (buy[1:] != buy[:-1])
    gid = np.cumsum(new) - 1
    et, eb = t[new], buy[new]
    eq = np.bincount(gid, weights=qty)
    fills = np.bincount(gid)
    tie = np.zeros(len(et), bool)
    tie[1:] = et[1:] == et[:-1]
    tie[:-1] |= tie[1:]
    rng = np.random.default_rng(seed)
    ts = et.astype(np.float64) + np.where(tie, rng.random(len(et)), 0.0)
    o = np.argsort(ts, kind="stable")
    return {"t_us": ts[o], "buy": eb[o], "qty": eq[o], "levels": fills[o], "n_aggtrades": int(len(t)),
            "n_events": int(len(et)), "n_tied": int(tie.sum())}


def windows(ev: dict, day: str, hours=range(24)):
    """Yield (hour, times in seconds from the window start, buy flags)."""
    import datetime as dt
    d0 = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1_000_000)
    for h in hours:
        a, b = d0 + h * HOUR_US, d0 + (h + 1) * HOUR_US
        i, j = np.searchsorted(ev["t_us"], [a, b])
        yield h, (ev["t_us"][i:j] - a) / 1e6, ev["buy"][i:j]
