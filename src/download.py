"""Download Binance spot aggregated trades (one row per taker order and price level) and keep what the model needs.

    python src/download.py

Source: Binance public market data (data.binance.vision), the bulk version of the REST endpoint /api/v3/aggTrades.
No API key. Each daily zip is checked against Binance's published SHA-256 checksum.
Writes data/raw/{SYMBOL}_{DAY}.npz with:
    t_us  int64   trade time in microseconds since the Unix epoch
    buy   bool    True when the taker (the market order) was a buyer
    qty   float32 base-asset quantity
    px    float64 price
"""
import hashlib
import io
import json
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "numpy", "pandas"])
    import numpy as np
    import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
CFG = json.load(open(ROOT / "data" / "config.json"))
UA = {"User-Agent": "Mozilla/5.0 (hawkes-order-flow research script)"}
COLS = ["agg_id", "price", "qty", "first_id", "last_id", "time", "is_buyer_maker", "best_match"]


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                return r.read()
        except Exception as e:
            print(f"  retry {attempt + 1}: {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def one(symbol, day):
    out = RAW / f"{symbol}_{day}.npz"
    if out.exists():
        print(f"{symbol} {day}: already downloaded")
        return
    url = CFG["source"].format(symbol=symbol, day=day)
    blob = get(url)
    check = get(url + ".CHECKSUM").decode().split()[0]
    digest = hashlib.sha256(blob).hexdigest()
    if digest != check:
        raise RuntimeError(f"checksum mismatch for {url}")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = z.read(z.namelist()[0])
    first = raw[:200].decode(errors="ignore")
    header = 0 if first[:1].isalpha() else None
    df = pd.read_csv(io.BytesIO(raw), header=header, names=None if header == 0 else COLS)
    df.columns = COLS
    t = df["time"].to_numpy(np.int64)
    if t.max() < 10**14:  # older files are in milliseconds
        t = t * 1000
    buy = ~df["is_buyer_maker"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    np.savez_compressed(out, t_us=t, buy=buy, qty=df["qty"].to_numpy(np.float32), px=df["price"].to_numpy(np.float64))
    print(f"{symbol} {day}: {len(df):,} aggTrades, {len(blob) / 1e6:.0f} MB zip, checksum ok")


if __name__ == "__main__":
    for s in CFG["symbols"]:
        for d in CFG["days"]:
            one(s, d)
    print("done")
