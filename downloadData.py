import requests
import pandas as pd
import time
from datetime import datetime

SYMBOL = "BTCUSDT"
INTERVAL = "1d"
START = "2017-08-17"
OUT = "data/btc_usdt_1d.csv"

def to_ms(date_str):
    return int(datetime.strptime(date_str, "%Y-%m-%d").timestamp() * 1000)

def download_klines(symbol, interval, start_date):
    url = "https://api.binance.com/api/v3/klines"
    start_time = to_ms(start_date)
    all_rows = []

    while True:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_time,
            "limit": 1000
        }

        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()

        if not data:
            break

        all_rows.extend(data)
        start_time = data[-1][0] + 1

        print(f"Pobrano: {len(all_rows)} świec | ostatnia data: {pd.to_datetime(data[-1][0], unit='ms')}")
        time.sleep(0.2)

        if len(data) < 1000:
            break

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"
    ]

    df = pd.DataFrame(all_rows, columns=columns)

    numeric_cols = [
        "open", "high", "low", "close", "volume",
        "quote_asset_volume", "number_of_trades",
        "taker_buy_base_volume", "taker_buy_quote_volume"
    ]

    df["date"] = pd.to_datetime(df["open_time"], unit="ms")
    df[numeric_cols] = df[numeric_cols].astype(float)

    df = df[[
        "date", "open", "high", "low", "close", "volume",
        "quote_asset_volume", "number_of_trades",
        "taker_buy_base_volume", "taker_buy_quote_volume"
    ]]

    return df

if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)

    df = download_klines(SYMBOL, INTERVAL, START)
    df.to_csv(OUT, index=False)

    print("\nZapisano:", OUT)
    print(df.head())
    print(df.tail())
    print(df.shape)