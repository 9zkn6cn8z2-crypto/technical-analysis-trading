#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 FinMind 補齊 2014-06-01 至今已下市/下櫃之 4 位數普通股日 K 線，
存入 research/delisted_patch_10y_cache.pkl 供 11 年回測消除存活者偏差。
"""

import os
import sys
import time
import pickle
import requests
import pandas as pd
from FinMind.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config

CACHE_PATH = os.path.join(ROOT_DIR, "research", "delisted_patch_10y_cache.pkl")
START_DATE = "2014-06-01"
END_DATE = "2026-12-16"


def get_pre2014_twse_delisted() -> set:
    pre = set()
    try:
        r = requests.get("https://www.twse.com.tw/rwd/zh/company/suspendListing?response=json", timeout=15)
        for row in r.json().get("data", []):
            if len(row) >= 3:
                parts = str(row[0]).strip().split("/")
                if parts[0].isdigit() and int(parts[0]) < 103:
                    pre.add(str(row[2]).strip())
    except Exception:
        pass
    return pre


def to_ohlcv_df(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = pd.DataFrame({
        "Date": pd.to_datetime(raw["date"]).dt.tz_localize(None),
        "Open": pd.to_numeric(raw["open"], errors="coerce"),
        "High": pd.to_numeric(raw["max"], errors="coerce"),
        "Low": pd.to_numeric(raw["min"], errors="coerce"),
        "Close": pd.to_numeric(raw["close"], errors="coerce"),
        "Volume": pd.to_numeric(raw["Trading_Volume"], errors="coerce").fillna(0),
    }).dropna()
    df = df[(df["Volume"] > 0) & (df["Close"] > 0)].sort_values("Date").drop_duplicates("Date")
    return df.set_index("Date")


def main():
    with open(config.STATIC_DB_FILE, "rb") as f:
        live_db = pickle.load(f)
    live_codes = {k.split(".")[0] for k in live_db.keys()}

    dl = DataLoader()
    info = dl.taiwan_stock_info()
    sub = info[info["type"].isin(["twse", "tpex"])].copy()
    sub["stock_id"] = sub["stock_id"].astype(str)
    sub = sub[sub["stock_id"].str.match(r"^\d{4}$") & ~sub["stock_id"].str.startswith("00")]
    all_codes = set(sub["stock_id"].unique())

    pre2014 = get_pre2014_twse_delisted()
    candidates = sorted((all_codes - live_codes) - pre2014)
    print(f"🎯 待補齊候選標的: {len(candidates)} 檔（已排除 2014 前下市上市股）", flush=True)

    cache = {}
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "rb") as f:
                cache = pickle.load(f)
        except Exception:
            cache = {}

    todo = [c for c in candidates if c not in cache]
    print(f"🚀 本次需從 FinMind 下載: {len(todo)} 檔", flush=True)

    for idx, code in enumerate(todo, 1):
        try:
            raw = dl.taiwan_stock_daily(stock_id=code, start_date=START_DATE, end_date=END_DATE)
            df = to_ohlcv_df(raw)
            if df.empty or len(df) < 120 or df.index.max() < pd.Timestamp("2015-07-01"):
                cache[code] = None
            else:
                cache[code] = df
            if idx % 25 == 0 or idx == len(todo):
                valid_cnt = sum(1 for v in cache.values() if isinstance(v, pd.DataFrame) and not v.empty)
                print(f"   [{idx}/{len(todo)}] 累計有效補齊: {valid_cnt} 檔", flush=True)
                with open(CACHE_PATH, "wb") as f:
                    pickle.dump(cache, f)
        except Exception as e:
            err = str(e)
            print(f"   [{idx}/{len(todo)}] {code} 失敗: {err[:80]}", flush=True)
            if any(x in err.lower() for x in ("402", "429", "limit", "rate")):
                print("⚠️ 觸及 FinMind 額度上限，已保存斷點。", flush=True)
                break
        time.sleep(0.15)

    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)
    valid_cnt = sum(1 for v in cache.values() if isinstance(v, pd.DataFrame) and not v.empty)
    print(f"✅ FinMind 下市櫃補齊完成！有效標的共 {valid_cnt} 檔，已存至 {CACHE_PATH}", flush=True)


if __name__ == "__main__":
    main()
