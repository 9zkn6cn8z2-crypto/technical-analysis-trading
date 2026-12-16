#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
🩹 補齊 2020 年後已下市/下櫃台股歷史資料 (消除存活者偏差)
=============================================================================
功能：
  1. 比對現有 backup/twse_clean_data_adj.pkl 與 FinMind 全市場股票清單
  2. 透過證交所終止上市 API 預先排除 2020 年前已下市的舊股，節省請求額度
  3. 透過 FinMind (taiwan_stock_daily) 下載缺漏標的 2019-06-01 至今之日 K
  4. 轉換為與 twse_clean_data_adj.pkl 完全相容之欄位格式並合併寫回（支援斷點續傳）
=============================================================================
"""

import os
import sys
import time
import pickle
import requests
import pandas as pd
from FinMind.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "backup", "twse_clean_data_adj.pkl")
BACKUP_PATH = os.path.join(BASE_DIR, "backup", "twse_clean_data_adj_no_delisted.pkl")
CACHE_PATH = os.path.join(BASE_DIR, "research", "delisted_patch_cache.pkl")

START_DATE = "2019-06-01"
END_DATE = "2026-11-26"


def get_pre2020_twse_delisted() -> set:
    """取得 2020 年 (民國 109 年) 以前已終止上市的股票代號，避免浪費額度"""
    pre2020 = set()
    try:
        r = requests.get(
            "https://www.twse.com.tw/rwd/zh/company/suspendListing?response=json",
            timeout=15
        )
        rows = r.json().get("data", [])
        for row in rows:
            if len(row) >= 3:
                roc_date = str(row[0]).strip()
                ticker = str(row[2]).strip()
                parts = roc_date.split("/")
                if parts[0].isdigit() and int(parts[0]) < 109:
                    pre2020.add(ticker)
    except Exception as e:
        print(f"⚠️ 無法取得證交所終止上市清單（略過預過濾）: {e}")
    return pre2020


def convert_finmind_df(raw_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """將 FinMind 日 K 資料轉換為 twse_clean_data_adj.pkl 標準欄位格式"""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = pd.DataFrame({
        "Date": pd.to_datetime(raw_df["date"]).dt.tz_localize(None),
        "Open": pd.to_numeric(raw_df["open"], errors="coerce").astype("float64"),
        "High": pd.to_numeric(raw_df["max"], errors="coerce").astype("float64"),
        "Low": pd.to_numeric(raw_df["min"], errors="coerce").astype("float64"),
        "Close": pd.to_numeric(raw_df["close"], errors="coerce").astype("float64"),
        "Volume": pd.to_numeric(raw_df["Trading_Volume"], errors="coerce").fillna(0).astype("int64"),
        "Adj_Factor": 1.0,
        "Ticker": str(ticker),
    })
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    df = df[(df["Volume"] > 0) & (df["Close"] > 0)].copy()
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)
    return df


def main():
    if not os.path.exists(DB_PATH):
        print(f"❌ 找不到資料庫: {DB_PATH}")
        sys.exit(1)

    print(f"📦 讀取現有資料庫: {DB_PATH} ...")
    df_existing = pd.read_pickle(DB_PATH)
    existing_tickers = set(df_existing["Ticker"].astype(str).unique())
    print(f"✅ 現有標的數: {len(existing_tickers)} 檔 ({len(df_existing):,} 筆日 K)")

    dl = DataLoader()
    info = dl.taiwan_stock_info()
    sub = info[info["type"].isin(["twse", "tpex"])].copy()
    sub["stock_id"] = sub["stock_id"].astype(str)
    sub = sub[sub["stock_id"].str.match(r"^\d{4}$")]
    sub = sub[~sub["stock_id"].str.startswith("00")]
    all_candidates = set(sub["stock_id"].unique())

    pre2020_twse = get_pre2020_twse_delisted()
    candidates = sorted((all_candidates - existing_tickers) - pre2020_twse)
    print(f"🔍 全市場 4 位數普通股: {len(all_candidates)} | 已排除 2020 前下市上市股: {len(pre2020_twse & (all_candidates - existing_tickers))}")
    print(f"🎯 待補抓候選標的: {len(candidates)} 檔")

    # 讀取斷點暫存
    cache = {}
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "rb") as f:
                cache = pickle.load(f)
            print(f"💾 已載入斷點暫存: {len(cache)} 檔已處理過")
        except Exception:
            cache = {}

    todo = [tk for tk in candidates if tk not in cache]
    print(f"🚀 本次尚需下載: {len(todo)} 檔")

    rate_limited = False
    for idx, tk in enumerate(todo, 1):
        try:
            raw = dl.taiwan_stock_daily(stock_id=tk, start_date=START_DATE, end_date=END_DATE)
            conv = convert_finmind_df(raw, tk)
            if conv.empty or len(conv) < 60 or conv["Date"].max() < pd.Timestamp("2020-01-01"):
                cache[tk] = None
                status = "略過 (2020後無有效交易或不足60日)"
            else:
                cache[tk] = conv
                status = f"成功 {len(conv)} 筆 ({conv['Date'].min().strftime('%Y-%m-%d')} ~ {conv['Date'].max().strftime('%Y-%m-%d')})"
            print(f"[{idx}/{len(todo)}] {tk}: {status}", flush=True)
        except Exception as e:
            err_str = str(e)
            print(f"[{idx}/{len(todo)}] {tk}: ❌ 失敗 ({err_str[:80]})", flush=True)
            if "402" in err_str or "429" in err_str or "limit" in err_str.lower() or "rate" in err_str.lower():
                print("⚠️ 觸及 FinMind 免費請求頻率上限，保存進度並先合併已下載資料。")
                rate_limited = True
                break

        if idx % 20 == 0:
            with open(CACHE_PATH, "wb") as f:
                pickle.dump(cache, f)
        time.sleep(0.15)

    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)

    valid_dfs = [v for v in cache.values() if isinstance(v, pd.DataFrame) and not v.empty]
    print(f"\n📊 暫存中累計有效補齊標的: {len(valid_dfs)} 檔")

    if not valid_dfs:
        print("ℹ️ 沒有新的有效標的需要寫入。")
        return

    if not os.path.exists(BACKUP_PATH):
        print(f"🛡️ 建立原始資料庫備份: {BACKUP_PATH}")
        df_existing.to_pickle(BACKUP_PATH)

    df_new = pd.concat(valid_dfs, ignore_index=True)
    df_merged = pd.concat([df_existing, df_new], ignore_index=True)
    df_merged = df_merged.drop_duplicates(subset=["Ticker", "Date"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)

    df_merged.to_pickle(DB_PATH)
    new_tickers_count = df_merged["Ticker"].nunique()
    print(f"✅ 資料庫補齊完成！總標的數: {len(existing_tickers)} -> {new_tickers_count} 檔 | 總筆數: {len(df_merged):,}")
    if rate_limited:
        print("💡 提示：因觸及小時額度限制尚未全數抓完，1 小時後可再次執行本腳本從斷點續傳。")


if __name__ == "__main__":
    main()
