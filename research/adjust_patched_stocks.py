#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
⚖️ 為補齊之 228 檔標的計算並套用還原權息因子 (Adj_Factor)
=============================================================================
資料來源：
  1. 證交所 TWT49U 除權息計算結果表 (涵蓋已下市上市股之除權息前收盤價與參考價)
  2. FinMind taiwan_stock_dividend (補齊現存新股 / 上櫃股之除權息紀錄)
=============================================================================
"""

import os
import re
import time
import pickle
import requests
import pandas as pd
from FinMind.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_SURVIVOR_DB = os.path.join(BASE_DIR, "backup", "twse_clean_data_adj_no_delisted.pkl")
TARGET_DB = os.path.join(BASE_DIR, "backup", "twse_clean_data_adj.pkl")
CACHE_PATH = os.path.join(BASE_DIR, "research", "delisted_patch_cache.pkl")


def parse_roc_date(roc_str: str):
    """將 '109年07月07日' 轉為 pd.Timestamp"""
    m = re.match(r"(\d+)年(\d+)月(\d+)日", str(roc_str).strip())
    if not m:
        return None
    y = int(m.group(1)) + 1911
    return pd.Timestamp(year=y, month=int(m.group(2)), day=int(m.group(3)))


def fetch_twse_exright_events() -> dict:
    """從證交所 TWT49U 逐年抓取 2019-06-01 至今全市場上市除權息事件"""
    events = {}
    ranges = [
        ("20190601", "20191231"),
        ("20200101", "20201231"),
        ("20210101", "20211231"),
        ("20220101", "20221231"),
        ("20230101", "20231231"),
        ("20240101", "20241231"),
        ("20250101", "20251231"),
        ("20260101", "20261126"),
    ]
    for s_dt, e_dt in ranges:
        url = f"https://www.twse.com.tw/rwd/zh/exRight/TWT49U?response=json&startDate={s_dt}&endDate={e_dt}"
        rows = []
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=45)
                rows = r.json().get("data", [])
                break
            except Exception as e:
                print(f"  ⚠️ {s_dt}~{e_dt} 第 {attempt+1} 次重試 ({e})")
                time.sleep(2)
        for row in rows:
            if len(row) < 5:
                continue
            dt = parse_roc_date(row[0])
            tk = str(row[1]).strip()
            try:
                prev_c = float(str(row[3]).replace(",", ""))
                ref_c = float(str(row[4]).replace(",", ""))
            except ValueError:
                continue
            if dt is not None and prev_c > 0 and ref_c > 0 and ref_c <= prev_c * 1.05:
                factor = ref_c / prev_c
                events.setdefault(tk, []).append((dt, factor))
        time.sleep(0.5)
    return events


def fetch_finmind_exright_events(dl: DataLoader, ticker: str, df_price: pd.DataFrame) -> list:
    """透過 FinMind 除權息表與前一日收盤價估算還原因子"""
    ev_list = []
    try:
        div = dl.taiwan_stock_dividend(stock_id=ticker, start_date="2019-06-01")
        if div is None or div.empty:
            return ev_list
        for _, row in div.iterrows():
            cash = float(row.get("CashEarningsDistribution") or 0) + float(row.get("CashStatutorySurplusDistribution") or 0)
            stock = float(row.get("StockEarningsDistribution") or 0) + float(row.get("StockStatutorySurplusDistribution") or 0)
            if cash <= 0 and stock <= 0:
                continue
            dt_str = str(row.get("CashExDividendTradingDate") or "").strip() or str(row.get("StockExDividendTradingDate") or "").strip()
            if not dt_str or dt_str == "None":
                continue
            ex_dt = pd.Timestamp(dt_str)
            prev_rows = df_price[df_price["Date"] < ex_dt]
            if prev_rows.empty:
                continue
            prev_c = float(prev_rows["Close"].iloc[-1])
            if prev_c > cash and prev_c > 0:
                ref_c = (prev_c - cash) / (1.0 + stock / 10.0)
                if ref_c > 0:
                    ev_list.append((ex_dt, ref_c / prev_c))
    except Exception:
        pass
    return ev_list


def apply_adj_factors(df: pd.DataFrame, ev_list: list) -> pd.DataFrame:
    """由新到舊套用除權息還原因子"""
    out = df.copy()
    out["Adj_Factor"] = 1.0
    if not ev_list:
        return out

    # 去重並依日期由新到舊排序
    unique_ev = {}
    for dt, fac in ev_list:
        unique_ev[dt] = fac
    for dt in sorted(unique_ev.keys(), reverse=True):
        fac = unique_ev[dt]
        mask = out["Date"] < dt
        out.loc[mask, "Adj_Factor"] = out.loc[mask, "Adj_Factor"] * fac

    for col in ["Open", "High", "Low", "Close"]:
        out[col] = out[col] * out["Adj_Factor"]
    return out


def main():
    if not os.path.exists(BASE_SURVIVOR_DB) or not os.path.exists(CACHE_PATH):
        print("❌ 找不到原始備份資料庫或補齊暫存檔。")
        return

    print("📦 讀取原始純淨資料庫與補齊暫存...")
    df_base = pd.read_pickle(BASE_SURVIVOR_DB)
    with open(CACHE_PATH, "rb") as f:
        cache = pickle.load(f)

    patched_items = {k: v for k, v in cache.items() if isinstance(v, pd.DataFrame) and not v.empty}
    print(f"✅ 待還原處理之補齊標的: {len(patched_items)} 檔")

    print("🌐 下載證交所 TWT49U 歷史除權息結果表...")
    twse_events = fetch_twse_exright_events()
    print(f"✅ 取得證交所除權息標的紀錄: {len(twse_events)} 檔")

    dl = DataLoader()
    adjusted_dfs = []
    adj_count = 0

    for idx, (tk, df_raw) in enumerate(sorted(patched_items.items()), 1):
        ev_list = list(twse_events.get(tk, []))
        # 若證交所無紀錄（可能為上櫃股），且為現存或有需要時嘗試 FinMind 除權息表
        if not ev_list:
            ev_list = fetch_finmind_exright_events(dl, tk, df_raw)
            time.sleep(0.05)

        df_adj = apply_adj_factors(df_raw, ev_list)
        if ev_list:
            adj_count += 1
        adjusted_dfs.append(df_adj)

    print(f"⚖️ 完成還原計算！共有 {adj_count} 檔套用真實除權息還原因子。")

    df_new = pd.concat(adjusted_dfs, ignore_index=True)
    df_merged = pd.concat([df_base, df_new], ignore_index=True)
    df_merged = df_merged.drop_duplicates(subset=["Ticker", "Date"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    df_merged.to_pickle(TARGET_DB)
    print(f"💾 已更新寫入 {TARGET_DB} (總標的: {df_merged['Ticker'].nunique()} 檔, 總筆數: {len(df_merged):,})")


if __name__ == "__main__":
    main()
