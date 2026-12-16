#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
📦 全市場向後復權還原資料庫自動更新器 (core/db_updater.py)
=============================================================================
功能：
  1. 向證交所與櫃買中心取得全市場上市、上櫃 4 碼普通股與 0050 清單
  2. 分批向 Yahoo Finance 下載近 360 天向後復權還原 (auto_adjust=True) 日線
  3. 原子化寫入 config.STATIC_DB_FILE (data/live_static_db.pkl)
=============================================================================
"""

import os
import time
import pickle
import logging
import warnings
import datetime
import urllib3
import pandas as pd
import yfinance as yf
import requests

from config import STATIC_DB_FILE, DATA_DIR

warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

TEMP_DB_FILE = os.path.join(DATA_DIR, "live_static_db_temp.pkl")
BATCH_SIZE = 200


def fetch_all_market_tickers():
    """向證交所與櫃買中心官方 API 取得最新全市場 4 碼普通股與 0050 清單"""
    stock_list = [("0050.TW", "元大台灣50")]
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
    }

    try:
        res_twse = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", headers=headers, timeout=15)
        if res_twse.status_code == 200:
            for item in res_twse.json():
                code = str(item.get('Code', '')).strip()
                name = str(item.get('Name', '')).strip()
                if len(code) == 4 and code.isdigit() and code != '0050':
                    stock_list.append((f"{code}.TW", name))
    except Exception as e:
        print(f"⚠️ 上市清單獲取異常: {e}")

    try:
        res_tpex = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", headers=headers, timeout=15, verify=False)
        if res_tpex.status_code == 200:
            for item in res_tpex.json():
                code = str(item.get('SecuritiesCompanyCode', '')).strip()
                name = str(item.get('CompanyName', '')).strip()
                if len(code) == 4 and code.isdigit():
                    stock_list.append((f"{code}.TWO", name))
    except Exception as e:
        print(f"⚠️ 上櫃清單獲取異常: {e}")

    seen = set()
    unique_list = []
    for tk, nm in stock_list:
        if tk not in seen:
            seen.add(tk)
            unique_list.append((tk, nm))
    return unique_list


def update_static_db() -> bool:
    """下載並原子化更新 data/live_static_db.pkl，成功回傳 True"""
    start_t = time.time()
    print("==========================================================================")
    print(f"📦 啟動全市場還原資料庫更新 ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
    print("==========================================================================")

    stock_list = fetch_all_market_tickers()
    if len(stock_list) < 1000:
        print(f"❌ 取得標的數量異常過低（僅 {len(stock_list)} 檔），為保護現有資料庫，本次更新中止。")
        return False

    tickers = [t[0] for t in stock_list]
    total_tickers = len(tickers)
    print(f"📋 1. 成功取得全市場目標清單：共 {total_tickers} 檔 (含上市、上櫃與 0050)")
    print("📥 2. 開始向 Yahoo Finance 分批下載近 360 天【向後復權還原】日線資料...")

    new_db = {}
    total_batches = (total_tickers + BATCH_SIZE - 1) // BATCH_SIZE

    for b_idx in range(total_batches):
        batch_tks = tickers[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
        print(f"   > 正在下載第 {b_idx + 1}/{total_batches} 批 ({len(batch_tks)} 檔)...", flush=True)

        try:
            batch_data = yf.download(
                batch_tks,
                period="360d",
                threads=True,
                progress=False,
                auto_adjust=False
            )
            if batch_data.empty or 'Close' not in batch_data:
                continue

            for tk in batch_tks:
                try:
                    if len(batch_tks) == 1:
                        raw_df = pd.DataFrame({
                            'Open': batch_data['Open'],
                            'High': batch_data['High'],
                            'Low': batch_data['Low'],
                            'Close': batch_data['Close'],
                            'Adj Close': batch_data['Adj Close'] if 'Adj Close' in batch_data else batch_data['Close'],
                            'Volume': batch_data['Volume']
                        })
                    else:
                        if tk not in batch_data['Close'].columns:
                            continue
                        adj_col = batch_data['Adj Close'][tk] if ('Adj Close' in batch_data and tk in batch_data['Adj Close'].columns) else batch_data['Close'][tk]
                        raw_df = pd.DataFrame({
                            'Open': batch_data['Open'][tk],
                            'High': batch_data['High'][tk],
                            'Low': batch_data['Low'][tk],
                            'Close': batch_data['Close'][tk],
                            'Adj Close': adj_col,
                            'Volume': batch_data['Volume'][tk]
                        })

                    raw_df = raw_df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'])
                    raw_df = raw_df[(raw_df['Volume'] > 0) & (raw_df['Close'] > 0) & (raw_df['Adj Close'] > 0)]
                    if raw_df.empty:
                        continue

                    adj_factor = raw_df['Adj Close'] / raw_df['Close']
                    df = pd.DataFrame({
                        'Open': raw_df['Open'] * adj_factor,
                        'High': raw_df['High'] * adj_factor,
                        'Low': raw_df['Low'] * adj_factor,
                        'Close': raw_df['Adj Close'],
                        'Volume': raw_df['Volume'],
                        'Raw_Close': raw_df['Close'],
                        'Adj_Factor': adj_factor
                    }, index=raw_df.index)

                    if df.index.tz is not None:
                        df.index = df.index.tz_localize(None)
                    df = df.sort_index()

                    if len(df) >= 60:
                        new_db[tk] = df
                except Exception:
                    pass
        except Exception as e:
            print(f"⚠️ 第 {b_idx + 1} 批下載發生異常: {e}")

        if b_idx < total_batches - 1:
            time.sleep(2.0)

    if len(new_db) >= 1000:
        with open(TEMP_DB_FILE, 'wb') as f:
            pickle.dump(new_db, f)
        os.replace(TEMP_DB_FILE, STATIC_DB_FILE)

        sample_df = new_db.get('0050.TW', next(iter(new_db.values())))
        latest_date = sample_df.index[-1].strftime('%Y-%m-%d')
        file_size_mb = os.path.getsize(STATIC_DB_FILE) / (1024 * 1024)

        print("✅ 3. 資料庫更新與驗證成功！")
        print(f"   • 有效收錄檔數：{len(new_db)} / {total_tickers} 檔")
        print(f"   • 最新交易日期：{latest_date}")
        print(f"   • 檔案儲存位置：{STATIC_DB_FILE} ({file_size_mb:.2f} MB)")
        print(f"   • 總共耗時：{time.time() - start_t:.1f} 秒")
        return True

    print(f"❌ 下載有效檔數過低（僅 {len(new_db)} 檔），已保留原有 {STATIC_DB_FILE} 未覆蓋。")
    return False
