#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
純測試腳本（不修改任何現有策略與 CSV）：
測試將大盤 0050 濾網從「季線 (60MA)」改為「半年線 (120MA)」後，
S1 ~ S4 四大策略的績效變化對比。
"""

import os
import sys
import time
import multiprocessing as mp
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "research", "optimizers"))

import S1_Optimizer
import S2_Optimizer
import S3_Optimizer
import S4_Optimizer


def summarize(rets_arr):
    if len(rets_arr) == 0:
        return dict(trades=0, wr=0.0, ev=0.0, tot=0.0, pf=0.0, avg_w=0.0, avg_l=0.0)
    wins = rets_arr[rets_arr > 0]
    losses = rets_arr[rets_arr <= 0]
    pf = abs(wins.sum() / losses.sum()) if len(losses) > 0 and losses.sum() < 0 else 99.0
    return dict(
        trades=len(rets_arr),
        wr=len(wins) / len(rets_arr) * 100.0,
        ev=rets_arr.mean(),
        tot=rets_arr.sum(),
        pf=pf,
        avg_w=wins.mean() if len(wins) > 0 else 0.0,
        avg_l=losses.mean() if len(losses) > 0 else 0.0,
    )


def main():
    t0 = time.time()
    db_path = os.path.join(BASE_DIR, "backup", "twse_clean_data_adj.pkl")
    print(f"📦 讀取資料庫: {db_path} ...")
    df_all = pd.read_pickle(db_path)
    if "Date" in df_all.columns:
        df_all["Date"] = pd.to_datetime(df_all["Date"])
        df_all.set_index("Date", inplace=True)
    df_all = df_all.sort_index()
    df_all["DateStr"] = df_all.index.strftime("%Y-%m-%d")
    df_all["Year"] = df_all.index.year

    # 建立 0050 的 60MA 與 120MA 大盤濾網字典
    df_0050 = df_all[df_all["Ticker"] == "0050"].copy().sort_index()
    df_0050["MA60"] = df_0050["Close"].rolling(60).mean()
    df_0050["MA120"] = df_0050["Close"].rolling(120).mean()
    m60_df = df_0050.dropna(subset=["MA60"])
    m120_df = df_0050.dropna(subset=["MA120"])
    mkt_60 = dict(zip(m60_df["DateStr"], zip(m60_df["Close"], m60_df["MA60"])))
    mkt_120 = dict(zip(m120_df["DateStr"], zip(m120_df["Close"], m120_df["MA120"])))

    # 計算全市場共同指標 (包含 S2 需要的 High_250)
    df_dict_100 = {}
    df_dict_250 = {}
    for tk, df in df_all.groupby("Ticker", sort=False):
        if len(df) < 100:
            continue
        d = df.copy()
        d["MA5"] = d["Close"].rolling(5).mean()
        d["MA10"] = d["Close"].rolling(10).mean()
        d["MA20"] = d["Close"].rolling(20).mean()
        d["MA60"] = d["Close"].rolling(60).mean()
        d["Vol_MA5"] = d["Volume"].rolling(5).mean()
        d["Vol_MA20"] = d["Volume"].rolling(20).mean()
        tr = pd.concat([
            d["High"] - d["Low"],
            (d["High"] - d["Close"].shift(1)).abs(),
            (d["Low"] - d["Close"].shift(1)).abs(),
        ], axis=1).max(axis=1)
        d["ATR"] = tr.rolling(14).mean()
        d_base = d.dropna()
        if len(d_base) >= 100:
            df_dict_100[tk] = d_base
        d["High_250"] = d["High"].rolling(250).max()
        d_250 = d.dropna()
        if len(d_250) >= 250:
            df_dict_250[tk] = d_250

    tests = [
        ("S1 拉回淨空", S1_Optimizer.process_ticker_s1_final, {k: v for k, v in df_dict_100.items() if len(v) > 120}),
        ("S2 絕對創高", S2_Optimizer.process_ticker_final, df_dict_250),
        ("S3 達瓦斯箱", S3_Optimizer.process_ticker_final, df_dict_100),
        ("S4 母子壓縮", S4_Optimizer.process_ticker_final, df_dict_100),
    ]

    print(f"⚙️ 指標準備完成 ({time.time() - t0:.1f}s)，開始對比 60MA vs 120MA...\n")
    with mp.Pool(mp.cpu_count()) as pool:
        for name, worker_fn, d_map in tests:
            rets_60, rets_120 = [], []
            for tr in pool.imap_unordered(worker_fn, [(tk, df, mkt_60) for tk, df in d_map.items()], chunksize=25):
                if tr: rets_60.extend([x["Return"] for x in tr])
            for tr in pool.imap_unordered(worker_fn, [(tk, df, mkt_120) for tk, df in d_map.items()], chunksize=25):
                if tr: rets_120.extend([x["Return"] for x in tr])

            s60 = summarize(np.array(rets_60))
            s120 = summarize(np.array(rets_120))
            print(f"=== {name} ===")
            print(f"  [60MA  季線]  {s60['trades']:4d} 次 | WR {s60['wr']:5.2f}% | EV {s60['ev']:+5.2f}% | PF {s60['pf']:4.2f} | 累積 {s60['tot']:7.1f}%")
            print(f"  [120MA 半年線] {s120['trades']:4d} 次 | WR {s120['wr']:5.2f}% | EV {s120['ev']:+5.2f}% | PF {s120['pf']:4.2f} | 累積 {s120['tot']:7.1f}%")

    print(f"\n⏱️ 總耗時: {time.time() - t0:.1f} 秒 (未更動任何正式檔案)")


if __name__ == "__main__":
    main()
