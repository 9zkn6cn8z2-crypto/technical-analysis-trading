#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
7 年全市場三情境 (BULL / REBOUND / BEAR) 回測統計產生器
輸出 data/backtest_7y_summary.json 供網頁戰情室直接呈現完整 7 年勝率、PF、平均 EV。
"""

import os
import sys
import json
import time
import pickle
import datetime
from typing import Dict, List
import pandas as pd
import yfinance as yf

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from core.risk_manager import get_strategy_exit_rules
from strategies.base import calculate_base_indicators
from strategies.s1_pullback import check_s1_signal
from strategies.s2_breakout import check_s2_signal
from strategies.s3_box import check_s3_signal
from strategies.s4_master_candle import check_s4_signal

OUT_FILE = os.path.join(config.DATA_DIR, "backtest_7y_summary.json")


def _extract_df(yf_df: pd.DataFrame, tk: str):
    if yf_df is None or yf_df.empty:
        return None
    try:
        if isinstance(yf_df.columns, pd.MultiIndex):
            lvl1 = yf_df.columns.get_level_values(1)
            if tk not in lvl1:
                return None
            sub = yf_df.xs(tk, axis=1, level=1).copy()
        else:
            sub = yf_df.copy()
        cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in sub.columns]
        if len(cols) < 5:
            return None
        sub = sub[cols].dropna()
        return sub[sub["Volume"] > 0]
    except Exception:
        return None


def _summarize(rets: List[float]) -> dict:
    if not rets:
        return {"count": 0, "wins": 0, "win_rate": 0.0, "avg_ev": 0.0, "pf": 0.0, "cum_ret": 0.0, "max_loss": 0.0}
    wins = sum(1 for r in rets if r > 0)
    gw = sum(r for r in rets if r > 0)
    gl = abs(sum(r for r in rets if r < 0))
    pf = (gw / gl) if gl > 0 else (99.9 if gw > 0 else 0.0)
    return {
        "count": len(rets),
        "wins": wins,
        "win_rate": round(wins / len(rets) * 100.0, 1),
        "avg_ev": round(sum(rets) / len(rets), 2),
        "pf": round(pf, 2),
        "cum_ret": round(sum(rets), 2),
        "max_loss": round(min(rets), 2),
    }


def main():
    t0 = time.time()
    with open(config.STATIC_DB_FILE, "rb") as f:
        local_db = pickle.load(f)
    all_tickers = [tk for tk in local_db.keys() if tk != config.MARKET_TICKER]

    print(f"📥 1. 下載 0050.TW 與 {len(all_tickers)} 檔近 7 年還原日線資料...")
    df_m = yf.download(config.MARKET_TICKER, period="7y", auto_adjust=True, progress=False)
    df_m = _extract_df(df_m, config.MARKET_TICKER)
    df_m["MA20"] = df_m["Close"].rolling(20).mean()
    df_m["MA60"] = df_m["Close"].rolling(config.MARKET_FILTER_MA).mean()

    regime_map: Dict[str, str] = {}
    for idx, row in df_m.iterrows():
        c = float(row["Close"])
        ma20 = float(row["MA20"]) if row["MA20"] == row["MA20"] else 0.0
        ma60 = float(row["MA60"]) if row["MA60"] == row["MA60"] else 0.0
        if ma60 > 0 and c >= ma60:
            regime_map[str(idx)[:10]] = "BULL"
        elif ma20 > 0 and c >= ma20:
            regime_map[str(idx)[:10]] = "REBOUND"
        else:
            regime_map[str(idx)[:10]] = "BEAR"

    dates_sorted = sorted(regime_map.keys())
    print(f"   ✅ 0050 期間：{dates_sorted[0]} ~ {dates_sorted[-1]} ({len(dates_sorted)} 交易日)")

    results: Dict[str, Dict[str, List[float]]] = {
        reg: {sid: [] for sid in ("S1", "S2", "S3", "S4")}
        for reg in ("BULL", "REBOUND", "BEAR")
    }
    rules_map = {sid: get_strategy_exit_rules(sid) for sid in ("S1", "S2", "S3", "S4")}

    batch_size = 200
    total_batches = (len(all_tickers) + batch_size - 1) // batch_size
    for b_idx in range(total_batches):
        batch = all_tickers[b_idx * batch_size : (b_idx + 1) * batch_size]
        print(f"   > 處理第 {b_idx+1}/{total_batches} 批 ({len(batch)} 檔)...", flush=True)
        try:
            yf_df = yf.download(batch, period="7y", auto_adjust=True, threads=True, progress=False)
        except Exception as e:
            print(f"   ⚠️ 下載失敗: {e}")
            continue

        for tk in batch:
            raw_df = _extract_df(yf_df, tk)
            if raw_df is None or len(raw_df) < 130:
                continue
            df = calculate_base_indicators(raw_df).dropna()
            if len(df) < 125:
                continue

            opens = df["Open"].values
            highs = df["High"].values
            lows = df["Low"].values
            closes = df["Close"].values
            ma5s = df["MA5"].values
            ma10s = df["MA10"].values
            ma20s = df["MA20"].values
            ma60s = df["MA60"].values
            vols = df["Volume"].values
            vma5s = df["Vol_MA5"].values
            d_strs = [str(x)[:10] for x in df.index]

            n = len(df)
            for i in range(120, n - 1):
                c_i = float(closes[i])
                if c_i <= float(opens[i]) or c_i <= float(ma60s[i]) or c_i <= float(ma20s[i]) or float(vols[i]) < 0.8 * float(vma5s[i]):
                    continue

                sub_df = df.iloc[: i + 1]
                sigs = []
                for fn in (check_s1_signal, check_s2_signal, check_s3_signal, check_s4_signal):
                    s = fn(sub_df)
                    if s:
                        sigs.append(s)
                if not sigs:
                    continue

                reg = regime_map.get(d_strs[i], "BEAR")
                for sig in sigs:
                    sid = sig.strategy_id
                    r = rules_map[sid]
                    sl_price = sig.stop_loss
                    max_p = 0.0
                    exit_p = float(closes[-1])
                    end_j = min(n, i + 45)
                    for j in range(i + 1, end_j):
                        lo_j = float(lows[j])
                        op_j = float(opens[j])
                        hi_j = float(highs[j])
                        cl_j = float(closes[j])
                        if lo_j <= sl_price:
                            exit_p = min(op_j, sl_price) if op_j < sl_price else sl_price
                            break
                        max_p = max(max_p, ((hi_j - c_i) / c_i) * 100.0)
                        ma_exit = float(ma5s[j]) if r["exit_ma"] == 5 else float(ma10s[j])
                        if max_p >= r["tp_trigger_pct"] and cl_j < ma_exit:
                            exit_p = cl_j
                            break
                        days_held = j - i
                        if r["time_stop_days"] > 0 and days_held >= r["time_stop_days"] and ((cl_j - c_i) / c_i) < (r["time_stop_pct"] / 100.0):
                            exit_p = cl_j
                            break
                    net_ret = (((exit_p - c_i) / c_i) - config.FEE_TAX_PCT) * 100.0
                    results[reg][sid].append(net_ret)

    summary = {
        "period": f"{dates_sorted[0]} ~ {dates_sorted[-1]}",
        "trading_days": len(dates_sorted),
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "by_regime": {
            reg: {sid: _summarize(results[reg][sid]) for sid in ("S1", "S2", "S3", "S4")}
            for reg in ("BULL", "REBOUND", "BEAR")
        },
    }
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    print(f"✅ 7 年全市場回測完成！耗時 {elapsed:.1f}s，已儲存至 {OUT_FILE}")
    for reg in ("BULL", "REBOUND", "BEAR"):
        print(f"=== {reg} ===", summary["by_regime"][reg])


if __name__ == "__main__":
    main()
