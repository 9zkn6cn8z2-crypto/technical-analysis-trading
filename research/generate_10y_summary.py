#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11 年全市場動態流動性回測統計產生器 (2015-07-01 起，台股 10% 漲跌幅新制後)
- 解決固定 1.5 億台幣門檻隨時間通膨失真的問題：改用「當日全市場 20 日均成交值前 30% 分位（上限 1.5 億、下限 3,000 萬）」。
- 同步產出近 5 年 / 近 10 年 / 全期 (2015-07~) 分期對比，存入 data/backtest_10y_summary.json。
"""

import os
import sys
import json
import time
import pickle
import datetime
from typing import Dict, List
import numpy as np
import pandas as pd
import yfinance as yf

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from core.risk_manager import get_strategy_exit_rules
from strategies.base import calculate_base_indicators
import strategies.s1_pullback as s1_mod
import strategies.s2_breakout as s2_mod
import strategies.s3_box as s3_mod
import strategies.s4_master_candle as s4_mod

OUT_FILE = os.path.join(config.DATA_DIR, "backtest_10y_summary.json")
DELISTED_CACHE = os.path.join(ROOT_DIR, "research", "delisted_patch_10y_cache.pkl")
START_DOWNLOAD = "2014-06-01"
EVAL_START = "2015-07-01"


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


def _set_dynamic_turnover(val: float):
    s1_mod.MIN_TURNOVER = val
    s2_mod.MIN_TURNOVER = val
    s2_mod.S2_CONFIG["MIN_TURNOVER"] = val
    s3_mod.MIN_TURNOVER = val
    s4_mod.MIN_TURNOVER = val


def main():
    t0 = time.time()
    with open(config.STATIC_DB_FILE, "rb") as f:
        local_db = pickle.load(f)
    all_tickers = [tk for tk in local_db.keys() if tk != config.MARKET_TICKER]

    print(f"📥 1. 下載 0050.TW 與 {len(all_tickers)} 檔自 {START_DOWNLOAD} 起還原日線資料...")
    df_m = yf.download(config.MARKET_TICKER, start=START_DOWNLOAD, auto_adjust=True, progress=False)
    df_m = _extract_df(df_m, config.MARKET_TICKER)
    df_m["MA20"] = df_m["Close"].rolling(20).mean()
    df_m["MA60"] = df_m["Close"].rolling(config.MARKET_FILTER_MA).mean()

    regime_map: Dict[str, str] = {}
    for idx, row in df_m.iterrows():
        dt_str = str(idx)[:10]
        if dt_str < EVAL_START:
            continue
        c = float(row["Close"])
        ma20 = float(row["MA20"]) if row["MA20"] == row["MA20"] else 0.0
        ma60 = float(row["MA60"]) if row["MA60"] == row["MA60"] else 0.0
        if ma60 > 0 and c >= ma60:
            regime_map[dt_str] = "BULL"
        elif ma20 > 0 and c >= ma20:
            regime_map[dt_str] = "REBOUND"
        else:
            regime_map[dt_str] = "BEAR"

    dates_sorted = sorted(regime_map.keys())
    last_dt = dates_sorted[-1]
    cut_5y = f"{int(last_dt[:4]) - 5}{last_dt[4:]}"
    cut_10y = f"{int(last_dt[:4]) - 10}{last_dt[4:]}"
    print(f"   ✅ 0050 評估期間：{dates_sorted[0]} ~ {last_dt} ({len(dates_sorted)} 交易日)")

    # 第 1 遍：下載並快取指標 DF，同時收集每日市場 20日均成交值分佈以計算動態前 30% 門檻
    stock_dfs: Dict[str, pd.DataFrame] = {}
    daily_turnovers: Dict[str, List[float]] = {}
    batch_size = 200
    total_batches = (len(all_tickers) + batch_size - 1) // batch_size

    for b_idx in range(total_batches):
        batch = all_tickers[b_idx * batch_size : (b_idx + 1) * batch_size]
        print(f"   > 下載第 {b_idx+1}/{total_batches} 批 ({len(batch)} 檔)...", flush=True)
        try:
            yf_df = yf.download(batch, start=START_DOWNLOAD, auto_adjust=True, threads=True, progress=False)
        except Exception as e:
            print(f"   ⚠️ 下載失敗: {e}")
            continue

        for tk in batch:
            raw_df = _extract_df(yf_df, tk)
            if raw_df is None or len(raw_df) < 260:
                continue
            df = calculate_base_indicators(raw_df).dropna()
            if len(df) < 255:
                continue
            stock_dfs[tk] = df
            tv20 = (df["Close"] * df["Vol_MA20"]).values
            for dt_obj, tv in zip(df.index, tv20):
                ds = str(dt_obj)[:10]
                if ds >= EVAL_START and tv > 0:
                    daily_turnovers.setdefault(ds, []).append(float(tv))

    # 併入 FinMind 補齊之已下市/下櫃標的 (2014-06 起)
    delisted_added = 0
    if os.path.exists(DELISTED_CACHE):
        try:
            with open(DELISTED_CACHE, "rb") as f:
                d_cache = pickle.load(f)
            for code, raw_df in d_cache.items():
                if not isinstance(raw_df, pd.DataFrame) or len(raw_df) < 260:
                    continue
                df = calculate_base_indicators(raw_df).dropna()
                if len(df) < 255:
                    continue
                key = f"{code}.DELISTED"
                stock_dfs[key] = df
                delisted_added += 1
                tv20 = (df["Close"] * df["Vol_MA20"]).values
                for dt_obj, tv in zip(df.index, tv20):
                    ds = str(dt_obj)[:10]
                    if ds >= EVAL_START and tv > 0:
                        daily_turnovers.setdefault(ds, []).append(float(tv))
        except Exception as e:
            print(f"   ⚠️ 讀取下市櫃快取失敗: {e}")
    print(f"   ✅ 合併完畢：現存+下市櫃共 {len(stock_dfs)} 檔（含 FinMind 下市櫃 {delisted_added} 檔）")

    # 計算每日動態門檻（做法 ②）：全市場 85 分位 (前 15%)，下限 3,000 萬
    dyn_threshold: Dict[str, float] = {}
    for ds, vals in daily_turnovers.items():
        p85 = float(np.percentile(vals, 85)) if len(vals) >= 20 else config.MIN_TURNOVER
        dyn_threshold[ds] = max(30_000_000.0, p85)

    sample_2016 = [v for k, v in dyn_threshold.items() if k.startswith("2016-")]
    sample_2025 = [v for k, v in dyn_threshold.items() if k.startswith("2025-")]
    if sample_2016 and sample_2025:
        print(f"   📊 動態流動性門檻驗證：2016 平均 {np.mean(sample_2016)/1e8:.2f} 億 vs 2025 平均 {np.mean(sample_2025)/1e8:.2f} 億")

    # 第 2 遍：掃描訊號並模擬出場，同時分出 5y / 10y / full
    horizons = ("full", "10y", "5y")
    results: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        h: {reg: {sid: [] for sid in ("S1", "S2", "S3", "S4")} for reg in ("BULL", "REBOUND", "BEAR")}
        for h in horizons
    }
    rules_map = {sid: get_strategy_exit_rules(sid) for sid in ("S1", "S2", "S3", "S4")}

    print(f"🔍 2. 開始掃描 {len(stock_dfs)} 檔十年訊號...")
    for idx_tk, (tk, df) in enumerate(stock_dfs.items(), 1):
        if idx_tk % 300 == 0:
            print(f"   > 掃描進度 {idx_tk}/{len(stock_dfs)}...", flush=True)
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
        for i in range(250, n - 1):
            ds = d_strs[i]
            if ds < EVAL_START:
                continue
            c_i = float(closes[i])
            if c_i <= float(opens[i]) or c_i <= float(ma60s[i]) or c_i <= float(ma20s[i]) or float(vols[i]) < 0.8 * float(vma5s[i]):
                continue

            _set_dynamic_turnover(dyn_threshold.get(ds, float(config.MIN_TURNOVER)))
            sub_df = df.iloc[: i + 1]
            sigs = []
            for fn in (s1_mod.check_s1_signal, s2_mod.check_s2_signal, s3_mod.check_s3_signal, s4_mod.check_s4_signal):
                s = fn(sub_df)
                if s:
                    sigs.append(s)
            if not sigs:
                continue

            reg = regime_map.get(ds, "BEAR")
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
                results["full"][reg][sid].append(net_ret)
                if ds >= cut_10y:
                    results["10y"][reg][sid].append(net_ret)
                if ds >= cut_5y:
                    results["5y"][reg][sid].append(net_ret)

    summary = {
        "period": f"{dates_sorted[0]} ~ {last_dt}",
        "trading_days": len(dates_sorted),
        "universe_count": len(stock_dfs),
        "delisted_count": delisted_added,
        "turnover_rule": "動態全市場前 15% 成交值門檻 (每日 85 分位，下限 3,000 萬)",
        "note": "涵蓋 2015/06 台股 10% 漲跌幅新制後完整區間，自 2014-06-01 起預留 ≥250 日暖機，並以 FinMind 補齊已下市櫃標的。",
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "by_horizon": {
            h: {
                reg: {sid: _summarize(results[h][reg][sid]) for sid in ("S1", "S2", "S3", "S4")}
                for reg in ("BULL", "REBOUND", "BEAR")
            }
            for h in horizons
        },
    }
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    print(f"✅ 11 年動態流動性全市場回測完成！耗時 {elapsed:.1f}s，已儲存至 {OUT_FILE}")
    for reg in ("BULL", "REBOUND", "BEAR"):
        print(f"=== FULL {reg} ===", summary["by_horizon"]["full"][reg])


if __name__ == "__main__":
    main()
