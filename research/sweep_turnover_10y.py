#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11.5 年流動性門檻多組百分比掃描器 (2015-07-01 ~ 2026-12-16)
一次掃描並快取所有 ≥2,000 萬門檻之候選訊號，再瞬間對比：
- 固定 1.5 億
- 純動態 前 10% / 15% / 20% / 25% / 30%
- 封頂動態 min(1.5億, 前 20% / 25% / 30%)
"""

import os
import sys
import json
import time
import pickle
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

DELISTED_CACHE = os.path.join(ROOT_DIR, "research", "delisted_patch_10y_cache.pkl")
SIG_CACHE = os.path.join(ROOT_DIR, "research", "signals_10y_floor20m.pkl")
OUT_JSON = os.path.join(ROOT_DIR, "research", "turnover_sweep_10y.json")
START_DOWNLOAD = "2014-06-01"
EVAL_START = "2015-07-01"
FLOOR_TURNOVER = 20_000_000.0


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


def _set_turnover(val: float):
    s1_mod.MIN_TURNOVER = val
    s2_mod.MIN_TURNOVER = val
    s2_mod.S2_CONFIG["MIN_TURNOVER"] = val
    s3_mod.MIN_TURNOVER = val
    s4_mod.MIN_TURNOVER = val


def build_or_load_signals():
    if os.path.exists(SIG_CACHE):
        with open(SIG_CACHE, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    with open(config.STATIC_DB_FILE, "rb") as f:
        local_db = pickle.load(f)
    all_tickers = [tk for tk in local_db.keys() if tk != config.MARKET_TICKER]

    df_m = yf.download(config.MARKET_TICKER, start=START_DOWNLOAD, auto_adjust=True, progress=False)
    df_m = _extract_df(df_m, config.MARKET_TICKER)
    df_m["MA20"] = df_m["Close"].rolling(20).mean()
    df_m["MA60"] = df_m["Close"].rolling(config.MARKET_FILTER_MA).mean()
    regime_map: Dict[str, str] = {}
    for idx, row in df_m.iterrows():
        ds = str(idx)[:10]
        if ds < EVAL_START:
            continue
        c = float(row["Close"])
        ma20 = float(row["MA20"]) if row["MA20"] == row["MA20"] else 0.0
        ma60 = float(row["MA60"]) if row["MA60"] == row["MA60"] else 0.0
        regime_map[ds] = "BULL" if (ma60 > 0 and c >= ma60) else ("REBOUND" if (ma20 > 0 and c >= ma20) else "BEAR")

    stock_dfs: Dict[str, pd.DataFrame] = {}
    daily_turnovers: Dict[str, List[float]] = {}
    batch_size = 200
    total_batches = (len(all_tickers) + batch_size - 1) // batch_size
    for b_idx in range(total_batches):
        batch = all_tickers[b_idx * batch_size : (b_idx + 1) * batch_size]
        print(f"   > 下載第 {b_idx+1}/{total_batches} 批...", flush=True)
        try:
            yf_df = yf.download(batch, start=START_DOWNLOAD, auto_adjust=True, threads=True, progress=False)
        except Exception:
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

    if os.path.exists(DELISTED_CACHE):
        with open(DELISTED_CACHE, "rb") as f:
            d_cache = pickle.load(f)
        for code, raw_df in d_cache.items():
            if not isinstance(raw_df, pd.DataFrame) or len(raw_df) < 260:
                continue
            df = calculate_base_indicators(raw_df).dropna()
            if len(df) < 255:
                continue
            stock_dfs[f"{code}.DELISTED"] = df
            tv20 = (df["Close"] * df["Vol_MA20"]).values
            for dt_obj, tv in zip(df.index, tv20):
                ds = str(dt_obj)[:10]
                if ds >= EVAL_START and tv > 0:
                    daily_turnovers.setdefault(ds, []).append(float(tv))

    pct_map: Dict[str, Dict[int, float]] = {}
    for ds, vals in daily_turnovers.items():
        if len(vals) >= 20:
            ps = np.percentile(vals, [70, 75, 80, 82, 85, 90])
            pct_map[ds] = {70: float(ps[0]), 75: float(ps[1]), 80: float(ps[2]), 82: float(ps[3]), 85: float(ps[4]), 90: float(ps[5])}
        else:
            pct_map[ds] = {p: float(config.MIN_TURNOVER) for p in (70, 75, 80, 82, 85, 90)}

    _set_turnover(FLOOR_TURNOVER)
    rules_map = {sid: get_strategy_exit_rules(sid) for sid in ("S1", "S2", "S3", "S4")}
    signals = []
    for idx_tk, (tk, df) in enumerate(stock_dfs.items(), 1):
        if idx_tk % 400 == 0:
            print(f"   > 掃描 {idx_tk}/{len(stock_dfs)}...", flush=True)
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
        vma20s = df["Vol_MA20"].values
        d_strs = [str(x)[:10] for x in df.index]

        n = len(df)
        for i in range(250, n - 1):
            ds = d_strs[i]
            if ds < EVAL_START:
                continue
            c_i = float(closes[i])
            y_c_i = float(closes[i - 1])
            h_i = float(highs[i])
            if c_i <= float(ma60s[i]) or c_i <= float(ma20s[i]):
                continue
            is_lu_i = ((h_i - c_i) / c_i < 0.001) and (c_i >= y_c_i * 1.085)
            if not is_lu_i:
                if c_i <= float(opens[i]) or float(vols[i]) < 0.8 * float(vma5s[i]):
                    continue
            tv20_i = float(vma20s[i]) * c_i
            day_tv_i = float(vols[i]) * c_i
            if tv20_i < FLOOR_TURNOVER:
                continue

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
                signals.append({
                    "date": ds, "sid": sid, "reg": reg,
                    "tv20": tv20_i, "day_tv": day_tv_i, "net_ret": float(net_ret),
                })

    payload = {"signals": signals, "pct_map": pct_map, "elapsed": round(time.time() - t0, 1)}
    with open(SIG_CACHE, "wb") as f:
        pickle.dump(payload, f)
    print(f"✅ 快取完成：{len(signals)} 筆候選訊號 (耗時 {payload['elapsed']}s)")
    return payload


def eval_rule(signals, pct_map, name, fn_thresh):
    rets_all, rets_bull, rets_reb = [], [], []
    for s in signals:
        th = fn_thresh(pct_map.get(s["date"], {}))
        if s["tv20"] < th:
            continue
        if s["sid"] == "S2" and s["day_tv"] < th:
            continue
        if s["reg"] == "BEAR":
            continue
        if s["reg"] == "REBOUND" and s["sid"] not in ("S2", "S3"):
            continue
        rets_all.append(s["net_ret"])
        if s["reg"] == "BULL":
            rets_bull.append(s["net_ret"])
        else:
            rets_reb.append(s["net_ret"])

    def stat(arr):
        if not arr:
            return {"n": 0, "wr": 0.0, "pf": 0.0, "ev": 0.0, "cum": 0.0}
        w = sum(1 for x in arr if x > 0)
        gw = sum(x for x in arr if x > 0)
        gl = abs(sum(x for x in arr if x < 0))
        return {
            "n": len(arr),
            "wr": round(w / len(arr) * 100, 1),
            "pf": round(gw / gl, 2) if gl > 0 else 99.9,
            "ev": round(sum(arr) / len(arr), 2),
            "cum": round(sum(arr), 1),
        }

    t16 = [fn_thresh(v) for k, v in pct_map.items() if k.startswith("2016-")]
    t25 = [fn_thresh(v) for k, v in pct_map.items() if k.startswith("2025-")]
    return {
        "rule": name,
        "avg_2016_億": round(float(np.mean(t16)) / 1e8, 2) if t16 else 0,
        "avg_2025_億": round(float(np.mean(t25)) / 1e8, 2) if t25 else 0,
        "active_three_tier": stat(rets_all),
        "bull": stat(rets_bull),
        "rebound_s2s3": stat(rets_reb),
    }


def main():
    data = build_or_load_signals()
    sigs, pm = data["signals"], data["pct_map"]
    rules = [
        ("固定 1.5 億", lambda d: 150_000_000.0),
        ("純動態 前10% (p90)", lambda d: max(30_000_000.0, d.get(90, 150_000_000.0))),
        ("純動態 前15% (p85)", lambda d: max(30_000_000.0, d.get(85, 150_000_000.0))),
        ("純動態 前18% (p82)", lambda d: max(30_000_000.0, d.get(82, 150_000_000.0))),
        ("純動態 前20% (p80)", lambda d: max(30_000_000.0, d.get(80, 150_000_000.0))),
        ("純動態 前25% (p75)", lambda d: max(30_000_000.0, d.get(75, 150_000_000.0))),
        ("純動態 前30% (p70)", lambda d: max(30_000_000.0, d.get(70, 150_000_000.0))),
        ("封頂 min(1.5億, 前20%)", lambda d: max(30_000_000.0, min(150_000_000.0, d.get(80, 150_000_000.0)))),
        ("封頂 min(1.5億, 前25%)", lambda d: max(30_000_000.0, min(150_000_000.0, d.get(75, 150_000_000.0)))),
        ("封頂 min(1.5億, 前30%)", lambda d: max(30_000_000.0, min(150_000_000.0, d.get(70, 150_000_000.0)))),
    ]
    rows = [eval_rule(sigs, pm, nm, fn) for nm, fn in rules]
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    for r in rows:
        a = r["active_three_tier"]
        print(f"{r['rule']:22s} | 16:{r['avg_2016_億']:.2f}億 25:{r['avg_2025_億']:.2f}億 | 筆數:{a['n']:5d} 勝率:{a['wr']:4.1f}% PF:{a['pf']:4.2f} EV:{a['ev']:+5.2f}% 累積:{a['cum']:+8.1f}%")


if __name__ == "__main__":
    main()
