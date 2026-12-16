#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
近 1 年全市場多變數 What-If 回測模擬沙盒
使用現有 live_static_db.pkl (1,987 檔 × ~358 交易日) 與正式 S1~S4 策略邏輯，
預先快取訊號與後續 K 線，支援毫秒級多參數互動回測。
"""

import os
import time
import pickle
from typing import Any, Dict, List

import config
from core.screener import fetch_stock_names
from strategies.base import calculate_base_indicators
from strategies.s1_pullback import check_s1_signal
from strategies.s2_breakout import check_s2_signal
from strategies.s3_box import check_s3_signal
from strategies.s4_master_candle import check_s4_signal

SIM_CACHE_FILE = os.path.join(config.DATA_DIR, "sim_signals_cache.pkl")
_MEM_CACHE: Dict[str, Any] = {"mtime": 0.0, "signals": None}


def _build_or_load_signal_cache() -> List[dict]:
    if not os.path.exists(config.STATIC_DB_FILE):
        if _MEM_CACHE["signals"] is not None:
            return _MEM_CACHE["signals"]
        if os.path.exists(SIM_CACHE_FILE):
            try:
                with open(SIM_CACHE_FILE, "rb") as f:
                    cached = pickle.load(f)
                if isinstance(cached, dict) and isinstance(cached.get("signals"), list):
                    _MEM_CACHE["mtime"] = float(cached.get("mtime") or 0.0)
                    _MEM_CACHE["signals"] = cached["signals"]
                    return cached["signals"]
            except Exception:
                pass
        return []
    db_mtime = os.path.getmtime(config.STATIC_DB_FILE)

    if _MEM_CACHE["signals"] is not None and _MEM_CACHE["mtime"] == db_mtime:
        return _MEM_CACHE["signals"]

    if os.path.exists(SIM_CACHE_FILE):
        try:
            with open(SIM_CACHE_FILE, "rb") as f:
                cached = pickle.load(f)
            if isinstance(cached, dict) and cached.get("mtime") == db_mtime:
                _MEM_CACHE["mtime"] = db_mtime
                _MEM_CACHE["signals"] = cached["signals"]
                return cached["signals"]
        except Exception:
            pass

    t0 = time.time()
    with open(config.STATIC_DB_FILE, "rb") as f:
        local_db = pickle.load(f)

    df_0050 = local_db.get(config.MARKET_TICKER)
    if df_0050 is None or len(df_0050) < 60:
        return []

    df_0050 = df_0050.copy()
    df_0050["MA20"] = df_0050["Close"].rolling(20).mean()
    df_0050["MA60"] = df_0050["Close"].rolling(config.MARKET_FILTER_MA).mean()
    market_by_date: Dict[str, dict] = {}
    for idx, row in df_0050.iterrows():
        c = float(row["Close"])
        ma20 = float(row["MA20"]) if row["MA20"] == row["MA20"] else 0.0
        ma60 = float(row["MA60"]) if row["MA60"] == row["MA60"] else 0.0
        if ma60 > 0 and c >= ma60:
            reg = "BULL"
        elif ma20 > 0 and c >= ma20:
            reg = "REBOUND"
        else:
            reg = "BEAR"
        market_by_date[str(idx)[:10]] = {
            "regime": reg,
            "above_ma20": bool(ma20 > 0 and c >= ma20),
            "above_ma60": bool(ma60 > 0 and c >= ma60),
        }

    names_map = fetch_stock_names()
    signals: List[dict] = []

    for tk, raw_df in local_db.items():
        if tk == config.MARKET_TICKER or raw_df is None or len(raw_df) < 130:
            continue
        base_cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in raw_df.columns]
        df = calculate_base_indicators(raw_df[base_cols]).dropna()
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
        vol_ma5s = df["Vol_MA5"].values if "Vol_MA5" in df.columns else df["Volume"].rolling(5).mean().values
        vols = df["Volume"].values
        dates = [str(x)[:10] for x in df.index]

        n = len(df)
        # 掃描最近 180 個交易日 (確保首次快取於數秒內完成，且涵蓋多頭/反彈/空頭時期)
        start_i = max(120, n - 180)
        for i in range(start_i, n - 1):
            c_i = float(closes[i])
            if (
                c_i <= float(opens[i])
                or c_i <= float(ma60s[i])
                or c_i <= float(ma20s[i])
                or float(vols[i]) < 0.8 * float(vol_ma5s[i])
            ):
                continue

            sub_df = df.iloc[: i + 1]
            found = []
            for fn in (check_s1_signal, check_s2_signal, check_s3_signal, check_s4_signal):
                sig = fn(sub_df)
                if sig:
                    found.append(sig)
            if not found:
                continue

            d_str = dates[i]
            m_info = market_by_date.get(d_str, {"regime": "BEAR", "above_ma20": False, "above_ma60": False})
            fut = []
            end_j = min(n, i + 36)
            for j in range(i + 1, end_j):
                fut.append((
                    dates[j],
                    float(opens[j]),
                    float(highs[j]),
                    float(lows[j]),
                    float(closes[j]),
                    float(ma5s[j]),
                    float(ma10s[j]),
                    float(ma20s[j]),
                ))

            for sig in found:
                signals.append({
                    "date": d_str,
                    "ticker": tk,
                    "name": names_map.get(tk, tk),
                    "strategy_id": sig.strategy_id,
                    "entry_price": round(c_i, 2),
                    "regime": m_info["regime"],
                    "above_ma20": m_info["above_ma20"],
                    "above_ma60": m_info["above_ma60"],
                    "future": fut,
                })

    signals.sort(key=lambda x: (x["date"], x["ticker"], x["strategy_id"]))
    try:
        with open(SIM_CACHE_FILE, "wb") as f:
            pickle.dump({"mtime": db_mtime, "signals": signals}, f)
    except Exception:
        pass

    _MEM_CACHE["mtime"] = db_mtime
    _MEM_CACHE["signals"] = signals
    print(f"⚡ [What-If Cache] 掃描完成 {len(signals)} 筆候選訊號 (耗時 {time.time() - t0:.1f}s)")
    return signals


def _simulate_single_trade(
    sig: dict,
    hard_stop_pct: float,
    tp_trigger_pct: float,
    exit_ma: int,
    time_stop_days: int,
    fee_pct: float,
) -> dict:
    entry = sig["entry_price"]
    stop_price = entry * (1.0 - hard_stop_pct / 100.0)
    max_profit = 0.0
    fut = sig["future"]

    exit_date = fut[-1][0]
    exit_price = fut[-1][4]
    reason = "持有至資料最新日"

    for day_idx, (dt, op, hi, lo, cl, ma5, ma10, ma20) in enumerate(fut, start=1):
        # 1. 硬停損
        if lo <= stop_price:
            exit_date = dt
            exit_price = min(op, stop_price) if op < stop_price else stop_price
            reason = f"{hard_stop_pct:.1f}% 硬停損"
            break

        max_profit = max(max_profit, ((hi - entry) / entry) * 100.0)
        ma_val = ma5 if exit_ma == 5 else (ma10 if exit_ma == 10 else ma20)

        # 2. 移動鎖利
        if max_profit >= tp_trigger_pct and cl < ma_val:
            exit_date = dt
            exit_price = cl
            reason = f"獲利達 {tp_trigger_pct:.0f}% 後跌破 {exit_ma}MA 鎖利"
            break

        # 3. 時間停損
        if time_stop_days > 0 and day_idx >= time_stop_days and ((cl - entry) / entry) < 0.02:
            exit_date = dt
            exit_price = cl
            reason = f"滿 {time_stop_days} 日時間停損"
            break

    net_ret = (((exit_price - entry) / entry) - (fee_pct / 100.0)) * 100.0
    return {
        "buy_date": sig["date"],
        "exit_date": exit_date,
        "ticker": sig["ticker"],
        "name": sig["name"],
        "strategy": sig["strategy_id"],
        "regime": sig["regime"],
        "entry_price": round(entry, 2),
        "exit_price": round(exit_price, 2),
        "net_ret": round(net_ret, 2),
        "reason": reason,
    }


def _summarize_trades(trades: List[dict]) -> dict:
    if not trades:
        return {"count": 0, "wins": 0, "win_rate": 0.0, "avg_ev": 0.0, "pf": 0.0, "cum_ret": 0.0, "max_loss": 0.0}
    wins = sum(1 for t in trades if t["net_ret"] > 0)
    gross_win = sum(t["net_ret"] for t in trades if t["net_ret"] > 0)
    gross_loss = abs(sum(t["net_ret"] for t in trades if t["net_ret"] < 0))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0)
    rets = [t["net_ret"] for t in trades]
    return {
        "count": len(trades),
        "wins": wins,
        "win_rate": round(wins / len(trades) * 100.0, 1),
        "avg_ev": round(sum(rets) / len(trades), 2),
        "pf": round(pf, 2),
        "cum_ret": round(sum(rets), 2),
        "max_loss": round(min(rets), 2),
    }


def run_whatif_simulation(
    strategy: str = "ALL",
    market_filter: str = "THREE_TIER",
    hard_stop_pct: float = 5.0,
    tp_trigger_pct: float = 10.0,
    exit_ma: int = 5,
    time_stop_days: int = 10,
    fee_pct: float = 0.4,
) -> dict:
    signals = _build_or_load_signal_cache()

    all_sim = [
        _simulate_single_trade(s, hard_stop_pct, tp_trigger_pct, exit_ma, time_stop_days, fee_pct)
        for s in signals
    ]

    # 依大盤濾網與策略過濾
    filtered_trades: List[dict] = []
    for sig, tr in zip(signals, all_sim):
        if strategy != "ALL" and sig["strategy_id"] != strategy:
            continue
        if market_filter == "THREE_TIER":
            if sig["regime"] == "BEAR":
                continue
            if sig["regime"] == "REBOUND" and sig["strategy_id"] not in ("S2", "S3"):
                continue
        elif market_filter == "MA60" and not sig["above_ma60"]:
            continue
        elif market_filter == "MA20" and not sig["above_ma20"]:
            continue
        filtered_trades.append(tr)

    # 累積報酬曲線
    cum = 0.0
    equity_curve = []
    for tr in filtered_trades:
        cum = round(cum + tr["net_ret"], 2)
        equity_curve.append({"date": tr["buy_date"], "ticker": tr["ticker"], "cum_ret": cum})

    # 依策略分組
    by_strategy = {}
    for sid in ("S1", "S2", "S3", "S4"):
        by_strategy[sid] = _summarize_trades([t for t in filtered_trades if t["strategy"] == sid])

    # 依三大市場氣象分組（不套用大盤濾網，呈現 S1~S4 在多頭/反彈/空頭的真實對比）
    by_regime = {}
    for reg in ("BULL", "REBOUND", "BEAR"):
        reg_trades = [t for t in all_sim if t["regime"] == reg]
        by_regime[reg] = {
            sid: _summarize_trades([t for t in reg_trades if t["strategy"] == sid])
            for sid in ("S1", "S2", "S3", "S4")
        }

    return {
        "summary": _summarize_trades(filtered_trades),
        "by_strategy": by_strategy,
        "by_regime": by_regime,
        "equity_curve": equity_curve,
        "recent_trades": list(reversed(filtered_trades[-15:])),
        "all_trades": filtered_trades,
    }
