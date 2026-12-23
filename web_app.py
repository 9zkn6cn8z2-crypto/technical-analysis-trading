#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
台股量化程式交易系統 — 獨立現代網頁戰情室後端 (FastAPI)
啟動指令: python3 web_app.py (或 uvicorn web_app:app --host 0.0.0.0 --port 8501)
"""

import os
import sys
import hmac
import json
import time
import hashlib
import pickle
import datetime
import subprocess
from typing import Optional

from fastapi import FastAPI, Request, Response, HTTPException, Depends
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from core.runtime_control import load_runtime_control, save_runtime_control
from core.risk_manager import (
    load_picks_history,
    parse_strategy_id,
    add_new_picks_to_history,
    close_pick_manually,
)
from core.notifier import _get_market_regime_context
from core.intraday_sniper import fetch_twse_mis_quotes
from core.audit_log import load_daily_audit_log
from core.stock_analyst import resolve_ticker, get_stock_data
from core.screener import fetch_stock_names

app = FastAPI(title="台股量化程式交易戰情室 API")

WEB_DIR = os.path.join(config.BASE_DIR, "web")
ASSETS_DIR = os.path.join(WEB_DIR, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")
app.mount("/charts", StaticFiles(directory=config.STATIC_DIR), name="charts")

_COOKIE_SECRET = (config.DASHBOARD_ADMIN_PIN or "viewer-only-default-secret") + "_pt_session_key"
_VIEWER_COOLDOWNS: dict = {}


def _make_admin_token() -> str:
    msg = b"program_trading_admin"
    return hmac.new(_COOKIE_SECRET.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def _is_admin_request(request: Request) -> bool:
    if not config.DASHBOARD_ADMIN_PIN:
        return False
    tok = request.cookies.get("pt_admin_token", "")
    if not tok:
        return False
    return hmac.compare_digest(tok, _make_admin_token())


def require_admin(request: Request):
    if not _is_admin_request(request):
        raise HTTPException(status_code=403, detail="僅限 Admin 管理員操作，請先登入 PIN 碼。")


def _check_viewer_cooldown(request: Request, action: str, sec: float):
    if _is_admin_request(request):
        return
    ip = request.client.host if request.client else "unknown"
    key = f"{ip}:{action}"
    now_m = time.monotonic()
    last = _VIEWER_COOLDOWNS.get(key, 0.0)
    if (now_m - last) < sec:
        wait_s = max(1, int(sec - (now_m - last)))
        raise HTTPException(status_code=429, detail=f"訪客查詢冷卻中，請於 {wait_s} 秒後再試。")
    _VIEWER_COOLDOWNS[key] = now_m


class LoginPayload(BaseModel):
    pin: str


class ControlPayload(BaseModel):
    trading_paused: bool
    mute_line_broadcast: bool
    bypass_market_filter: bool
    near_limit_pct: float
    max_daily_entries: int
    order_mode: str


class BuyPayload(BaseModel):
    ticker: str
    name: str = ""
    buy_date: str
    buy_price: float
    stop_loss: float
    strategy_id: str = "S1"
    resonance_tag: str = ""


class SellPayload(BaseModel):
    buy_date: str
    ticker: str
    exit_price: float
    exit_date: str
    reason: str = "手動結算出場"


class PersonalCheckPayload(BaseModel):
    ticker: str
    cost_price: float


class WhatIfPayload(BaseModel):
    strategy: str = "ALL"
    market_filter: str = "THREE_TIER"
    hard_stop_pct: float = 5.0
    tp_trigger_pct: float = 10.0
    exit_ma: int = 5
    time_stop_days: int = 10
    fee_pct: float = 0.4


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join(WEB_DIR, "index.html")
    if not os.path.exists(html_path):
        return HTMLResponse("<h1>Missing web/index.html</h1>", status_code=500)
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/session")
def get_session(request: Request):
    return {
        "is_admin": _is_admin_request(request),
        "pin_configured": bool(config.DASHBOARD_ADMIN_PIN),
    }


@app.post("/api/login")
def login(payload: LoginPayload, response: Response):
    expected = (config.DASHBOARD_ADMIN_PIN or "").strip()
    if not expected:
        raise HTTPException(status_code=400, detail="尚未設定 DASHBOARD_ADMIN_PIN 環境變數。")
    if not hmac.compare_digest(payload.pin.strip(), expected):
        raise HTTPException(status_code=401, detail="PIN 碼錯誤。")
    response.set_cookie(
        key="pt_admin_token",
        value=_make_admin_token(),
        httponly=True,
        samesite="lax",
        max_age=86400 * 7,
    )
    return {"ok": True, "is_admin": True}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie("pt_admin_token")
    return {"ok": True, "is_admin": False}


_CLOUD_0050_CACHE = {"ts": 0.0, "df": None}
_LONG_0050_CACHE = {"ts": 0.0, "df": None}


def _get_0050_df():
    if os.path.exists(config.STATIC_DB_FILE):
        try:
            with open(config.STATIC_DB_FILE, "rb") as f:
                db = pickle.load(f)
            df_m = db.get(config.MARKET_TICKER)
            if df_m is not None and not df_m.empty:
                return df_m
        except Exception:
            pass
    now_t = time.monotonic()
    if _CLOUD_0050_CACHE["df"] is not None and (now_t - _CLOUD_0050_CACHE["ts"]) < 600:
        return _CLOUD_0050_CACHE["df"]
    try:
        df_m = get_stock_data(config.MARKET_TICKER)
        if df_m is not None and not df_m.empty:
            _CLOUD_0050_CACHE["df"] = df_m
            _CLOUD_0050_CACHE["ts"] = now_t
            return df_m
    except Exception:
        pass
    return _CLOUD_0050_CACHE["df"]


def _get_0050_long_df():
    """取得 2020 年起至今的 0050 還原日線供 K 線圖自由縮放至 2020"""
    import pandas as pd
    import yfinance as yf
    now_t = time.monotonic()
    if _LONG_0050_CACHE["df"] is not None and (now_t - _LONG_0050_CACHE["ts"]) < 3600:
        return _LONG_0050_CACHE["df"]
    try:
        raw = yf.download(config.MARKET_TICKER, start="2020-01-01", auto_adjust=True, progress=False, timeout=8)
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                raw = raw.xs(config.MARKET_TICKER, level=1, axis=1)
            df_long = raw[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
            if len(df_long) >= 250:
                _LONG_0050_CACHE["df"] = df_long
                _LONG_0050_CACHE["ts"] = now_t
                return df_long
    except Exception:
        pass
    return _LONG_0050_CACHE["df"] if _LONG_0050_CACHE["df"] is not None else _get_0050_df()


@app.get("/api/overview")
def get_overview(request: Request):
    mctx = _get_market_regime_context()
    rt = load_runtime_control()
    df_m = _get_0050_df()
    if mctx.get("regime") == "UNKNOWN" and df_m is not None and len(df_m) >= config.MARKET_FILTER_MA:
        try:
            c_m = float(df_m["Close"].iloc[-1])
            ma20_m = float(df_m["Close"].rolling(20).mean().iloc[-1])
            ma60_m = float(df_m["Close"].rolling(config.MARKET_FILTER_MA).mean().iloc[-1])
            if c_m >= ma60_m:
                regime = "BULL"
                desc = f"🟢 多頭軌道 (0050 ${c_m:.2f} >= 60MA ${ma60_m:.2f}，S1~S4 全開)"
            elif c_m >= ma20_m:
                regime = "REBOUND"
                desc = f"🟡 反彈軌道 (20MA ${ma20_m:.2f} <= 0050 ${c_m:.2f} < 60MA ${ma60_m:.2f}，僅開放 S2/S3，S1/S4 負 EV 排除)"
            else:
                regime = "BEAR"
                desc = f"🔴 空頭警戒 (0050 ${c_m:.2f} < 20MA ${ma20_m:.2f} 且 < 60MA ${ma60_m:.2f}，系統風控全面停火靜音)"
            mctx = {"regime": regime, "close": c_m, "ma20": ma20_m, "ma60": ma60_m, "desc": desc}
        except Exception:
            pass

    watchlist = {}
    wl_mtime = ""
    wl_is_today = False
    if os.path.exists(config.WATCHLIST_FILE):
        try:
            dt = datetime.datetime.fromtimestamp(os.path.getmtime(config.WATCHLIST_FILE))
            wl_mtime = dt.strftime("%Y-%m-%d %H:%M")
            wl_is_today = (dt.date() == datetime.date.today())
            with open(config.WATCHLIST_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                watchlist = data
        except Exception:
            pass

    wl_list = []
    for tk, info in watchlist.items():
        strats = [s.get("id", "") for s in info.get("strategies", []) if isinstance(s, dict)]
        wl_list.append({
            "ticker": tk,
            "code": tk.split(".")[0],
            "name": info.get("name", tk),
            "resonance_tag": info.get("resonance_tag", ""),
            "strategies": strats,
            "today_close": float(info.get("today_close", 0.0)),
            "est_limit_up": float(info.get("est_limit_up", 0.0)),
            "stop_loss": float(info.get("stop_loss", 0.0)),
        })

    # 0050 2020 年起至今 K 線 + 量能 + 5/10/20/60/120MA
    series_0050 = []
    df_chart = _get_0050_long_df()
    if df_chart is not None and not df_chart.empty:
        try:
            df_chart = df_chart.copy()
            df_chart["MA5"] = df_chart["Close"].rolling(5).mean()
            df_chart["MA10"] = df_chart["Close"].rolling(10).mean()
            df_chart["MA20"] = df_chart["Close"].rolling(20).mean()
            df_chart["MA60"] = df_chart["Close"].rolling(config.MARKET_FILTER_MA).mean()
            df_chart["MA120"] = df_chart["Close"].rolling(120).mean()
            for idx, row in df_chart.iterrows():
                series_0050.append({
                    "date": str(idx)[:10],
                    "open": round(float(row["Open"]), 2),
                    "high": round(float(row["High"]), 2),
                    "low": round(float(row["Low"]), 2),
                    "close": round(float(row["Close"]), 2),
                    "volume": int(float(row.get("Volume", 0) or 0)),
                    "ma5": round(float(row["MA5"]), 2) if not pickle_isnan(row["MA5"]) else None,
                    "ma10": round(float(row["MA10"]), 2) if not pickle_isnan(row["MA10"]) else None,
                    "ma20": round(float(row["MA20"]), 2) if not pickle_isnan(row["MA20"]) else None,
                    "ma60": round(float(row["MA60"]), 2) if not pickle_isnan(row["MA60"]) else None,
                    "ma120": round(float(row["MA120"]), 2) if not pickle_isnan(row["MA120"]) else None,
                })
        except Exception:
            pass

    # 實盤摘要
    history_data = load_picks_history()
    active_count = 0
    settled = []
    for dt, picks in sorted(history_data.items()):
        for p in picks:
            if p.get("結算狀態") == "持有中":
                active_count += 1
            elif p.get("結算狀態") == "已結算":
                settled.append({
                    "buy_date": dt,
                    "exit_date": p.get("出場日期", "-"),
                    "ticker": p.get("完整代號", ""),
                    "name": p.get("名稱", ""),
                    "strategy": parse_strategy_id(p),
                    "buy_price": float(p.get("買進價", 0.0)),
                    "exit_price": float(p.get("出場價", 0.0)),
                    "days": int(p.get("持有天數") or 0),
                    "net_ret": float(p.get("淨報酬率") if p.get("淨報酬率") is not None else p.get("最終報酬", 0.0)),
                    "reason": p.get("出場原因", ""),
                })

    close_signals = None
    if os.path.exists(config.TODAY_CLOSE_SIGNALS_FILE):
        try:
            with open(config.TODAY_CLOSE_SIGNALS_FILE, "r", encoding="utf-8") as f:
                cs = json.load(f)
            if isinstance(cs, dict):
                close_signals = cs
        except Exception:
            close_signals = None

    return {
        "is_admin": _is_admin_request(request),
        "market": mctx,
        "runtime": rt,
        "watchlist": wl_list,
        "watchlist_mtime": wl_mtime,
        "watchlist_is_today": wl_is_today,
        "close_signals": close_signals,
        "series_0050": series_0050,
        "active_count": active_count,
        "settled_count": len(settled),
    }


def pickle_isnan(val) -> bool:
    try:
        import math
        return math.isnan(float(val))
    except Exception:
        return True


def _fetch_yfinance_quotes_fallback(tickers: list) -> dict:
    """雲端（如 Render 海外節點遭證交所 MIS 阻擋）或 MIS 逾時時，改由 yfinance 批次抓取即時／當日價。"""
    if not tickers:
        return {}
    import pandas as pd
    import yfinance as yf
    quotes = {}
    try:
        df = yf.download(tickers, period="5d", interval="1d", progress=False, threads=True, group_by="ticker")
        if df is None or df.empty:
            return {}
        is_multi = isinstance(df.columns, pd.MultiIndex)
        lvl0 = set(df.columns.get_level_values(0)) if is_multi else set()
        for tk in tickers:
            try:
                sub = df[tk] if (is_multi and tk in lvl0) else df
                sub = sub.dropna(subset=["Close"])
                if sub.empty:
                    continue
                curr_p = float(sub["Close"].iloc[-1])
                ref_p = float(sub["Close"].iloc[-2]) if len(sub) >= 2 else curr_p
                open_p = float(sub["Open"].iloc[-1]) if "Open" in sub and pd.notna(sub["Open"].iloc[-1]) else curr_p
                high_p = float(sub["High"].iloc[-1]) if "High" in sub and pd.notna(sub["High"].iloc[-1]) else curr_p
                low_p = float(sub["Low"].iloc[-1]) if "Low" in sub and pd.notna(sub["Low"].iloc[-1]) else curr_p
                quotes[tk] = {
                    "ticker": tk,
                    "price": curr_p,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "ref_price": ref_p,
                    "has_bidask": False,
                    "source": "yfinance",
                }
            except Exception:
                continue
    except Exception:
        pass
    return quotes


@app.get("/api/live-quotes")
def get_live_quotes(request: Request):
    _check_viewer_cooldown(request, "mis", 10.0)
    watchlist = {}
    if os.path.exists(config.WATCHLIST_FILE):
        try:
            with open(config.WATCHLIST_FILE, "r", encoding="utf-8") as f:
                watchlist = json.load(f)
        except Exception:
            pass
    tks = list(watchlist.keys())
    if config.MARKET_TICKER not in tks:
        tks.append(config.MARKET_TICKER)
    quotes = {}
    if not os.environ.get("RENDER"):
        quotes = fetch_twse_mis_quotes(tks)
    if not quotes:
        quotes = _fetch_yfinance_quotes_fallback(tks)
    return {"quotes": quotes}


@app.get("/api/diagnose/{ticker}")
def diagnose_stock(ticker: str, request: Request):
    _check_viewer_cooldown(request, "ai", 15.0)
    try:
        from main import build_ai_diagnosis_result
        from core.screener import calc_twse_limit_up
        chart_path, ai_text, res = build_ai_diagnosis_result(ticker.strip(), unique_chart=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"診斷引擎異常：{e}")
    if not res.get("success"):
        raise HTTPException(status_code=404, detail=res.get("error", "查無此股票"))
    chart_url = f"/charts/{os.path.basename(chart_path)}?t={int(time.time())}" if chart_path and os.path.exists(chart_path) else ""
    close_p = float(res["today_close"])
    est_lu = float(calc_twse_limit_up(close_p))
    rec_stop = float(res.get("recommended_stop") or 0.0)
    if rec_stop <= 0 or rec_stop >= close_p:
        rec_stop = round(close_p * 0.95, 2)
    primary = res.get("primary_pattern") or {}
    cat = res.get("category", "NONE")
    if cat == "NONE":
        wl_strats = []
        if os.path.exists(config.WATCHLIST_FILE):
            try:
                with open(config.WATCHLIST_FILE, "r", encoding="utf-8") as f:
                    wl_data = json.load(f)
                info = wl_data.get(res["ticker"])
                if isinstance(info, dict):
                    wl_strats = [s.get("id", "") for s in info.get("strategies", []) if isinstance(s, dict)]
            except Exception:
                pass
        if wl_strats:
            primary_name = f"盤前預篩候選 ({'+'.join(wl_strats)}｜攻漲停 ${est_lu:.2f} 觸發)"
        else:
            primary_name = "尚未觸發策略買點（純均線走勢）"
    else:
        primary_name = primary.get("strategy_name", "技術面綜合診斷")
    return {
        "ticker": res["ticker"],
        "name": res["stock_name"],
        "close": close_p,
        "est_limit_up": est_lu,
        "stop_loss": rec_stop,
        "stop_pct": round(abs((close_p - rec_stop) / close_p * 100.0), 1) if close_p > 0 else 5.0,
        "primary_name": primary_name,
        "category": cat,
        "chart_url": chart_url,
        "ai_text": ai_text,
    }


@app.get("/api/kline/{ticker}")
def get_kline_series(ticker: str, days: int = 60):
    full_tk, nm = resolve_ticker(ticker.strip())
    if not full_tk:
        raise HTTPException(status_code=404, detail="找不到該股票代號")
    df = get_stock_data(full_tk)
    if df is None or len(df) < 20:
        raise HTTPException(status_code=404, detail="歷史資料不足")
    df_ma = df.copy()
    df_ma["MA5"] = df_ma["Close"].rolling(5).mean()
    df_ma["MA20"] = df_ma["Close"].rolling(20).mean()
    df_ma["MA60"] = df_ma["Close"].rolling(60).mean()
    series = []
    for idx, row in df_ma.tail(max(20, min(180, days))).iterrows():
        series.append({
            "date": str(idx)[:10],
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "ma5": round(float(row["MA5"]), 2) if not pickle_isnan(row["MA5"]) else None,
            "ma20": round(float(row["MA20"]), 2) if not pickle_isnan(row["MA20"]) else None,
            "ma60": round(float(row["MA60"]), 2) if not pickle_isnan(row["MA60"]) else None,
        })
    return {"ticker": full_tk, "name": nm or full_tk, "series": series}


@app.post("/api/personal-check")
def personal_check(payload: PersonalCheckPayload):
    if payload.cost_price <= 0:
        raise HTTPException(status_code=400, detail="買進成本必須大於 0")
    full_tk, nm = resolve_ticker(payload.ticker.strip())
    if not full_tk:
        raise HTTPException(status_code=404, detail="找不到該股票代號")
    df = get_stock_data(full_tk)
    if df is None or len(df) < 60:
        raise HTTPException(status_code=404, detail="歷史資料不足 60 日")
    c = float(df["Close"].iloc[-1])
    ma5 = float(df["Close"].tail(5).mean())
    ma20 = float(df["Close"].tail(20).mean())
    ma60 = float(df["Close"].tail(60).mean())
    net_pnl = (((c - payload.cost_price) / payload.cost_price) - config.FEE_TAX_PCT) * 100.0
    hard_sl = round(payload.cost_price * 0.95, 2)
    if c >= ma20 and c >= ma60:
        status = "BULL_ABOVE"
        advice = f"股價站穩月線 (${ma20:.2f}) 與季線 (${ma60:.2f}) 之上，短線可留意 5MA (${ma5:.2f}) 移動防守。"
    elif c >= ma60:
        status = "BELOW_MA20"
        advice = f"股價已跌破月線 (${ma20:.2f}) 但仍守季線 (${ma60:.2f})，注意轉弱風險與停損紀律。"
    else:
        status = "BELOW_BOTH"
        advice = f"股價同時位於月線 (${ma20:.2f}) 與季線 (${ma60:.2f}) 之下，建議嚴守停損保護本金。"

    df_ma = df.copy()
    df_ma["MA5"] = df_ma["Close"].rolling(5).mean()
    df_ma["MA20"] = df_ma["Close"].rolling(20).mean()
    df_ma["MA60"] = df_ma["Close"].rolling(60).mean()
    series = []
    for idx, row in df_ma.tail(60).iterrows():
        series.append({
            "date": str(idx)[:10],
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "ma5": round(float(row["MA5"]), 2) if not pickle_isnan(row["MA5"]) else None,
            "ma20": round(float(row["MA20"]), 2) if not pickle_isnan(row["MA20"]) else None,
            "ma60": round(float(row["MA60"]), 2) if not pickle_isnan(row["MA60"]) else None,
        })

    return {
        "ticker": full_tk,
        "name": nm or full_tk,
        "close": round(c, 2),
        "cost": round(payload.cost_price, 2),
        "net_pnl_pct": round(net_pnl, 2),
        "hard_stop_5pct": hard_sl,
        "ma5": round(ma5, 2),
        "ma20": round(ma20, 2),
        "ma60": round(ma60, 2),
        "status": status,
        "advice": advice,
        "series": series,
    }


def _load_0050_close_map() -> dict:
    df_m = _get_0050_df()
    if df_m is None or df_m.empty:
        return {}
    try:
        return {str(idx)[:10]: float(row["Close"]) for idx, row in df_m.iterrows()}
    except Exception:
        return {}


def _calc_bm_ret(close_map: dict, buy_date: str, exit_date: str):
    if not close_map or not buy_date or not exit_date or exit_date == "-":
        return None
    dates = sorted(close_map.keys())
    b_dates = [d for d in dates if d <= buy_date]
    e_dates = [d for d in dates if d <= exit_date]
    if not b_dates or not e_dates:
        return None
    p0 = close_map.get(b_dates[-1], 0.0)
    p1 = close_map.get(e_dates[-1], 0.0)
    if p0 <= 0 or p1 <= 0:
        return None
    return round((((p1 - p0) / p0) - config.FEE_TAX_PCT) * 100.0, 2)


def _infer_strat_group(raw_status: str, fallback_sid: str) -> str:
    txt = str(raw_status or "")
    if "共振" in txt or "+" in txt:
        return "多重共振"
    return fallback_sid or "未知"


@app.get("/api/portfolio")
def get_portfolio():
    history_data = load_picks_history()
    close_map = _load_0050_close_map()
    active = []
    settled = []
    for dt, picks in sorted(history_data.items()):
        for p in picks:
            if p.get("結算狀態") == "持有中":
                active.append({
                    "buy_date": dt,
                    "ticker": p.get("完整代號", ""),
                    "name": p.get("名稱", ""),
                    "strategy": parse_strategy_id(p),
                    "buy_price": float(p.get("買進價", 0.0)),
                    "init_stop": float(p.get("初始停損", 0.0)),
                    "curr_stop": float(p.get("最新防守線", 0.0)),
                    "days": int(p.get("持有天數") or 0),
                    "max_profit": float(p.get("最大帳面獲利", 0.0)),
                    "max_loss": float(p.get("最大帳面虧損", 0.0)),
                })
            elif p.get("結算狀態") == "已結算":
                sid = parse_strategy_id(p)
                ex_dt = p.get("出場日期", "-")
                settled.append({
                    "buy_date": dt,
                    "exit_date": ex_dt,
                    "ticker": p.get("完整代號", ""),
                    "name": p.get("名稱", ""),
                    "strategy": _infer_strat_group(p.get("狀態", ""), sid),
                    "buy_price": float(p.get("買進價", 0.0)),
                    "exit_price": float(p.get("出場價", 0.0)),
                    "days": int(p.get("持有天數") or 0),
                    "net_ret": float(p.get("淨報酬率") if p.get("淨報酬率") is not None else p.get("最終報酬", 0.0)),
                    "bm_ret": _calc_bm_ret(close_map, dt, ex_dt),
                    "reason": p.get("出場原因", ""),
                })
    settled.sort(key=lambda x: (x["exit_date"], x["buy_date"]))
    cum = 0.0
    cum_bm = 0.0
    for item in settled:
        cum = round(cum + item["net_ret"], 2)
        item["cum_ret"] = cum
        if item["bm_ret"] is not None:
            cum_bm = round(cum_bm + item["bm_ret"], 2)
        item["cum_bm_ret"] = cum_bm
    active_tks = list({a["ticker"] for a in active if a.get("ticker")})
    if active_tks:
        quotes = {}
        if not os.environ.get("RENDER"):
            quotes = fetch_twse_mis_quotes(active_tks)
        if not quotes:
            quotes = _fetch_yfinance_quotes_fallback(active_tks)
        for a in active:
            q = quotes.get(a["ticker"], {})
            cp = float(q.get("price") or 0) or float(q.get("best_ask") or 0) or float(q.get("open") or 0)
            if cp > 0:
                a["curr_price"] = round(cp, 2)
    return {"active": active, "settled": settled}


@app.get("/api/demo-2026-perf")
def get_demo_2026_perf():
    from core.whatif_simulator import run_whatif_simulation
    sim = run_whatif_simulation(
        strategy="ALL",
        market_filter="THREE_TIER",
        hard_stop_pct=5.0,
        tp_trigger_pct=10.0,
        exit_ma=5,
        time_stop_days=10,
        fee_pct=0.4,
    )
    close_map = _load_0050_close_map()
    trades = list(sim.get("all_trades") or [])
    trades.sort(key=lambda x: (x.get("exit_date", ""), x.get("buy_date", "")))
    out = []
    c1 = 0.0
    c2 = 0.0
    for t in trades:
        r = float(t.get("net_ret", 0.0))
        bm = _calc_bm_ret(close_map, t.get("buy_date", ""), t.get("exit_date", ""))
        c1 = round(c1 + r, 2)
        if bm is not None:
            c2 = round(c2 + bm, 2)
        out.append({
            "buy_date": t.get("buy_date", ""),
            "exit_date": t.get("exit_date", ""),
            "ticker": t.get("ticker", ""),
            "name": t.get("name", ""),
            "strategy": t.get("strategy", ""),
            "buy_price": float(t.get("entry_price", 0.0)),
            "exit_price": float(t.get("exit_price", 0.0)),
            "net_ret": r,
            "bm_ret": bm,
            "reason": t.get("reason", ""),
            "cum_ret": c1,
            "cum_bm_ret": c2,
        })
    return {"settled": out}


@app.get("/api/audit-log")
def get_audit_log():
    data = load_daily_audit_log()
    entries = [data[k] for k in sorted(data.keys(), reverse=True)]
    return {"entries": entries}


_DEFAULT_SHADOW_REPLAY_10D = [
    {"date": "2026-11-25", "regime": "BEAR", "c0050": 90.30, "gt": 0, "live": 0, "missed": 0, "extra": 0, "lu_pm": "0/0"},
    {"date": "2026-11-26", "regime": "BEAR", "c0050": 92.85, "gt": 0, "live": 0, "missed": 0, "extra": 0, "lu_pm": "0/0"},
    {"date": "2026-11-27", "regime": "BEAR", "c0050": 92.40, "gt": 0, "live": 0, "missed": 0, "extra": 0, "lu_pm": "0/0"},
    {"date": "2026-11-30", "regime": "REBOUND", "c0050": 96.90, "gt": 2, "live": 2, "missed": 0, "extra": 0, "lu_pm": "1/1"},
    {"date": "2026-12-01", "regime": "REBOUND", "c0050": 97.90, "gt": 1, "live": 1, "missed": 0, "extra": 0, "lu_pm": "0/0"},
    {"date": "2026-12-02", "regime": "REBOUND", "c0050": 97.30, "gt": 1, "live": 1, "missed": 0, "extra": 0, "lu_pm": "1/1"},
    {"date": "2026-12-03", "regime": "REBOUND", "c0050": 99.20, "gt": 1, "live": 1, "missed": 0, "extra": 0, "lu_pm": "1/1"},
    {"date": "2026-12-04", "regime": "REBOUND", "c0050": 96.40, "gt": 2, "live": 2, "missed": 0, "extra": 0, "lu_pm": "0/0"},
    {"date": "2026-12-07", "regime": "BEAR", "c0050": 91.65, "gt": 0, "live": 0, "missed": 0, "extra": 0, "lu_pm": "0/0"},
    {"date": "2026-12-08", "regime": "BEAR", "c0050": 91.30, "gt": 0, "live": 0, "missed": 0, "extra": 0, "lu_pm": "0/0"},
]


@app.get("/api/research")
def get_research():
    from core.whatif_simulator import SIM_CACHE_FILE, run_whatif_simulation
    playbook = [
        {
            "id": "S1",
            "name": "S1 拉回淨空",
            "tagline": "強勢多頭回檔洗盤後，帶量紅 K 重新站上 5MA",
            "regime_allowed": "🟢 僅多頭軌道（0050 ≥ 60MA）",
            "entry_rules": f"均線多排 (5>10>20>60MA)、創低後 {config.S1_CONFIG['MAX_PULLBACK_DAYS']} 天內以實體 ≥{config.S1_CONFIG['BODY_PCT_MIN']*100:.1f}% 紅 K 帶量 ≥{config.S1_CONFIG['MIN_VOL_MULT']}x 站上 5MA。",
            "exit_rules": f"硬停損 {config.S1_CONFIG['HARD_STOP_PCT']*100:.0f}%｜獲利 ≥{config.S1_CONFIG['TP_TRIGGER_PCT']*100:.0f}% 啟動跌破 {config.S1_CONFIG['EXIT_MA']}MA 移動鎖利｜滿 {config.S1_CONFIG['TIME_STOP_DAYS']} 天未漲 {config.S1_CONFIG['TIME_STOP_PCT']*100:.0f}% 撤退。",
            "premarket_hit": "98.37%",
            "rebound_ev": "-1.27% (反彈期自動靜音)",
        },
        {
            "id": "S2",
            "name": "S2 絕對淨空創高",
            "tagline": "距一年高點 10% 以內，帶量突破近 120 日內轉折頸線（上方淨空 ≥4%）",
            "regime_allowed": "🟢 多頭軌道 ＋ 🟡 反彈軌道皆開放",
            "entry_rules": f"距 250 日高點 {config.S2_CONFIG['MAX_FROM_HIGH']*100:.0f}% 內、突破近 {config.S2_CONFIG['LOOKBACK_DAYS']} 日內轉折頸線 ≥{config.S2_CONFIG['CORE_THRESHOLD']*100:.1f}%（上方淨空 ≥{config.S2_CONFIG['MIN_PROFIT_ROOM']*100:.0f}%）、爆量 ≥{config.S2_CONFIG['MIN_VOL_MULT']}x、日均成交值 ≥1.5 億。",
            "exit_rules": f"硬停損 {config.S2_CONFIG['HARD_STOP_PCT']*100:.0f}%｜獲利 ≥{config.S2_CONFIG['TP_TRIGGER_PCT']*100:.0f}% 啟動跌破 {config.S2_CONFIG['EXIT_MA']}MA 移動鎖利｜滿 {config.S2_CONFIG['TIME_STOP_DAYS']} 天未漲撤退。",
            "premarket_hit": "99.12%",
            "rebound_ev": "+2.62% (PF 1.94)",
        },
        {
            "id": "S3",
            "name": "S3 達瓦斯箱體",
            "tagline": "箱體沉澱後帶量突破箱頂，啟動主升段",
            "regime_allowed": "🟢 多頭軌道 ＋ 🟡 反彈軌道皆開放",
            "entry_rules": f"箱體沉澱 ≥{config.S3_CONFIG['BOX_AGE_MIN']} 天（箱高 {config.S3_CONFIG['MIN_HEIGHT_PCT']*100:.0f}%~{config.S3_CONFIG['MAX_HEIGHT_PCT']*100:.0f}%）、收盤突破箱頂 ≥{config.S3_CONFIG['MIN_BREAK_PCT']*100:.1f}%、量能 ≥{config.S3_CONFIG['VOL_MIN']}x。",
            "exit_rules": f"跌破箱頂 {config.S3_CONFIG['TOP_SL_PCT']*100:.0f}% 或進場價 {config.S3_CONFIG['HARD_SL_PCT']*100:.0f}% 硬停損｜獲利 ≥{config.S3_CONFIG['TP_TRIGGER_PCT']*100:.0f}% 跌破 {config.S3_CONFIG['EXIT_MA']}MA 鎖利。",
            "premarket_hit": "99.44%",
            "rebound_ev": "+1.68% (PF 1.46)",
        },
        {
            "id": "S4",
            "name": "S4 母子線壓縮",
            "tagline": "高波動大母 K 後極致量縮壓縮，突破母 K 高點噴發",
            "regime_allowed": "🟢 僅多頭軌道（0050 ≥ 60MA）",
            "entry_rules": f"母 K 區間壓縮 {config.S4_CONFIG['MIN_CONSOL_DAYS']}~{config.S4_CONFIG['MAX_CONSOL_DAYS']} 天、實體 ≥{config.S4_CONFIG['BODY_PCT_MIN']*100:.1f}% 帶量 ≥{config.S4_CONFIG['MIN_VOL_MULT']}x 突破母 K 高點 +{config.S4_CONFIG['BREAKOUT_PCT']*100:.1f}%。",
            "exit_rules": f"硬停損 {config.S4_CONFIG['HARD_STOP_PCT']*100:.0f}%｜獲利 ≥{config.S4_CONFIG['TP_TRIGGER_PCT']*100:.0f}% 跌破 {config.S4_CONFIG['EXIT_MA']}MA 鎖利｜滿 {config.S4_CONFIG['TIME_STOP_DAYS']} 天未漲撤退。",
            "premarket_hit": "99.72%",
            "rebound_ev": "+0.09% (反彈期靜音)",
        },
    ]

    sim_data = None
    if os.path.exists(SIM_CACHE_FILE):
        try:
            sim_data = run_whatif_simulation()
        except Exception:
            sim_data = None

    shadow_file = os.path.join(config.DATA_DIR, "shadow_replay_latest.json")
    shadow_rows = _DEFAULT_SHADOW_REPLAY_10D
    if os.path.exists(shadow_file):
        try:
            with open(shadow_file, "r", encoding="utf-8") as f:
                loaded_sr = json.load(f)
            if isinstance(loaded_sr, list) and loaded_sr:
                shadow_rows = loaded_sr
        except Exception:
            pass

    summary_7y = None
    summary_7y_file = os.path.join(config.DATA_DIR, "backtest_7y_summary.json")
    if os.path.exists(summary_7y_file):
        try:
            with open(summary_7y_file, "r", encoding="utf-8") as f:
                summary_7y = json.load(f)
        except Exception:
            pass

    summary_10y = None
    summary_10y_file = os.path.join(config.DATA_DIR, "backtest_10y_summary.json")
    if os.path.exists(summary_10y_file):
        try:
            with open(summary_10y_file, "r", encoding="utf-8") as f:
                summary_10y = json.load(f)
        except Exception:
            pass

    return {
        "playbook": playbook,
        "shadow_replay": shadow_rows,
        "summary_7y": summary_7y,
        "summary_10y": summary_10y,
        "sim_ready": sim_data is not None,
        "sim_default": sim_data,
    }


@app.post("/api/whatif")
def post_whatif(payload: WhatIfPayload, request: Request):
    _check_viewer_cooldown(request, "whatif", 2.0)
    from core.whatif_simulator import run_whatif_simulation
    return run_whatif_simulation(
        strategy=payload.strategy,
        market_filter=payload.market_filter,
        hard_stop_pct=payload.hard_stop_pct,
        tp_trigger_pct=payload.tp_trigger_pct,
        exit_ma=payload.exit_ma,
        time_stop_days=payload.time_stop_days,
        fee_pct=payload.fee_pct,
    )


@app.post("/api/control", dependencies=[Depends(require_admin)])
def update_control(payload: ControlPayload):
    saved = save_runtime_control(payload.model_dump())
    return {"ok": True, "runtime": saved}


class MyTradeBuyPayload(BaseModel):
    ticker: str
    name: str = ""
    buy_date: str
    buy_price: float
    shares: int = 1000
    stop_loss: float
    strategy_id: str = "S2"
    note: str = ""


class MyTradeSellPayload(BaseModel):
    trade_id: str
    exit_price: float
    exit_date: str
    reason: str = "實際賣出結算"


def _gist_enabled() -> bool:
    return bool(os.getenv("GITHUB_GIST_TOKEN", "").strip() and os.getenv("MY_TRADES_GIST_ID", "").strip())


def _load_my_trades_from_gist() -> list | None:
    if not _gist_enabled():
        return None
    import requests
    token = os.getenv("GITHUB_GIST_TOKEN", "").strip()
    gist_id = os.getenv("MY_TRADES_GIST_ID", "").strip()
    try:
        res = requests.get(
            f"https://api.github.com/gists/{gist_id}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            timeout=6,
        )
        if res.status_code == 200:
            files = res.json().get("files", {})
            fobj = files.get("my_trades.json")
            if fobj and isinstance(fobj.get("content"), str):
                data = json.loads(fobj["content"])
                if isinstance(data, list):
                    return data
    except Exception:
        pass
    return None


def _save_my_trades_to_gist(items: list):
    if not _gist_enabled():
        return
    import requests
    token = os.getenv("GITHUB_GIST_TOKEN", "").strip()
    gist_id = os.getenv("MY_TRADES_GIST_ID", "").strip()
    try:
        requests.patch(
            f"https://api.github.com/gists/{gist_id}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"files": {"my_trades.json": {"content": json.dumps(items, ensure_ascii=False, indent=2)}}},
            timeout=6,
        )
    except Exception:
        pass


def _load_my_trades() -> list:
    if not os.path.exists(config.MY_TRADES_FILE):
        gist_items = _load_my_trades_from_gist()
        if gist_items is not None:
            try:
                os.makedirs(os.path.dirname(config.MY_TRADES_FILE), exist_ok=True)
                with open(config.MY_TRADES_FILE, "w", encoding="utf-8") as f:
                    json.dump(gist_items, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
            return gist_items
        return []
    try:
        with open(config.MY_TRADES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_my_trades(items: list):
    os.makedirs(os.path.dirname(config.MY_TRADES_FILE), exist_ok=True)
    tmp = config.MY_TRADES_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    os.replace(tmp, config.MY_TRADES_FILE)
    _save_my_trades_to_gist(items)


@app.get("/api/my-trades", dependencies=[Depends(require_admin)])
def get_my_trades():
    items = _load_my_trades()
    close_map = _load_0050_close_map()
    active = [x for x in items if x.get("status") == "HOLDING"]
    settled = []
    for x in items:
        if x.get("status") == "CLOSED":
            bm = _calc_bm_ret(close_map, x.get("buy_date", ""), x.get("exit_date", ""))
            settled.append({**x, "bm_ret": bm})
    return {"active": active, "settled": list(reversed(settled)), "cloud_sync": _gist_enabled(), "raw": items}


@app.post("/api/my-trades/buy", dependencies=[Depends(require_admin)])
def my_trades_buy(payload: MyTradeBuyPayload):
    if payload.buy_price <= 0 or payload.shares <= 0:
        raise HTTPException(status_code=400, detail="價格與股數必須大於 0")
    tk = payload.ticker.strip().upper()
    if "." not in tk:
        tk = f"{tk}.TW"
    names_map = fetch_stock_names()
    nm = payload.name.strip() or names_map.get(tk, tk)
    items = _load_my_trades()
    tid = f"{int(time.time() * 1000)}"
    items.append({
        "id": tid,
        "ticker": tk,
        "name": nm,
        "buy_date": payload.buy_date,
        "buy_price": round(float(payload.buy_price), 2),
        "shares": int(payload.shares),
        "stop_loss": round(float(payload.stop_loss), 2),
        "strategy_id": payload.strategy_id,
        "note": payload.note.strip(),
        "status": "HOLDING",
    })
    _save_my_trades(items)
    return {"ok": True, "message": f"已登記實際買進 {tk} {nm} {payload.shares} 股 @ ${payload.buy_price:.2f}（存入 my_trades.json，未動到系統 picks_history.json）"}


@app.post("/api/my-trades/sell", dependencies=[Depends(require_admin)])
def my_trades_sell(payload: MyTradeSellPayload):
    if payload.exit_price <= 0:
        raise HTTPException(status_code=400, detail="出場價格必須大於 0")
    items = _load_my_trades()
    target = next((x for x in items if x.get("id") == payload.trade_id and x.get("status") == "HOLDING"), None)
    if not target:
        raise HTTPException(status_code=404, detail="找不到該筆持有中實際成交紀錄")
    entry_p = float(target["buy_price"])
    shares = int(target["shares"])
    raw_pnl = (payload.exit_price - entry_p) * shares
    fee_cost = (entry_p * shares) * config.FEE_TAX_PCT
    net_pnl = round(raw_pnl - fee_cost)
    net_ret_pct = round((((payload.exit_price - entry_p) / entry_p) - config.FEE_TAX_PCT) * 100.0, 2)
    target["status"] = "CLOSED"
    target["exit_price"] = round(float(payload.exit_price), 2)
    target["exit_date"] = payload.exit_date
    target["reason"] = payload.reason
    target["net_pnl_twd"] = net_pnl
    target["net_ret_pct"] = net_ret_pct
    _save_my_trades(items)
    return {"ok": True, "message": f"已結算 {target['ticker']} {target['name']}：淨損益 NT$ {net_pnl:+,} ({net_ret_pct:+.2f}%)"}


@app.delete("/api/my-trades/{trade_id}", dependencies=[Depends(require_admin)])
def my_trades_delete(trade_id: str):
    items = _load_my_trades()
    new_items = [x for x in items if str(x.get("id", "")) != str(trade_id)]
    if len(new_items) == len(items):
        raise HTTPException(status_code=404, detail="找不到該筆紀錄")
    _save_my_trades(new_items)
    return {"ok": True, "message": "已刪除該筆成交紀錄"}


@app.post("/api/my-trades/import", dependencies=[Depends(require_admin)])
def my_trades_import(payload: dict):
    items = payload.get("items")
    if not isinstance(items, list):
        raise HTTPException(status_code=400, detail="格式錯誤：items 必須為陣列")
    _save_my_trades(items)
    return {"ok": True, "message": f"已還原 {len(items)} 筆實際成交紀錄"}


def _file_meta(path: str) -> dict:
    if not os.path.exists(path):
        return {"exists": False, "mtime": None, "size_kb": 0.0, "name": os.path.basename(path)}
    st = os.stat(path)
    return {
        "exists": True,
        "mtime": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "size_kb": round(st.st_size / 1024.0, 1),
        "name": os.path.basename(path),
    }


@app.get("/api/system-status")
def get_system_status():
    plist_path = os.path.expanduser("~/Library/LaunchAgents/com.programtrading.autoday.plist")
    plist_exists = os.path.exists(plist_path)
    launchd_loaded = False
    launchd_detail = "已安裝設定檔" if plist_exists else "未安裝 plist"
    try:
        proc = subprocess.run(
            ["launchctl", "list", "com.programtrading.autoday"],
            capture_output=True, text=True, timeout=3,
        )
        if proc.returncode == 0:
            launchd_loaded = True
            launchd_detail = "已載入排程（每個交易日 08:30 自動啟動）"
        else:
            launchd_detail = "plist 存在但未載入" if plist_exists else "未安裝 plist"
    except Exception:
        launchd_detail = "已安裝設定檔（無法查詢 launchctl）" if plist_exists else "未安裝 plist"

    main_running = False
    try:
        pg = subprocess.run(["pgrep", "-f", "main.py"], capture_output=True, text=True, timeout=3)
        main_running = (pg.returncode == 0 and bool(pg.stdout.strip()))
    except Exception:
        pass

    logs_dir = os.path.join(config.BASE_DIR, "logs")
    latest_log_path = ""
    if os.path.isdir(logs_dir):
        candidates = sorted(
            [os.path.join(logs_dir, fn) for fn in os.listdir(logs_dir) if fn.startswith("autoday_") and fn.endswith(".log")],
            reverse=True,
        )
        if candidates:
            latest_log_path = candidates[0]

    is_trading_day = None
    try:
        from main import is_twse_trading_day
        is_trading_day = bool(is_twse_trading_day(datetime.datetime.now().date()))
    except Exception:
        is_trading_day = datetime.datetime.now().weekday() < 5

    return {
        "now": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "is_trading_day_today": is_trading_day,
        "launchd_loaded": launchd_loaded,
        "launchd_plist_exists": plist_exists,
        "launchd_detail": launchd_detail,
        "main_running": main_running,
        "files": {
            "watchlist": _file_meta(config.WATCHLIST_FILE),
            "audit_log": _file_meta(os.path.join(config.BASE_DIR, "data", "daily_audit_log.json")),
            "static_db": _file_meta(config.STATIC_DB_FILE),
            "latest_log": _file_meta(latest_log_path) if latest_log_path else {"exists": False, "mtime": None, "size_kb": 0.0, "name": "—"},
        },
        "runtime": load_runtime_control(),
    }


@app.get("/api/logs", dependencies=[Depends(require_admin)])
def get_logs(file: str = "", lines: int = 120):
    logs_dir = os.path.join(config.BASE_DIR, "logs")
    if not os.path.isdir(logs_dir):
        return {"files": [], "active_file": "", "content": "", "updated_at": None, "total_lines": 0}
    files = sorted(
        [fn for fn in os.listdir(logs_dir) if fn.endswith(".log") and os.path.isfile(os.path.join(logs_dir, fn))],
        reverse=True,
    )
    if not files:
        return {"files": [], "active_file": "", "content": "", "updated_at": None, "total_lines": 0}
    chosen = os.path.basename(file) if file else ""
    if chosen not in files:
        # 預設優先選最新的 autoday_*.log
        autoday_files = [fn for fn in files if fn.startswith("autoday_")]
        chosen = autoday_files[0] if autoday_files else files[0]
    target = os.path.join(logs_dir, chosen)
    limit = max(20, min(500, int(lines)))
    try:
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()
        tail = all_lines[-limit:]
        content = "".join(tail)
        total_lines = len(all_lines)
        updated_at = datetime.datetime.fromtimestamp(os.path.getmtime(target)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"讀取日誌失敗：{e}")
    return {
        "files": files,
        "active_file": chosen,
        "content": content,
        "updated_at": updated_at,
        "total_lines": total_lines,
        "shown_lines": min(limit, total_lines),
    }


@app.post("/api/tests/run", dependencies=[Depends(require_admin)])
def run_health_tests():
    proc = subprocess.run(
        [sys.executable, os.path.join(config.BASE_DIR, "tests", "test_system_health.py")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return {
        "ok": proc.returncode == 0,
        "output": (proc.stdout or "") + (proc.stderr or ""),
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8501"))
    uvicorn.run(app, host="0.0.0.0", port=port)
