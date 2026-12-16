#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
每日紀律值班日誌 (Daily Audit Log)
即使遇空頭停火空手日，仍於盤後留存當日大盤氣象、候選檔數與風控執行紀錄，供戰情室日曆展示。
"""

import os
import json
import datetime
from typing import Dict, Optional

import config
from core.notifier import _get_market_regime_context
from core.risk_manager import load_picks_history


def load_daily_audit_log() -> Dict[str, dict]:
    if not os.path.exists(config.DAILY_AUDIT_LOG_FILE):
        return {}
    try:
        with open(config.DAILY_AUDIT_LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def record_daily_audit_entry(target_date: Optional[str] = None, stage_note: str = "") -> dict:
    """記錄或更新指定交易日之值班摘要至 data/daily_audit_log.json。"""
    day_str = target_date or datetime.date.today().strftime("%Y-%m-%d")
    mctx = _get_market_regime_context(target_date=day_str)
    regime = mctx.get("regime", "UNKNOWN")

    wl_count = 0
    if os.path.exists(config.WATCHLIST_FILE):
        try:
            wl_date = datetime.date.fromtimestamp(os.path.getmtime(config.WATCHLIST_FILE)).strftime("%Y-%m-%d")
            if wl_date == day_str or target_date is None:
                with open(config.WATCHLIST_FILE, "r", encoding="utf-8") as f:
                    wl = json.load(f)
                if isinstance(wl, dict):
                    wl_count = len(wl)
        except Exception:
            pass

    history_data = load_picks_history()
    today_entries = len(history_data.get(day_str, []))
    active_count = 0
    settled_today = 0
    for _, picks in history_data.items():
        for p in picks:
            if p.get("結算狀態") == "持有中":
                active_count += 1
            elif p.get("結算狀態") == "已結算" and p.get("出場日期") == day_str:
                settled_today += 1

    if stage_note:
        note = stage_note
    elif today_entries > 0:
        note = f"進場 {today_entries} 筆"
    elif regime == "BEAR":
        note = "🔴 大盤空頭警戒，紀律空手保護資金"
    elif regime == "REBOUND":
        note = "🟡 反彈軌道僅開放 S2/S3，無符合買點"
    else:
        note = "🟢 多頭軌道監控中，無符合買點"

    entry = {
        "date": day_str,
        "regime": regime,
        "close_0050": round(float(mctx.get("close", 0.0)), 2),
        "ma20_0050": round(float(mctx.get("ma20", 0.0)), 2),
        "ma60_0050": round(float(mctx.get("ma60", 0.0)), 2),
        "watchlist_count": wl_count,
        "new_picks": today_entries,
        "settled_today": settled_today,
        "active_holdings": active_count,
        "note": note,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    log_data = load_daily_audit_log()
    log_data[day_str] = entry
    # 僅保留最近 120 筆交易日紀錄
    if len(log_data) > 120:
        keep_keys = sorted(log_data.keys())[-120:]
        log_data = {k: log_data[k] for k in keep_keys}

    tmp_path = config.DAILY_AUDIT_LOG_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=4)
    os.replace(tmp_path, config.DAILY_AUDIT_LOG_FILE)
    return entry
