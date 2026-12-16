#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
即時執行控制設定 (Runtime Control / Kill Switch)
供 Streamlit 戰情室與主交易引擎共用，調整後立即生效，不需重啟排程。
"""

import os
import json
import datetime
from typing import Any, Dict

from config import DATA_DIR, BYPASS_MARKET_FILTER, NEAR_LIMIT_PCT

RUNTIME_CONTROL_FILE = os.path.join(DATA_DIR, "runtime_control.json")

DEFAULT_RUNTIME_CONTROL: Dict[str, Any] = {
    "trading_paused": False,
    "mute_line_broadcast": False,
    "bypass_market_filter": bool(BYPASS_MARKET_FILTER),
    "near_limit_pct": float(NEAR_LIMIT_PCT),
    "max_daily_entries": 5,
    "order_mode": "MANUAL",  # MANUAL / SEMI_AUTO / SIMULATION
    "updated_at": "",
}


def load_runtime_control() -> Dict[str, Any]:
    """讀取即時控制設定；若檔案不存在或格式異常則安全回退預設值。"""
    cfg = dict(DEFAULT_RUNTIME_CONTROL)
    if not os.path.exists(RUNTIME_CONTROL_FILE):
        return cfg
    try:
        with open(RUNTIME_CONTROL_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k in DEFAULT_RUNTIME_CONTROL:
                if k in data and data[k] is not None:
                    cfg[k] = data[k]
    except Exception:
        pass
    return cfg


def save_runtime_control(updates: Dict[str, Any]) -> Dict[str, Any]:
    """原子寫入即時控制設定，供主程式下一輪立即讀取。"""
    cfg = load_runtime_control()
    for k, v in updates.items():
        if k in DEFAULT_RUNTIME_CONTROL:
            cfg[k] = v
    cfg["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp_path = RUNTIME_CONTROL_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=4)
    os.replace(tmp_path, RUNTIME_CONTROL_FILE)
    return cfg
