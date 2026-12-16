#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""系統全身健檢自動化回歸測試（不消耗任何 LINE 推播額度）"""

import os
import sys
import json
import time
import shutil
import tempfile
import datetime
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def test_yf_single_ticker_multiindex():
    from core.risk_manager import _extract_yf_ticker_df
    dates = pd.date_range("2026-11-01", periods=10, freq="B")
    cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["2330.TW"]])
    yf_df = pd.DataFrame(100.0, index=dates, columns=cols)
    sub = _extract_yf_ticker_df(yf_df, "2330.TW")
    assert sub is not None and not sub.empty
    assert list(sub.columns) == ["Open", "High", "Low", "Close"]
    val = float(sub["Close"].iloc[-1])
    assert val == 100.0


def test_intraday_risk_no_yf_and_zero_low_guard():
    import core.risk_manager as rm
    tmp_dir = tempfile.mkdtemp()
    orig_hist = rm.HISTORY_FILE
    try:
        rm.HISTORY_FILE = os.path.join(tmp_dir, "picks_history.json")
        yesterday = (datetime.date.today() - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        with open(rm.HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump({
                yesterday: [{
                    "完整代號": "2330.TW",
                    "名稱": "台積電",
                    "買進價": 1000.0,
                    "停損價": 950.0,
                    "結算狀態": "持有中",
                    "最大帳面獲利": 0.0,
                    "最大帳面虧損": 0.0,
                    "strategy_id": "S2",
                }]
            }, f)

        orig_yf = rm.yf.download
        yf_called = []
        rm.yf.download = lambda *a, **kw: yf_called.append(1)

        # low=0.0 剛訂閱空白期不可誤觸發 -100% 假停損
        alerts = rm.check_active_holdings(
            intraday_quotes={"2330.TW": {"price": 1010.0, "open": 1005.0, "high": 1015.0, "low": 0.0}},
            notify_stop_loss=True,
        )
        assert yf_called == [], f"Intraday check should NOT call yf.download, called {yf_called}"
        assert alerts == [], f"Zero low should NOT trigger false stop-loss, got {alerts}"

        with open(rm.HISTORY_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        p = saved[yesterday][0]
        assert p["結算狀態"] == "持有中"
        assert p["最大帳面虧損"] == 0.0
    finally:
        rm.yf.download = orig_yf
        rm.HISTORY_FILE = orig_hist
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_mis_ref_price_and_stale_watchlist():
    import core.intraday_sniper as snp
    orig_mis = snp.fetch_twse_mis_quotes
    orig_sj = snp._fetch_shioaji_snapshots_raw
    try:
        snp._fetch_shioaji_snapshots_raw = lambda tks: {}
        snp.fetch_twse_mis_quotes = lambda tks: {
            "2330.TW": {
                "price": 1050.0, "open": 1040.0, "high": 1055.0, "low": 1035.0,
                "volume": 12345, "ref_price": 1000.0, "limit_up": 1100.0,
                "best_ask": 1055.0, "best_ask_vol": 10, "has_bidask": True,
            }
        }
        ref_map = snp.fetch_today_reference_prices(["2330.TW"])
        assert ref_map.get("2330.TW") == 1000.0, f"Expected 1000.0, got {ref_map}"
        snaps = snp.fetch_full_market_snapshots(["2330.TW"])
        assert snaps["2330.TW"]["ref_price"] == 1000.0
    finally:
        snp.fetch_twse_mis_quotes = orig_mis
        snp._fetch_shioaji_snapshots_raw = orig_sj

    # Stale watchlist mtime guard
    tmp_dir = tempfile.mkdtemp()
    orig_wl = snp.WATCHLIST_FILE
    try:
        stale_path = os.path.join(tmp_dir, "today_watchlist.json")
        with open(stale_path, "w") as f:
            json.dump({"2330.TW": {"ticker": "2330.TW"}}, f)
        yesterday_ts = time.time() - 86400
        os.utime(stale_path, (yesterday_ts, yesterday_ts))
        snp.WATCHLIST_FILE = stale_path
        sa, ha = snp.poll_intraday_sniper_once()
        assert sa == [] and ha == []
    finally:
        snp.WATCHLIST_FILE = orig_wl
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_bidask_race_and_trading_day_guard():
    import core.intraday_sniper as snp
    import main as app_main

    tmp_dir = tempfile.mkdtemp()
    orig_dedup = snp._ALERT_DEDUP_FILE
    try:
        snp._ALERT_DEDUP_FILE = os.path.join(tmp_dir, "dedup.json")
        snp._NOTIFIED_ALERTS.clear()
        snp._NOTIFIED_DATE = ""

        wl = {
            "2330.TW": {
                "ticker": "2330.TW", "name": "台積電", "est_limit_up": 110.0,
                "resonance_tag": "[S2]", "stop_loss": 95.0,
                "strategies": [{"id": "S2", "name": "S2"}],
            }
        }
        # has_bidask=False must NOT fire LIMIT_LOCKED even when best_ask==0.0
        quotes = {
            "2330.TW": {
                "price": 110.0, "open": 101.0, "high": 110.0, "low": 100.0,
                "ref_price": 100.0, "limit_up": 110.0, "best_ask": 0.0,
                "best_ask_vol": 0, "has_bidask": False,
            }
        }
        alerts = snp.check_sniper_signals(quotes, wl, regime="BULL")
        assert len(alerts) == 1 and "尚未鎖死" in alerts[0], f"Unexpected alert: {alerts}"
    finally:
        snp._ALERT_DEDUP_FILE = orig_dedup
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Holiday cache guard
    today_str = datetime.date.today().strftime("%Y-%m-%d")
    orig_cache = dict(app_main._HOLIDAY_CACHE)
    try:
        app_main._HOLIDAY_CACHE["date"] = today_str
        app_main._HOLIDAY_CACHE["holidays"] = {today_str}
        assert app_main.is_twse_trading_day(check_live_mis=False) is False
    finally:
        app_main._HOLIDAY_CACHE.update(orig_cache)


def test_notifier_truncate_and_fallback_regime():
    from core.notifier import _truncate_line_text, _generate_local_fallback_insight
    from core.stock_analyst import analyze_stock_full

    assert _truncate_line_text("   \n  ") == ""
    long_txt = _truncate_line_text("A" * 6000)
    assert len(long_txt) <= 4900 and "截斷" in long_txt

    res = analyze_stock_full("1476")
    assert res.get("success")
    bear_ctx = {"regime": "BEAR", "close": 91.3, "ma20": 94.7, "ma60": 103.8, "desc": "BEAR"}
    txt = _generate_local_fallback_insight("儒鴻", "1476.TW", res["today_close"], res, market_ctx=bear_ctx)
    import re
    m = re.search(r"【綜合評分】：(\d+)\s*/\s*100", txt)
    assert m and 1 <= int(m.group(1)) <= 60, f"Expected capped BEAR score <= 60, got:\n{txt}"


def test_shioaji_reconnect():
    from core.intraday_sniper import ShioajiStreamManager
    mgr = ShioajiStreamManager()
    logout_called = []

    class DummyApi:
        def logout(self):
            logout_called.append(1)

    mgr.api = DummyApi()
    mgr.connected = True
    mgr.subscribed_codes = {"2330", "0050"}
    mgr._code_to_ticker = {"2330": "2330.TW", "0050": "0050.TW"}
    mgr.quotes = {"2330.TW": {"price": 1000.0}}
    mgr.connect = lambda: False

    ok = mgr.reconnect(cooldown_sec=0.0)
    assert ok is False
    assert logout_called == [1]
    assert mgr.connected is False
    assert mgr.subscribed_codes == set()
    assert mgr.quotes == {}
    # Cooldown prevents immediate retry
    assert mgr.reconnect(cooldown_sec=15.0) is False


def test_runtime_control_kill_switch():
    import core.runtime_control as rc
    import core.intraday_sniper as snp
    tmp_dir = tempfile.mkdtemp()
    orig_file = rc.RUNTIME_CONTROL_FILE
    try:
        rc.RUNTIME_CONTROL_FILE = os.path.join(tmp_dir, "runtime_control.json")
        rc.save_runtime_control({"trading_paused": True, "mute_line_broadcast": True, "near_limit_pct": 8.0})
        cfg = rc.load_runtime_control()
        assert cfg["trading_paused"] is True
        assert cfg["near_limit_pct"] == 8.0

        wl = {"2330.TW": {"ticker": "2330.TW", "name": "台積電", "est_limit_up": 110.0, "strategies": [{"id": "S2"}]}}
        quotes = {"2330.TW": {"price": 110.0, "open": 101.0, "high": 110.0, "low": 100.0, "ref_price": 100.0, "limit_up": 110.0, "best_ask": 0.0, "best_ask_vol": 0, "has_bidask": True}}
        assert snp.check_sniper_signals(quotes, wl, regime="BULL") == []
    finally:
        rc.RUNTIME_CONTROL_FILE = orig_file
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_audit_log_and_manual_close():
    import config as cfg
    import core.audit_log as al
    import core.risk_manager as rm

    tmp_dir = tempfile.mkdtemp()
    orig_audit = cfg.DAILY_AUDIT_LOG_FILE
    orig_hist = rm.HISTORY_FILE
    try:
        cfg.DAILY_AUDIT_LOG_FILE = os.path.join(tmp_dir, "daily_audit_log.json")
        rm.HISTORY_FILE = os.path.join(tmp_dir, "picks_history.json")

        with open(rm.HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "2026-12-08": [{
                    "完整代號": "1476.TW",
                    "名稱": "儒鴻",
                    "買進價": 400.0,
                    "初始停損": 380.0,
                    "最新防守線": 380.0,
                    "結算狀態": "持有中",
                    "strategy_id": "S2",
                }]
            }, f)

        ok, msg = rm.close_pick_manually("2026-12-08", "1476.TW", 420.0, exit_date="2026-12-09")
        assert ok, msg
        with open(rm.HISTORY_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        p = saved["2026-12-08"][0]
        assert p["結算狀態"] == "已結算"
        assert p["最終報酬"] == 4.6  # (420-400)/400 - 0.004 = 4.6%

        entry = al.record_daily_audit_entry(target_date="2026-12-08")
        assert entry["date"] == "2026-12-08"
        assert entry["regime"] in ("BULL", "REBOUND", "BEAR", "UNKNOWN")
        loaded = al.load_daily_audit_log()
        assert "2026-12-08" in loaded
    finally:
        cfg.DAILY_AUDIT_LOG_FILE = orig_audit
        rm.HISTORY_FILE = orig_hist
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_yf_single_ticker_multiindex()
    test_intraday_risk_no_yf_and_zero_low_guard()
    test_mis_ref_price_and_stale_watchlist()
    test_bidask_race_and_trading_day_guard()
    test_notifier_truncate_and_fallback_regime()
    test_shioaji_reconnect()
    test_runtime_control_kill_switch()
    test_audit_log_and_manual_close()
    print("ALL_SYSTEM_HEALTH_TESTS_PASSED")
