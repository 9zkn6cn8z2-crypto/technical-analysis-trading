#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
🚀 台股量化程式交易主程式 (Main Orchestrator)
=============================================================================
期末專案暨實盤輔助系統 - S1~S4 最終優化確認版
核心管線：
  1. 盤前預篩漏斗 (08:30)：精算法定漲停價，產出今日觀察名單與共振標籤
  2. 盤中即時狙擊 (09:00~13:30)：證交所 3 秒零延遲報價，快漲停 +7.5% 衝刺警報
  3. 持倉風控出場 (全日)：S1~S4 專屬神聖硬停損 (-5%)、移動鎖利與時間停損
  4. 盤後圖文點評 (13:40)：自動繪製技術診斷圖，呼叫 Gemini AI 產出短評並推播 LINE
=============================================================================
"""

import os
import sys
import time
from typing import Optional, List
import argparse
import datetime
import schedule
import pandas as pd
import pickle

import config
from core.screener import run_premarket_screener
from core.intraday_sniper import poll_intraday_sniper_once
from core.risk_manager import (
    check_active_holdings,
    add_new_picks_to_history,
    load_picks_history,
    generate_portfolio_health_report,
    generate_performance_stats
)
from core.line_webhook import run_line_webhook_server
from core.notifier import send_line_broadcast, send_line_local_image, plot_stock_chart, generate_ai_insight
from core.stock_analyst import analyze_stock_full
from core.db_updater import update_static_db

_HOLIDAY_CACHE = {'date': '', 'holidays': set()}
_LIVE_OPEN_CACHE = {'ts': 0.0, 'date': '', 'is_open': True}


def _parse_twse_holiday_dates() -> set:
    """抓取並快取證交所年度休市日曆 (失敗時回傳空集合，不影響平日執行)。"""
    today_str = datetime.date.today().strftime('%Y-%m-%d')
    if _HOLIDAY_CACHE['date'] == today_str:
        return _HOLIDAY_CACHE['holidays']
    holidays = set()
    try:
        import requests, re
        res = requests.get(
            "https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?response=json",
            headers={'User-Agent': 'Mozilla/5.0'},
            timeout=5,
        )
        if res.status_code == 200:
            payload = res.json()
            for row in payload.get('data', []):
                if not row:
                    continue
                txt = str(row[0])
                m = re.search(r'(\d{3,4})\D+(\d{1,2})\D+(\d{1,2})', txt)
                if m:
                    yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    if yr < 1911:
                        yr += 1911
                    holidays.add(f"{yr:04d}-{mo:02d}-{dy:02d}")
    except Exception:
        pass
    _HOLIDAY_CACHE['date'] = today_str
    _HOLIDAY_CACHE['holidays'] = holidays
    return holidays


def is_twse_trading_day(check_live_mis: bool = False) -> bool:
    """判斷今日是否為台股開市日 (排除週六日、國定假日，以及盤中透過 MIS d 欄位偵測颱風假)。"""
    now = datetime.datetime.now()
    today = now.date()
    if today.weekday() >= 5:
        return False
    today_str = today.strftime('%Y-%m-%d')
    if today_str in _parse_twse_holiday_dates():
        return False

    if check_live_mis and (now.hour > 9 or (now.hour == 9 and now.minute >= 5)):
        now_ts = time.time()
        if _LIVE_OPEN_CACHE['date'] == today_str and (now_ts - _LIVE_OPEN_CACHE['ts']) < 60.0:
            return _LIVE_OPEN_CACHE['is_open']
        is_open = True
        try:
            from core.intraday_sniper import fetch_twse_mis_quotes
            q_m = fetch_twse_mis_quotes([config.MARKET_TICKER]).get(config.MARKET_TICKER, {})
            mis_date = str(q_m.get('date', '')).strip()
            if mis_date and len(mis_date) == 8 and mis_date != today.strftime('%Y%m%d'):
                is_open = False
        except Exception:
            pass
        _LIVE_OPEN_CACHE['date'] = today_str
        _LIVE_OPEN_CACHE['ts'] = now_ts
        _LIVE_OPEN_CACHE['is_open'] = is_open
        return is_open

    return True


def sync_public_data_to_github(stage_tag: str = "daily", async_push: bool = False):
    """自動將公開安全資料 (觀察名單、每日紀律日誌、官方訊號帳本) 同步至 GitHub 觸發 Render 雲端更新"""
    import subprocess
    import threading
    targets = [
        p for p in (
            "data/today_watchlist.json",
            "data/today_close_signals.json",
            "data/daily_audit_log.json",
            "data/picks_history.json",
        )
        if os.path.exists(os.path.join(config.BASE_DIR, p))
    ]
    if not targets:
        return

    def _do_push():
        try:
            subprocess.run(["git", "add", "--"] + targets, cwd=config.BASE_DIR, check=True, capture_output=True, timeout=15)
            diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=config.BASE_DIR, timeout=10)
            if diff.returncode == 0:
                return
            today_s = datetime.date.today().strftime("%Y-%m-%d")
            msg = f"Auto-sync daily data ({today_s} {stage_tag})"
            subprocess.run(["git", "commit", "-m", msg], cwd=config.BASE_DIR, check=True, capture_output=True, timeout=15)
            subprocess.run(["git", "push", "origin", "main"], cwd=config.BASE_DIR, check=True, capture_output=True, timeout=25)
            print(f"☁️ [自動同步] 已推送最新資料至 GitHub/Render ({stage_tag})")
        except Exception as e:
            print(f"⚠️ [自動同步] GitHub 推送略過（不影響交易）: {e}")

    if async_push:
        threading.Thread(target=_do_push, daemon=True).start()
    else:
        _do_push()


def task_premarket_screening():
    """任務 1：盤前預篩漏斗與 LINE 推播 (預設 08:30 執行)"""
    if not is_twse_trading_day(check_live_mis=False):
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🏖️ 今日為非交易日，略過盤前預篩。")
        return
    print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🌅 啟動盤前預篩漏斗...")
    watchlist, summary_msg = run_premarket_screener()
    if watchlist and summary_msg and "🔴 昨收空頭警戒" not in summary_msg:
        send_line_broadcast(summary_msg)
    elif summary_msg:
        print(summary_msg)
    sync_public_data_to_github("premarket")

def task_intraday_sniper():
    """任務 2：盤中 3 秒即時 Tick 狙擊與持倉風控 (09:00 ~ 13:25 試搓前)"""
    now = datetime.datetime.now()
    # 僅在台股盤中正式撮合時段執行 (09:00 ~ 13:24:59，避開 13:25~13:30 盤後試撮)
    if not (now.hour in (9, 10, 11, 12) or (now.hour == 13 and now.minute < 25)):
        return
    if not is_twse_trading_day(check_live_mis=True):
        return

    sniper_alerts, holding_alerts = poll_intraday_sniper_once()
    all_alerts = sniper_alerts + holding_alerts

    if all_alerts:
        alert_text = "⚡ 【盤中即時警報】\n════════════════════\n" + "\n────────────────────\n".join(all_alerts)
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🚨 偵測到即時事件，發送 LINE 推播：\n{alert_text}")
        send_line_broadcast(alert_text)

def task_closing_auction_check(record_history: bool = False):
    """任務 2.5：13:25 尾盤試撮提醒（僅推播）與 13:32 收盤定案入庫（record_history=True 才正式寫入 picks_history.json）"""
    if not is_twse_trading_day(check_live_mis=True):
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🏖️ 今日為非交易日，略過尾盤/收盤檢查。")
        return
    stage_name = "13:32 收盤定案確認" if record_history else "13:25 尾盤集中競價提醒"
    print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🎯 啟動 {stage_name}...")
    if not os.path.exists(config.WATCHLIST_FILE) or not os.path.exists(config.STATIC_DB_FILE):
        return

    import json
    try:
        wl_date = datetime.date.fromtimestamp(os.path.getmtime(config.WATCHLIST_FILE))
        if wl_date != datetime.date.today():
            print("⚠️ 今日尚未更新觀察名單，略過尾盤檢查。")
            return
        with open(config.WATCHLIST_FILE, 'r', encoding='utf-8') as f:
            watchlist = json.load(f)
    except Exception:
        return
    if not watchlist:
        return

    try:
        with open(config.STATIC_DB_FILE, 'rb') as f:
            local_db = pickle.load(f)
    except Exception:
        return

    from core.intraday_sniper import fetch_twse_mis_quotes, _get_live_market_regime
    from core.screener import adjust_df_by_reference_price
    from strategies.s1_pullback import check_s1_signal
    from strategies.s2_breakout import check_s2_signal
    from strategies.s3_box import check_s3_signal
    from strategies.s4_master_candle import check_s4_signal

    tickers = list(watchlist.keys())
    if config.MARKET_TICKER not in tickers:
        tickers.append(config.MARKET_TICKER)
    quotes = fetch_twse_mis_quotes(tickers)

    from core.runtime_control import load_runtime_control
    rt_cfg = load_runtime_control()
    if rt_cfg.get("trading_paused"):
        print(f"⏸️ 已啟用總停火開關，略過 {stage_name}。")
        return

    regime = 'BULL'
    if not (config.BYPASS_MARKET_FILTER or rt_cfg.get("bypass_market_filter", False)):
        regime, c0, ma20_0, ma60_0 = _get_live_market_regime(quotes)
        if regime == 'BEAR':
            print(f"🛑 大盤 0050 (${c0:.2f} < 20MA ${ma20_0:.2f} 且 < 60MA ${ma60_0:.2f})，略過 {stage_name} 與 LINE 推播。")
            return

    confirmed_picks = []
    today_ts = pd.Timestamp(datetime.date.today())

    for tk, info in watchlist.items():
        q = quotes.get(tk)
        raw_hist = local_db.get(tk)
        if not q or raw_hist is None or q['price'] <= 0:
            continue

        hist = raw_hist[raw_hist.index.normalize() < today_ts]
        if len(hist) < 60:
            continue
        hist, _ = adjust_df_by_reference_price(hist, q.get('ref_price', 0.0))

        # 將今日即時成交資訊組裝為最後一根即將成型的 K 棒
        today_bar = pd.DataFrame({
            'Open': [q['open']],
            'High': [q['high']],
            'Low': [q['low']],
            'Close': [q['price']],
            'Volume': [q['volume'] * 1000]
        }, index=[today_ts])

        full_df = pd.concat([hist, today_bar])

        signals = []
        for fn in [check_s1_signal, check_s2_signal, check_s3_signal, check_s4_signal]:
            sig = fn(full_df)
            if sig:
                signals.append(sig)

        if signals and regime == 'REBOUND' and not (config.BYPASS_MARKET_FILTER or rt_cfg.get("bypass_market_filter", False)):
            signals = [s for s in signals if s.strategy_id in ('S2', 'S3')]

        if signals:
            name = info.get('name', tk)
            res_tag = info.get('resonance_tag', '')
            max_sl = max([s.stop_loss for s in signals])
            action_tip = (
                "👉 13:30 收盤已定案並入庫！若尚未買進可於 14:00～14:30 參與盤後定價交易！"
                if record_history else
                "👉 尾盤試撮達標！請於 13:30 前掛單參與最後一盤收盤撮合（收盤定案後於 13:32 正式入庫）！"
            )
            msg = (
                f"🎯 【{stage_name}】\n"
                f"[{tk[:4]}] {name} | {'收盤價' if record_history else '尾盤試撮價'}: ${q['price']:.2f}\n"
                f"{res_tag}\n"
                f"建議防守停損線: ${max_sl:.2f}\n"
                f"{action_tip}"
            )
            confirmed_picks.append(msg)

            if record_history:
                add_new_picks_to_history(
                    date_str=datetime.date.today().strftime("%Y-%m-%d"),
                    picks_list=[{
                        '完整代號': tk,
                        '名稱': name,
                        '買進價': q['price'],
                        '狀態': res_tag,
                        '觸發時間': '13:32(收盤定案)',
                        '初始停損': max_sl,
                        '最新防守線': max_sl,
                        '結算狀態': '持有中',
                        'strategy_id': signals[0].strategy_id
                    }]
                )

    if confirmed_picks:
        alert_msg = "════════════════════\n" + "\n────────────────────\n".join(confirmed_picks) + "\n════════════════════"
        print(alert_msg)
        send_line_broadcast(alert_msg)
    else:
        print(f"ℹ️ {stage_name}完成：今日無新增確認買點。")


def task_preclose_full_scan():
    """任務 2.4：13:20 全市場快照掃描（僅非假日交易日執行）"""
    if not is_twse_trading_day(check_live_mis=True):
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🏖️ 今日為非交易日，略過 13:20 全市場掃描。")
        return
    run_full_market_snapshot_scan(record_history=False, stage_name="13:20 全市場快照掃描", push_line=True)


def task_closing_confirmed_record():
    """任務 2.6：13:32 收盤定案確認並正式入庫"""
    if not is_twse_trading_day(check_live_mis=True):
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🏖️ 今日為非交易日，略過 13:32 收盤定案。")
        return
    run_full_market_snapshot_scan(record_history=True, stage_name="13:32 全市場收盤定案確認", push_line=True)


def _save_today_close_signals(date_str: str, regime: str, record_history: bool, non_lu_items: list, lu_items: list):
    """將 13:20 快照與 13:32 收盤定案（特別區分未漲停可買標的）獨立存至 data/today_close_signals.json"""
    import json
    data = {}
    if os.path.exists(config.TODAY_CLOSE_SIGNALS_FILE):
        try:
            with open(config.TODAY_CLOSE_SIGNALS_FILE, "r", encoding="utf-8") as f:
                old = json.load(f)
            if isinstance(old, dict) and old.get("date") == date_str:
                data = old
        except Exception:
            data = {}
    if not data:
        data = {"date": date_str}
    data["regime"] = regime
    slot = "confirm_1332" if record_history else "scan_1320"
    data[slot] = {
        "updated_at": datetime.datetime.now().strftime("%H:%M:%S"),
        "non_limit_up": non_lu_items,
        "limit_up": lu_items,
    }
    tmp = config.TODAY_CLOSE_SIGNALS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, config.TODAY_CLOSE_SIGNALS_FILE)


def run_full_market_snapshot_scan(
    record_history: bool = False,
    stage_name: str = "13:20 全市場快照掃描",
    bypass_market: Optional[bool] = None,
    push_line: bool = True,
):
    """
    13:20 / 13:32 全市場 Shioaji snapshots() 實戰總掃描：
    直接抓取全市場 ~1,988 檔即時 OHLC 與量能，重跑 S1~S4 回測買點函式，
    徹底補齊非漲停買點與極端邊界股（完全無預篩假設衝突）。
    """
    import pickle
    import pandas as pd
    from core.intraday_sniper import fetch_full_market_snapshots
    from core.screener import (
        fetch_stock_names,
        adjust_df_by_reference_price,
        compute_dynamic_min_turnover,
        apply_dynamic_turnover,
    )
    from strategies.base import calculate_base_indicators
    from strategies.s1_pullback import check_s1_signal
    from strategies.s2_breakout import check_s2_signal
    from strategies.s3_box import check_s3_signal
    from strategies.s4_master_candle import check_s4_signal

    t0 = time.time()
    print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🚀 啟動【{stage_name}】...")

    if not os.path.exists(config.STATIC_DB_FILE):
        print(f"⚠️ 找不到靜態資料庫 {config.STATIC_DB_FILE}，無法執行全市場掃描。")
        return

    with open(config.STATIC_DB_FILE, 'rb') as f:
        local_db = pickle.load(f)

    dyn_tv = apply_dynamic_turnover(compute_dynamic_min_turnover(local_db))
    print(f"💧 [動態流動性門檻 T-1] min(昨日p80, 60日均) = ${dyn_tv/1e8:.2f} 億")

    all_tickers = list(local_db.keys())
    quotes = fetch_full_market_snapshots(all_tickers)
    if not quotes:
        print("⚠️ 無法取得全市場即時快照，略過本次掃描。")
        return

    today_dt = datetime.date.today()
    today_ts = pd.Timestamp(today_dt)
    bypass = bypass_market if bypass_market is not None else config.BYPASS_MARKET_FILTER

    # 1. 大盤 0050.TW 三段式即時氣象檢查
    regime = 'BULL'
    if config.MARKET_TICKER in local_db and config.MARKET_TICKER in quotes:
        df_m = local_db[config.MARKET_TICKER]
        df_m_prev = df_m[df_m.index.normalize() < today_ts]
        qm = quotes[config.MARKET_TICKER]
        m_series = pd.concat([df_m_prev['Close'], pd.Series([qm['price']], index=[today_ts])])
        c_0050 = float(qm['price'])
        ma20_0050 = float(m_series.rolling(20).mean().iloc[-1])
        ma60_0050 = float(m_series.rolling(config.MARKET_FILTER_MA).mean().iloc[-1])
        if c_0050 >= ma60_0050:
            regime = 'BULL'
            r_txt = "🟢多頭(站上60MA)"
        elif c_0050 >= ma20_0050:
            regime = 'REBOUND'
            r_txt = "🟡反彈(20MA<=0050<60MA，僅開放S2/S3)"
        else:
            regime = 'BEAR'
            r_txt = "🔴空頭(同時低於60MA與20MA)"
        print(f"🌍 大盤 {config.MARKET_TICKER} 即時：${c_0050:.2f} | 20MA：${ma20_0050:.2f} | 60MA：${ma60_0050:.2f} ({r_txt})")
        if regime == 'BEAR' and not bypass:
            print("🛑 大盤同時位於 60MA 與 20MA 之下，依風控紀律今日全面停火。")
            _save_today_close_signals(today_dt.strftime('%Y-%m-%d'), regime, record_history, [], [])
            if push_line:
                sync_public_data_to_github("close-confirm" if record_history else "scan-1320", async_push=True)
            return
        if regime != 'BULL' and bypass:
            print("⚠️ 已啟用 bypass_market，全策略繼續進行全市場演練掃描...")

    names_map = fetch_stock_names()
    confirmed_picks = []
    excluded_rebound_notes = []
    non_lu_items = []
    lu_items = []
    scanned_candidates = 0

    for tk, raw_df in local_db.items():
        if tk == config.MARKET_TICKER or raw_df is None or len(raw_df) < 120:
            continue
        q = quotes.get(tk)
        if not q or q.get('price', 0) <= 0:
            continue

        hist = raw_df[raw_df.index.normalize() < today_ts]
        if len(hist) < 120:
            continue

        # 先依今日平盤參考價還原歷史序列 (避免除權息缺口造成粗篩誤殺)
        hist, _ = adjust_df_by_reference_price(hist, q.get('ref_price', 0.0))

        # 粗篩加速：若現價大幅低於前一日 60MA*0.90 或前 20 日均量過低，快速略過
        est_ma60 = float(hist['Close'].tail(60).mean())
        est_vma20 = float(hist['Volume'].tail(20).mean())
        if q['price'] < est_ma60 * 0.90 or (est_vma20 * q['price']) < 3_000_000:
            continue
        base_cols = [c for c in ('Open', 'High', 'Low', 'Close', 'Volume') if c in hist.columns]
        today_bar = pd.DataFrame({
            'Open': [q['open']],
            'High': [q['high']],
            'Low': [q['low']],
            'Close': [q['price']],
            'Volume': [q['volume'] * 1000]
        }, index=[today_ts])
        full_df = calculate_base_indicators(pd.concat([hist[base_cols], today_bar])).dropna()
        if len(full_df) < 120:
            continue

        scanned_candidates += 1
        signals = []
        for fn in (check_s1_signal, check_s2_signal, check_s3_signal, check_s4_signal):
            sig = fn(full_df)
            if sig:
                signals.append(sig)

        if signals and regime == 'REBOUND' and not (config.BYPASS_MARKET_FILTER or rt_cfg.get("bypass_market_filter", False)):
            signals = [s for s in signals if s.strategy_id in ('S2', 'S3')]

        if signals:
            name = names_map.get(tk, tk)
            if regime == 'REBOUND' and not bypass:
                active_sigs = [s for s in signals if s.strategy_id in ('S2', 'S3')]
                excluded_sigs = [s for s in signals if s.strategy_id not in ('S2', 'S3')]
                if excluded_sigs:
                    ex_str = "+".join(f"⚠️{s.strategy_id}" for s in excluded_sigs)
                    excluded_rebound_notes.append(f"  • [{tk[:4]}] {name} (${q['price']:.2f}) | {ex_str} 負EV排除進場")
                signals = active_sigs
                if not signals:
                    continue

            s_ids = [s.strategy_id for s in signals]
            if len(s_ids) >= 2:
                res_tag = f"✨【{'雙重' if len(s_ids)==2 else '多重'}共振 {'+'.join(s_ids)}】"
            else:
                res_tag = f"【{signals[0].strategy_name}】"
            max_sl = max(s.stop_loss for s in signals)
            action_tip = (
                "👉 13:30 收盤已定案並入庫！若尚未買進可於 14:00～14:30 參與盤後定價交易！"
                if record_history else
                "👉 全市場即時掃描達標！請評估於 13:25～13:30 尾盤撮合進場（13:32 定案入庫）！"
            )
            msg = (
                f"🎯 【{stage_name}】\n"
                f"[{tk[:4]}] {name} | {'收盤價' if record_history else '即時價'}: ${q['price']:.2f}\n"
                f"{res_tag}\n"
                f"建議防守停損線: ${max_sl:.2f}\n"
                f"{action_tip}"
            )
            confirmed_picks.append(msg)
            ref_p_q = float(q.get('ref_price') or 0.0)
            lu_p_q = float(q.get('limit_up') or 0.0)
            is_lu_now = (lu_p_q > 0 and q['price'] >= lu_p_q - 1e-6) or (ref_p_q > 0 and (q['price'] - ref_p_q) / ref_p_q >= 0.095)
            pct_now = ((q['price'] - ref_p_q) / ref_p_q * 100.0) if ref_p_q > 0 else 0.0
            sig_entry = {
                "ticker": tk,
                "code": tk.split(".")[0],
                "name": name,
                "strategies": s_ids,
                "resonance_tag": res_tag,
                "price": round(float(q['price']), 2),
                "pct": round(pct_now, 2),
                "stop_loss": round(float(max_sl), 2),
                "is_limit_up": bool(is_lu_now),
            }
            if is_lu_now:
                lu_items.append(sig_entry)
            else:
                non_lu_items.append(sig_entry)

            if record_history:
                add_new_picks_to_history(
                    date_str=today_dt.strftime("%Y-%m-%d"),
                    picks_list=[{
                        '完整代號': tk,
                        '名稱': name,
                        '買進價': q['price'],
                        '狀態': res_tag,
                        '觸發時間': '13:32(收盤定案)',
                        '初始停損': max_sl,
                        '最新防守線': max_sl,
                        '結算狀態': '持有中',
                        'strategy_id': signals[0].strategy_id,
                        'strategies': s_ids,
                    }]
                )

    elapsed = time.time() - t0
    print(f"⏱️ 全市場快照掃描完成：取得 {len(quotes)} 檔報價、精算 {scanned_candidates} 檔候選，耗時 {elapsed:.2f} 秒。")
    if excluded_rebound_notes:
        print(f"⚠️ 【反彈期間排除名單 (S1/S4 負 EV，僅列出不進場/不推播)】（共 {len(excluded_rebound_notes)} 檔）")
        for ln in excluded_rebound_notes:
            print(ln)
    exit_warnings: List[str] = []
    if not record_history:
        from core.risk_manager import check_preclose_exit_warnings
        exit_warnings = check_preclose_exit_warnings(quotes, local_db=local_db)

    _save_today_close_signals(today_dt.strftime("%Y-%m-%d"), regime, record_history, non_lu_items, lu_items)
    if push_line:
        sync_public_data_to_github("close-confirm" if record_history else "scan-1320")
    combined_msgs = exit_warnings + confirmed_picks
    if combined_msgs:
        alert_msg = "════════════════════\n" + "\n────────────────────\n".join(combined_msgs) + "\n════════════════════"
        print(alert_msg)
        if push_line:
            send_line_broadcast(alert_msg)
    else:
        print(f"ℹ️ {stage_name}完成：今日全市場無符合 S1~S4 買點或尾盤出場預警。")

def task_postmarket_settlement():
    """任務 3：盤後持倉正式結算 (預設 13:40 執行，自動結算入庫；停損不傳 LINE)"""
    if not is_twse_trading_day(check_live_mis=True):
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🏖️ 今日為非交易日，略過盤後結算。")
        return
    print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 📊 啟動盤後持倉自動結算...")

    # 取得目前持有中標的之最新收盤 MIS 報價 (避免 yfinance 延遲)
    from core.intraday_sniper import fetch_twse_mis_quotes
    hist_data = load_picks_history()
    active_tks = list({p['完整代號'] for picks in hist_data.values() for p in picks if p.get('結算狀態') == '持有中'})
    mis_quotes = fetch_twse_mis_quotes(active_tks) if active_tks else None

    # 1. 持倉結算檢驗 (停損自動入庫但不傳 LINE；僅鎖利出場推播 LINE)
    holding_alerts = check_active_holdings(intraday_quotes=mis_quotes, is_postmarket=True, notify_stop_loss=False)
    if holding_alerts:
        exit_msg = f"🎯 【盤後鎖利出場通知】\n════════════════════\n" + "\n────────────────────\n".join(holding_alerts)
        print(exit_msg)
        send_line_broadcast(exit_msg)

    # 2. 每日持倉風控摘要 (精簡版：累積淨報酬與出場防守線)
    summary_list, health_report = generate_portfolio_health_report(intraday_quotes=mis_quotes)
    if summary_list:
        print(health_report)
        send_line_broadcast(health_report)

    from core.audit_log import record_daily_audit_entry
    record_daily_audit_entry()
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] ✅ 盤後結算完畢（Gemini AI 點評僅限手動 --run-ai 觸發）。")

def task_update_static_db():
    """盤後 14:30 自動更新全市場還原資料庫 (live_static_db.pkl)"""
    if not is_twse_trading_day(check_live_mis=True):
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🏖️ 今日為非交易日，略過資料庫更新。")
        return
    print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 📦 啟動盤後全市場資料庫自動更新...")
    ok = update_static_db()
    from core.audit_log import record_daily_audit_entry
    record_daily_audit_entry()
    if ok:
        print("✅ 盤後資料庫自動更新完畢！")
    else:
        print("⚠️ 盤後資料庫自動更新未完成，已保留舊版資料庫。")
    sync_public_data_to_github("eod")

def run_auto_day_scheduler():
    """單日全自動排程 (開盤日 08:30 啟動、14:30 更新完自動結束；假日/颱風假自動略過退出)"""
    if not is_twse_trading_day(check_live_mis=False):
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 🏖️ 今日為台股非交易日，單日自動排程直接結束。")
        return

    print("=" * 70)
    print("🚀 【開盤日單日全自動排程已啟動 (Auto-Day Mode)】")
    print("• 啟動後立即確認今日盤前預篩 (08:30)")
    print("• 09:00 ~ 13:25 試搓前 每 3 秒執行盤中即時監控 (含颱風假自動偵測)")
    print("• 13:20 全市場快照 | 13:25 尾盤 | 13:32 收盤定案 | 13:40 結算 | 14:30 更新DB 後自動結束")
    print("=" * 70)

    today = datetime.date.today()
    now_dt = datetime.datetime.now()

    # 若尚未產生今日觀察名單且仍在收盤前，立即補跑 08:30 盤前預篩
    wl_is_today = False
    if os.path.exists(config.WATCHLIST_FILE):
        try:
            wl_is_today = (datetime.date.fromtimestamp(os.path.getmtime(config.WATCHLIST_FILE)) == today)
        except Exception:
            wl_is_today = False
    if not wl_is_today and (now_dt.hour, now_dt.minute) < (13, 25):
        task_premarket_screening()

    slots = [
        ((13, 20), "13:20", task_preclose_full_scan),
        ((13, 25), "13:25", lambda: task_closing_auction_check(record_history=False)),
        ((13, 32), "13:32", task_closing_confirmed_record),
        ((13, 40), "13:40", task_postmarket_settlement),
        ((14, 30), "14:30", task_update_static_db),
    ]
    # 若開機時間已晚於某時段超過 5 分鐘，標記為略過避免過時補觸發
    done = set()
    cur_hm = (now_dt.hour, now_dt.minute)
    for (h, m), name, _ in slots:
        if (cur_hm[0] * 60 + cur_hm[1]) > (h * 60 + m + 5):
            done.add(name)

    last_sniper_poll = 0.0
    while True:
        try:
            now_dt = datetime.datetime.now()
            hm = (now_dt.hour, now_dt.minute)

            # 09:05 後若偵測到臨時停開市 (颱風假)，立即安全退出
            if hm >= (9, 5) and not is_twse_trading_day(check_live_mis=True):
                print(f"[{now_dt.strftime('%H:%M:%S')}] 🌀 偵測到今日台股未開市，自動結束排程。")
                return

            # 盤中 3 秒狙擊輪詢 (09:00 ~ 13:24:59)
            now_ts = time.time()
            if (now_ts - last_sniper_poll) >= config.POLL_INTERVAL_SEC:
                task_intraday_sniper()
                last_sniper_poll = now_ts

            # 依序觸發下午各關鍵節點
            for target_hm, name, fn in slots:
                if name not in done and hm >= target_hm:
                    done.add(name)
                    fn()

            # 14:30 任務完成後即結束本日排程
            if "14:30" in done or hm >= (14, 45):
                print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] ✅ 今日開盤排程已全數完成，系統自動安全結束。")
                return

            time.sleep(1)
        except KeyboardInterrupt:
            print("\n🛑 單日自動排程已手動終止。")
            return
        except Exception as e:
            print(f"⚠️ 單日排程異常警告: {e}")
            time.sleep(3)


def run_daemon_scheduler():
    """啟動全日自動排程守護進程 (按台股作息全自動值班)"""
    print("=" * 70)
    print("🤖 【全自動交易守護進程已啟動 (Daemon Mode)】")
    print("• 08:30 執行盤前預篩漏斗與精準漲停試算（含平盤除權息校正）")
    print("• 09:00 ~ 13:25 試搓前 每 3 秒執行盤中 Tick 狙擊手與持倉監控 (衝刺型買點)")
    print("• 13:20 執行全市場 Shioaji snapshots() 實戰掃描 (補齊非漲停與邊界買點)")
    print("• 13:25 執行盤前名單尾盤集中競價提醒 (僅推播，不入庫)")
    print("• 13:32 執行全市場收盤定案確認 (正式寫入 picks_history.json)")
    print("• 13:40 執行盤後持倉結算與風控摘要")
    print("• 14:30 自動更新全市場還原日 K 資料庫 (live_static_db.pkl)")
    print("按 Ctrl + C 可隨時安全終止。")
    print("=" * 70)

    # 註冊定時任務
    schedule.every().day.at("08:30").do(task_premarket_screening)
    schedule.every().day.at("13:20").do(task_preclose_full_scan)
    schedule.every().day.at("13:25").do(task_closing_auction_check, record_history=False)
    schedule.every().day.at("13:32").do(task_closing_confirmed_record)
    schedule.every().day.at("13:40").do(task_postmarket_settlement)
    schedule.every().day.at("14:30").do(task_update_static_db)

    last_sniper_poll = 0
    while True:
        try:
            schedule.run_pending()
            now = time.time()
            # 盤中每 3 秒輪詢一次即時報價
            if now - last_sniper_poll >= config.POLL_INTERVAL_SEC:
                task_intraday_sniper()
                last_sniper_poll = now
            time.sleep(1)
        except KeyboardInterrupt:
            print("\n🛑 交易守護進程已安全關閉。")
            break
        except Exception as e:
            print(f"⚠️ 排程異常警告: {e}")
            time.sleep(3)

def build_ai_diagnosis_result(ticker: str, target_date: str = None, unique_chart: bool = False):
    """產出單一個股 K 線診斷圖與 Gemini AI 點評文字，供 CLI 與 Webhook 共用"""
    date_note = f" (截至 {target_date})" if target_date else ""
    print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🔍 正在對 '{ticker}'{date_note} 啟動全維度深度診斷...")
    res = analyze_stock_full(ticker, target_date=target_date)
    if not res.get('success'):
        err = res.get('error', '未知錯誤')
        print(f"❌ 診斷失敗: {err}")
        return None, f"❌ 診斷失敗: {err}", res

    full_tk = res['ticker']
    stock_nm = res['stock_name']
    c_p = res['today_close']
    has_pattern = res['has_pattern']
    category = res['category']

    wl_strats = []
    if not has_pattern and os.path.exists(config.WATCHLIST_FILE):
        try:
            import json
            with open(config.WATCHLIST_FILE, 'r', encoding='utf-8') as f:
                wl_data = json.load(f)
            info = wl_data.get(full_tk)
            if isinstance(info, dict):
                wl_strats = [s.get('id', '') for s in info.get('strategies', []) if isinstance(s, dict) and s.get('id')]
        except Exception:
            wl_strats = []
        if wl_strats:
            has_pattern = True
            category = 'B'

    # 1. 若為情況 A（今日買點）或情況 B（準備是買點 / 預篩觀察股），繪製方案 B 分層 K 線診斷圖
    chart_path = None
    strat_label = ""
    if has_pattern:
        key_levels = {'category': category}
        for s in res['all_strategies']:
            sid = s.get('strategy_id')
            if sid == 'S1':
                if s.get('zigzag_pivots'):
                    key_levels['zigzag_pivots'] = s['zigzag_pivots']
                if s.get('last_2_highs'):
                    key_levels['last_2_highs'] = s['last_2_highs']
                if s.get('last_2_lows'):
                    key_levels['last_2_lows'] = s['last_2_lows']
                if s.get('prior_low'):
                    key_levels['prior_low'] = s['prior_low']
            elif sid == 'S2':
                if s.get('prior_high'):
                    key_levels['prior_high'] = s['prior_high']
                if s.get('nearest_high_above'):
                    key_levels['nearest_high_above'] = s['nearest_high_above']
                if s.get('neckline'):
                    key_levels['neckline'] = s['neckline']
                if s.get('neckline_low'):
                    key_levels['neckline_low'] = s['neckline_low']
                if s.get('s2_curve_points'):
                    key_levels['s2_curve_points'] = s['s2_curve_points']
                if s.get('s2_curve_shape'):
                    key_levels['s2_curve_shape'] = s['s2_curve_shape']
            elif sid == 'S3':
                if s.get('box_top') and s.get('box_bottom'):
                    key_levels['box_top'] = s['box_top']
                    key_levels['box_bottom'] = s['box_bottom']
                    key_levels['box_start_idx'] = s.get('box_start_idx')
                if s.get('zigzag_pivots') and 'zigzag_pivots' not in key_levels:
                    key_levels['zigzag_pivots'] = s['zigzag_pivots']
            elif sid == 'S4':
                if s.get('mother_high') and s.get('mother_low'):
                    key_levels['mother_high'] = s['mother_high']
                    key_levels['mother_low'] = s['mother_low']
                    key_levels['mother_idx'] = s.get('mother_idx')

        primary = res.get('primary_pattern')
        secondary = res.get('secondary_pattern')
        if wl_strats:
            wl_primary = next((s for s in res['all_strategies'] if s.get('strategy_id') == wl_strats[0]), primary)
            wl_sec = next((s for s in res['all_strategies'] if len(wl_strats) > 1 and s.get('strategy_id') == wl_strats[1]), None)
            primary = wl_primary or primary
            secondary = wl_sec
        p_id = primary.get('strategy_id', 'S1') if primary else 'S1'
        s_id = secondary.get('strategy_id', '') if secondary else ''

        key_levels['primary_strategy_id'] = p_id
        key_levels['secondary_strategy_id'] = s_id

        strat_label = primary['strategy_name'] if primary else "型態蓄勢"
        if s_id and s_id != p_id:
            strat_label += f" + {secondary.get('strategy_name', '')[:2]}共振"

        resonance_desc = f"{p_id} 主型態" + (f" + {s_id} 次要共振" if s_id else "")
        print(f"🎨 正在繪製【{resonance_desc}】方案 B 分層 K 線診斷圖...")
        chart_path = plot_stock_chart(
            df=res['df'],
            full_ticker=full_tk,
            stock_name=stock_nm,
            stop_loss_price=res['recommended_stop'] if category == 'A' else None,
            strategy_label=strat_label,
            key_levels=key_levels,
            unique=unique_chart
        )
    else:
        print(f"🎨 正在繪製【純均線 K 線診斷圖】(Category C 無特定策略標註)...")
        chart_path = plot_stock_chart(
            df=res['df'],
            full_ticker=full_tk,
            stock_name=stock_nm,
            stop_loss_price=None,
            strategy_label="純均線走勢 (無策略型態)",
            key_levels=None,
            unique=unique_chart
        )

    # 2. 呼叫 Gemini AI 進行全維度實戰點評
    print(f"🧠 正在呼叫 Gemini AI 對沖基金交易員模型進行深度剖析...")
    ai_text = generate_ai_insight(
        ticker=full_tk,
        stock_name=stock_nm,
        df=res['df'],
        strategy_summary=strat_label or "技術面綜合診斷",
        image_path=chart_path,
        analysis_data=res
    )

    return chart_path, ai_text, res


def run_single_ai_analysis(ticker: str, target_date: str = None, push_line: bool = False):
    """手動為指定單一股票生成全維度技術診斷、K 線圖與 Gemini 深度點評 (可指定歷史日期 --date 回放測試)"""
    chart_path, ai_text, res = build_ai_diagnosis_result(ticker, target_date=target_date)
    if not res.get('success'):
        return

    full_tk = res['ticker']
    stock_nm = res['stock_name']
    primary = res.get('primary_pattern')
    secondary = res.get('secondary_pattern')
    p_id = primary.get('strategy_id', 'S1') if primary else 'S1'
    s_id = secondary.get('strategy_id', '') if secondary else ''

    print("\n" + "═" * 65)
    print(f"🧠 【[{full_tk[:4]}] {stock_nm} 全維度 AI 交易員個股診斷報告】")
    print("═" * 65)
    print(ai_text)
    if chart_path:
        print("─" * 65)
        print(f"📊 型態標註圖檔已輸出: {chart_path}")
        if secondary:
            print(f"🔥 【方案 B 雙重共振】：主型態 [{p_id}] 高亮主導，次要共振 [{s_id}] 已化為淡色背景輔助，無關型態完全隱藏！")
    print("═" * 65)

    if push_line:
        if chart_path:
            send_line_local_image(chart_path)
        send_line_broadcast(ai_text)

def main():
    parser = argparse.ArgumentParser(description="台股量化程式交易主系統 - S1~S4 最終版")
    parser.add_argument("--run-screen", action="store_true", help="立即執行一次盤前預篩漏斗與共振標註")
    parser.add_argument("--run-sniper", action="store_true", help="立即執行一次盤中 Tick 報價與快漲停狙擊")
    parser.add_argument("--run-exits", action="store_true", help="立即執行持倉部位巡檢與出場風控")
    parser.add_argument("--run-auction", action="store_true", help="立即執行 13:25 尾盤集中競價買點確認掃描")
    parser.add_argument("--run-fullscan", action="store_true", help="立即執行 13:20 全市場 Shioaji snapshots() 實戰掃描")
    parser.add_argument("--bypass-market", action="store_true", help="搭配 --run-fullscan 使用，忽略大盤 60MA 濾網強制演練掃描")
    parser.add_argument("--run-settle", action="store_true", help="立即執行盤後結算與 AI 圖文點評")
    parser.add_argument("--update-db", action="store_true", help="立即更新全市場還原日 K 資料庫 (live_static_db.pkl)")
    parser.add_argument("--run-ai", type=str, help="手動為指定股票產出走勢圖與 AI 點評 (例如: 2330.TW, 1477)")
    parser.add_argument("--date", type=str, default=None, help="搭配 --run-ai 使用，指定回放診斷日期 YYYY-MM-DD (預設最新)")
    parser.add_argument("--line", action="store_true", help="搭配 --run-ai / --run-stats 使用，將結果推播至 LINE")
    parser.add_argument("--run-stats", action="store_true", help="統計實盤歷史勝率、淨期望值與同期 0050 大盤對比")
    parser.add_argument("--run-webhook", action="store_true", help="啟動免費 LINE Webhook 查詢伺服器 (/stats, /status, /help)")
    parser.add_argument("--port", type=int, default=5000, help="搭配 --run-webhook 使用的監聽埠號 (預設 5000)")
    parser.add_argument("--daemon", action="store_true", help="以排程守護進程模式持續運行 (每日自動值班)")
    parser.add_argument("--auto-day", action="store_true", help="開盤日單日全自動模式 (08:30 啟動、14:30 更新完自動結束)")

    args = parser.parse_args()

    if args.run_screen:
        task_premarket_screening()
    elif args.run_sniper:
        print("⚡ 正在執行單次盤中即時 Tick 掃描...")
        s_alerts, h_alerts = poll_intraday_sniper_once()
        print(f"狙擊警報: {len(s_alerts)} 筆 | 持倉警報: {len(h_alerts)} 筆")
        for a in s_alerts + h_alerts:
            print("─" * 40)
            print(a)
    elif args.run_exits:
        print("🛡️ 正在巡檢持倉部位...")
        alerts = check_active_holdings()
        print(f"出場警訊: {len(alerts)} 筆")
        for a in alerts:
            print("─" * 40)
            print(a)
    elif args.run_auction:
        task_closing_auction_check()
    elif args.run_fullscan:
        run_full_market_snapshot_scan(
            record_history=False,
            stage_name="全市場快照掃描(手動測試)",
            bypass_market=True if args.bypass_market else None,
            push_line=args.line,
        )
    elif args.run_settle:
        task_postmarket_settlement()
    elif args.update_db:
        task_update_static_db()
    elif args.run_ai:
        run_single_ai_analysis(args.run_ai, target_date=args.date, push_line=args.line)
    elif args.run_stats:
        stats_msg = generate_performance_stats(compact=False)
        print(stats_msg)
        if args.line:
            send_line_broadcast(generate_performance_stats(compact=True))
    elif args.run_webhook:
        run_line_webhook_server(port=args.port)
    elif args.daemon:
        run_daemon_scheduler()
    elif args.auto_day:
        run_auto_day_scheduler()
    else:
        # 預設執行盤前預篩
        task_premarket_screening()

if __name__ == "__main__":
    main()
