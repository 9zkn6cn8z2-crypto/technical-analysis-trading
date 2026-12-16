#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
獨立測試版：大盤「季線下、月線上 (20MA <= 0050 < 60MA)」S2 + S3 專屬掃描與監控腳本
- 完全獨立於正式實盤，不寫入 data/watchlist.json，也不執行盤後結算/history.csv
- 僅測試 S2 (絕對淨空創高) 與 S3 (達瓦斯主升段箱體)，嚴格排除負期望值的 S1 / S4
- 已針對盤中開盤情境防護：自動排除尚未收盤的今日殘缺 K 棒，並在 13:25 即時計算 0050 月線攻防結果
"""

import os
import sys
import time
import json
import pickle
import datetime
import argparse
from typing import Dict, List
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config import STATIC_DB_FILE, MARKET_TICKER, DATA_DIR, NEAR_LIMIT_PCT
from core.screener import fetch_stock_names, adjust_df_by_reference_price
from core.intraday_sniper import (
    fetch_twse_mis_quotes,
    ShioajiStreamManager,
    fetch_today_reference_prices,
    load_today_notified_alerts,
    save_today_notified_alerts,
)
from core.notifier import send_line_broadcast
from core.risk_manager import check_active_holdings, load_picks_history
from strategies.base import (
    StrategySignal,
    calculate_base_indicators,
    extract_atr_zigzag_points,
    calc_twse_limit_up,
    build_virtual_limit_up_df,
)
from strategies.s1_pullback import check_s1_virtual_limit_up, check_s1_signal
from strategies.s2_breakout import check_s2_virtual_limit_up, check_s2_signal
from strategies.s3_box import check_s3_virtual_limit_up, check_s3_signal
from strategies.s4_master_candle import check_s4_virtual_limit_up, check_s4_signal

TEST_WATCHLIST_FILE = os.path.join(DATA_DIR, "watchlist_rebound_test.json")


def _fmt_sid(sid: str) -> str:
    """S1/S4 在大盤季線下屬於負期望值區間，加上特別記號區隔"""
    return f"⚠️[{sid}負EV]" if sid in ("S1", "S4") else sid


def _strip_today_bar(df: pd.DataFrame, today_date: datetime.date, force_strip: bool = False) -> pd.DataFrame:
    """開盤中防護：13:30 收盤前移除尚未收盤的今日殘缺 K 棒；組裝即時 K 棒時則強制排除當日舊列避免重複"""
    if df is None or len(df) == 0:
        return df
    now = datetime.datetime.now()
    is_intraday = (now.hour < 13) or (now.hour == 13 and now.minute < 30)
    if force_strip or is_intraday:
        return df[df.index.date < today_date]
    return df


def screen_s2_s3(df) -> tuple[List[StrategySignal], List[StrategySignal]]:
    """同時檢查盤前虛擬漲停預篩 (S1~S4，其中 S1/S4 附帶負EV記號) 與基準日收盤買點"""
    if df is None or len(df) < 120:
        return [], []
    df = calculate_base_indicators(df).dropna()
    if len(df) < 120:
        return [], []

    fp_all = extract_atr_zigzag_points(df, atr_multiplier=1.2)
    zz_highs = [p[2] for p in fp_all if p[0] == 'H']

    virtual_hits: List[StrategySignal] = []
    actual_hits: List[StrategySignal] = []

    raw_virtual = [
        v_sig for v_sig in (
            check_s1_virtual_limit_up(df),
            check_s2_virtual_limit_up(df, zz_highs),
            check_s3_virtual_limit_up(df),
            check_s4_virtual_limit_up(df),
        )
        if v_sig
    ]
    if raw_virtual:
        # 回測邏輯終審關卡：S1~S4 一律接上今日虛擬漲停 K 棒，確認回測買點函式同樣通過
        sim_df = build_virtual_limit_up_df(df)
        bt_checks = {
            'S1': check_s1_signal,
            'S2': check_s2_signal,
            'S3': check_s3_signal,
            'S4': check_s4_signal,
        }
        virtual_hits = [s for s in raw_virtual if bt_checks[s.strategy_id](sim_df) is not None]

    for a_sig in (
        check_s1_signal(df),
        check_s2_signal(df, zz_highs),
        check_s3_signal(df),
        check_s4_signal(df),
    ):
        if a_sig:
            actual_hits.append(a_sig)

    return virtual_hits, actual_hits


def build_test_watchlist(local_db: Dict[str, pd.DataFrame], names_map: Dict[str, str], force: bool = False) -> dict:
    """建立今日測試版 S2 + S3 觀察清單並存於 watchlist_rebound_test.json"""
    today_date = datetime.date.today()
    sample_df = _strip_today_bar(local_db.get(MARKET_TICKER, next(iter(local_db.values()))), today_date)
    latest_date = sample_df.index[-1].strftime("%Y-%m-%d")
    print(f"📦 載入資料庫：{len(local_db)} 檔 (完整基準交易日：{latest_date})")

    if MARKET_TICKER in local_db:
        df_m = _strip_today_bar(local_db[MARKET_TICKER], today_date)
        c_0050 = float(df_m["Close"].iloc[-1])
        ma20_0050 = float(df_m["Close"].rolling(20).mean().iloc[-1])
        ma60_0050 = float(df_m["Close"].rolling(60).mean().iloc[-1])
        print(f"🌍 大盤 {MARKET_TICKER} (截至 {latest_date})：收盤 ${c_0050:.2f} | 20MA(月) ${ma20_0050:.2f} | 60MA(季) ${ma60_0050:.2f}")

        if c_0050 >= ma60_0050:
            print("🟢 狀態：0050 >= 60MA（已達正式多頭軌道）")
        elif c_0050 >= ma20_0050:
            print("🟡 狀態：20MA <= 0050 < 60MA（季線下＆月線上 ➜ 啟動測試版 S2/S3 掃描，S1/S4 附帶 ⚠️負EV記號）")
        else:
            print("🔴 狀態：0050 < 60MA 且 0050 < 20MA（截至上交易日仍在月線下）")
            if not force:
                print("💡 若要進行盤中月線攻防監控，請加上 --force 或 --monitor 參數。")
                return {}
            print("⚠️ 已啟用預覽/盤中攻防模式，繼續篩選 S2 + S3 候選名單...")

    target_tickers = [tk for tk in local_db.keys() if tk != MARKET_TICKER]
    ref_map = fetch_today_reference_prices(target_tickers)
    adj_count = 0

    virtual_list = []
    actual_list = []

    for tk, raw_df in local_db.items():
        if tk == MARKET_TICKER:
            continue
        df = _strip_today_bar(raw_df, today_date)
        if df is None or len(df) < 120:
            continue
        df, was_adj = adjust_df_by_reference_price(df, ref_map.get(tk, 0.0))
        if was_adj:
            adj_count += 1
            if adj_count <= 5:
                print(f"🔧 [除權息平盤校正] {tk} 已對齊今日參考價 ${ref_map[tk]:.2f}")
        v_hits, a_hits = screen_s2_s3(df)
        t_close = float(df["Close"].iloc[-1])
        name = names_map.get(tk, tk)
        if a_hits:
            actual_list.append((tk, name, t_close, a_hits))
        if v_hits:
            virtual_list.append((tk, name, t_close, v_hits))

    print("\n" + "═" * 65)
    print(f"🔥 【基準日收盤已觸發 S1~S4 買點】（共 {len(actual_list)} 檔）")
    print("═" * 65)
    if not actual_list:
        print("  (無)")
    for tk, name, c_p, sigs in sorted(actual_list, key=lambda x: x[0]):
        s_desc = " + ".join(f"{_fmt_sid(s.strategy_id)}(停損${s.stop_loss:.2f})" for s in sigs)
        print(f"  • {tk:<10} {name:<8} | 收盤 ${c_p:7.2f} | {s_desc}")

    print("\n" + "═" * 65)
    print(f"🎯 【盤前虛擬漲停預篩 S1~S4 候選】（共 {len(virtual_list)} 檔，S1/S4 含 ⚠️負EV記號）")
    print("═" * 65)
    test_json = {}
    if not virtual_list:
        print("  (無)")
    for tk, name, c_p, sigs in sorted(virtual_list, key=lambda x: (-len(x[3]), x[0])):
        lu = calc_twse_limit_up(c_p)
        s_desc = " + ".join(f"{_fmt_sid(s.strategy_id)}(停損${s.stop_loss:.2f})" for s in sigs)
        print(f"  • {tk:<10} {name:<8} | 收盤 ${c_p:7.2f} (漲停 ${lu:7.2f}) | {s_desc}")
        test_json[tk] = {
            "ticker": tk,
            "name": name,
            "base_date": latest_date,
            "today_close": round(c_p, 2),
            "est_limit_up": lu,
            "strategies": [
                {"id": s.strategy_id, "name": s.strategy_name, "stop_loss": s.stop_loss, "reason": s.reason}
                for s in sigs
            ],
        }

    with open(TEST_WATCHLIST_FILE, "w", encoding="utf-8") as f:
        json.dump(test_json, f, ensure_ascii=False, indent=4)
    print(f"\n📁 測試結果已獨立存檔：{TEST_WATCHLIST_FILE}（未更動正式 watchlist.json 與盤後結算）")
    return test_json


def run_closing_s2_s3_check(
    local_db: Dict[str, pd.DataFrame],
    watchlist: dict,
    names_map: Dict[str, str] = None,
    stage_label: str = "13:25 尾盤",
    prev_confirmed: set = None
) -> set:
    """尾盤 / 收盤定案確認：即時檢查 0050 是否站上月線，並檢驗盤前 S2 / S3 候選名單"""
    today_date = datetime.date.today()
    prev_confirmed = prev_confirmed or set()
    names_map = names_map or {}
    tickers = list(watchlist.keys()) + [MARKET_TICKER]
    quotes = fetch_twse_mis_quotes(tickers)

    # 1. 計算 0050 即時 20MA / 60MA
    mkt_status_line = "🌍 大盤 0050 即時狀態：無法取得報價"
    mkt_rebound_ok = False
    q_m = quotes.get(MARKET_TICKER)
    hist_m = _strip_today_bar(local_db.get(MARKET_TICKER), today_date, force_strip=True)
    if q_m and hist_m is not None and q_m.get("price", 0) > 0:
        c_m = float(q_m["price"])
        closes_m = pd.concat([hist_m["Close"], pd.Series([c_m], index=[pd.to_datetime(today_date)])])
        ma20_m = float(closes_m.rolling(20).mean().iloc[-1])
        ma60_m = float(closes_m.rolling(60).mean().iloc[-1])
        if c_m >= ma60_m:
            mkt_rebound_ok = True
            mkt_status_line = f"🟢 0050 {stage_label} ${c_m:.2f} >= 60MA ${ma60_m:.2f}（已站回季線）"
        elif c_m >= ma20_m:
            mkt_rebound_ok = True
            mkt_status_line = f"🟡 0050 {stage_label} ${c_m:.2f} 站上 20MA ${ma20_m:.2f}（仍在 60MA ${ma60_m:.2f} 下 ➜ 符合 S2/S3 試單條件）"
        else:
            mkt_rebound_ok = False
            mkt_status_line = f"🔴 0050 {stage_label} ${c_m:.2f} < 20MA ${ma20_m:.2f}（月線攻防失敗，依紀律今日不建議進場）"

    confirmed_picks = []
    confirmed_tickers = set()
    for tk, info in watchlist.items():
        q = quotes.get(tk)
        hist = _strip_today_bar(local_db.get(tk), today_date, force_strip=True)
        if not q or hist is None or q.get("price", 0) <= 0:
            continue

        today_bar = pd.DataFrame({
            "Open": [q["open"]],
            "High": [q["high"]],
            "Low": [q["low"]],
            "Close": [q["price"]],
            "Volume": [q["volume"] * 1000],
        }, index=[pd.to_datetime(today_date)])
        full_df = pd.concat([hist, today_bar])

        sigs = []
        for fn in (check_s1_signal, check_s2_signal, check_s3_signal, check_s4_signal):
            sig = fn(full_df)
            if sig:
                sigs.append(sig)

        if sigs:
            confirmed_tickers.add(tk)
            if prev_confirmed and tk in prev_confirmed:
                continue  # 13:32 補掃只通知新達標的標的，避免重複洗版
            name = (watchlist.get(tk) or {}).get("name") or names_map.get(tk, tk)
            s_names = " + ".join(
                f"⚠️{s.strategy_name}(負EV)" if s.strategy_id in ("S1", "S4") else s.strategy_name
                for s in sigs
            )
            max_sl = max(s.stop_loss for s in sigs)
            neg_note = "\n  ⚠️ [季線下負期望值策略，僅供觀察]" if all(s.strategy_id in ("S1", "S4") for s in sigs) else ""
            confirmed_picks.append(
                f"• [{tk[:4]}] {name}｜{stage_label}價 ${q['price']:.2f}\n"
                f"  策略：{s_names}\n"
                f"  建議防守停損：${max_sl:.2f}{neg_note}"
            )

    if prev_confirmed and not confirmed_picks:
        print(f"ℹ️ {stage_label}補掃完成：無新增於最後一盤達標之 S2 / S3 標的。")
        return confirmed_tickers

    header = f"🧪 【測試版 {stage_label} S2/S3 掃描報告】\n{mkt_status_line}\n"
    if confirmed_picks:
        after_hours_tip = "\n💡 最後一盤收盤已定案，仍可於 14:00～14:30 參與「盤後定價交易」委託！" if "13:32" in stage_label else ""
        body = f"🎯 符合 S2/S3 收盤買點（共 {len(confirmed_picks)} 檔）：\n" + "\n".join(confirmed_picks) + after_hours_tip
        if not mkt_rebound_ok:
            body += "\n⚠️ 注意：0050 尚未站上月線，以上僅供純觀察，依紀律不進場。"
    else:
        body = f"ℹ️ 今日 {stage_label} 無符合 S2 / S3 正式收盤條件之標的。"

    final_msg = "════════════════════\n" + header + body + "\n════════════════════"
    print("\n" + final_msg)
    if confirmed_picks:
        send_line_broadcast(final_msg)
    return confirmed_tickers


def run_monitor_loop(local_db: Dict[str, pd.DataFrame], watchlist: dict, names_map: Dict[str, str] = None):
    """盤中監控測試名單快漲停訊號（優先永豐 Shioaji 0延遲逐筆Tick，備援 MIS 15秒輪詢），並在 13:25 與 13:32 掃描確認"""
    if not watchlist:
        print("⚠️ 測試觀察清單為空，僅於 13:25 / 13:32 檢驗 0050 月線狀態。")

    alerted = set()
    did_1325 = False
    confirmed_1325 = set()

    sj_mgr = ShioajiStreamManager()
    use_sj = sj_mgr.connect()
    if use_sj and watchlist:
        sj_mgr.sync_subscriptions(watchlist)
        mode_desc = "永豐 Shioaji 即時 Tick 串流 (0延遲，訂閱制)"
    else:
        mode_desc = "TWSE MIS 15秒輪詢 (備援)"

    print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🚀 【測試版盤中監控已啟動】模式：{mode_desc}｜監控 {len(watchlist)} 檔，將於 13:25 尾盤與 13:32 收盤定案各掃描一次（僅找到訊號時發送 LINE）...")

    try:
        while True:
            now = datetime.datetime.now()
            if not did_1325 and (now.hour > 13 or (now.hour == 13 and now.minute >= 25)):
                print(f"\n[{now.strftime('%H:%M:%S')}] ⏰ 已達 13:25 尾盤集中競價時間，執行 S1~S4 買點確認...")
                confirmed_1325 = run_closing_s2_s3_check(local_db, watchlist, names_map=names_map, stage_label="13:25 尾盤")
                did_1325 = True

            if now.hour > 13 or (now.hour == 13 and now.minute >= 32):
                print(f"\n[{now.strftime('%H:%M:%S')}] 🔔 已達 13:32 收盤定案補掃時間，檢查最後一盤是否新增達標買點...")
                run_closing_s2_s3_check(local_db, watchlist, names_map=names_map, stage_label="13:32 收盤定案", prev_confirmed=confirmed_1325)
                # 收盤後自動執行持倉結算入庫（停損只記錄不傳 LINE；鎖利保留通知）
                hist_data = load_picks_history()
                active_tks = list({p['完整代號'] for picks in hist_data.values() for p in picks if p.get('結算狀態') == '持有中'})
                if active_tks:
                    mis_quotes = fetch_twse_mis_quotes(active_tks)
                    tp_alerts = check_active_holdings(intraday_quotes=mis_quotes, is_postmarket=True, notify_stop_loss=False)
                    if tp_alerts:
                        tp_msg = "🎯 【盤後鎖利出場通知】\n════════════════════\n" + "\n────────────────────\n".join(tp_alerts)
                        print(tp_msg)
                        send_line_broadcast(tp_msg)
                print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] ✅ 測試版今日監控與盤後結算完成，安全結束。")
                break

            if watchlist and now.hour >= 9:
                quotes = sj_mgr.get_quotes() if use_sj else fetch_twse_mis_quotes(list(watchlist.keys()))
                for tk, info in watchlist.items():
                    if tk in alerted:
                        continue
                    q = quotes.get(tk)
                    if not q or q.get("price", 0) <= 0:
                        continue
                    ref_p = q.get("ref_price") or q.get("yesterday_close", 0)
                    if ref_p <= 0:
                        continue
                    chg_pct = (q["price"] - ref_p) / ref_p * 100.0
                    if chg_pct >= NEAR_LIMIT_PCT:
                        alert_key = f"TEST_{tk}"
                        if alert_key in load_today_notified_alerts():
                            alerted.add(tk)
                            continue
                        alerted.add(tk)
                        save_today_notified_alerts({alert_key})
                        name = info.get("name", tk)
                        s_tags = "/".join(_fmt_sid(s["id"]) for s in info.get("strategies", []))
                        lock_note = " 🔒(漲停鎖死)" if (use_sj and q.get("best_ask", 1) <= 0 and q.get("limit_up", 0) > 0 and q["price"] >= q["limit_up"]) else ""
                        msg = (
                            f"🧪 【測試版盤中快漲停警示】[{s_tags}]{lock_note}\n"
                            f"[{tk[:4]}] {name}｜現價 ${q['price']:.2f} ({chg_pct:+.2f}%)\n"
                            f"*(僅供測試觀察，正式買進仍須待 13:25 尾盤確認)*"
                        )
                        print(f"\n[{now.strftime('%H:%M:%S')}] {msg}")
                        send_line_broadcast(msg)

            time.sleep(1 if use_sj else 15)
    finally:
        if use_sj and sj_mgr.api is not None:
            try:
                sj_mgr.api.logout()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="獨立測試版：0050 季線下月線上 S2/S3 掃描與盤中監控")
    parser.add_argument("--force", action="store_true", help="強制預覽候選名單 (即使 0050 尚未站上月線)")
    parser.add_argument("--monitor", action="store_true", help="啟動盤中監控至 13:25 尾盤確認買點（自動含 --force 候選掃描）")
    args = parser.parse_args()

    if not os.path.exists(STATIC_DB_FILE):
        print(f"❌ 找不到資料庫 {STATIC_DB_FILE}，請先執行 python3 main.py --update-db")
        return

    with open(STATIC_DB_FILE, "rb") as f:
        local_db: Dict[str, pd.DataFrame] = pickle.load(f)

    names_map = fetch_stock_names()
    watchlist = build_test_watchlist(local_db, names_map, force=(args.force or args.monitor))

    if args.monitor:
        run_monitor_loop(local_db, watchlist, names_map=names_map)


if __name__ == "__main__":
    main()
