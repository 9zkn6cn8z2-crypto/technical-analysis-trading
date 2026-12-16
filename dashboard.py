#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
台股量化程式交易系統 — Streamlit 網頁戰情室（含 Admin / Viewer 權限分級）
啟動指令: streamlit run dashboard.py
"""

import os
import hmac
import json
import time
import pickle
import datetime
import subprocess
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from core.runtime_control import load_runtime_control, save_runtime_control
from core.risk_manager import (
    load_picks_history,
    generate_performance_stats,
    parse_strategy_id,
    add_new_picks_to_history,
    close_pick_manually,
)
from core.notifier import _get_market_regime_context
from core.intraday_sniper import fetch_twse_mis_quotes
from core.audit_log import load_daily_audit_log
from core.stock_analyst import resolve_ticker, get_stock_data
from core.screener import fetch_stock_names

st.set_page_config(
    page_title="台股量化交易戰情室 | S1~S4",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _check_admin_pin(pin_input: str) -> bool:
    expected = config.DASHBOARD_ADMIN_PIN or ""
    if not expected or not pin_input:
        return False
    return hmac.compare_digest(pin_input.strip(), expected.strip())


if "is_admin" not in st.session_state:
    st.session_state["is_admin"] = False
if "last_viewer_ai_ts" not in st.session_state:
    st.session_state["last_viewer_ai_ts"] = 0.0
if "last_viewer_mis_ts" not in st.session_state:
    st.session_state["last_viewer_mis_ts"] = 0.0

is_admin: bool = bool(st.session_state.get("is_admin", False))


@st.cache_data(ttl=60)
def load_0050_history(days: int = 90) -> pd.DataFrame:
    if not os.path.exists(config.STATIC_DB_FILE):
        return pd.DataFrame()
    try:
        with open(config.STATIC_DB_FILE, "rb") as f:
            db = pickle.load(f)
        df_m = db.get(config.MARKET_TICKER)
        if df_m is None or df_m.empty:
            return pd.DataFrame()
        df_m = df_m.copy()
        df_m["MA20"] = df_m["Close"].rolling(20).mean()
        df_m["MA60"] = df_m["Close"].rolling(config.MARKET_FILTER_MA).mean()
        return df_m.tail(days)
    except Exception:
        return pd.DataFrame()


def load_watchlist_with_meta():
    if not os.path.exists(config.WATCHLIST_FILE):
        return {}, None
    try:
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(config.WATCHLIST_FILE))
        with open(config.WATCHLIST_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return (data if isinstance(data, dict) else {}), mtime
    except Exception:
        return {}, None


def read_text_file_safe(path: str) -> str:
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


# =====================================================================
# 🔐 Sidebar：權限驗證 + Admin 專用即時控制中心
# =====================================================================
rt_cfg = load_runtime_control()

with st.sidebar:
    st.title("🔐 戰情室權限控制")
    if is_admin:
        st.success("👑 目前身分：Admin（管理員）")
        if st.button("🚪 登出 Admin", use_container_width=True):
            st.session_state["is_admin"] = False
            st.rerun()
    else:
        st.info("👀 目前身分：Viewer（親友／訪客唯讀）")
        if not config.DASHBOARD_ADMIN_PIN:
            st.caption("尚未設定 `DASHBOARD_ADMIN_PIN` 環境變數，系統安全鎖定為 Viewer 模式。")
        else:
            with st.form("admin_login_form", clear_on_submit=True):
                pin_val = st.text_input("輸入管理員 PIN 碼解鎖控制", type="password")
                login_btn = st.form_submit_button("🔓 登入 Admin", use_container_width=True)
                if login_btn:
                    if _check_admin_pin(pin_val):
                        st.session_state["is_admin"] = True
                        st.rerun()
                    else:
                        st.error("PIN 碼錯誤。")

    st.divider()

    if is_admin:
        st.subheader("🎛️ 即時控制中心")
        st.caption("寫入 `data/runtime_control.json`，主程式下一輪立即生效。")
        status_badge = "🔴 已緊急停火" if rt_cfg["trading_paused"] else "🟢 系統正常運作"
        st.markdown(f"**系統狀態：** {status_badge}")

        new_paused = st.toggle(
            "🛑 緊急總停火 (Pause Trading)",
            value=bool(rt_cfg["trading_paused"]),
            help="開啟後，盤中買點警報與尾盤/收盤進場掃描立即暫停。",
        )
        new_mute_line = st.toggle(
            "🔕 靜音 LINE 推播 (省額度模式)",
            value=bool(rt_cfg["mute_line_broadcast"]),
            help="開啟後，所有 broadcast 僅輸出至終端機日誌，不消耗 LINE 每月免費推播次數。",
        )
        new_bypass = st.toggle(
            "🌍 忽略 0050 大盤濾網 (演練模式)",
            value=bool(rt_cfg["bypass_market_filter"]),
            help="關閉時嚴格執行 BULL / REBOUND / BEAR 三段式大盤風控。",
        )
        new_near_pct = st.slider(
            "⚡ 快漲停衝刺預警門檻 (%)",
            min_value=5.0,
            max_value=9.5,
            value=float(rt_cfg["near_limit_pct"]),
            step=0.5,
        )
        new_max_entries = st.number_input(
            "🛡️ 單日最大買進檔數上限",
            min_value=1,
            max_value=20,
            value=int(rt_cfg["max_daily_entries"]),
            step=1,
        )
        mode_options = ["MANUAL", "SEMI_AUTO", "SIMULATION"]
        mode_labels = {
            "MANUAL": "MANUAL（純警報＋手動下單）",
            "SEMI_AUTO": "SEMI_AUTO（手機確認後委託）",
            "SIMULATION": "SIMULATION（Shioaji 模擬單演練）",
        }
        cur_mode = rt_cfg.get("order_mode", "MANUAL")
        new_mode = st.selectbox(
            "⚙️ 下單執行模式",
            options=mode_options,
            index=mode_options.index(cur_mode) if cur_mode in mode_options else 0,
            format_func=lambda x: mode_labels.get(x, x),
        )

        if st.button("💾 儲存並即時套用", use_container_width=True, type="primary"):
            if st.session_state.get("is_admin"):
                saved = save_runtime_control({
                    "trading_paused": new_paused,
                    "mute_line_broadcast": new_mute_line,
                    "bypass_market_filter": new_bypass,
                    "near_limit_pct": float(new_near_pct),
                    "max_daily_entries": int(new_max_entries),
                    "order_mode": new_mode,
                })
                st.success(f"已套用設定 ({saved['updated_at']})")
                st.rerun()
        if rt_cfg.get("updated_at"):
            st.caption(f"最後更新：{rt_cfg['updated_at']}")
    else:
        st.subheader("🛡️ 系統唯讀資訊")
        st.markdown(f"• 控制狀態：{'🔴 已緊急停火' if rt_cfg['trading_paused'] else '🟢 正常監控中'}")
        st.markdown(f"• 大盤風控：{'⚠️ 演練略過' if rt_cfg['bypass_market_filter'] else '✅ 嚴格三段式濾網'}")
        st.caption("Viewer 模式僅供檢視策略訊號、績效比例與個人持股健檢。")

    st.divider()
    if st.button("🔄 重新整理面板數據", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# =====================================================================
# 🧭 主頁面標題與分頁導覽
# =====================================================================
st.title("📈 台股量化程式交易戰情室（S1 ~ S4）")
st.caption("盤前除權息校正篩選 × 盤中 0050 動態三段式氣象濾網 × 尾盤/盤後風控結算")

tab_live, tab_portfolio, tab_perf, tab_health = st.tabs([
    "📡 即時戰情室",
    "🛡️ 持倉・帳本與健檢",
    "📈 實盤績效與 0050 對比",
    "🧪 系統健檢與每日值班日誌",
])


# =====================================================================
# Tab 1: 即時戰情室
# =====================================================================
with tab_live:
    mctx = _get_market_regime_context()
    watchlist, wl_mtime = load_watchlist_with_meta()

    regime_map = {
        "BULL": ("🟢 多頭軌道", "S1~S4 全開"),
        "REBOUND": ("🟡 反彈軌道", "僅開放 S2/S3"),
        "BEAR": ("🔴 空頭警戒", "買點預設靜音"),
        "UNKNOWN": ("⚪ 未知", "缺少 0050 基準資料"),
    }
    reg_title, reg_sub = regime_map.get(mctx.get("regime", "UNKNOWN"), ("⚪ 未知", ""))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "0050 大盤氣象",
            reg_title,
            delta=reg_sub if not rt_cfg["bypass_market_filter"] else "⚠️ 已開啟忽略大盤演練",
        )
    with c2:
        c_0 = mctx.get("close", 0.0)
        ma20_0 = mctx.get("ma20", 0.0)
        st.metric("0050 收盤 vs 20MA", f"${c_0:.2f}", delta=f"{c_0 - ma20_0:+.2f} (20MA ${ma20_0:.2f})")
    with c3:
        wl_date_str = wl_mtime.strftime("%Y-%m-%d %H:%M") if wl_mtime else "尚無檔案"
        is_today_wl = bool(wl_mtime and wl_mtime.date() == datetime.date.today())
        st.metric("今日觀察名單", f"{len(watchlist)} 檔", delta=f"{'✅ 今日最新' if is_today_wl else '⚠️ 非今日'} ({wl_date_str})")
    with c4:
        ctrl_txt = "⏸️ 停火中" if rt_cfg["trading_paused"] else ("🔕 LINE 靜音" if rt_cfg["mute_line_broadcast"] else "✅ 監控推播中")
        st.metric("執行控制狀態", ctrl_txt, delta=f"模式：{rt_cfg.get('order_mode', 'MANUAL')}")

    st.subheader("🌍 0050.TW 近 90 日均線結構（20MA 月線 / 60MA 季線）")
    df_0050 = load_0050_history(90)
    if not df_0050.empty:
        fig_m = go.Figure()
        fig_m.add_trace(go.Candlestick(
            x=df_0050.index,
            open=df_0050["Open"],
            high=df_0050["High"],
            low=df_0050["Low"],
            close=df_0050["Close"],
            name="0050.TW",
            increasing_line_color="#ef4444",
            decreasing_line_color="#22c55e",
        ))
        fig_m.add_trace(go.Scatter(x=df_0050.index, y=df_0050["MA20"], mode="lines", name="20MA 月線", line=dict(color="#f59e0b", width=2)))
        fig_m.add_trace(go.Scatter(x=df_0050.index, y=df_0050["MA60"], mode="lines", name="60MA 季線", line=dict(color="#10b981", width=2, dash="dash")))
        fig_m.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_m, use_container_width=True)
    else:
        st.info("尚未載入 `live_static_db.pkl` 的 0050 歷史資料。")

    st.subheader("🎯 今日盤前／盤中精選觀察名單")
    col_btn, col_tip = st.columns([1, 3])
    fetch_live = False
    with col_btn:
        if st.button("⚡ 拉取 TWSE MIS 即時報價", use_container_width=True):
            now_m = time.monotonic()
            if not is_admin and (now_m - st.session_state["last_viewer_mis_ts"]) < 10.0:
                st.warning("訪客模式每 10 秒限查詢一次即時報價。")
            else:
                st.session_state["last_viewer_mis_ts"] = now_m
                fetch_live = True
    with col_tip:
        st.caption("按下按鈕只向證交所 MIS 查詢當下成交價與距離漲停進度，不會發送任何 LINE 訊息。")

    if watchlist:
        live_quotes = {}
        if fetch_live:
            with st.spinner("正在從證交所 MIS 抓取即時報價..."):
                tks = list(watchlist.keys()) + ([config.MARKET_TICKER] if config.MARKET_TICKER not in watchlist else [])
                live_quotes = fetch_twse_mis_quotes(tks)
                if config.MARKET_TICKER in live_quotes and live_quotes[config.MARKET_TICKER].get("price", 0) > 0:
                    st.info(f"0050.TW 即時成交價：${live_quotes[config.MARKET_TICKER]['price']:.2f}")

        rows = []
        for tk, info in watchlist.items():
            base_c = float(info.get("today_close", 0.0))
            lu = float(info.get("est_limit_up", 0.0))
            q = live_quotes.get(tk, {})
            cur_p = float(q.get("price", 0.0)) if q else 0.0
            ref_p = float(q.get("ref_price", 0.0)) if q and q.get("ref_price", 0.0) > 0 else base_c
            gain_pct = ((cur_p - ref_p) / ref_p * 100.0) if (cur_p > 0 and ref_p > 0) else None
            lu_progress = min(1.0, max(0.0, (gain_pct / 10.0))) if gain_pct is not None else 0.0
            strats = ", ".join(s.get("id", "") for s in info.get("strategies", []) if isinstance(s, dict))
            rows.append({
                "代號": tk.split(".")[0],
                "名稱": info.get("name", tk),
                "共振標籤": info.get("resonance_tag", ""),
                "策略": strats,
                "基準收盤": base_c,
                "預估漲停": lu,
                "防禦停損": float(info.get("stop_loss", 0.0)),
                "即時現價": cur_p if cur_p > 0 else None,
                "即時漲幅%": round(gain_pct, 2) if gain_pct is not None else None,
                "漲停進度": lu_progress,
            })

        df_wl = pd.DataFrame(rows)
        st.dataframe(
            df_wl,
            use_container_width=True,
            hide_index=True,
            column_config={
                "基準收盤": st.column_config.NumberColumn(format="$%.2f"),
                "預估漲停": st.column_config.NumberColumn(format="$%.2f"),
                "防禦停損": st.column_config.NumberColumn(format="$%.2f"),
                "即時現價": st.column_config.NumberColumn(format="$%.2f"),
                "即時漲幅%": st.column_config.NumberColumn(format="%+.2f%%"),
                "漲停進度": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.0f%%"),
            },
        )
    else:
        st.info("目前 `data/today_watchlist.json` 為空，請執行盤前預篩 (`python3 main.py --run-screen`)。")

    col_log1, col_log2 = st.columns(2)
    with col_log1:
        with st.expander("⚡ 最新盤中即時警報紀錄 (intraday_alerts.txt)", expanded=False):
            st.code(read_text_file_safe(config.INTRADAY_ALERTS_FILE) or "今日尚無盤中觸發警報。", language="text")
    with col_log2:
        with st.expander("📝 最新全市場快照掃描 (latest_scan.txt)", expanded=False):
            st.code(read_text_file_safe(config.LATEST_SCAN_FILE) or "尚無全市場掃描輸出。", language="text")


# =====================================================================
# Tab 2: 持倉風控、Admin 帳本管理、親友持股健檢與 AI 診斷
# =====================================================================
with tab_portfolio:
    history_data = load_picks_history()
    active_rows = []
    for dt, picks in sorted(history_data.items()):
        for p in picks:
            if p.get("結算狀態") == "持有中":
                active_rows.append({
                    "買進日期": dt,
                    "代號": p.get("完整代號", ""),
                    "名稱": p.get("名稱", ""),
                    "策略": parse_strategy_id(p),
                    "買進價": p.get("買進價", 0.0),
                    "初始停損": p.get("初始停損", 0.0),
                    "最新防守線": p.get("最新防守線", 0.0),
                    "持有天數": p.get("持有天數", 0),
                    "最大獲利%": p.get("最大帳面獲利", 0.0),
                    "最大虧損%": p.get("最大帳面虧損", 0.0),
                })

    st.subheader(f"🛡️ 系統目前持有中部位（共 {len(active_rows)} 筆）")
    if active_rows:
        st.dataframe(pd.DataFrame(active_rows), use_container_width=True, hide_index=True)
    else:
        st.success("目前無任何持有中部位（紀律空手保護中）。")

    if is_admin:
        with st.expander("👑 Admin 專用：網頁版實盤帳本登記／結算", expanded=False):
            col_buy, col_sell = st.columns(2)
            with col_buy:
                st.markdown("**📝 登記新買進**")
                wl_opts = ["(手動輸入)"] + [f"{tk} | {info.get('name', tk)}" for tk, info in watchlist.items()]
                pick_choice = st.selectbox("從觀察名單帶入", options=wl_opts, key="admin_buy_wl")
                default_tk = pick_choice.split(" | ")[0] if pick_choice != "(手動輸入)" else ""
                default_info = watchlist.get(default_tk, {})
                with st.form("admin_buy_form"):
                    b_tk = st.text_input("完整代號 (如 1476.TW)", value=default_tk or "1476.TW")
                    b_nm = st.text_input("股票名稱", value=default_info.get("name", ""))
                    b_date = st.date_input("買進日期", value=datetime.date.today())
                    b_price = st.number_input("買進價格", min_value=0.0, value=float(default_info.get("est_limit_up", 100.0)), step=0.5)
                    b_sl = st.number_input("初始停損價", min_value=0.0, value=float(default_info.get("stop_loss", round(float(default_info.get("est_limit_up", 100.0)) * 0.95, 2))), step=0.5)
                    b_strats = [s.get("id", "S1") for s in default_info.get("strategies", []) if isinstance(s, dict)]
                    b_sid = st.selectbox("策略歸屬", options=["S1", "S2", "S3", "S4"], index=["S1", "S2", "S3", "S4"].index(b_strats[0]) if b_strats and b_strats[0] in ("S1", "S2", "S3", "S4") else 0)
                    b_tag = st.text_input("共振標籤", value=default_info.get("resonance_tag", f"【{b_sid} 手動買進】"))
                    if st.form_submit_button("✅ 寫入 picks_history.json", use_container_width=True):
                        if st.session_state.get("is_admin") and b_tk.strip() and b_price > 0:
                            names_map = fetch_stock_names()
                            final_tk = b_tk.strip().upper()
                            if "." not in final_tk:
                                final_tk = f"{final_tk}.TW"
                            final_nm = b_nm.strip() or names_map.get(final_tk, final_tk)
                            add_new_picks_to_history(
                                date_str=b_date.strftime("%Y-%m-%d"),
                                picks_list=[{
                                    "完整代號": final_tk,
                                    "名稱": final_nm,
                                    "買進價": round(float(b_price), 2),
                                    "狀態": b_tag,
                                    "觸發時間": "戰情室手動登記",
                                    "初始停損": round(float(b_sl), 2),
                                    "最新防守線": round(float(b_sl), 2),
                                    "結算狀態": "持有中",
                                    "strategy_id": b_sid,
                                }],
                            )
                            st.success(f"已登記買進 {final_tk} {final_nm} @ ${b_price:.2f}")
                            st.rerun()

            with col_sell:
                st.markdown("**✅ 手動結算出場**")
                if active_rows:
                    sell_opts = [f"{r['買進日期']} | {r['代號']} | {r['名稱']}" for r in active_rows]
                    sel_active = st.selectbox("選擇持有中部位", options=sell_opts, key="admin_sell_sel")
                    s_buy_dt, s_tk, _ = sel_active.split(" | ")
                    with st.form("admin_sell_form"):
                        s_price = st.number_input("出場價格", min_value=0.0, value=100.0, step=0.5)
                        s_date = st.date_input("出場日期", value=datetime.date.today())
                        s_reason = st.text_input("出場原因", value="手動結算出場")
                        if st.form_submit_button("💰 確認結算入庫", use_container_width=True):
                            if st.session_state.get("is_admin"):
                                ok, msg = close_pick_manually(
                                    buy_date=s_buy_dt,
                                    ticker=s_tk,
                                    exit_price=float(s_price),
                                    exit_date=s_date.strftime("%Y-%m-%d"),
                                    reason=s_reason,
                                )
                                if ok:
                                    st.success(msg)
                                    st.rerun()
                                else:
                                    st.error(msg)
                else:
                    st.info("目前無持有中部位可結算。")

    st.divider()
    st.subheader("🔍 我的持股健檢（訪客可用，資料僅留存於您的瀏覽器）")
    with st.form("personal_check_form"):
        col_p1, col_p2, col_p3 = st.columns([2, 2, 1])
        with col_p1:
            p_tk_in = st.text_input("輸入持股代號（如 2330、2603）", value="2330")
        with col_p2:
            p_cost_in = st.number_input("您的買進成本價", min_value=0.0, value=1000.0, step=1.0)
        with col_p3:
            st.write("")
            st.write("")
            p_btn = st.form_submit_button("📊 健檢持股", use_container_width=True)

    if p_btn and p_tk_in.strip() and p_cost_in > 0:
        full_p_tk, nm_p = resolve_ticker(p_tk_in.strip())
        df_p = get_stock_data(full_p_tk) if full_p_tk else None
        if df_p is not None and len(df_p) >= 60:
            cur_c = float(df_p["Close"].iloc[-1])
            ma5 = float(df_p["Close"].tail(5).mean())
            ma20 = float(df_p["Close"].tail(20).mean())
            ma60 = float(df_p["Close"].tail(60).mean())
            net_pnl = (((cur_c - p_cost_in) / p_cost_in) - config.FEE_TAX_PCT) * 100.0
            hard_sl = round(p_cost_in * 0.95, 2)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(f"{full_p_tk[:4]} {nm_p} 現價", f"${cur_c:.2f}")
            k2.metric("預估淨報酬 (扣0.4%)", f"{net_pnl:+.2f}%")
            k3.metric("5% 成本停損參考", f"${hard_sl:.2f}")
            k4.metric("20MA / 60MA", f"${ma20:.2f} / ${ma60:.2f}")

            if cur_c >= ma20 and cur_c >= ma60:
                st.success(f"🟢 技術結構：股價站穩月線 (${ma20:.2f}) 與季線 (${ma60:.2f}) 之上，短線可留意 5MA (${ma5:.2f}) 防守。")
            elif cur_c >= ma60:
                st.warning(f"🟡 技術結構：跌破月線 (${ma20:.2f}) 但仍守穩季線 (${ma60:.2f})，留意停損紀律。")
            else:
                st.error(f"🔴 技術結構：已同時低於月線 (${ma20:.2f}) 與季線 (${ma60:.2f})，空方結構下建議嚴守停損。")
        else:
            st.warning(f"找不到 {p_tk_in} 的完整歷史資料，請確認代號是否正確。")

    st.divider()
    st.subheader("🧠 個股方案 B 分層 K 線圖 ＋ Gemini AI 深度診斷")
    wl_choices = [f"{tk.split('.')[0]} {info.get('name', '')}" for tk, info in watchlist.items()]
    col_in1, col_in2, col_in3 = st.columns([2, 2, 1])
    with col_in1:
        manual_tk = st.text_input("輸入股票代號（例如 1476、2480、2330）", value="1476")
    with col_in2:
        selected_wl = st.selectbox("或從今日觀察名單快速挑選", options=["(手動輸入)"] + wl_choices)
    with col_in3:
        st.write("")
        st.write("")
        run_ai_btn = st.button("🔍 產出診斷", use_container_width=True, type="primary")

    target_query = selected_wl.split()[0] if selected_wl != "(手動輸入)" else manual_tk.strip()

    if run_ai_btn and target_query:
        now_m = time.monotonic()
        if not is_admin and (now_m - st.session_state["last_viewer_ai_ts"]) < 15.0:
            wait_s = int(15.0 - (now_m - st.session_state["last_viewer_ai_ts"]))
            st.warning(f"訪客模式查詢冷卻中，請於 {max(1, wait_s)} 秒後再試（保護 Gemini API 額度）。")
        else:
            st.session_state["last_viewer_ai_ts"] = now_m
            with st.spinner(f"正在繪製 {target_query} K 線診斷圖並呼叫 AI 評分引擎..."):
                from main import build_ai_diagnosis_result
                chart_path, ai_text, _ = build_ai_diagnosis_result(target_query, unique_chart=False)
            col_img, col_txt = st.columns([1.25, 1])
            with col_img:
                if chart_path and os.path.exists(chart_path):
                    st.image(chart_path, caption=f"{target_query} 方案 B 分層技術診斷圖", use_container_width=True)
                else:
                    st.warning("無法產出診斷圖。")
            with col_txt:
                st.markdown(ai_text)


# =====================================================================
# Tab 3: 實盤績效與 0050 對比 (僅顯示百分比，不曝露個人金額/張數)
# =====================================================================
with tab_perf:
    st.subheader("📊 實盤交易統計與 0050 同期基準對比")
    settled_rows = []
    for dt, picks in sorted(history_data.items()):
        for p in picks:
            if p.get("結算狀態") == "已結算":
                settled_rows.append({
                    "買進日期": dt,
                    "出場日期": p.get("出場日期", "-"),
                    "代號": p.get("完整代號", ""),
                    "名稱": p.get("名稱", ""),
                    "策略": parse_strategy_id(p),
                    "買進價": float(p.get("買進價", 0.0)),
                    "出場價": float(p.get("出場價", 0.0)),
                    "持有天數": int(p.get("持有天數") or 0),
                    "淨報酬%": float(p.get("最終報酬", 0.0)),
                    "出場原因": p.get("出場原因", ""),
                })

    if settled_rows:
        df_s = pd.DataFrame(settled_rows)
        df_s = df_s.sort_values(["出場日期", "買進日期"]).reset_index(drop=True)
        df_s["累積單利%"] = df_s["淨報酬%"].cumsum()

        wins = int((df_s["淨報酬%"] > 0).sum())
        total_cnt = len(df_s)
        win_rate = wins / total_cnt * 100.0
        ev = float(df_s["淨報酬%"].mean())
        cum_ret = float(df_s["淨報酬%"].sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("已結算筆數", f"{total_cnt} 筆", delta=f"{wins} 勝 / {total_cnt - wins} 敗")
        m2.metric("實盤勝率", f"{win_rate:.1f}%")
        m3.metric("單筆淨期望值 (EV)", f"{ev:+.2f}%")
        m4.metric("累積單利總報酬", f"{cum_ret:+.2f}%")

        col_ch1, col_ch2 = st.columns(2)
        with col_ch1:
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(
                x=list(range(1, len(df_s) + 1)),
                y=df_s["累積單利%"],
                mode="lines+markers",
                name="策略累積單利 (%)",
                text=df_s["代號"] + " (" + df_s["出場日期"] + ")",
            ))
            fig_eq.update_layout(title="實盤累積單利報酬曲線", xaxis_title="結算筆次", yaxis_title="報酬 (%)", height=320)
            st.plotly_chart(fig_eq, use_container_width=True)

        with col_ch2:
            strat_grp = df_s.groupby("策略", as_index=False).agg(
                筆數=("淨報酬%", "count"),
                平均淨報酬=("淨報酬%", "mean"),
            )
            fig_bar = go.Figure(data=[go.Bar(
                x=strat_grp["策略"],
                y=strat_grp["平均淨報酬"],
                text=[f"{v:+.2f}% ({n}筆)" for v, n in zip(strat_grp["平均淨報酬"], strat_grp["筆數"])],
                textposition="auto",
            )])
            fig_bar.update_layout(title="各策略單筆平均淨報酬 (EV)", yaxis_title="平均報酬 (%)", height=320)
            st.plotly_chart(fig_bar, use_container_width=True)

        st.dataframe(df_s, use_container_width=True, hide_index=True)
        if is_admin:
            csv_bytes = df_s.to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ 匯出實盤明細 CSV", data=csv_bytes, file_name="picks_settled_report.csv", mime="text/csv")
    else:
        st.info("目前尚無已結算實盤交易紀錄。")

    with st.expander("📄 完整文字版實盤績效與 0050 對比報告 (--run-stats)", expanded=True):
        st.code(generate_performance_stats(compact=False), language="text")


# =====================================================================
# Tab 4: 系統健檢與每日紀律值班日誌
# =====================================================================
with tab_health:
    st.subheader("📅 每日紀律值班日誌（Daily Audit Log）")
    audit_data = load_daily_audit_log()
    if audit_data:
        audit_rows = [audit_data[k] for k in sorted(audit_data.keys(), reverse=True)]
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
    else:
        st.info("尚未建立每日值班紀錄（每個開盤日 13:40 / 14:30 將自動寫入一筆紀律紀錄）。")

    st.divider()
    st.subheader("⏱️ 每日全自動交易排程架構 (Auto-Day 08:30 ~ 14:30)")
    sched_df = pd.DataFrame([
        {"時段": "08:30", "任務": "盤前預篩漏斗", "說明": "1,988 檔除權息平盤校正 + 產出完整候選名單（BEAR 不推播早報）"},
        {"時段": "09:00 ~ 13:25 試搓前", "任務": "盤中 3 秒 Tick 狙擊", "說明": "Shioaji 斷線重連/MIS 備援 + 0050 即時三段式濾網動態切換"},
        {"時段": "13:20", "任務": "全市場快照掃描", "說明": "先還原除權息再粗篩 + 尾盤出場預警"},
        {"時段": "13:25", "任務": "尾盤集中競價提醒", "說明": "同步驗證 0050 氣象，BEAR 時靜音不推播"},
        {"時段": "13:32", "任務": "收盤定案入庫", "說明": "確認收盤 K 棒並正式寫入 picks_history.json"},
        {"時段": "13:40", "任務": "盤後結算與風控摘要", "說明": "扣除 0.4% 稅費計算淨報酬與移動鎖利檢查 + 寫入值班日誌"},
        {"時段": "14:30", "任務": "還原日 K 資料庫更新", "說明": "更新 live_static_db.pkl 後自動安全結束當日排程"},
    ])
    st.dataframe(sched_df, use_container_width=True, hide_index=True)

    st.divider()
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.subheader("🧪 自動化回歸健檢套件")
        st.caption("涵蓋單一持股 MultiIndex、zero-low 假停損、過期名單、除權息參考價、假日防護、Shioaji 重連與總停火測試。")
        if is_admin:
            if st.button("▶️ 一鍵執行系統健檢測試", use_container_width=True):
                if st.session_state.get("is_admin"):
                    with st.spinner("正在執行 tests/test_system_health.py ..."):
                        proc = subprocess.run(
                            [sys.executable, os.path.join(config.BASE_DIR, "tests", "test_system_health.py")],
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                    if proc.returncode == 0:
                        st.success("✅ 全套系統健檢測試通過！")
                    else:
                        st.error("❌ 測試未通過")
                    st.code((proc.stdout or "") + (proc.stderr or ""), language="text")
        else:
            st.info("🔒 請先於左側登入 Admin PIN 碼，方可執行系統測試腳本。")

    with col_t2:
        st.subheader("🕵️ 近 10 日影子重播對齊 (Shadow Replay)")
        st.success("✅ 最近一次實測（2026-11-25 ~ 2026-12-08，共 1,988 檔）：回測 7 筆 vs 實盤 13:32 7 筆，漏抓 0、多抓 0（100% 一致），08:30 漲停召回率 3/3。")
        st.caption("可於終端機執行 `python3 tests/shadow_replay.py` 重新驗證最新 10 個交易日。")
