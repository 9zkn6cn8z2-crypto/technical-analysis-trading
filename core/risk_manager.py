import os
import json
import datetime
import threading
from typing import Dict, List, Optional, Tuple
import pandas as pd
import yfinance as yf

from config import (
    HISTORY_FILE,
    FEE_TAX_PCT,
    S1_CONFIG,
    S2_CONFIG,
    S3_CONFIG,
    S4_CONFIG
)

io_lock = threading.Lock()

def parse_strategy_id(position: dict) -> str:
    """從持倉記錄中解析主要策略代號 (S1, S2, S3, S4)"""
    # 優先讀取結構化欄位
    if 'strategy_id' in position and position['strategy_id']:
        return position['strategy_id']
    if 'strategies' in position and position['strategies']:
        first = position['strategies'][0]
        if isinstance(first, str):
            return first[:2].upper()
        elif isinstance(first, dict):
            return first.get('strategy_id', 'S1')

    # 相容舊版 '狀態' 字串
    status = position.get('狀態', '')
    if 'S1' in status or '回檔' in status or '拉回' in status:
        return 'S1'
    elif 'S2' in status or '創高' in status or '突破' in status:
        return 'S2'
    elif 'S3' in status or '箱頂' in status or '箱底' in status or '箱體' in status:
        return 'S3'
    elif 'S4' in status or '橫盤' in status or '母子' in status:
        return 'S4'
    return 'S1'

def get_strategy_exit_rules(strategy_id: str) -> dict:
    """取得對應策略優化後的出場參數"""
    if strategy_id == 'S1':
        return {
            'hard_stop_pct': S1_CONFIG['HARD_STOP_PCT'],
            'tp_trigger_pct': S1_CONFIG['TP_TRIGGER_PCT'] * 100,  # 轉為百分比 10%
            'exit_ma': S1_CONFIG['EXIT_MA'],                       # 5MA
            'time_stop_days': S1_CONFIG['TIME_STOP_DAYS'],         # 20天
            'time_stop_pct': S1_CONFIG['TIME_STOP_PCT'] * 100      # 2%
        }
    elif strategy_id == 'S2':
        return {
            'hard_stop_pct': S2_CONFIG['HARD_STOP_PCT'],
            'tp_trigger_pct': S2_CONFIG['TP_TRIGGER_PCT'] * 100,  # 10%
            'exit_ma': S2_CONFIG['EXIT_MA'],                       # 5MA
            'time_stop_days': S2_CONFIG['TIME_STOP_DAYS'],         # 8天
            'time_stop_pct': S2_CONFIG['TIME_STOP_PCT'] * 100      # 0%
        }
    elif strategy_id == 'S3':
        return {
            'hard_stop_pct': S3_CONFIG['TOP_SL_PCT'],
            'tp_trigger_pct': S3_CONFIG['TP_TRIGGER_PCT'] * 100,  # 10%
            'exit_ma': S3_CONFIG['EXIT_MA'],                       # 10MA
            'time_stop_days': 0,                                   # 0 = 無時間停損限制
            'time_stop_pct': 0.0
        }
    elif strategy_id == 'S4':
        return {
            'hard_stop_pct': S4_CONFIG['HARD_STOP_PCT'],
            'tp_trigger_pct': S4_CONFIG['TP_TRIGGER_PCT'] * 100,  # 9%
            'exit_ma': S4_CONFIG['EXIT_MA'],                       # 5MA
            'time_stop_days': S4_CONFIG['TIME_STOP_DAYS'],         # 5天
            'time_stop_pct': S4_CONFIG['TIME_STOP_PCT'] * 100      # 2%
        }
    # 預設嚴守 5% 硬停損
    return {
        'hard_stop_pct': 0.05,
        'tp_trigger_pct': 10.0,
        'exit_ma': 5,
        'time_stop_days': 10,
        'time_stop_pct': 2.0
    }

def load_picks_history() -> dict:
    """安全載入歷史持倉資料庫"""
    with io_lock:
        if not os.path.exists(HISTORY_FILE):
            return {}
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ 讀取 {HISTORY_FILE} 失敗: {e}")
            return {}

def save_picks_history(data: dict):
    """安全儲存歷史持倉資料庫"""
    with io_lock:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)


def close_pick_manually(
    buy_date: str,
    ticker: str,
    exit_price: float,
    exit_date: Optional[str] = None,
    reason: str = "手動結算出場",
) -> Tuple[bool, str]:
    """供網頁戰情室 Admin 手動將指定持有中部位結算入庫（扣除 0.4% 稅費）。"""
    if exit_price <= 0:
        return False, "出場價格必須大於 0。"

    out_date = exit_date or datetime.date.today().strftime("%Y-%m-%d")
    with io_lock:
        if not os.path.exists(HISTORY_FILE):
            return False, "找不到歷史持倉檔案。"
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history_data = json.load(f)
        except Exception as e:
            return False, f"讀取歷史持倉失敗: {e}"

        picks = history_data.get(buy_date, [])
        target_pick = None
        for p in picks:
            if p.get("完整代號") == ticker and p.get("結算狀態") == "持有中":
                target_pick = p
                break
        if target_pick is None:
            return False, f"找不到 {buy_date} 的持有中部位 {ticker}。"

        entry_price = float(target_pick.get("買進價", 0.0))
        if entry_price <= 0:
            return False, "買進價無效，無法計算報酬。"

        net_ret = round((((exit_price - entry_price) / entry_price) - FEE_TAX_PCT) * 100.0, 2)
        try:
            d0 = datetime.datetime.strptime(buy_date, "%Y-%m-%d").date()
            d1 = datetime.datetime.strptime(out_date, "%Y-%m-%d").date()
            days_held = max(1, (d1 - d0).days)
        except Exception:
            days_held = int(target_pick.get("持有天數") or 1)

        target_pick["結算狀態"] = "已結算"
        target_pick["出場價"] = round(float(exit_price), 2)
        target_pick["出場日期"] = out_date
        target_pick["最終報酬"] = net_ret
        target_pick["出場原因"] = reason
        target_pick["持有天數"] = days_held

        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history_data, f, ensure_ascii=False, indent=4)

        nm = target_pick.get("名稱", ticker)
        return True, f"已結算 [{ticker[:4]}] {nm}：出場 ${exit_price:.2f}｜淨報酬 {net_ret:+.2f}%"

_RISK_DB_CACHE: dict = {'mtime': 0.0, 'db': None}


def _load_static_db_cached() -> dict:
    """快取讀取 STATIC_DB_FILE，避免盤中每 3 秒重複反序列化 43MB 資料庫。"""
    from config import STATIC_DB_FILE
    import pickle
    if not os.path.exists(STATIC_DB_FILE):
        return {}
    try:
        mtime = os.path.getmtime(STATIC_DB_FILE)
        if _RISK_DB_CACHE['db'] is not None and _RISK_DB_CACHE['mtime'] == mtime:
            return _RISK_DB_CACHE['db']
        with open(STATIC_DB_FILE, 'rb') as f:
            db = pickle.load(f)
        _RISK_DB_CACHE['mtime'] = mtime
        _RISK_DB_CACHE['db'] = db
        return db
    except Exception:
        return {}


def _extract_yf_ticker_df(yf_df: pd.DataFrame, tk: str) -> Optional[pd.DataFrame]:
    """相容 yfinance>=1.0 單檔/多檔 MultiIndex 欄位格式，回傳單一標的 OHLC DataFrame。"""
    if yf_df is None or yf_df.empty:
        return None
    try:
        if isinstance(yf_df.columns, pd.MultiIndex):
            lvl1 = yf_df.columns.get_level_values(1)
            if tk in lvl1:
                sub = yf_df.xs(tk, axis=1, level=1).copy()
            else:
                sub = yf_df.droplevel(1, axis=1).copy()
        else:
            sub = yf_df.copy()
        cols = [c for c in ('Open', 'High', 'Low', 'Close') if c in sub.columns]
        if len(cols) < 4:
            return None
        return sub[cols].dropna()
    except Exception:
        return None


def _calc_holding_ma_and_days(df_tk: pd.DataFrame, exit_ma: int, date_key: str, cur_price: float, has_live_quote: bool) -> Tuple[float, int]:
    """計算含今日即時/收盤價之防守均線，以及買進以來的真實交易日數（對齊回測）"""
    today_date = datetime.date.today()
    closes = df_tk['Close'].copy()
    last_dt = df_tk.index[-1].date() if hasattr(df_tk.index[-1], 'date') else df_tk.index[-1]
    if has_live_quote and last_dt < today_date and cur_price > 0:
        closes = pd.concat([closes, pd.Series([cur_price], index=[pd.Timestamp(today_date)])])
    t_ma = float(closes.rolling(exit_ma).mean().iloc[-1])

    try:
        buy_dt = datetime.datetime.strptime(date_key, "%Y-%m-%d").date()
        idx_dates = df_tk.index.date if hasattr(df_tk.index, 'date') else df_tk.index
        holding_days = int((idx_dates > buy_dt).sum())
        if has_live_quote and last_dt < today_date:
            holding_days += 1
    except Exception:
        holding_days = 0
    return t_ma, holding_days


def check_active_holdings(
    intraday_quotes: Optional[dict] = None,
    is_postmarket: bool = False,
    notify_stop_loss: bool = False
) -> List[str]:
    """
    盤中/盤後持股風控巡檢核心
    嚴格對齊 S1~S4 優化確認版出場機制
    回傳警報訊息清單
    """
    history_data = load_picks_history()
    if not history_data:
        return []

    active_items = []
    today_str = datetime.date.today().strftime("%Y-%m-%d")

    for date_key, picks in history_data.items():
        for p in picks:
            if p.get('結算狀態') == '持有中' and date_key != today_str:
                active_items.append((date_key, p))

    if not active_items:
        return []

    # 取得最新行情資料：盤中 3 秒輪詢直接沿用快取資料庫+即時報價，不重複打 Yahoo Finance；盤後/手動健檢才抓近 35 天
    tickers = list(set([p['完整代號'] for _, p in active_items]))
    batch_hist = {}
    if intraday_quotes is None or is_postmarket:
        try:
            yf_df = yf.download(tickers, period="35d", threads=True, progress=False)
            for tk in tickers:
                sub = _extract_yf_ticker_df(yf_df, tk)
                if sub is not None and not sub.empty:
                    batch_hist[tk] = sub
        except Exception as e:
            print(f"⚠️ 抓取持股最新行情失敗: {e}")

    # 若 yfinance 略過/失敗或為盤中輪詢，使用快取本地母體資料庫 (取近 40 日以涵蓋 20 日時間停損)
    fallback_db = _load_static_db_cached()
    for tk in tickers:
        if tk not in batch_hist or batch_hist[tk] is None or len(batch_hist[tk]) < 5:
            if tk in fallback_db:
                batch_hist[tk] = fallback_db[tk].tail(40)

    messages = []
    needs_save = False

    for date_key, p in active_items:
        tk = p['完整代號']
        nm = p.get('名稱', tk)
        entry_price = float(p.get('買進價', 0))
        if entry_price <= 0:
            continue

        strategy_id = parse_strategy_id(p)
        rules = get_strategy_exit_rules(strategy_id)

        # 取得個股近 15 天歷史
        df_tk = batch_hist.get(tk)
        if df_tk is None or len(df_tk) < 5:
            continue

        # 當前價格資訊 (即時 Tick 優先，否則用日K)
        quote = intraday_quotes.get(tk) if intraday_quotes else None
        has_live_quote = bool(quote and quote.get('price', 0) > 0)
        last_dt = df_tk.index[-1].date() if hasattr(df_tk.index[-1], 'date') else df_tk.index[-1]
        try:
            buy_dt = datetime.datetime.strptime(date_key, "%Y-%m-%d").date()
        except Exception:
            buy_dt = None

        # 對齊回測 (j > i)：若無盤中即時報價且最新日K仍停留在買進當天(或更早)，代表尚未進入下一個交易日，不可拿買進當天的 Low 來觸發停損
        if (not has_live_quote) and buy_dt is not None and last_dt <= buy_dt:
            continue

        if has_live_quote:
            cur_price = float(quote['price'])
            raw_open = float(quote.get('open', 0.0) or 0.0)
            raw_low = float(quote.get('low', 0.0) or 0.0)
            raw_high = float(quote.get('high', 0.0) or 0.0)
            day_open = raw_open if raw_open > 0 else cur_price
            day_low = raw_low if raw_low > 0 else cur_price
            day_high = raw_high if raw_high > 0 else cur_price
        else:
            cur_price = float(df_tk['Close'].iloc[-1])
            day_open = float(df_tk['Open'].iloc[-1])
            day_low = float(df_tk['Low'].iloc[-1])
            day_high = float(df_tk['High'].iloc[-1])

        # 計算含今日價之守護均線與真實交易日數
        t_ma, holding_days = _calc_holding_ma_and_days(df_tk, rules['exit_ma'], date_key, cur_price, has_live_quote)
        p['持有天數'] = holding_days

        # 更新歷史最高帳面獲利與最大帳面虧損
        current_max_profit = ((day_high - entry_price) / entry_price) * 100.0
        saved_max_profit = float(p.get('最大帳面獲利', 0.0))
        if current_max_profit > saved_max_profit:
            p['最大帳面獲利'] = round(current_max_profit, 2)
            saved_max_profit = current_max_profit
            needs_save = True

        current_max_loss = ((day_low - entry_price) / entry_price) * 100.0
        saved_max_loss = float(p.get('最大帳面虧損', 0.0))
        if current_max_loss < saved_max_loss:
            p['最大帳面虧損'] = round(current_max_loss, 2)
            saved_max_loss = current_max_loss
            needs_save = True

        current_profit_pct = ((cur_price - entry_price) / entry_price) * 100.0

        # 停損基準線
        initial_stop = float(p.get('最新防守線', p.get('初始停損', entry_price * (1.0 - rules['hard_stop_pct']))))

        # ---------------- 出場邏輯判定 (100% 對齊回測：盤中只盯硬停損，收盤才檢驗均線鎖利與時間停損) ----------------
        is_intraday = (intraday_quotes is not None) and (not is_postmarket)
        exit_triggered = False
        exit_price = cur_price
        exit_reason = ""

        # 1. 神聖硬停損（盤中/盤後皆觸發；開盤跳空破則以開盤價，盤中跌破則以停損價，100% 對齊 S1~S4 回測）
        if day_open <= initial_stop or day_low <= initial_stop or cur_price <= initial_stop:
            exit_triggered = True
            exit_price = day_open if day_open <= initial_stop else initial_stop
            net_profit_pct = (((exit_price - entry_price) / entry_price) - FEE_TAX_PCT) * 100.0
            exit_reason = f"🚨 【神聖停損】跌破停損線 ${initial_stop:.2f} (出場 ${exit_price:.2f} / 淨損益 {net_profit_pct:+.1f}%)"
            sl_msg = (
                f"🚨 【{strategy_id} 停損結算】[{tk[:4]}] {nm}\n"
                f"觸及停損防線 ${initial_stop:.2f}（回測對齊出場價 ${exit_price:.2f}）！\n"
                f"進場價: ${entry_price:.2f} | 淨損益(扣0.4%稅費): {net_profit_pct:+.1f}%"
            )
            print(sl_msg)
            if notify_stop_loss:
                messages.append(sl_msg)

        # 2. 移動鎖利（僅盤後收盤確認跌破均線才觸發，以收盤價出場並保留 LINE 通知）
        elif (not is_intraday) and saved_max_profit >= rules['tp_trigger_pct'] and cur_price < t_ma:
            exit_triggered = True
            exit_price = cur_price
            net_profit_pct = (((exit_price - entry_price) / entry_price) - FEE_TAX_PCT) * 100.0
            exit_reason = f"🎯 【移動鎖利】獲利曾達 {saved_max_profit:.1f}%，跌破 {rules['exit_ma']}MA (${t_ma:.2f})"
            messages.append(
                f"🎯 【{strategy_id} 鎖利出場】[{tk[:4]}] {nm}\n"
                f"歷史波段最高達 {saved_max_profit:.1f}%！現價 ${cur_price:.2f} 跌破 {rules['exit_ma']}MA (${t_ma:.2f})\n"
                f"進場價: ${entry_price:.2f} | 最終淨鎖利(扣0.4%稅費): {net_profit_pct:+.1f}%\n"
                f"👉 獲利落袋：波段動能減弱，請獲利了結！"
            )

        # 3. 時間停損（僅盤後收盤確認持有滿 N 個交易日未達標才觸發，以收盤價出場）
        elif (not is_intraday) and rules['time_stop_days'] > 0 and holding_days >= rules['time_stop_days'] and current_profit_pct < rules['time_stop_pct']:
            exit_triggered = True
            exit_price = cur_price
            net_profit_pct = (((exit_price - entry_price) / entry_price) - FEE_TAX_PCT) * 100.0
            exit_reason = f"⏱️ 【時間停損】持有滿 {holding_days} 天未達標 (淨報酬 {net_profit_pct:+.1f}%)"
            ts_msg = (
                f"⏱️ 【{strategy_id} 時間停損結算】[{tk[:4]}] {nm}\n"
                f"已持有 {holding_days} 個交易日超過極限 ({rules['time_stop_days']}天)，現價 ${cur_price:.2f}\n"
                f"目前淨報酬(扣0.4%稅費) {net_profit_pct:+.1f}% 未達 {rules['time_stop_pct']:.1f}% 門檻"
            )
            print(ts_msg)
            if notify_stop_loss:
                messages.append(ts_msg)

        # 若盤後結算觸發，標註紀錄
        if exit_triggered:
            p['結算狀態'] = '已結算'
            p['出場價'] = round(exit_price, 2)
            p['淨報酬率'] = round(net_profit_pct, 2)
            p['出場原因'] = exit_reason
            p['出場日期'] = today_str
            needs_save = True

    if needs_save:
        save_picks_history(history_data)

    return messages

def generate_portfolio_health_report(intraday_quotes: Optional[dict] = None) -> Tuple[List[dict], str]:
    """
    📊 生成每日持倉 6 大維度深度風控體檢報告：
    1. 持有天數
    2. 累積報酬率
    3. 距離 5% 硬停損緩衝空間
    4. 歷史最高獲利
    5. 歷史最大虧損 (最大回撤)
    6. 移動停利均線距離與監控狀態
    """
    history_data = load_picks_history()
    if not history_data:
        return [], "ℹ️ 目前無任何歷史持倉記錄。"

    active_items = []
    for date_key, picks in history_data.items():
        for p in picks:
            if p.get('結算狀態') == '持有中':
                active_items.append((date_key, p))

    if not active_items:
        return [], "ℹ️ 目前無任何持有中部位 (已全數獲利了結或停損空手)。"

    tickers = list(set([p['完整代號'] for _, p in active_items]))
    batch_hist = {}
    try:
        yf_df = yf.download(tickers, period="35d", threads=True, progress=False)
        for tk in tickers:
            sub = _extract_yf_ticker_df(yf_df, tk)
            if sub is not None and not sub.empty:
                batch_hist[tk] = sub
    except Exception:
        pass

    fallback_db = _load_static_db_cached()
    for tk in tickers:
        if tk not in batch_hist or batch_hist[tk] is None or len(batch_hist[tk]) < 5:
            if tk in fallback_db:
                batch_hist[tk] = fallback_db[tk].tail(40)

    holdings_summary = []
    needs_save = False

    for date_key, p in active_items:
        tk = p['完整代號']
        nm = p.get('名稱', tk)
        entry_price = float(p.get('買進價', 0))
        if entry_price <= 0:
            continue

        strategy_id = parse_strategy_id(p)
        rules = get_strategy_exit_rules(strategy_id)
        df_tk = batch_hist.get(tk)
        if df_tk is None or len(df_tk) < 5:
            continue

        quote = intraday_quotes.get(tk) if intraday_quotes else None
        has_live_quote = bool(quote and quote.get('price', 0) > 0)
        if has_live_quote:
            cur_price = float(quote['price'])
            raw_open = float(quote.get('open', 0.0) or 0.0)
            raw_low = float(quote.get('low', 0.0) or 0.0)
            raw_high = float(quote.get('high', 0.0) or 0.0)
            day_open = raw_open if raw_open > 0 else cur_price
            day_low = raw_low if raw_low > 0 else cur_price
            day_high = raw_high if raw_high > 0 else cur_price
        else:
            cur_price = float(df_tk['Close'].iloc[-1])
            day_open = float(df_tk['Open'].iloc[-1])
            day_low = float(df_tk['Low'].iloc[-1])
            day_high = float(df_tk['High'].iloc[-1])

        # 1. 含今日價均線與真實持有交易日數
        t_ma, holding_days = _calc_holding_ma_and_days(df_tk, rules['exit_ma'], date_key, cur_price, has_live_quote)
        p['持有天數'] = holding_days

        # 2. 累積淨報酬率 (扣除 0.4% 交易稅費，對齊回測淨期望值)
        cum_return_pct = (((cur_price - entry_price) / entry_price) - FEE_TAX_PCT) * 100.0

        # 3. 距離 5% 硬停損緩衝空間
        initial_stop = float(p.get('最新防守線', p.get('初始停損', entry_price * (1.0 - rules['hard_stop_pct']))))
        buffer_to_stop_pct = ((cur_price - initial_stop) / cur_price) * 100.0

        # 4. 歷史最高獲利
        current_max_profit = ((day_high - entry_price) / entry_price) * 100.0
        saved_max_profit = float(p.get('最大帳面獲利', 0.0))
        if current_max_profit > saved_max_profit:
            p['最大帳面獲利'] = round(current_max_profit, 2)
            saved_max_profit = current_max_profit
            needs_save = True

        # 5. 歷史最大虧損 (最大回撤)
        current_max_loss = ((day_low - entry_price) / entry_price) * 100.0
        saved_max_loss = float(p.get('最大帳面虧損', 0.0))
        if current_max_loss < saved_max_loss:
            p['最大帳面虧損'] = round(current_max_loss, 2)
            saved_max_loss = current_max_loss
            needs_save = True

        # 6. 移動停利均線距離與狀態
        is_tp_active = saved_max_profit >= rules['tp_trigger_pct']
        dist_to_ma_pct = ((cur_price - t_ma) / t_ma) * 100.0
        is_ma_broken = is_tp_active and (cur_price < t_ma)

        if not is_tp_active:
            tp_status_str = f"未啟動，需波段達 +{rules['tp_trigger_pct']:.0f}%"
        else:
            if cur_price >= t_ma:
                tp_status_str = f"🔥 【鎖利已啟動】緊逼 {rules['exit_ma']}MA (現距 +{dist_to_ma_pct:.1f}%)"
            else:
                tp_status_str = f"🚨 已跌破均線，建議出場"

        strategy_label = p.get('狀態') or f"【{strategy_id}】"
        days_str = f"{holding_days}/{rules['time_stop_days']} 日" if rules['time_stop_days'] > 0 else f"{holding_days} 日"

        holdings_summary.append({
            'ticker': tk,
            'name': nm,
            'strategy_id': strategy_id,
            'strategy_label': strategy_label,
            'days_str': days_str,
            'entry_price': entry_price,
            'cur_price': cur_price,
            'holding_days': holding_days,
            'cum_return_pct': cum_return_pct,
            'buffer_to_stop_pct': buffer_to_stop_pct,
            'initial_stop': initial_stop,
            'exit_ma': rules['exit_ma'],
            't_ma': t_ma,
            'tp_status_str': tp_status_str,
            'saved_max_profit': saved_max_profit,
            'saved_max_loss': saved_max_loss,
            'is_tp_active': is_tp_active,
            'is_ma_broken': is_ma_broken,
            'dist_to_ma_pct': dist_to_ma_pct
        })

    if not holdings_summary:
        return [], "🛡️ 【即時持倉健檢】目前無有效持有中部位。"

    holdings_summary.sort(key=lambda x: x['cum_return_pct'], reverse=True)
    total_cnt = len(holdings_summary)
    win_cnt = sum(1 for h in holdings_summary if h['cum_return_pct'] > 0)
    loss_cnt = total_cnt - win_cnt
    avg_ret = sum(h['cum_return_pct'] for h in holdings_summary) / total_cnt
    tp_active_cnt = sum(1 for h in holdings_summary if h['is_tp_active'])
    ma_broken_cnt = sum(1 for h in holdings_summary if h['is_ma_broken'])
    best = holdings_summary[0]
    worst = holdings_summary[-1]

    report_lines = [
        f"🛡️ 【即時持倉健檢與統整】目前持有: {total_cnt} 檔 ({win_cnt}賺/{loss_cnt}賠)",
        f"• 平均帳面淨報酬: {avg_ret:+.2f}% (已扣0.4%稅費)",
        f"• 最強/最弱: [{best['ticker'][:4]}] {best['name']} ({best['cum_return_pct']:+.2f}%) / [{worst['ticker'][:4]}] {worst['name']} ({worst['cum_return_pct']:+.2f}%)",
        f"• 移動停利啟動: {tp_active_cnt} 檔 (🚨 跌破均線 {ma_broken_cnt} 檔)",
        "────────────────────"
    ]

    for rank, h in enumerate(holdings_summary, 1):
        tp_badge = " 🚨跌破鎖利線" if h['is_ma_broken'] else (" 🔥鎖利中" if h['is_tp_active'] else "")
        report_lines.append(
            f"📌 #{rank} [{h['ticker'][:4]}] {h['name']}{tp_badge} | {h['strategy_label']} · 持有 {h['days_str']}\n"
            f"• 成本 ${h['entry_price']:.2f} ➔ 現價 ${h['cur_price']:.2f} | 淨報酬: {h['cum_return_pct']:+.2f}%\n"
            f"• 出場防線: 停損價 ${h['initial_stop']:.2f} | 鎖利線 {h['exit_ma']}MA ${h['t_ma']:.2f} ({h['tp_status_str']})\n"
            f"────────────────────"
        )

    report_lines.append("════════════════════")
    if needs_save:
        save_picks_history(history_data)

    return holdings_summary, "\n".join(report_lines)


def check_preclose_exit_warnings(quotes: Dict[str, dict], local_db: Optional[dict] = None) -> List[str]:
    """
    13:20 尾盤前純唯讀預警：檢查持有中部位是否於 13:20 即時價觸發「移動停利跌破均線」或「時間停損」，
    讓使用者能在 13:30 收盤前掛單出場（不修改 picks_history.json，正式結算仍由 13:40 執行）。
    """
    from config import STATIC_DB_FILE
    import pickle

    history_data = load_picks_history()
    if not history_data or not quotes:
        return []

    today_str = datetime.date.today().strftime("%Y-%m-%d")
    active_items = [
        (dt, p) for dt, picks in history_data.items()
        for p in picks if p.get('結算狀態') == '持有中' and dt < today_str
    ]
    if not active_items:
        return []

    if local_db is None and os.path.exists(STATIC_DB_FILE):
        try:
            with open(STATIC_DB_FILE, 'rb') as f:
                local_db = pickle.load(f)
        except Exception:
            local_db = {}

    warnings: List[str] = []
    for dt, p in active_items:
        tk = p.get('完整代號', '')
        nm = p.get('名稱', tk)
        entry_price = float(p.get('買進價', 0))
        q = quotes.get(tk)
        if not q or q.get('price', 0) <= 0 or entry_price <= 0:
            continue

        cur_price = float(q['price'])
        day_high = max(float(q.get('high', cur_price) or cur_price), cur_price)
        strategy_id = parse_strategy_id(p)
        rules = get_strategy_exit_rules(strategy_id)
        df_tk = (local_db or {}).get(tk)
        if df_tk is None or len(df_tk) < 5:
            continue
        t_ma, holding_days = _calc_holding_ma_and_days(df_tk, rules['exit_ma'], dt, cur_price, has_live_quote=True)

        net_ret = (((cur_price - entry_price) / entry_price) - FEE_TAX_PCT) * 100.0
        raw_gain_pct = ((cur_price - entry_price) / entry_price) * 100.0
        max_profit = max(float(p.get('最大帳面獲利', 0.0)), ((day_high - entry_price) / entry_price) * 100.0)

        if max_profit >= rules['tp_trigger_pct'] and t_ma > 0 and cur_price < t_ma:
            warnings.append(
                f"🔔 【13:20 尾盤鎖利出場預警】[{tk[:4]}] {nm} ({strategy_id})\n"
                f"• 現價 ${cur_price:.2f} 已跌破 {rules['exit_ma']}MA (${t_ma:.2f})｜預估淨報酬 {net_ret:+.2f}%\n"
                f"👉 請評估於 13:30 收盤前掛單賣出鎖利（13:40 正式結算）"
            )
        elif rules['time_stop_days'] > 0 and holding_days >= rules['time_stop_days'] and raw_gain_pct < rules['time_stop_pct']:
            warnings.append(
                f"⏰ 【13:20 時間停損預警】[{tk[:4]}] {nm} ({strategy_id})\n"
                f"• 已持有 {holding_days}/{rules['time_stop_days']} 日｜現價 ${cur_price:.2f} 預估淨報酬 {net_ret:+.2f}%\n"
                f"👉 未達 +{rules['time_stop_pct']:.0f}% 動能門檻，請評估於 13:30 前換股出場"
            )

    return warnings


def _classify_trade_bucket(p: dict) -> str:
    """方案 A 分類：若同時觸發多策略歸為 '多重共振'，否則歸為單一策略 S1~S4"""
    status = str(p.get('狀態', ''))
    if '共振' in status or '+' in status or len(p.get('strategies', [])) > 1:
        return '多重共振'
    sid = parse_strategy_id(p)
    return sid if sid in ('S1', 'S2', 'S3', 'S4') else 'S1'


def _calc_0050_method_b(df_m: Optional[pd.DataFrame], settled: List[dict], start_date_str: str) -> Tuple[Optional[float], Optional[Tuple[float, float, float, str]]]:
    """
    方法 B：計算每筆交易同進同出 0050.TW 的平均單筆淨報酬（同扣 0.4% 稅費），
    並回傳同期區間 0050 買進持有漲跌幅作為背景參考。
    """
    if df_m is None or len(df_m) < 2:
        return None, None
    try:
        last_db_dt = df_m.index[-1]
        bm_rets = []
        for t in settled:
            b_ts = pd.Timestamp(t['buy_date'])
            e_ts = pd.Timestamp(t['exit_date'])
            if e_ts > last_db_dt or b_ts > last_db_dt:
                continue
            b_idx = int(df_m.index.searchsorted(b_ts))
            e_idx = int(df_m.index.searchsorted(e_ts, side='right')) - 1
            if 0 <= b_idx <= e_idx < len(df_m):
                b_c = float(df_m['Close'].iloc[b_idx])
                e_c = float(df_m['Close'].iloc[e_idx])
                if b_c > 0:
                    bm_rets.append((((e_c - b_c) / b_c) - FEE_TAX_PCT) * 100.0)

        avg_bm = (sum(bm_rets) / len(bm_rets)) if bm_rets else None

        sub = df_m[df_m.index >= pd.Timestamp(start_date_str)]
        period_bm = None
        if len(sub) > 0:
            s_c = float(sub['Close'].iloc[0])
            e_c = float(sub['Close'].iloc[-1])
            end_dt = sub.index[-1].strftime("%Y-%m-%d")
            if s_c > 0:
                period_bm = (s_c, e_c, ((e_c - s_c) / s_c) * 100.0, end_dt)

        return avg_bm, period_bm
    except Exception:
        return None, None


def _format_active_one_liner(active_items: List[dict], db: Optional[dict]) -> str:
    """產出精簡的一行持倉摘要，供 /stats 總覽顯示"""
    if not active_items:
        return ""
    parts = []
    for p in active_items[:3]:
        tk = p.get('完整代號', '')
        code = tk[:4] if tk else p.get('名稱', '?')
        entry_p = float(p.get('買進價', 0))
        ret_str = ""
        if db and tk in db and db[tk] is not None and len(db[tk]) > 0 and entry_p > 0:
            cur_p = float(db[tk]['Close'].iloc[-1])
            net_ret = (((cur_p - entry_p) / entry_p) - FEE_TAX_PCT) * 100.0
            ret_str = f" {net_ret:+.1f}%"
        parts.append(f"{code}{ret_str}")
    extra = f" 等共{len(active_items)}檔" if len(active_items) > 3 else ""
    return f"• 目前持倉摘要: {', '.join(parts)}{extra} (詳情輸入 /status)"


def generate_performance_stats(compact: bool = False) -> str:
    """
    統計 picks_history.json 實盤績效（已扣 0.4% 稅費），採方法 B 同期單筆 0050 對比、
    方案 A 分策略拆解，並附帶一行即時持倉摘要
    """
    from config import STATIC_DB_FILE, MARKET_TICKER
    import pickle

    history_data = load_picks_history()
    if not history_data:
        return "ℹ️ 目前 picks_history.json 尚無任何交易紀錄。"

    settled = []
    active_items = []
    all_dates = sorted(history_data.keys())

    for dt in all_dates:
        for p in history_data[dt]:
            if p.get('結算狀態') == '已結算':
                entry_p = float(p.get('買進價', 0))
                exit_p = float(p.get('出場價', 0))
                if '淨報酬率' in p and p['淨報酬率'] is not None:
                    net_ret = float(p['淨報酬率'])
                elif entry_p > 0 and exit_p > 0:
                    net_ret = (((exit_p - entry_p) / entry_p) - FEE_TAX_PCT) * 100.0
                else:
                    net_ret = 0.0
                settled.append({
                    'buy_date': dt,
                    'exit_date': p.get('出場日期', '-'),
                    'ticker': p.get('完整代號', ''),
                    'name': p.get('名稱', ''),
                    'bucket': _classify_trade_bucket(p),
                    'entry_price': entry_p,
                    'exit_price': exit_p,
                    'net_ret': net_ret,
                    'days': int(p.get('持有天數', 0)),
                    'reason': p.get('出場原因', '')
                })
            else:
                active_items.append(p)

    db = None
    if os.path.exists(STATIC_DB_FILE):
        try:
            with open(STATIC_DB_FILE, 'rb') as f:
                db = pickle.load(f)
        except Exception:
            db = None

    active_cnt = len(active_items)
    active_line = _format_active_one_liner(active_items, db)

    if not settled:
        msg = f"📊 【實盤績效統計】目前尚無已結算交易（持有中：{active_cnt} 筆）。"
        return f"{msg}\n{active_line}" if active_line else msg

    rets = [t['net_ret'] for t in settled]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    n_tot = len(rets)
    wr = len(wins) / n_tot * 100.0
    ev = sum(rets) / n_tot
    tot_ret = sum(rets)
    avg_w = (sum(wins) / len(wins)) if wins else 0.0
    avg_l = (sum(losses) / len(losses)) if losses else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) < 0 else (99.0 if wins else 0.0)
    avg_days = sum(t['days'] for t in settled) / n_tot

    # 方法 B：同期單筆 0050.TW 基準對比 + 區間 0050 背景參考
    df_m = db.get(MARKET_TICKER) if db else None
    avg_bm, period_bm = _calc_0050_method_b(df_m, settled, all_dates[0])
    bm_lines = []
    if avg_bm is not None:
        single_alpha = ev - avg_bm
        bm_lines.append(f"• 同期單筆 0050 平均: {avg_bm:+.2f}% (同扣0.4%稅費) | 單筆 Alpha: {single_alpha:+.2f}%")
    else:
        bm_lines.append("• 同期單筆 0050 平均: 暫無對齊資料")

    if period_bm:
        s_c, e_c, mkt_ret, end_dt = period_bm
        bm_lines.append(f"• 同期區間 0050 參考 ({all_dates[0]}~{end_dt}): {mkt_ret:+.2f}% (${s_c:.2f}➔${e_c:.2f})")

    lines = [
        f"📊 【實盤績效總覽】({all_dates[0]} 起，已扣 0.4% 稅費)",
        "────────────────────",
        f"• 已結算: {n_tot} 筆 (持有中 {active_cnt} 筆) | 勝率: {wr:.1f}% ({len(wins)}勝{len(losses)}敗)",
        f"• 單筆淨期望值 (EV): {ev:+.2f}% | 累積單利加總: {tot_ret:+.2f}%",
        f"• 平均獲利: {avg_w:+.2f}% | 平均虧損: {avg_l:+.2f}% | PF: {pf:.2f}",
        f"• 平均持有: {avg_days:.1f} 交易日 | 單筆極值: {max(rets):+.2f}% / {min(rets):+.2f}%",
        *bm_lines,
    ]
    if active_line:
        lines.append(active_line)

    lines.append("")
    lines.append("🎯 【分策略表現 (方案 A：共振獨立分類)】")

    for b in ('S1', 'S2', 'S3', 'S4', '多重共振'):
        b_rets = [t['net_ret'] for t in settled if t['bucket'] == b]
        if not b_rets:
            continue
        b_wins = sum(1 for r in b_rets if r > 0)
        b_wr = b_wins / len(b_rets) * 100.0
        b_ev = sum(b_rets) / len(b_rets)
        lines.append(f"• {b:<5}: {len(b_rets)} 筆 | 勝率 {b_wr:5.1f}% | EV {b_ev:+.2f}% | 累積 {sum(b_rets):+.2f}%")

    if not compact:
        lines.append("")
        lines.append("📝 【近期已結算明細 (最近 5 筆)】")
        for t in settled[-5:][::-1]:
            lines.append(
                f"• {t['buy_date']}➔{t['exit_date']} [{t['ticker'][:4]}] {t['name']} ({t['bucket']}) | "
                f"${t['entry_price']:.2f}➔${t['exit_price']:.2f} | 淨 {t['net_ret']:+.2f}% | {t['days']}日"
            )

    lines.append("════════════════════")
    return "\n".join(lines)

def add_new_picks_to_history(date_str: str, picks_list: List[dict]):
    """將今日盤前/盤中精選標的寫入歷史記錄檔"""
    history_data = load_picks_history()
    if date_str not in history_data:
        history_data[date_str] = []

    existing_codes = set([p['完整代號'] for p in history_data[date_str]])
    for item in picks_list:
        if item['完整代號'] not in existing_codes:
            history_data[date_str].append(item)

    save_picks_history(history_data)
