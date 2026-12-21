#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
🔍 個股多維度深度診斷模組 (Stock Multi-Dimensional Diagnostic Engine)
=============================================================================
功能：
  1. 任意台股代號/名稱智能解析 (支援 2330, 2330.TW, 台積電)
  2. S1~S4 四大策略型態獨立深度掃描：
     - S1 回後買上漲：多頭底底高、回檔波數、離 5MA 距離、回檔量縮幅度、前低支撐
     - S2 創高突破：歷史/近60日前高位置、距離突破空間、突破量能比、籌碼壁
     - S3 達瓦斯箱體：當前箱頂/箱底、處於箱體位置百分比、箱高空間、突破蓄勢度
     - S4 母子線壓縮：母K區間、處於母K相對位置(上半部蓄勢/下半部轉弱)、壓縮天數
  3. 進階技術指標計算：KD (9,3,3)、RSI (14)、MACD (12,26,9)、布林通道 (%B)
  4. 輕量基本面數據：EPS、本益比 (PE)、月營收 YoY
  5. 智慧狀態分類：
     - 具備型態 (Primary + Secondary) -> 繪製關鍵價位圖並出具深度診斷
     - 接近型態 (蓄勢中) -> 明確告知距離買點還差什麼具體條件
     - 完全不符 (空頭/弱勢整理) -> 說明目前狀態，條列後續觀察等待條件
=============================================================================
"""

import os
import json
import pickle
import datetime
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import yfinance as yf

from config import (
    STATIC_DB_FILE,
    S1_CONFIG,
    S2_CONFIG,
    S3_CONFIG,
    S4_CONFIG
)
from strategies.base import (
    calculate_base_indicators,
    extract_atr_zigzag_points,
    calc_twse_limit_up
)
from strategies.s1_pullback import check_s1_signal
from strategies.s2_breakout import check_s2_signal
from strategies.s3_box import check_s3_signal
from strategies.s4_master_candle import check_s4_signal
from core.screener import fetch_stock_names

# =============================================================================
# 1. 個股代號與名稱解析
# =============================================================================

def resolve_ticker(query: str) -> Tuple[Optional[str], Optional[str]]:
    """
    智能解析使用者輸入的股票代號或名稱：
    - '2330' -> ('2330.TW', '台積電')
    - '台積電' -> ('2330.TW', '台積電')
    - '2618.TW' -> ('2618.TW', '長榮航')
    - '1259' -> ('1259.TWO', '安心')
    """
    query = query.strip().upper()
    stock_names = dict(fetch_stock_names() or {})

    # 補充本地歷史快取與今日訊號中的股票中文名稱（避免雲端上櫃 OpenAPI 失敗時漏掉 .TWO）
    for fn in ['data/picks_history.json', 'data/today_watchlist.json']:
        if os.path.exists(fn):
            try:
                with open(fn, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    for k, v in data.items():
                        if isinstance(v, list):
                            for item in v:
                                if '完整代號' in item and '名稱' in item and item['完整代號'] not in stock_names:
                                    stock_names[item['完整代號']] = item['名稱']
                        elif isinstance(v, dict):
                            if 'name' in v and k not in stock_names:
                                stock_names[k] = v['name']
            except Exception:
                pass
    if os.path.exists('data/today_close_signals.json'):
        try:
            with open('data/today_close_signals.json', 'r', encoding='utf-8') as f:
                cs = json.load(f)
            for slot in ('scan_1320', 'confirm_1332'):
                for grp in ('non_limit_up', 'limit_up'):
                    for item in cs.get(slot, {}).get(grp, []):
                        tk_i, nm_i = item.get('ticker'), item.get('name')
                        if tk_i and nm_i and tk_i not in stock_names:
                            stock_names[tk_i] = nm_i
        except Exception:
            pass
    # 內建台股核心權值股快取
    top_stocks = {
        '2330.TW': '台積電', '2317.TW': '鴻海', '2454.TW': '聯發科', '2308.TW': '台達電',
        '2382.TW': '廣達', '2603.TW': '長榮', '2609.TW': '陽明', '2615.TW': '萬海',
        '2618.TW': '長榮航', '2610.TW': '華航', '1477.TW': '聚陽', '1476.TW': '儒鴻',
        '3008.TW': '大立光', '2412.TW': '中華電', '2881.TW': '富邦金', '2882.TW': '國泰金'
    }
    for k, v in top_stocks.items():
        if k not in stock_names:
            stock_names[k] = v

    # 1. 直接命中代號
    if query in stock_names:
        return query, stock_names[query]

    # 2. 只有純數字代號
    if query.isdigit():
        for candidate in [f"{query}.TW", f"{query}.TWO"]:
            if candidate in stock_names:
                return candidate, stock_names[candidate]

    # 3. 中文名稱精準比對 (優先完全相等)
    for tk, name in stock_names.items():
        if query == name:
            return tk, name

    # 4. 中文名稱模糊比對 (次之包含)
    for tk, name in stock_names.items():
        if query in name or name in query:
            return tk, name

    # 4. 若不在官方快取中，嘗試從靜態資料庫尋找
    if os.path.exists(STATIC_DB_FILE):
        try:
            with open(STATIC_DB_FILE, 'rb') as f:
                db = pickle.load(f)
            if query in db:
                return query, stock_names.get(query, query)
            if query.isdigit():
                for candidate in [f"{query}.TW", f"{query}.TWO"]:
                    if candidate in db:
                        return candidate, stock_names.get(candidate, candidate)
        except Exception:
            pass

    # 預設回退
    if query.isdigit():
        return f"{query}.TW", query
    return query, query


# =============================================================================
# 2. 歷史 K 棒資料獲取與指標計算
# =============================================================================

def get_stock_data(ticker: str, min_bars: int = 60) -> Optional[pd.DataFrame]:
    """
    獲取個股 K 棒資料：
    1. 優先嘗試線上下載最新日 K (含今日最新數據)
    2. 若離線或下載失敗，回退至本地靜態資料庫
    3. 若最新一根 K 棒非今日且處於開盤/收盤後，自動融合證交所 MIS 即時/收盤報價生成今日 K 棒
    """
    df = None

    # 1. 優先連線下載最新 K 棒
    try:
        online_df = yf.download(ticker, period="1y", interval="1d", progress=False, timeout=5)
        if online_df is not None and len(online_df) >= min_bars:
            if isinstance(online_df.columns, pd.MultiIndex):
                online_df = online_df.xs(ticker, level=1, axis=1)
            df = online_df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    except Exception:
        pass

    # 2. 離線回退本地靜態 DB
    if df is None or len(df) < min_bars:
        if os.path.exists(STATIC_DB_FILE):
            try:
                with open(STATIC_DB_FILE, 'rb') as f:
                    db = pickle.load(f)
                if ticker in db:
                    df = db[ticker].copy()
            except Exception:
                pass

    if df is None or len(df) < min_bars:
        return None

    # 3. 確保今日 K 棒融合 (若最新日期小於今日，嘗試補充證交所即時/今日收盤報價)
    try:
        today_date = datetime.date.today()
        last_date = df.index[-1].date() if hasattr(df.index[-1], 'date') else df.index[-1]
        if last_date < today_date:
            # 優先嘗試 TWSE MIS 即時/收盤報價
            from core.intraday_sniper import fetch_twse_mis_quotes
            quotes = fetch_twse_mis_quotes([ticker])
            q = quotes.get(ticker)
            if q and q.get('price', 0) > 0:
                p = float(q['price'])
                o = float(q.get('open', p))
                h = float(q.get('high', max(p, o)))
                l = float(q.get('low', min(p, o)))
                v = float(q.get('volume', 0)) * 1000.0
                today_row = pd.DataFrame([{
                    'Open': o, 'High': h, 'Low': l, 'Close': p, 'Volume': v
                }], index=[pd.Timestamp(today_date)])
                df = pd.concat([df, today_row])
    except Exception:
        pass

    return df


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """計算基礎與進階技術指標 (MA, ATR, KD, RSI, MACD, Bollinger Bands)"""
    df = calculate_base_indicators(df)

    # 1. KD (9, 3, 3)
    low_9 = df['Low'].rolling(window=9).min()
    high_9 = df['High'].rolling(window=9).max()
    rsv = ((df['Close'] - low_9) / (high_9 - low_9 + 1e-9)) * 100
    rsv = rsv.fillna(50)

    k_list, d_list = [], []
    curr_k, curr_d = 50.0, 50.0
    for r in rsv:
        curr_k = (2/3) * curr_k + (1/3) * r
        curr_d = (2/3) * curr_d + (1/3) * curr_k
        k_list.append(curr_k)
        d_list.append(curr_d)

    df['K'] = k_list
    df['D'] = d_list

    # 2. RSI (14)
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=14, min_periods=14).mean()
    avg_loss = loss.rolling(window=14, min_periods=14).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df['RSI'] = 100 - (100 / (1 + rs))
    df['RSI'] = df['RSI'].fillna(50)

    # 3. MACD (12, 26, 9)
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['DIF'] = ema12 - ema26
    df['MACD'] = df['DIF'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = (df['DIF'] - df['MACD']) * 2

    # 4. Bollinger Bands (20, 2)
    bb_mid = df['MA20']
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = bb_mid + (bb_std * 2)
    df['BB_Lower'] = bb_mid - (bb_std * 2)
    df['BB_PctB'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'] + 1e-9)

    return df


# =============================================================================
# 3. 輕量基本面數據抓取
# =============================================================================

def get_basic_fundamentals(ticker: str) -> Dict[str, Any]:
    """獲取個股基本面摘要 (EPS, PE, 營收年增率等)"""
    fundamentals = {
        'eps': None,
        'pe_ratio': None,
        'pb_ratio': None,
        'revenue_yoy': None,
        'dividend_yield': None
    }
    try:
        t = yf.Ticker(ticker)
        info = t.info
        if info:
            fundamentals['eps'] = info.get('trailingEps') or info.get('forwardEps')
            fundamentals['pe_ratio'] = info.get('trailingPE') or info.get('forwardPE')
            fundamentals['pb_ratio'] = info.get('priceToBook')
            fundamentals['dividend_yield'] = info.get('dividendYield')
            fundamentals['revenue_yoy'] = info.get('revenueGrowth')
    except Exception:
        pass
    return fundamentals


# =============================================================================
# 4. 四大策略型態獨立深度評估
# =============================================================================

def extract_diagnostic_zigzag(
    df: pd.DataFrame,
    atr_multiplier: float = 1.2
) -> List[Tuple[str, float, int]]:
    """
    診斷繪圖專用 ATR ZigZag 轉折點探測器：
    - 保留左側 2 根 K 棒結構確認
    - 移除右側必須有 2 根 K 棒的確認限制（允許最近轉折點出現於最新 K 棒附近）
    - 保證轉折線一路延伸畫到最新一根 K 棒
    回傳: [('H' or 'L' or 'END', 價格, bar_index), ...]
    """
    n_bars = len(df)
    if n_bars < 5:
        return []

    hist_high = df['High'].values
    hist_low = df['Low'].values
    hist_close = df['Close'].values
    hist_open = df['Open'].values
    atr_vals = df['ATR'].values if 'ATR' in df.columns else np.full(n_bars, float(hist_close[-1]) * 0.02)

    raw_pivots = []
    left_bars = 2
    for i in range(left_bars, n_bars):
        right_end = min(n_bars, i + 3)  # 右側最多看 2 根，不足 2 根時看到最新 K 棒即可
        high_i = float(hist_high[i])
        low_i = float(hist_low[i])
        is_pivot_high = (high_i == float(hist_high[i - left_bars : right_end].max()))
        is_pivot_low = (low_i == float(hist_low[i - left_bars : right_end].min()))

        if is_pivot_high and is_pivot_low:
            if float(hist_close[i]) >= float(hist_open[i]):
                raw_pivots.append(('H', high_i, i))
            else:
                raw_pivots.append(('L', low_i, i))
        else:
            if is_pivot_high:
                raw_pivots.append(('H', high_i, i))
            if is_pivot_low:
                raw_pivots.append(('L', low_i, i))

    if not raw_pivots:
        return [('END', float(hist_close[-1]), n_bars - 1)]

    filtered_points = [raw_pivots[0]]
    for p in raw_pivots[1:]:
        last_type, last_price, last_idx = filtered_points[-1]
        curr_type, curr_price, curr_idx = p
        atr_val = float(atr_vals[curr_idx]) if not np.isnan(atr_vals[curr_idx]) else curr_price * 0.02
        min_swing = atr_val * atr_multiplier
        if curr_type == last_type:
            if (curr_type == 'H' and curr_price >= last_price) or (curr_type == 'L' and curr_price <= last_price):
                filtered_points[-1] = p
        else:
            # 最後 3 根內的近期轉折免除嚴格振幅門檻，讓最近轉折能即時呈現
            if abs(curr_price - last_price) >= min_swing or curr_idx >= n_bars - 3:
                filtered_points.append(p)

    # 確保轉折線一路畫到最新一根 K 棒
    last_idx = filtered_points[-1][2]
    if last_idx < n_bars - 1:
        last_type = filtered_points[-1][0]
        tail_high_idx = last_idx + 1 + int(np.argmax(hist_high[last_idx + 1:]))
        tail_low_idx = last_idx + 1 + int(np.argmin(hist_low[last_idx + 1:]))

        if last_type == 'H':
            if tail_low_idx < n_bars - 1:
                filtered_points.append(('L', float(hist_low[tail_low_idx]), tail_low_idx))
                filtered_points.append(('END', float(hist_close[-1]), n_bars - 1))
            else:
                filtered_points.append(('L', float(hist_low[-1]), n_bars - 1))
        else:
            if tail_high_idx < n_bars - 1:
                filtered_points.append(('H', float(hist_high[tail_high_idx]), tail_high_idx))
                filtered_points.append(('END', float(hist_close[-1]), n_bars - 1))
            else:
                filtered_points.append(('H', float(hist_high[-1]), n_bars - 1))

    return filtered_points


def evaluate_s1_pullback(df: pd.DataFrame) -> Dict[str, Any]:
    """
    S1 回後買上漲 深度評估：
    - 均線多頭結構 (Close > 60MA 或 60MA 上揚)
    - ZigZag 波段底底高、頭頭高 (畫到最新 K 棒，最近轉折不需右側 2 根確認)
    - 離 5MA 距離
    - 回檔量縮比例 (成交量 vs 20MA均量)
    - 前低支撐價位與停損 (對齊回測公式)
    """
    today = df.iloc[-1]
    c_p = float(today['Close'])
    ma5 = float(today['MA5'])
    ma20 = float(today['MA20'])
    ma60 = float(today['MA60'])
    atr = float(today['ATR']) if 'ATR' in today and not np.isnan(today['ATR']) else c_p * 0.02
    vol = float(today['Volume'])
    vol_ma20 = float(today['Vol_MA20']) if 'Vol_MA20' in today and today['Vol_MA20'] > 0 else 1.0

    # 1. 均線趨勢結構
    ma60_up = ma60 >= df['MA60'].iloc[-5] if len(df) >= 5 else True
    is_bullish_ma = c_p > ma60 and ma20 > ma60 and ma60_up

    # 2. ZigZag 結構分析 (診斷專用，畫到最新 K 棒)
    pivots = extract_diagnostic_zigzag(df, atr_multiplier=1.2)
    low_pivots = [p for p in pivots if p[0] == 'L']
    high_pivots = [p for p in pivots if p[0] == 'H']

    has_higher_lows = False
    prior_low = ma20 * 0.95
    if len(low_pivots) >= 2:
        has_higher_lows = low_pivots[-1][1] > low_pivots[-2][1]
        prior_low = low_pivots[-1][1]
    elif len(low_pivots) == 1:
        prior_low = low_pivots[-1][1]

    # 3. 離 5MA 距離
    dist_ma5_pct = ((c_p - ma5) / ma5) * 100.0
    above_ma5 = c_p >= ma5

    # 4. 回檔波段高點與拉回幅度
    recent_high = float(df['High'].tail(20).max())
    pullback_pct = ((recent_high - c_p) / recent_high) * 100.0

    # 5. 量縮程度 (今日量 vs 20MA)
    vol_ratio = vol / (vol_ma20 + 1e-9)
    is_volume_dry = vol_ratio < 0.9

    # 判定型態符合度：買點 100% 依循回測對齊之 check_s1_signal
    # S1 回檔期間收盤不得跌破 20MA；一旦收破月線即喪失本輪 S1 資格，須待重新創高再拉回
    above_ma20 = c_p >= ma20
    sig = check_s1_signal(calculate_base_indicators(df))
    is_pattern = is_bullish_ma and above_ma20 and has_higher_lows and (0.5 <= pullback_pct <= 12.0)
    is_buy_point = sig is not None
    is_close = (not is_buy_point) and is_pattern

    if is_buy_point:
        status_text = f"🟢 符合買點：{sig.reason}"
    elif is_close and not above_ma5:
        status_text = f"🟡 蓄勢觀察中：具備底底高多頭結構，目前回檔拉回 {pullback_pct:.1f}%，等待放量突破轉強站上 5MA (${ma5:.2f}) 與前高確認。"
    elif is_close:
        status_text = f"🟡 蓄勢觀察中：已初步站上 5MA (${ma5:.2f})，但尚未達到回測點火條件（需量增且實體紅K突破昨高），持續觀察。"
    elif is_bullish_ma and not above_ma20:
        status_text = f"⚪ 已破月線：收盤已跌破 20MA (${ma20:.2f})，不符合 S1 回檔不破月線原則，須待重新創高後再拉回。"
    elif is_bullish_ma and not has_higher_lows:
        status_text = f"⚪ 結構偏多：站上 60MA，但近期尚未打出明確次低點（底底高），建議等待拉回守住前低 ${prior_low:.2f}。"
    else:
        status_text = "🔴 不符合：現價低於 60MA 或趨勢偏空，無多頭回檔買點結構。"

    maturity_score = 0.0
    if is_buy_point:
        maturity_score = 100.0 + (2.5 - abs(dist_ma5_pct)) * 5.0
    elif is_close:
        maturity_score = 60.0 + max(0.0, 10.0 - pullback_pct) * 2.0
    elif is_bullish_ma and above_ma20:
        maturity_score = 25.0
    elif is_bullish_ma:
        maturity_score = 15.0

    # 停損公式對齊回測：若為今日買點直接使用 StrategySignal.stop_loss
    if sig is not None:
        stop_loss = sig.stop_loss
    else:
        stop_loss = round(max(c_p * (1.0 - S1_CONFIG['HARD_STOP_PCT']), prior_low - atr * S1_CONFIG['ATR_STOP_MULT']), 2)

    return {
        'strategy_id': 'S1',
        'strategy_name': 'S1 回後買上漲',
        'maturity_score': maturity_score,
        'is_match': is_buy_point,
        'is_close': is_close,
        'status_text': status_text,
        'c_p': c_p,
        'ma5': ma5,
        'dist_ma5_pct': dist_ma5_pct,
        'pullback_pct': pullback_pct,
        'prior_low': prior_low,
        'vol_ratio': vol_ratio,
        'is_volume_dry': is_volume_dry,
        'stop_loss': stop_loss,
        'zigzag_pivots': pivots,
        'last_2_highs': high_pivots[-2:],
        'last_2_lows': low_pivots[-2:]
    }


def evaluate_s2_breakout(df: pd.DataFrame) -> Dict[str, Any]:
    """
    S2 創高突破 深度評估：
    - 近 60 日前高位置與上方最近前高水平線
    - 頸線與回檔曲線計算 (自動辨識碗形 / W型 / V型)
    - 停損公式對齊回測：max(進場價 * 95%, 頸線 - 1 * ATR)
    """
    today = df.iloc[-1]
    c_p = float(today['Close'])
    atr = float(today['ATR']) if 'ATR' in today and not np.isnan(today['ATR']) else c_p * 0.02
    vol = float(today['Volume'])
    vol_ma20 = float(today['Vol_MA20']) if 'Vol_MA20' in today and today['Vol_MA20'] > 0 else 1.0

    # 1. 近 N 日前高 (對齊 S2_CONFIG['LOOKBACK_DAYS'] 與 MIN_CONSOLIDATION，避免把昨天高點當成大底起點)
    lookback = min(S2_CONFIG['LOOKBACK_DAYS'], len(df) - 1)
    min_consol = min(S2_CONFIG.get('MIN_CONSOLIDATION', 5), max(1, lookback - 1))
    window_df = df.iloc[-(lookback + 1):-min_consol] if lookback > min_consol else df.iloc[:-1]
    prior_high = float(window_df['High'].max()) if len(window_df) > 0 else c_p
    prior_high_idx = int(np.argmax(window_df['High'].values)) + max(0, len(df) - 1 - lookback) if len(window_df) > 0 else 0

    # 2. 找出近 N 日內上方「最近且尚未被突破（含今日盤中）」的轉折前高
    pivots = extract_diagnostic_zigzag(df, atr_multiplier=1.2)
    win_start_idx = max(0, len(df) - 1 - lookback)
    highs_above = [p for p in pivots if p[0] == 'H' and win_start_idx <= p[2] < len(df) - 1 and p[1] > c_p]
    unbroken_highs = [
        p for p in highs_above
        if (p[2] + 1 >= len(df)) or (float(df['High'].iloc[p[2] + 1:].max()) <= p[1] + 1e-6)
    ]
    if unbroken_highs:
        nearest_high_above_p = max(unbroken_highs, key=lambda p: p[2])
        nearest_high_above = float(nearest_high_above_p[1])
        nearest_high_above_idx = int(nearest_high_above_p[2])
        # 若同區間 (30 個交易日內) 有誤差在 NECK_ZONE_PCT (3%) 內的未突破前高，對齊 S2 頸線區間合併並取最高點與較早起點
        zone_lower = 1.0 - S2_CONFIG['NECK_ZONE_PCT']
        zone_upper = 1.0 + S2_CONFIG['NECK_ZONE_PCT']
        zone_pts = [nearest_high_above_p]
        for p in reversed([u for u in unbroken_highs if u[2] < nearest_high_above_idx and (nearest_high_above_idx - u[2]) <= 30]):
            if (nearest_high_above * zone_lower) <= p[1] <= (nearest_high_above * zone_upper):
                zone_pts.append(p)
        if len(zone_pts) > 1:
            nearest_high_above_idx = int(min(p[2] for p in zone_pts))
            nearest_high_above = float(max(p[1] for p in zone_pts))
    else:
        nearest_high_above = prior_high
        nearest_high_above_idx = prior_high_idx

    # 3. 計算頸線與回檔連結線 (從前高到最新 K 棒)
    # 找出前高之後的轉折點
    sub_pivots = [p for p in pivots if p[2] > prior_high_idx]
    s2_curve_points = [(prior_high_idx, prior_high)]
    for p in sub_pivots:
        s2_curve_points.append((p[2], p[1]))
    if s2_curve_points[-1][0] < len(df) - 1:
        s2_curve_points.append((len(df) - 1, c_p))

    # 判斷回檔低點與頸線
    after_high_df = df.iloc[prior_high_idx:]
    neckline_low = float(after_high_df['Low'].min()) if len(after_high_df) > 0 else c_p
    low_pivots_after = [p for p in sub_pivots if p[0] == 'L']
    high_pivots_after = [p for p in sub_pivots if p[0] == 'H' and p[2] < len(df) - 1]

    # 若為 W 底結構 (前高之後有 >=2 個低點且中間有反彈高點)，頸線可取中間反彈高點；否則頸線即突破前高
    if len(low_pivots_after) >= 2 and len(high_pivots_after) >= 1:
        s2_curve_shape = 'W'
        neckline = float(max(p[1] for p in high_pivots_after))
    else:
        pullback_span = (len(df) - 1) - prior_high_idx
        if pullback_span > 12:
            s2_curve_shape = 'bowl'
        else:
            s2_curve_shape = 'V'
        neckline = prior_high

    dist_to_high_pct = ((c_p - prior_high) / prior_high) * 100.0
    vol_ratio = vol / (vol_ma20 + 1e-9)

    sig = check_s2_signal(calculate_base_indicators(df))
    ma60_val = float(df['MA60'].iloc[-1]) if ('MA60' in df.columns and pd.notna(df['MA60'].iloc[-1])) else c_p
    above_ma60 = c_p >= ma60_val
    near_ma60_limitup = (c_p * 1.10) >= ma60_val
    is_match = sig is not None
    is_breakout = c_p >= prior_high
    is_volume_fueled = vol_ratio >= 1.3
    is_close_to_high = (-10.0 <= dist_to_high_pct < 0.0)
    is_close = (not is_match) and above_ma60 and (is_close_to_high or is_breakout)

    if is_match:
        status_text = f"🟢 符合買點：{sig.reason}"
    elif not above_ma60 and near_ma60_limitup and (is_close_to_high or is_breakout):
        status_text = f"🟡 低於季線待站上：現價暫低於 60MA (${ma60_val:.2f})，距離前高 ${prior_high:.2f} {abs(dist_to_high_pct):.1f}%，須強攻站上季線才算有效買點。"
    elif not above_ma60:
        status_text = f"🔴 跌破季線：現價低於 60MA，S2 創高多頭結構已遭破壞。"
    elif is_breakout:
        status_text = f"🟡 突破觀察：今日現價 (${c_p:.2f}) 已站上前高 ${prior_high:.2f} (+{abs(dist_to_high_pct):.1f}%)，但尚未達回測買點漲幅 (+{S2_CONFIG['CORE_THRESHOLD']*100:.1f}%)、量能或純紅K結構條件。"
    elif is_close_to_high:
        status_text = f"🟡 蓄勢待發：現價距離 {lookback} 日前高 ${prior_high:.2f} 僅差 {abs(dist_to_high_pct):.1f}%，等待帶量逾 {vol_ma20*1.3/1000:.0f} 張一舉衝關。"
    elif dist_to_high_pct < -10.0:
        near_note = f"（上方最近轉折壓力為 ${nearest_high_above:.2f}）" if nearest_high_above < prior_high * 0.995 else ""
        status_text = f"🔴 距離遙遠：目前距離 {lookback} 日前高 ${prior_high:.2f} 仍有 {abs(dist_to_high_pct):.1f}% 之遙{near_note}，上方多重均線解套賣壓沉重。"
    else:
        status_text = f"⚪ 區間震盪：距離 {lookback} 日前高 ${prior_high:.2f} 尚有 {abs(dist_to_high_pct):.1f}% 空間，尚未具備創高噴發動能。"

    maturity_score = 0.0
    if is_match:
        maturity_score = 100.0 + min(50.0, vol_ratio * 10.0)
    elif is_close and is_close_to_high:
        maturity_score = 70.0 + max(0.0, 10.0 - abs(dist_to_high_pct)) * 2.0
    elif is_close and is_breakout:
        maturity_score = 65.0
    elif (not above_ma60) and near_ma60_limitup and (is_close_to_high or is_breakout):
        maturity_score = 48.0 + max(0.0, 10.0 - abs(dist_to_high_pct))
    else:
        maturity_score = max(0.0, 30.0 + dist_to_high_pct) if (above_ma60 and dist_to_high_pct > -30.0) else 0.0

    # 停損公式對齊回測：若為今日買點直接使用 StrategySignal.stop_loss
    stop_loss = sig.stop_loss if sig is not None else round(max(c_p * (1.0 - S2_CONFIG['HARD_STOP_PCT']), neckline - atr), 2)

    return {
        'strategy_id': 'S2',
        'strategy_name': 'S2 絕對淨空創高',
        'maturity_score': maturity_score,
        'is_match': is_match,
        'is_close': is_close,
        'status_text': status_text,
        'c_p': c_p,
        'prior_high': prior_high,
        'prior_high_idx': prior_high_idx,
        'nearest_high_above': nearest_high_above,
        'nearest_high_above_idx': nearest_high_above_idx,
        'neckline': neckline,
        'neckline_low': neckline_low,
        's2_curve_points': s2_curve_points,
        's2_curve_shape': s2_curve_shape,
        'dist_to_high_pct': dist_to_high_pct,
        'vol_ratio': vol_ratio,
        'stop_loss': stop_loss
    }


def evaluate_s3_darvas_box(df: pd.DataFrame) -> Dict[str, Any]:
    """
    S3 達瓦斯箱體 深度評估（狀態機完全對齊 strategies/s3_box.py）：
    - SEARCH_TOP (3日不創高) -> SEARCH_BOTTOM (3日不破底) -> 高度落在 MIN~MAX_HEIGHT_PCT -> HOLDING
    - 跌破箱底立即作廢重置，避免產生跨波段的假大箱體
    """
    today = df.iloc[-1]
    c_p = float(today['Close'])

    state = 'SEARCH_TOP'
    top, bottom = 0.0, float('inf')
    days_below_top, days_above_bottom = 0, 0
    top_idx = 0

    high_arr = df['High'].values
    low_arr = df['Low'].values
    close_arr = df['Close'].values

    for i in range(1, len(df)):
        h, l, c = float(high_arr[i]), float(low_arr[i]), float(close_arr[i])
        if state == 'SEARCH_TOP':
            if h > top:
                top, top_idx, days_below_top = h, i, 0
            else:
                days_below_top += 1
                if days_below_top >= 3:
                    state, bottom, days_above_bottom = 'SEARCH_BOTTOM', l, 0
        elif state == 'SEARCH_BOTTOM':
            if h > top:
                state, top, top_idx, days_below_top = 'SEARCH_TOP', h, i, 0
            elif l < bottom:
                bottom, days_above_bottom = l, 0
            else:
                days_above_bottom += 1
                if days_above_bottom >= 3:
                    if bottom > 0 and S3_CONFIG['MIN_HEIGHT_PCT'] <= (top - bottom) / bottom <= S3_CONFIG['MAX_HEIGHT_PCT']:
                        state = 'HOLDING'
                    else:
                        state, top, top_idx, days_below_top = 'SEARCH_TOP', h, i, 0
        elif state == 'HOLDING':
            if c < bottom:
                state, top, days_below_top = 'SEARCH_TOP', 0.0, 0
                continue
            elif i < len(df) - 1 and c > top:
                # 過去已向上突破完成該箱體，重置以尋找後續新箱體
                state, top, top_idx, days_below_top = 'SEARCH_TOP', h, i, 0
                continue

    has_valid_box = (state == 'HOLDING' and top > bottom > 0)
    if has_valid_box:
        box_top = float(top)
        box_bottom = float(bottom)
        box_top_idx = int(top_idx)
        box_start_idx = int(top_idx)
        box_height_pct = ((box_top - box_bottom) / (box_bottom + 1e-9)) * 100.0
        position_in_box_pct = ((c_p - box_bottom) / (box_top - box_bottom)) * 100.0
    else:
        box_top, box_bottom = 0.0, 0.0
        box_top_idx, box_start_idx = -1, -1
        box_height_pct, position_in_box_pct = 0.0, 0.0

    sig = check_s3_signal(calculate_base_indicators(df))
    above_ma60 = (c_p >= float(df['MA60'].iloc[-1])) if ('MA60' in df.columns and pd.notna(df['MA60'].iloc[-1])) else True
    is_match = sig is not None
    max_box_h = S3_CONFIG['MAX_HEIGHT_PCT'] * 100.0
    is_breakout = has_valid_box and c_p >= box_top * 0.995 and (len(df) - 1 - box_top_idx) >= S3_CONFIG['BOX_AGE_MIN']
    is_at_top = has_valid_box and 80.0 <= position_in_box_pct < 100.0 and (len(df) - 1 - box_top_idx) >= 3
    is_at_bottom = has_valid_box and position_in_box_pct <= 25.0
    # 只要有效達瓦斯箱體還在（未破箱底重置）且守在 60MA 之上，即使處於箱體中段或下緣仍屬 S3 觀察中
    is_close = (not is_match) and has_valid_box and above_ma60

    near_ma60_limitup = (c_p * 1.10) >= (float(df['MA60'].iloc[-1]) if ('MA60' in df.columns and pd.notna(df['MA60'].iloc[-1])) else c_p)

    if is_match:
        status_text = f"🟢 符合買點：{sig.reason}"
    elif not has_valid_box:
        status_text = "🔴 無有效達瓦斯箱體：目前尚未築底完成或已跌破前箱底重置，無箱體突破結構。"
    elif not above_ma60 and near_ma60_limitup:
        status_text = f"🟡 低於季線待站上：現價暫低於 60MA，雖有箱體輪廓 (${box_bottom:.2f}~${box_top:.2f}) 須強攻站上季線才算有效買點。"
    elif not above_ma60:
        status_text = f"🔴 跌破季線：現價低於 60MA，雖有箱體輪廓 (${box_bottom:.2f}~${box_top:.2f}) 但中期趨勢偏空。"
    elif is_at_top or is_breakout:
        status_text = f"🟡 箱頂蓄勢：目前處於箱體頂部 ({position_in_box_pct:.0f}% 位置)，距離箱頂 ${box_top:.2f} 僅一步之遙，等待站穩季線與帶量突破箱頂 {S3_CONFIG['MIN_BREAK_PCT']*100:.1f}%。"
    elif is_at_bottom:
        status_text = f"🟡 箱底觀察：目前處於箱體下緣 ({position_in_box_pct:.0f}% 位置)，箱體結構仍在，防守支撐看箱底 ${box_bottom:.2f}、突破看箱頂 ${box_top:.2f}。"
    else:
        status_text = f"🟡 箱中觀察：位於箱體中段 ({position_in_box_pct:.0f}% 位置)，箱頂 ${box_top:.2f} 為壓、箱底 ${box_bottom:.2f} 為撐，區間蓄勢中。"

    maturity_score = 0.0
    if is_match:
        maturity_score = 100.0 + max(0.0, max_box_h - box_height_pct) * 2.0
    elif is_close and (is_at_top or (is_breakout and box_height_pct <= max_box_h)):
        maturity_score = min(95.0, 65.0 + max(0.0, position_in_box_pct - 80.0) * 1.5)
    elif is_close:
        maturity_score = 50.0 + max(0.0, min(80.0, position_in_box_pct)) * 0.18
    elif has_valid_box and (not above_ma60) and near_ma60_limitup:
        maturity_score = 45.0 + max(0.0, min(100.0, position_in_box_pct)) * 0.12
    elif has_valid_box:
        maturity_score = max(0.0, position_in_box_pct * 0.3)

    pivots = extract_diagnostic_zigzag(df, atr_multiplier=1.2)
    if sig is not None:
        stop_loss = sig.stop_loss
    elif has_valid_box:
        stop_loss = round(max(c_p * (1.0 - S3_CONFIG['HARD_SL_PCT']), box_top * (1.0 - S3_CONFIG['TOP_SL_PCT'])), 2)
    else:
        stop_loss = round(c_p * (1.0 - S3_CONFIG['HARD_SL_PCT']), 2)

    return {
        'strategy_id': 'S3',
        'strategy_name': 'S3 達瓦斯主升段箱體',
        'maturity_score': maturity_score,
        'is_match': is_match,
        'is_close': is_close,
        'status_text': status_text,
        'c_p': c_p,
        'box_top': box_top,
        'box_bottom': box_bottom,
        'box_height_pct': box_height_pct,
        'position_in_box_pct': position_in_box_pct,
        'box_start_idx': box_start_idx,
        'zigzag_pivots': pivots,
        'stop_loss': stop_loss
    }


def evaluate_s4_inside_bar(df: pd.DataFrame) -> Dict[str, Any]:
    """
    S4 母子K棒壓縮 深度評估：
    - 尋找近 12 日內具備標竿意義之母K (振幅顯著放大之長K棒)
    - 後續子K棒壓縮天數
    - 當前位置處於母K上半部還是下半部
    - 停損公式對齊回測：max(進場價 * 95%, 母K低點)
    """
    today = df.iloc[-1]
    c_p = float(today['Close'])

    window = min(S4_CONFIG['MAX_CONSOL_DAYS'] + 2, len(df))
    sub = df.iloc[-window:]

    has_mother = False
    best_mother_idx = -1
    best_mother_range = 0.0
    mother_high, mother_low = 0.0, 0.0
    compression_days = 0
    pos_in_mother_pct = 50.0
    mother_date = ""

    tol_h_mult = 1.0 + S4_CONFIG['BODY_TOL_PCT']
    tol_l_mult = 1.0 - S4_CONFIG['BODY_TOL_PCT']

    for i in range(len(sub) - 2):
        row = sub.iloc[i]
        m_high_i = float(row['High'])
        m_low_i = float(row['Low'])
        if m_low_i <= 0:
            continue
        rng = m_high_i - m_low_i
        rng_pct = rng / m_low_i
        if not (S4_CONFIG['MASTER_MIN_RANGE'] <= rng_pct <= S4_CONFIG['MASTER_MAX_RANGE']):
            continue

        subsequent = sub.iloc[i + 1:]
        if len(subsequent) < 2:
            continue
        tol_h = m_high_i * tol_h_mult
        tol_l = m_low_i * tol_l_mult
        is_all_inside = True
        yellow_card = False
        for _, s_row in subsequent.iterrows():
            s_h, s_l = float(s_row['High']), float(s_row['Low'])
            if (s_h - m_high_i) / m_high_i > S4_CONFIG['WICK_OUT_PCT'] or (m_low_i - s_l) / m_low_i > S4_CONFIG['WICK_OUT_PCT']:
                is_all_inside = False
                break
            c_bh = max(float(s_row['Open']), float(s_row['Close']))
            c_bl = min(float(s_row['Open']), float(s_row['Close']))
            if c_bh > tol_h or c_bl < tol_l:
                if not S4_CONFIG['ALLOW_YELLOW_CARD'] or yellow_card:
                    is_all_inside = False
                    break
                yellow_card = True
            else:
                yellow_card = False

        if is_all_inside and rng > best_mother_range:
            best_mother_range = rng
            best_mother_idx = i
            has_mother = True
            mother_high = m_high_i
            mother_low = m_low_i
            mother_date = sub.index[i].strftime('%m-%d')
            compression_days = len(subsequent)
            pos_in_mother_pct = ((c_p - mother_low) / (mother_high - mother_low + 1e-9)) * 100.0

    sig = check_s4_signal(calculate_base_indicators(df))

    if not has_mother or sig is not None:
        # 若今日已向上突破母K（或已觸發正式買點），改以「昨日以前」區間回溯找出被突破的母K供繪圖標註
        for i in range(len(sub) - 2):
            row = sub.iloc[i]
            m_high_i = float(row['High'])
            m_low_i = float(row['Low'])
            if m_low_i <= 0:
                continue
            rng = m_high_i - m_low_i
            rng_pct = rng / m_low_i
            if not (S4_CONFIG['MASTER_MIN_RANGE'] <= rng_pct <= S4_CONFIG['MASTER_MAX_RANGE']):
                continue
            subsequent = sub.iloc[i + 1:-1]
            if len(subsequent) < S4_CONFIG['MIN_CONSOL_DAYS']:
                continue
            tol_h = m_high_i * tol_h_mult
            tol_l = m_low_i * tol_l_mult
            is_all_inside = True
            yellow_card = False
            for _, s_row in subsequent.iterrows():
                s_h, s_l = float(s_row['High']), float(s_row['Low'])
                if (s_h - m_high_i) / m_high_i > S4_CONFIG['WICK_OUT_PCT'] or (m_low_i - s_l) / m_low_i > S4_CONFIG['WICK_OUT_PCT']:
                    is_all_inside = False
                    break
                c_bh = max(float(s_row['Open']), float(s_row['Close']))
                c_bl = min(float(s_row['Open']), float(s_row['Close']))
                if c_bh > tol_h or c_bl < tol_l:
                    if not S4_CONFIG['ALLOW_YELLOW_CARD'] or yellow_card:
                        is_all_inside = False
                        break
                    yellow_card = True
                else:
                    yellow_card = False
            if is_all_inside and c_p > m_high_i and rng > best_mother_range:
                best_mother_range = rng
                best_mother_idx = i
                has_mother = True
                mother_high = m_high_i
                mother_low = m_low_i
                mother_date = sub.index[i].strftime('%m-%d')
                compression_days = len(subsequent)
                pos_in_mother_pct = ((c_p - mother_low) / (mother_high - mother_low + 1e-9)) * 100.0
    above_ma60 = (c_p >= float(df['MA60'].iloc[-1])) if ('MA60' in df.columns and pd.notna(df['MA60'].iloc[-1])) else True
    is_match = sig is not None
    # 統一觀察門檻：守住季線與母K低點、壓縮 2~MAX_CONSOL_DAYS 天，且收盤距母K頂部 <= 10% 或漲停有機會突破
    from strategies.base import calc_twse_limit_up as _calc_lu
    est_lu_p = _calc_lu(c_p) if c_p > 0 else 0.0
    near_mother_top = has_mother and mother_high > 0 and (
        c_p >= mother_high * 0.90 or est_lu_p >= mother_high * (1.0 + S4_CONFIG['BREAKOUT_PCT'])
    )
    within_consol_limit = (2 <= compression_days <= S4_CONFIG['MAX_CONSOL_DAYS'])
    above_mother_low = has_mother and c_p >= mother_low
    is_close = (not is_match) and above_ma60 and above_mother_low and near_mother_top and within_consol_limit

    near_ma60_limitup = (c_p * 1.10) >= (float(df['MA60'].iloc[-1]) if ('MA60' in df.columns and pd.notna(df['MA60'].iloc[-1])) else c_p)

    if is_match:
        status_text = f"🟢 符合買點：{sig.reason}"
    elif is_close:
        dist_top_pct = max(0.0, (mother_high - c_p) / mother_high * 100.0)
        status_text = f"🟡 強勢壓縮中：已在 {mother_date} 母K內橫盤壓縮 {compression_days} 天，收盤距母K高點 ${mother_high:.2f} 僅 {dist_top_pct:.1f}%，等待帶量突破。"
    elif has_mother and not above_ma60 and near_ma60_limitup and above_mother_low and near_mother_top and within_consol_limit:
        status_text = f"🟡 低於季線待站上：已在 {mother_date} 母K內壓縮 {compression_days} 天，但現價暫低於 60MA，須強攻站上季線才算有效買點。"
    elif has_mother and not within_consol_limit:
        status_text = f"⚪ 壓縮逾時：已在母K內整理 {compression_days} 天（超過 {S4_CONFIG['MAX_CONSOL_DAYS']} 天上限），動能已鈍化。"
    elif has_mother and not above_ma60:
        status_text = f"🔴 跌破季線：現價低於 60MA，S4 母子壓縮結構已遭破壞。"
    elif has_mother:
        status_text = f"⚪ 弱勢壓縮：雖在母K內部震盪 {compression_days} 天，但收盤距母K高點 ${mother_high:.2f} 超過 8%（位階 {pos_in_mother_pct:.0f}%），動能偏弱。"
    else:
        status_text = "🔴 無壓縮型態：近期 K 棒無明顯長母K壓縮特徵，多空方向由日常波動主導。"

    maturity_score = 0.0
    if is_match:
        maturity_score = 100.0 + compression_days * 3.0
    elif is_close:
        maturity_score = min(95.0, 65.0 + max(0.0, pos_in_mother_pct - 50.0) + compression_days * 2.0)
    elif has_mother and (not above_ma60) and near_ma60_limitup and above_mother_low and near_mother_top and within_consol_limit:
        maturity_score = 48.0 + compression_days * 1.0
    elif has_mother and above_ma60 and within_consol_limit:
        maturity_score = 30.0
    elif has_mother:
        maturity_score = 15.0

    if sig is not None:
        stop_loss = sig.stop_loss
    elif mother_low > 0:
        stop_loss = round(max(c_p * (1.0 - S4_CONFIG['HARD_STOP_PCT']), mother_low), 2)
    else:
        stop_loss = round(c_p * (1.0 - S4_CONFIG['HARD_STOP_PCT']), 2)

    return {
        'strategy_id': 'S4',
        'strategy_name': 'S4 母子線極致壓縮',
        'maturity_score': maturity_score,
        'is_match': is_match,
        'is_close': is_close,
        'status_text': status_text,
        'c_p': c_p,
        'has_mother': has_mother,
        'mother_high': mother_high,
        'mother_low': mother_low,
        'mother_idx': (len(df) - len(sub) + best_mother_idx) if best_mother_idx >= 0 else -1,
        'compression_days': compression_days,
        'pos_in_mother_pct': pos_in_mother_pct,
        'stop_loss': stop_loss
    }


# =============================================================================
# 5. 全方位整合診斷核心 (Main Analyst Entrypoint)
# =============================================================================

def analyze_stock_full(query: str, target_date: Optional[str] = None) -> Dict[str, Any]:
    """
    全方位多維度個股診斷核心函式
    回傳：包含標的資訊、技術面、四大策略掃描、進階指標、基本面、綜合結論的結構化字典
    """
    full_ticker, stock_name = resolve_ticker(query)
    if not full_ticker:
        return {'success': False, 'error': f"找不到股票 '{query}'"}

    df = get_stock_data(full_ticker)
    if (df is None or len(df) < 60) and query.strip().isdigit() and full_ticker.endswith('.TW'):
        alt_ticker = f"{query.strip()}.TWO"
        alt_df = get_stock_data(alt_ticker)
        if alt_df is not None and len(alt_df) >= 60:
            full_ticker = alt_ticker
            df = alt_df
            if stock_name == query.strip():
                stock_name = (fetch_stock_names() or {}).get(alt_ticker, alt_ticker)
    if target_date and df is not None and len(df) > 0:
        cutoff = pd.Timestamp(target_date)
        df = df[df.index <= cutoff]
    if df is None or len(df) < 60:
        return {'success': False, 'error': f"股票 {full_ticker} ({stock_name}) 歷史 K 棒不足 60 根，無法進行技術診斷。"}

    # 1. 計算進階技術指標
    df = compute_technical_indicators(df)
    today = df.iloc[-1]
    yest = df.iloc[-2] if len(df) >= 2 else today

    c_p = float(today['Close'])
    y_c = float(yest['Close'])
    pct_chg = ((c_p - y_c) / y_c) * 100.0
    atr_val = float(today['ATR']) if 'ATR' in today and not np.isnan(today['ATR']) else c_p * 0.02

    # 2. 獲取基本面摘要
    fundamentals = get_basic_fundamentals(full_ticker)

    # 3. 四大策略個別評估
    s1_res = evaluate_s1_pullback(df)
    s2_res = evaluate_s2_breakout(df)
    s3_res = evaluate_s3_darvas_box(df)
    s4_res = evaluate_s4_inside_bar(df)

    all_strategies = [s1_res, s2_res, s3_res, s4_res]

    # 4. 優先排序正式買點 (is_match=True)，再依成熟度分數客觀選出第一主角與次要共振
    sorted_strategies = sorted(all_strategies, key=lambda s: (bool(s.get('is_match')), s.get('maturity_score', 0.0)), reverse=True)
    primary_pattern = sorted_strategies[0]
    secondary_pattern = sorted_strategies[1] if len(sorted_strategies) > 1 and sorted_strategies[1].get('maturity_score', 0.0) >= 40.0 else None

    # 5. 判斷整體型態類別 (A: 今日是買點, B: 準備是買點或漲停可站上 60MA 之結構, C: 空頭或不符合)
    ma60_val = float(today['MA60']) if not pd.isna(today.get('MA60')) else c_p
    above_ma60 = c_p > ma60_val
    near_ma60_limitup = (c_p * 1.10) >= ma60_val
    if primary_pattern.get('is_match'):
        category = 'A'
        has_pattern = True
    elif (above_ma60 and (primary_pattern.get('is_close') or primary_pattern.get('maturity_score', 0.0) >= 50.0)) or (near_ma60_limitup and primary_pattern.get('maturity_score', 0.0) >= 45.0):
        category = 'B'
        has_pattern = True
    else:
        category = 'C'
        has_pattern = False

    # 6. 進階指標多空解讀
    kd_val = f"K={today['K']:.1f}, D={today['D']:.1f}"
    kd_status = "多頭黃金交叉" if today['K'] > today['D'] else "空頭死亡交叉"
    if today['K'] >= 80:
        kd_status += " (高檔超買鈍化)"
    elif today['K'] <= 20:
        kd_status += " (低檔超跌區)"

    rsi_val = f"{today['RSI']:.1f}"
    rsi_status = "多方強勢區 (>60)" if today['RSI'] >= 60 else ("空方弱勢區 (<40)" if today['RSI'] <= 40 else "中性平衡區")

    macd_status = "紅柱放大 (動能增強)" if today['MACD_Hist'] > 0 and today['MACD_Hist'] >= yest.get('MACD_Hist', 0) else (
        "紅柱收斂" if today['MACD_Hist'] > 0 else (
            "綠柱放大 (空方施壓)" if today['MACD_Hist'] < yest.get('MACD_Hist', 0) else "綠柱收斂 (跌勢趨緩)"
        )
    )

    indicators_summary = {
        'kd': f"{kd_val} [{kd_status}]",
        'rsi': f"RSI={rsi_val} [{rsi_status}]",
        'macd': f"DIF={today['DIF']:.2f}, MACD={today['MACD']:.2f} [{macd_status}]",
        'pct_b': f"布林位階 {today['BB_PctB']*100:.1f}% (上軌 ${today['BB_Upper']:.2f} / 下軌 ${today['BB_Lower']:.2f})"
    }

    # 7. 彙整防守價位 (直接採用主策略對齊回測之停損價)
    recommended_stop = round(c_p * 0.95, 2)
    if primary_pattern and primary_pattern.get('stop_loss', 0) > 0:
        recommended_stop = round(float(primary_pattern['stop_loss']), 2)

    return {
        'success': True,
        'ticker': full_ticker,
        'stock_name': stock_name,
        'df': df,
        'today_close': c_p,
        'pct_chg': pct_chg,
        'atr': atr_val,
        'category': category,
        'has_pattern': has_pattern,
        'primary_pattern': primary_pattern,
        'secondary_pattern': secondary_pattern,
        'all_strategies': all_strategies,
        'indicators': indicators_summary,
        'fundamentals': fundamentals,
        'recommended_stop': recommended_stop
    }
