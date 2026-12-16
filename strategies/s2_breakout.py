from typing import Optional, List
import pandas as pd
import numpy as np

from config import S2_CONFIG, MIN_TURNOVER, MIN_ATR_PCT
from strategies.base import (
    StrategySignal,
    calculate_base_indicators,
    extract_atr_zigzag_points,
    calc_twse_limit_up,
    sim_today_mas
)

def check_s2_signal(
    df: pd.DataFrame,
    zz_highs: Optional[List[int]] = None
) -> Optional[StrategySignal]:
    """
    🎯 S2 絕對淨空狙擊 (創高突破) - 盤後正式信號探測器 (100% 符號級對齊 S2_Optimizer.py)
    """
    df = calculate_base_indicators(df)
    i = len(df) - 1
    if i < S2_CONFIG['LOOKBACK_DAYS'] or pd.isna(df['MA60'].iloc[i]) or pd.isna(df['ATR'].iloc[i]):
        return None

    close_arr = df['Close'].values
    open_arr = df['Open'].values
    high_arr = df['High'].values
    low_arr = df['Low'].values
    vol_arr = df['Volume'].values
    atr_arr = df['ATR'].values
    ma5_arr = df['MA5'].values
    ma10_arr = df['MA10'].values
    ma20_arr = df['MA20'].values
    ma60_arr = df['MA60'].values
    vol_ma5_arr = df['Vol_MA5'].values
    vol_ma20_arr = df['Vol_MA20'].values
    if 'High_250' in df.columns:
        high250_arr = df['High_250'].values
    else:
        high250_arr = df['High'].rolling(250, min_periods=60).max().values

    t_o, t_h, t_l, t_c = open_arr[i], high_arr[i], low_arr[i], close_arr[i]
    y_c = close_arr[i - 1]

    # 1. 基礎條件與位階
    if (vol_arr[i] * t_c) < S2_CONFIG.get('MIN_TURNOVER', 150_000_000):
        return None
    if (high250_arr[i] - t_c) / high250_arr[i] > S2_CONFIG['MAX_FROM_HIGH']:
        return None
    if t_c < ma60_arr[i] or (t_c - ma60_arr[i]) / ma60_arr[i] > S2_CONFIG['MA60_DIST_MAX']:
        return None
    if (vol_ma20_arr[i] * t_c) < MIN_TURNOVER:
        return None
    if (atr_arr[i] / t_c) < S2_CONFIG['MIN_ATR_PCT']:
        return None

    # 均線多排
    if not (ma5_arr[i] > ma10_arr[i] > ma20_arr[i] and ma20_arr[i] > ma60_arr[i]):
        return None

    # 排除開盤一字漲停鎖死
    is_locked_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085) and ((t_h - t_o) / t_o < 0.001) and ((t_h - t_l) / t_l < 0.001)
    if is_locked_up:
        return None

    # 2. 尋找頸線
    if zz_highs is None:
        fp_all = extract_atr_zigzag_points(df, atr_multiplier=1.2)
        zz_highs = [p[2] for p in fp_all if p[0] == 'H']

    valid_highs = [h for h in zz_highs if h <= i - 2 and (i - h) <= S2_CONFIG['LOOKBACK_DAYS']]
    final_neckline, final_idx = None, None

    for h_idx in reversed(valid_highs):
        if (high_arr[h_idx] * (1.0 + S2_CONFIG['CORE_THRESHOLD'])) >= y_c:
            final_neckline, final_idx = high_arr[h_idx], h_idx
            break
    if not final_neckline:
        return None

    zone_lower = 1.0 - S2_CONFIG['NECK_ZONE_PCT']
    zone_upper = 1.0 + S2_CONFIG['NECK_ZONE_PCT']
    zone_highs = [final_idx]
    for h_idx in reversed([h for h in valid_highs if h < final_idx]):
        h_price = high_arr[h_idx]
        if (final_neckline * zone_lower) <= h_price <= (final_neckline * zone_upper):
            if final_idx > h_idx + 1 and close_arr[h_idx + 1:final_idx].max() > h_price:
                break
            zone_highs.append(h_idx)
    if len(zone_highs) > 1:
        final_idx = min(zone_highs)
        final_neckline = max([high_arr[h] for h in zone_highs])

    if (i - final_idx - 1) < S2_CONFIG['MIN_CONSOLIDATION']:
        return None
    if close_arr[final_idx + 1:i].max() >= (final_neckline * (1.0 + S2_CONFIG['CORE_THRESHOLD'])):
        return None
    if t_c <= final_neckline:
        return None

    # 確認上方萬里無雲淨空空間
    min_profit_room = 99.0
    for h in valid_highs:
        p_price = high_arr[h]
        if p_price > final_neckline:
            if i > h + 1 and close_arr[h + 1:i].max() > p_price:
                continue
            if p_price > t_c:
                min_profit_room = min(min_profit_room, (p_price - t_c) / t_c)
    if min_profit_room < S2_CONFIG['MIN_PROFIT_ROOM']:
        return None

    # 3. 突破與紅K純度判定
    brk_pct = (t_c - final_neckline) / final_neckline
    vol_m = vol_arr[i] / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0
    is_limit_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085)

    k_len = (t_h - t_l) + 0.0001
    body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
    upper_shadow_ratio = (t_h - max(t_c, t_o)) / k_len

    if not is_limit_up:
        if (brk_pct < S2_CONFIG['CORE_THRESHOLD'] or
            vol_m < S2_CONFIG['MIN_VOL_MULT'] or
            t_c <= t_o or
            body_pct < S2_CONFIG['BODY_PCT_MIN'] or
            upper_shadow_ratio > S2_CONFIG['UPPER_SHADOW_MAX']):
            return None

    sl_price = round(max(t_c * (1.0 - S2_CONFIG['HARD_STOP_PCT']), final_neckline - atr_arr[i]), 2)

    return StrategySignal(
        strategy_id='S2',
        strategy_name=S2_CONFIG['NAME'],
        label='S2創高',
        entry_price=round(float(t_c), 2),
        stop_loss=sl_price,
        hard_stop_pct=S2_CONFIG['HARD_STOP_PCT'],
        tp_trigger_pct=S2_CONFIG['TP_TRIGGER_PCT'],
        exit_ma=S2_CONFIG['EXIT_MA'],
        time_stop_days=S2_CONFIG['TIME_STOP_DAYS'],
        time_stop_pct=S2_CONFIG['TIME_STOP_PCT'],
        reason=f"半年頸線(${final_neckline:.2f})沉澱突破，上方萬里無雲淨空放量"
    )

def check_s2_virtual_limit_up(
    df: pd.DataFrame,
    zz_highs: Optional[List[int]] = None
) -> Optional[StrategySignal]:
    """
    🎯 S2 盤前漲停潛力預篩 (完全對齊 Premarket_Screener)
    """
    if 'MA60' not in df.columns or 'ATR' not in df.columns or 'Vol_MA20' not in df.columns:
        df = calculate_base_indicators(df)
    df = df.dropna(subset=['MA60', 'ATR', 'Vol_MA20'])
    i = len(df) - 1
    if i < S2_CONFIG['LOOKBACK_DAYS']:
        return None

    close_arr = df['Close'].values
    high_arr = df['High'].values
    ma5_arr = df['MA5'].values
    ma10_arr = df['MA10'].values
    ma20_arr = df['MA20'].values
    ma60_arr = df['MA60'].values
    atr_arr = df['ATR'].values
    vol_ma20_arr = df['Vol_MA20'].values
    if 'High_250' in df.columns:
        high250_arr = df['High_250'].values
    else:
        high250_arr = df['High'].rolling(250, min_periods=60).max().values
    y_c = close_arr[i - 1]

    t_c = close_arr[i]
    est_lu = calc_twse_limit_up(t_c)
    sim_ma5, sim_ma10, sim_ma20, sim_ma60 = sim_today_mas(close_arr, i, est_lu)
    if (high250_arr[i] - est_lu) / high250_arr[i] > S2_CONFIG['MAX_FROM_HIGH']:
        return None
    if (est_lu - sim_ma60) / sim_ma60 > S2_CONFIG['MA60_DIST_MAX']:
        return None
    if (vol_ma20_arr[i] * est_lu) < MIN_TURNOVER * 0.70:
        return None
    if (atr_arr[i] / t_c) < S2_CONFIG['MIN_ATR_PCT'] or est_lu < sim_ma60:
        return None
    if not (sim_ma5 > sim_ma10 > sim_ma20 and sim_ma20 > sim_ma60):
        return None

    # 一律將「今日虛擬漲停 K 棒」接進 K 線重算 ZigZag，避免呼叫端傳入昨日快取之 zz_highs 導致時間差誤報
    offset = max(0, i - S2_CONFIG['LOOKBACK_DAYS'] - 10)
    sub_df = df.iloc[offset:i + 1][['Open', 'High', 'Low', 'Close', 'Volume', 'ATR']].copy()
    v_row = pd.DataFrame([{
        'Open': float(t_c), 'High': float(est_lu), 'Low': float(t_c),
        'Close': float(est_lu), 'Volume': float(df['Volume'].iloc[i]), 'ATR': float(atr_arr[i])
    }], index=[df.index[i] + pd.Timedelta(days=1)])
    sim_df = pd.concat([sub_df, v_row])
    fp_all = extract_atr_zigzag_points(sim_df, atr_multiplier=1.2)
    zz_highs = [p[2] + offset for p in fp_all if p[0] == 'H']

    valid_highs = [h for h in zz_highs if h <= i - 1 and (i + 1 - h) <= S2_CONFIG['LOOKBACK_DAYS']]
    final_neckline, final_idx = None, None

    for h_idx in reversed(valid_highs):
        if (high_arr[h_idx] * (1.0 + S2_CONFIG['CORE_THRESHOLD'])) >= t_c:
            final_neckline, final_idx = high_arr[h_idx], h_idx
            break
    if not final_neckline:
        return None

    zone_lower = 1.0 - S2_CONFIG['NECK_ZONE_PCT']
    zone_upper = 1.0 + S2_CONFIG['NECK_ZONE_PCT']
    zone_highs = [final_idx]
    for h_idx in reversed([h for h in valid_highs if h < final_idx]):
        h_price = high_arr[h_idx]
        if (final_neckline * zone_lower) <= h_price <= (final_neckline * zone_upper):
            if final_idx > h_idx + 1 and close_arr[h_idx + 1:final_idx].max() > h_price:
                break
            zone_highs.append(h_idx)
    if len(zone_highs) > 1:
        final_idx = min(zone_highs)
        final_neckline = max([high_arr[h] for h in zone_highs])

    if (i - final_idx) < S2_CONFIG['MIN_CONSOLIDATION']:
        return None
    if close_arr[final_idx + 1:].max() >= (final_neckline * (1.0 + S2_CONFIG['CORE_THRESHOLD'])):
        return None
    if est_lu <= final_neckline:
        return None

    min_profit_room = 99.0
    for h in valid_highs:
        p_price = high_arr[h]
        if p_price > final_neckline:
            if i >= h + 1 and close_arr[h + 1:].max() > p_price:
                continue
            if p_price > est_lu:
                min_profit_room = min(min_profit_room, (p_price - est_lu) / est_lu)
    if min_profit_room < S2_CONFIG['MIN_PROFIT_ROOM']:
        return None

    sl = max(est_lu * (1.0 - S2_CONFIG['HARD_STOP_PCT']), final_neckline - atr_arr[i])

    return StrategySignal(
        strategy_id='S2',
        strategy_name=S2_CONFIG['NAME'],
        label='S2創高',
        entry_price=est_lu,
        stop_loss=round(sl, 2),
        hard_stop_pct=S2_CONFIG['HARD_STOP_PCT'],
        tp_trigger_pct=S2_CONFIG['TP_TRIGGER_PCT'],
        exit_ma=S2_CONFIG['EXIT_MA'],
        time_stop_days=S2_CONFIG['TIME_STOP_DAYS'],
        time_stop_pct=S2_CONFIG['TIME_STOP_PCT'],
        reason=f"半年頸線(${final_neckline:.2f})沉澱完畢，攻上漲停即完成突破大底",
        is_virtual_limit_up=True
    )
