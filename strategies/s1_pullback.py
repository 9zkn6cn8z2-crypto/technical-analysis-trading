from typing import Optional, List, Tuple
import pandas as pd
import numpy as np

from config import S1_CONFIG, MIN_TURNOVER, MIN_ATR_PCT
from strategies.base import (
    StrategySignal,
    calculate_base_indicators,
    extract_atr_zigzag_points,
    calc_twse_limit_up,
    sim_today_mas
)

def check_s1_signal(
    df: pd.DataFrame,
    fp_all: Optional[List[Tuple[str, float, int]]] = None
) -> Optional[StrategySignal]:
    """
    🎯 S1 拉回淨空狙擊 - 盤後正式信號探測器 (100% 符號級對齊 S1_Optimizer.py)
    """
    df = calculate_base_indicators(df)
    i = len(df) - 1
    if i < 120 or pd.isna(df['MA60'].iloc[i]) or pd.isna(df['ATR'].iloc[i]):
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

    t_o, t_h, t_l, t_c, t_v = open_arr[i], high_arr[i], low_arr[i], close_arr[i], vol_arr[i]
    y_c, y_h, y_ma5 = close_arr[i - 1], high_arr[i - 1], ma5_arr[i - 1]

    # 1. 基礎環境與流動性
    if (vol_ma20_arr[i] * t_c) < MIN_TURNOVER:
        return None
    if (atr_arr[i] / t_c) < 0.018 or t_c < ma60_arr[i]:
        return None
    if not (ma5_arr[i] > ma10_arr[i] > ma20_arr[i]):
        return None

    # 排除開盤一字漲停鎖死 (實盤買不到)
    is_locked_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085) and ((t_h - t_o) / t_o < 0.001) and ((t_h - t_l) / t_l < 0.001)
    if is_locked_up:
        return None

    # 2. ATR ZigZag 轉折點計算 (與無未來函數定案版同步：僅切近 120 根歷史視窗)
    if fp_all is None:
        offset = max(0, i - 120)
        sub_pivots = extract_atr_zigzag_points(df.iloc[offset:i + 1], atr_multiplier=1.2)
        current_pivots = [(p[0], p[1], p[2] + offset) for p in sub_pivots if (p[2] + offset) <= i - 2]
    else:
        current_pivots = [p for p in fp_all if p[2] <= i - 2 and (i - p[2]) <= 120]

    highs = [p for p in current_pivots if p[0] == 'H']
    lows = [p for p in current_pivots if p[0] == 'L']

    if len(highs) < 2:
        return None

    h1, h2 = highs[-2][1], highs[-1][1]
    h2_idx = highs[-1][2]
    # 預篩評估的是「今日 (i + 1)」，因此對齊 check_s1_signal 的 i_today <= h2_idx + 1 即為 (i + 1) <= h2_idx + 1
    if (i + 1) <= h2_idx + 1:
        return None

    dip_low = float(df['Low'].iloc[h2_idx:i].min())
    dip_idx = h2_idx + int(df['Low'].iloc[h2_idx:i].argmin())

    valid_lows = [p for p in lows if p[2] < h2_idx]
    last_l = valid_lows[-1][1] if valid_lows else float(df['Low'].iloc[max(0, h2_idx - 60):h2_idx].min())

    # 結構條件
    is_structure_high = h2 >= (h1 * S1_CONFIG['STRUCTURE_PCT'])
    is_defense_held = dip_low >= (last_l * S1_CONFIG['STRUCTURE_PCT'])
    is_h2_recent = (i - 1 - h2_idx) <= S1_CONFIG['H2_RECENT_DAYS']

    h2_vol_m = vol_arr[h2_idx] / vol_ma5_arr[h2_idx] if vol_ma5_arr[h2_idx] > 0 else 0
    if h2_vol_m >= S1_CONFIG['H2_VOL_MAX']:
        return None

    ma20_bias = (t_c - ma20_arr[i]) / ma20_arr[i]
    if ma20_bias > S1_CONFIG['MA20_BIAS_MAX']:
        return None

    days_since_low = i - 1 - dip_idx
    is_time_valid = days_since_low <= S1_CONFIG['MAX_PULLBACK_DAYS']

    pullback_condition = (y_c <= y_ma5)
    dip_ma20_ok = not (close_arr[h2_idx + 1:i] < ma20_arr[h2_idx + 1:i]).any()

    if not (is_structure_high and is_defense_held and is_time_valid and pullback_condition and dip_ma20_ok and is_h2_recent):
        return None

    # 3. 今日點火與 K 線純度
    k_len = (t_h - t_l) + 0.0001
    body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
    upper_shadow_ratio = (t_h - max(t_c, t_o)) / k_len
    vol_m = t_v / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0

    is_limit_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085)
    if is_limit_up:
        is_valid_rebound = (t_c > t_o) and (t_c > ma5_arr[i]) and (t_c > y_h)
    else:
        is_valid_rebound = (
            (t_c > t_o) and (t_c > ma5_arr[i]) and (t_c > y_h) and
            (body_pct >= S1_CONFIG['BODY_PCT_MIN']) and
            (upper_shadow_ratio <= S1_CONFIG['UPPER_SHADOW_MAX']) and
            (vol_m >= S1_CONFIG['MIN_VOL_MULT'])
        )

    if not is_valid_rebound:
        return None

    initial_stop = round(max(t_c * (1.0 - S1_CONFIG['HARD_STOP_PCT']), dip_low - (atr_arr[i] * S1_CONFIG['ATR_STOP_MULT'])), 2)

    return StrategySignal(
        strategy_id='S1',
        strategy_name=S1_CONFIG['NAME'],
        label='S1拉回',
        entry_price=round(float(t_c), 2),
        stop_loss=initial_stop,
        hard_stop_pct=S1_CONFIG['HARD_STOP_PCT'],
        tp_trigger_pct=S1_CONFIG['TP_TRIGGER_PCT'],
        exit_ma=S1_CONFIG['EXIT_MA'],
        time_stop_days=S1_CONFIG['TIME_STOP_DAYS'],
        time_stop_pct=S1_CONFIG['TIME_STOP_PCT'],
        reason=f"N字拉回洗盤守穩(低點${dip_low:.2f})，今日放量突破發動點火"
    )

def check_s1_virtual_limit_up(
    df: pd.DataFrame,
    fp_all: Optional[List[Tuple[str, float, int]]] = None
) -> Optional[StrategySignal]:
    """
    🎯 S1 盤前漲停潛力預篩 (完全對齊 Premarket_Screener)
    """
    if 'MA60' not in df.columns or 'ATR' not in df.columns or 'Vol_MA20' not in df.columns:
        df = calculate_base_indicators(df)
    df = df.dropna(subset=['MA60', 'ATR', 'Vol_MA20'])
    i = len(df) - 1
    if i < 120:
        return None

    close_arr = df['Close'].values
    high_arr = df['High'].values
    vol_arr = df['Volume'].values
    atr_arr = df['ATR'].values
    ma20_arr = df['MA20'].values
    ma5_arr = df['MA5'].values
    vol_ma5_arr = df['Vol_MA5'].values
    vol_ma20_arr = df['Vol_MA20'].values

    t_c = close_arr[i]
    est_lu = calc_twse_limit_up(t_c)
    sim_ma5, sim_ma10, sim_ma20, sim_ma60 = sim_today_mas(close_arr, i, est_lu)

    if (vol_ma20_arr[i] * est_lu) < MIN_TURNOVER * 0.70:
        return None
    if (atr_arr[i] / t_c) < MIN_ATR_PCT or est_lu < sim_ma60:
        return None
    if not (sim_ma5 > sim_ma10 > sim_ma20):
        return None
    if t_c > ma5_arr[i]:
        return None

    # 一律將「今日虛擬漲停 K 棒」接進 K 線重算 ZigZag，避免呼叫端傳入昨日快取之 fp_all 導致時間差誤報
    offset = max(0, i - 120)
    sub_df = df.iloc[offset:i + 1][['Open', 'High', 'Low', 'Close', 'Volume', 'ATR']].copy()
    v_row = pd.DataFrame([{
        'Open': float(t_c), 'High': float(est_lu), 'Low': float(t_c),
        'Close': float(est_lu), 'Volume': float(df['Volume'].iloc[i]), 'ATR': float(atr_arr[i])
    }], index=[df.index[i] + pd.Timedelta(days=1)])
    sim_df = pd.concat([sub_df, v_row])
    sub_pivots = extract_atr_zigzag_points(sim_df, atr_multiplier=1.2)
    sim_i = len(sim_df) - 1
    current_pivots = [(p[0], p[1], p[2] + offset) for p in sub_pivots if p[2] <= sim_i - 2]

    highs = [p for p in current_pivots if p[0] == 'H']
    lows = [p for p in current_pivots if p[0] == 'L']
    if len(highs) < 2:
        return None

    h1, h2 = highs[-2][1], highs[-1][1]
    h2_idx = highs[-1][2]
    # 預篩評估的是「今日 (i + 1)」，因此對齊 check_s1_signal 的 i_today <= h2_idx + 1 即為 (i + 1) <= h2_idx + 1
    if (i + 1) <= h2_idx + 1:
        return None

    dip_low = float(df['Low'].iloc[h2_idx:i + 1].min())
    dip_idx = h2_idx + int(df['Low'].iloc[h2_idx:i + 1].argmin())

    valid_lows = [p for p in lows if p[2] < h2_idx]
    last_l = valid_lows[-1][1] if valid_lows else float(df['Low'].iloc[max(0, h2_idx - 60):h2_idx].min())

    if not (h2 >= (h1 * S1_CONFIG['STRUCTURE_PCT']) and dip_low >= (last_l * S1_CONFIG['STRUCTURE_PCT'])):
        return None
    if (close_arr[h2_idx + 1:i + 1] < ma20_arr[h2_idx + 1:i + 1]).any():
        return None

    h2_vol_m = vol_arr[h2_idx] / vol_ma5_arr[h2_idx] if vol_ma5_arr[h2_idx] > 0 else 0
    if h2_vol_m >= S1_CONFIG['H2_VOL_MAX']:
        return None
    if (i - h2_idx) > S1_CONFIG['H2_RECENT_DAYS']:
        return None
    if (i - dip_idx) > S1_CONFIG['MAX_PULLBACK_DAYS']:
        return None

    sl_price = round(max(dip_low - (atr_arr[i] * S1_CONFIG['ATR_STOP_MULT']), est_lu * (1.0 - S1_CONFIG['HARD_STOP_PCT'])), 2)

    return StrategySignal(
        strategy_id='S1',
        strategy_name=S1_CONFIG['NAME'],
        label='S1拉回',
        entry_price=est_lu,
        stop_loss=sl_price,
        hard_stop_pct=S1_CONFIG['HARD_STOP_PCT'],
        tp_trigger_pct=S1_CONFIG['TP_TRIGGER_PCT'],
        exit_ma=S1_CONFIG['EXIT_MA'],
        time_stop_days=S1_CONFIG['TIME_STOP_DAYS'],
        time_stop_pct=S1_CONFIG['TIME_STOP_PCT'],
        reason=f"N字拉回守穩(低點${dip_low:.2f})，今日攻上漲停(${est_lu})即刻發動反彈點火",
        is_virtual_limit_up=True
    )
