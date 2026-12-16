from typing import Optional
import pandas as pd
import numpy as np

from config import S4_CONFIG, MIN_TURNOVER, MIN_ATR_PCT
from strategies.base import (
    StrategySignal,
    calculate_base_indicators,
    calc_twse_limit_up,
    sim_today_mas
)

def check_s4_signal(df: pd.DataFrame) -> Optional[StrategySignal]:
    """
    🚀 S4 母子線壓縮突破 - 盤後正式信號探測器 (對齊 S4_Optimizer 最終確認版)
    """
    df = calculate_base_indicators(df)
    i = len(df) - 1
    if i < 60 or pd.isna(df['MA60'].iloc[i]):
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
    y_c = close_arr[i - 1]

    # 1. 基礎環境與流動性濾網
    if (vol_ma20_arr[i] * t_c) < MIN_TURNOVER:
        return None
    if (atr_arr[i] / t_c) < MIN_ATR_PCT or t_c < ma60_arr[i]:
        return None
    if not (ma5_arr[i] > ma10_arr[i] > ma20_arr[i]):
        return None

    # 2. 排除一字線漲停鎖死 (實盤買不到)
    is_limit_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085)
    is_locked_up = is_limit_up and ((t_h - t_o) / t_o < 0.001) and ((t_h - t_l) / t_l < 0.001)
    if is_locked_up:
        return None

    # 3. 今日突破點火判定 (漲停享有免除部分K棒純度豁免)
    vol_m = t_v / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0
    k_len = (t_h - t_l) + 1e-9
    body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
    upper_shadow_ratio = (t_h - max(t_c, t_o)) / k_len

    if not is_limit_up:
        if (t_c <= t_o or
            vol_m < S4_CONFIG['MIN_VOL_MULT'] or
            body_pct < S4_CONFIG['BODY_PCT_MIN'] or
            upper_shadow_ratio > S4_CONFIG['UPPER_SHADOW_MAX']):
            return None

    # 4. 尋找符合母子線壓縮結構的母K (4~8天)
    min_d = S4_CONFIG['MIN_CONSOL_DAYS']
    max_d = S4_CONFIG['MAX_CONSOL_DAYS']
    start_k = max(0, i - max_d - 1)
    matched_master = None

    for m_idx in range(start_k, i - min_d):
        m_h, m_l = high_arr[m_idx], low_arr[m_idx]
        if m_l <= 0:
            continue

        m_range = (m_h - m_l) / m_l
        if m_range < S4_CONFIG['MASTER_MIN_RANGE'] or m_range > S4_CONFIG['MASTER_MAX_RANGE']:
            continue

        breakout_req = m_h * (1.0 + S4_CONFIG['BREAKOUT_PCT'])
        if y_c >= breakout_req or t_c < breakout_req:
            continue

        # 影線極限邊界檢查 (<= 6%)
        if (high_arr[m_idx + 1 : i].max() - m_h) / m_h > S4_CONFIG['WICK_OUT_PCT']:
            continue
        if (m_l - low_arr[m_idx + 1 : i].min()) / m_l > S4_CONFIG['WICK_OUT_PCT']:
            continue

        # 實體包容誤差 (0.5%) 與單日黃牌容錯
        tol_h = m_h * (1.0 + S4_CONFIG['BODY_TOL_PCT'])
        tol_l = m_l * (1.0 - S4_CONFIG['BODY_TOL_PCT'])
        valid_inside = True
        yellow_card = False

        for j in range(m_idx + 1, i):
            c_bh = max(open_arr[j], close_arr[j])
            c_bl = min(open_arr[j], close_arr[j])
            if (c_bh > tol_h) or (c_bl < tol_l):
                if not S4_CONFIG['ALLOW_YELLOW_CARD'] or yellow_card:
                    valid_inside = False
                    break
                yellow_card = True
            else:
                yellow_card = False

        if valid_inside:
            matched_master = (m_idx, m_h, m_l)
            break

    if matched_master is None:
        return None

    m_idx, m_h, m_l = matched_master
    consol_days = i - m_idx - 1
    initial_stop = round(max(t_c * (1.0 - S4_CONFIG['HARD_STOP_PCT']), m_l), 2)

    return StrategySignal(
        strategy_id='S4',
        strategy_name=S4_CONFIG['NAME'],
        label=f"S4母子線({consol_days}d)",
        entry_price=round(float(t_c), 2),
        stop_loss=initial_stop,
        hard_stop_pct=S4_CONFIG['HARD_STOP_PCT'],
        tp_trigger_pct=S4_CONFIG['TP_TRIGGER_PCT'],
        exit_ma=S4_CONFIG['EXIT_MA'],
        time_stop_days=S4_CONFIG['TIME_STOP_DAYS'],
        time_stop_pct=S4_CONFIG['TIME_STOP_PCT'],
        reason=f"母K振幅{(m_h-m_l)/m_l*100:.1f}%，壓縮沉澱 {consol_days} 天突破母K高點(${m_h:.2f})"
    )

def check_s4_virtual_limit_up(df: pd.DataFrame) -> Optional[StrategySignal]:
    """
    🚀 S4 盤前漲停潛力預篩 (完全對齊 Premarket_Screener)
    若今日攻上漲停即完成母子線突破
    """
    if 'MA60' not in df.columns or 'ATR' not in df.columns or 'Vol_MA20' not in df.columns:
        df = calculate_base_indicators(df)
    df = df.dropna(subset=['MA60', 'ATR', 'Vol_MA20'])
    i = len(df) - 1
    if i < 60:
        return None

    open_arr = df['Open'].values
    high_arr = df['High'].values
    low_arr = df['Low'].values
    close_arr = df['Close'].values
    atr_arr = df['ATR'].values
    ma5_arr = df['MA5'].values
    ma10_arr = df['MA10'].values
    ma20_arr = df['MA20'].values
    ma60_arr = df['MA60'].values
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

    min_d = S4_CONFIG['MIN_CONSOL_DAYS']
    max_d = S4_CONFIG['MAX_CONSOL_DAYS']
    start_k = max(0, i - max_d - 1)

    for m_idx in range(start_k, i - min_d + 1):
        m_h, m_l = high_arr[m_idx], low_arr[m_idx]
        if m_l <= 0:
            continue

        m_range = (m_h - m_l) / m_l
        if m_range < S4_CONFIG['MASTER_MIN_RANGE'] or m_range > S4_CONFIG['MASTER_MAX_RANGE']:
            continue

        # 昨日尚未達突破標準，且今日漲停價可達母K高點 + BREAKOUT_PCT
        breakout_req = m_h * (1.0 + S4_CONFIG['BREAKOUT_PCT'])
        if t_c >= breakout_req or est_lu < breakout_req:
            continue

        tol_h = m_h * (1.0 + S4_CONFIG['BODY_TOL_PCT'])
        tol_l = m_l * (1.0 - S4_CONFIG['BODY_TOL_PCT'])
        valid_inside = True
        yellow_card = False

        for j in range(m_idx + 1, i + 1):
            if (high_arr[j] - m_h) / m_h > S4_CONFIG['WICK_OUT_PCT'] or (m_l - low_arr[j]) / m_l > S4_CONFIG['WICK_OUT_PCT']:
                valid_inside = False
                break
            c_bh = max(open_arr[j], close_arr[j])
            c_bl = min(open_arr[j], close_arr[j])
            if (c_bh > tol_h) or (c_bl < tol_l):
                if yellow_card:
                    valid_inside = False
                    break
                yellow_card = True
            else:
                yellow_card = False

        if valid_inside:
            consol_days = i - m_idx
            initial_stop = round(max(est_lu * (1.0 - S4_CONFIG['HARD_STOP_PCT']), m_l), 2)
            return StrategySignal(
                strategy_id='S4',
                strategy_name=S4_CONFIG['NAME'],
                label=f"S4母子線({consol_days}d)",
                entry_price=est_lu,
                stop_loss=initial_stop,
                hard_stop_pct=S4_CONFIG['HARD_STOP_PCT'],
                tp_trigger_pct=S4_CONFIG['TP_TRIGGER_PCT'],
                exit_ma=S4_CONFIG['EXIT_MA'],
                time_stop_days=S4_CONFIG['TIME_STOP_DAYS'],
                time_stop_pct=S4_CONFIG['TIME_STOP_PCT'],
                reason=f"母K壓縮沉澱 {consol_days} 天，今日攻上漲停(${est_lu})即刻突破母K高點(${m_h:.2f})",
                is_virtual_limit_up=True
            )

    return None
