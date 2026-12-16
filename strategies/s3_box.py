from typing import Optional
import pandas as pd
import numpy as np

from config import S3_CONFIG, MIN_TURNOVER, MIN_ATR_PCT
from strategies.base import (
    StrategySignal,
    calculate_base_indicators,
    calc_twse_limit_up,
    sim_today_mas
)

def check_s3_signal(df: pd.DataFrame) -> Optional[StrategySignal]:
    """
    💰 S3 達瓦斯主升段箱頂突破 - 盤後正式信號探測器 (對齊 S3_Optimizer 無偏差定案版)
    """
    df = calculate_base_indicators(df)
    if len(df) < 100 or pd.isna(df['MA60'].iloc[-1]) or pd.isna(df['ATR'].iloc[-1]):
        return None

    state = 'SEARCH_TOP'
    top, bottom = 0.0, float('inf')
    days_below_top, days_above_bottom = 0, 0
    top_idx = 0
    last_idx = len(df) - 1

    high_arr = df['High'].values
    low_arr = df['Low'].values
    close_arr = df['Close'].values
    open_arr = df['Open'].values
    vol_arr = df['Volume'].values
    atr_arr = df['ATR'].values
    vol_ma5_arr = df['Vol_MA5'].values
    vol_ma20_arr = df['Vol_MA20'].values
    ma20_arr = df['MA20'].values
    ma60_arr = df['MA60'].values

    for i in range(1, len(df)):
        h, l, c, o = float(high_arr[i]), float(low_arr[i]), float(close_arr[i]), float(open_arr[i])
        y_c = float(close_arr[i - 1])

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
                    if S3_CONFIG['MIN_HEIGHT_PCT'] <= (top - bottom) / bottom <= S3_CONFIG['MAX_HEIGHT_PCT']:
                        state = 'HOLDING'
                    else:
                        state, top, top_idx, days_below_top = 'SEARCH_TOP', h, i, 0

        elif state == 'HOLDING':
            if c < bottom:
                state, top, days_below_top = 'SEARCH_TOP', 0.0, 0
                continue

            # 偵測突破瞬間
            if c > top and y_c <= top:
                if i == last_idx:
                    # 1. 箱體沉澱與防追高限制
                    box_age = i - top_idx
                    if box_age < S3_CONFIG['BOX_AGE_MIN'] or c > top * (1.0 + S3_CONFIG['MAX_ENTRY_PCT']):
                        return None

                    # 2. 基礎流動性與波動率防線 (對齊 S3_Optimizer)
                    if (vol_ma20_arr[i] * c) < MIN_TURNOVER:
                        return None
                    if (atr_arr[i] / c) < MIN_ATR_PCT:
                        return None

                    # 3. 趨勢濾網 (C > 60MA 且 20MA > 60MA)
                    if not (c > ma60_arr[i] and ma20_arr[i] > ma60_arr[i]):
                        return None

                    # 排除開盤一字鎖死
                    is_limit_up = ((h - c) / c < 0.001) and (c >= y_c * 1.085)
                    is_locked_up = is_limit_up and ((h - o) / o < 0.001) and ((h - l) / l < 0.001)
                    if is_locked_up:
                        return None

                    # 4. 實體紅K、突破幅度與爆量 (漲停享有豁免)
                    if not is_limit_up:
                        if not (c >= top * (1.0 + S3_CONFIG['MIN_BREAK_PCT']) and c > o):
                            return None
                        if (vol_arr[i] / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0) < S3_CONFIG['VOL_MIN']:
                            return None

                    # 停損：取 進場價 5% 硬停損 與 箱頂 4% 假突破防禦 之嚴格者
                    initial_stop = round(max(c * (1.0 - S3_CONFIG['HARD_SL_PCT']), top * (1.0 - S3_CONFIG['TOP_SL_PCT'])), 2)

                    return StrategySignal(
                        strategy_id='S3',
                        strategy_name=S3_CONFIG['NAME'],
                        label='S3達瓦斯箱體',
                        entry_price=round(c, 2),
                        stop_loss=initial_stop,
                        hard_stop_pct=S3_CONFIG['HARD_SL_PCT'],
                        tp_trigger_pct=S3_CONFIG['TP_TRIGGER_PCT'],
                        exit_ma=S3_CONFIG['EXIT_MA'],
                        time_stop_days=0,
                        time_stop_pct=0.0,
                        reason=f"沉澱 {box_age} 天突破箱頂(${top:.2f})，站穩季線帶量突破"
                    )

                state, top, days_below_top = 'SEARCH_TOP', 0.0, 0

    return None

def check_s3_virtual_limit_up(df: pd.DataFrame) -> Optional[StrategySignal]:
    """
    💰 S3 盤前漲停潛力預篩 (對齊 S3_Optimizer 無偏差定案版)
    若今日攻上漲停即完成達瓦斯箱頂突破
    """
    if 'MA60' not in df.columns or 'ATR' not in df.columns or 'Vol_MA20' not in df.columns:
        df = calculate_base_indicators(df)
    df = df.dropna(subset=['MA60', 'ATR', 'Vol_MA20'])
    if len(df) < 100:
        return None

    state = 'SEARCH_TOP'
    top, bottom = 0.0, float('inf')
    days_below_top, days_above_bottom = 0, 0
    top_idx = 0
    last_idx = len(df) - 1

    high_arr = df['High'].values
    low_arr = df['Low'].values
    close_arr = df['Close'].values
    atr_arr = df['ATR'].values
    vol_ma20_arr = df['Vol_MA20'].values
    ma20_arr = df['MA20'].values
    ma60_arr = df['MA60'].values

    for i in range(1, len(df)):
        h, l, c = float(high_arr[i]), float(low_arr[i]), float(close_arr[i])
        y_c = float(close_arr[i - 1])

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
                    if S3_CONFIG['MIN_HEIGHT_PCT'] <= (top - bottom) / bottom <= S3_CONFIG['MAX_HEIGHT_PCT']:
                        state = 'HOLDING'
                    else:
                        state, top, top_idx, days_below_top = 'SEARCH_TOP', h, i, 0
                elif i == last_idx and days_above_bottom == 2:
                    # 昨日已守穩箱底第 2 天，今日攻上漲停即剛好滿 3 天鎖定箱體並同日突破
                    if S3_CONFIG['MIN_HEIGHT_PCT'] <= (top - bottom) / bottom <= S3_CONFIG['MAX_HEIGHT_PCT']:
                        state = 'HOLDING'

        if state == 'HOLDING':
            if c < bottom:
                state, top, days_below_top = 'SEARCH_TOP', 0.0, 0
                continue

            # 檢查最後一天若漲停是否剛好突破箱頂 (以今日索引 i + 1 計算 box_age)
            if i == last_idx and c <= top:
                est_lu = calc_twse_limit_up(c)
                box_age = (i + 1) - top_idx
                if est_lu > top and box_age >= S3_CONFIG['BOX_AGE_MIN'] and est_lu <= top * (1.0 + S3_CONFIG['MAX_ENTRY_PCT']):
                    _, _, sim_ma20, sim_ma60 = sim_today_mas(close_arr, i, est_lu)
                    if (vol_ma20_arr[i] * est_lu) >= MIN_TURNOVER * 0.70 and (atr_arr[i] / c) >= MIN_ATR_PCT * 0.85:
                        if est_lu > sim_ma60 and sim_ma20 > sim_ma60:
                            initial_stop = round(max(est_lu * (1.0 - S3_CONFIG['HARD_SL_PCT']), top * (1.0 - S3_CONFIG['TOP_SL_PCT'])), 2)
                            return StrategySignal(
                                strategy_id='S3',
                                strategy_name=S3_CONFIG['NAME'],
                                label='S3達瓦斯箱體',
                                entry_price=est_lu,
                                stop_loss=initial_stop,
                                hard_stop_pct=S3_CONFIG['HARD_SL_PCT'],
                                tp_trigger_pct=S3_CONFIG['TP_TRIGGER_PCT'],
                                exit_ma=S3_CONFIG['EXIT_MA'],
                                time_stop_days=0,
                                time_stop_pct=0.0,
                                reason=f"達瓦斯箱體沉澱 {box_age} 天(頂部${top:.2f})，今日攻上漲停(${est_lu})即刻突破",
                                is_virtual_limit_up=True
                            )

            if c > top and y_c <= top:
                state, top, days_below_top = 'SEARCH_TOP', 0.0, 0

    return None
