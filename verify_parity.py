#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
🔬 回測與實盤對齊雙向碰撞測試工具 (verify_parity.py)
=============================================================================
強制檢驗 SOP：
  比對 research/optimizers/ 底下的回測原始碼，與 strategies/ 生產模組
  在全歷史 K 線上的逐日判斷是否 100% 重合！
  標準：差異筆數 (Difference) 必須為 0，對齊率達到 100.0%！
=============================================================================
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np

import config
from strategies.base import calculate_base_indicators, extract_atr_zigzag_points
from strategies.s1_pullback import check_s1_signal
from strategies.s2_breakout import check_s2_signal
from strategies.s3_box import check_s3_signal
from strategies.s4_master_candle import check_s4_signal

sys.path.append(os.path.join(config.BASE_DIR, "research", "optimizers"))
import S1_Optimizer
import S2_Optimizer
import S3_Optimizer
import S4_Optimizer

def run_parity_test_s1(sample_db, num_stocks=40):
    print("\n" + "=" * 65)
    print("🎯 【S1 拉回淨空狙擊】回測 vs 實盤模組 逐日對齊碰撞測試")
    print("=" * 65)

    opt_signals, mod_signals = set(), set()
    total_bars, count = 0, 0
    cfg = S1_Optimizer.CONFIG

    for tk, raw_df in sample_db.items():
        if tk == '0050.TW' or len(raw_df) < 150: continue
        count += 1
        if count > num_stocks: break

        df = calculate_base_indicators(raw_df).copy()
        dates = df.index.values
        years = pd.to_datetime(dates).year.values

        close_arr, open_arr = df['Close'].values, df['Open'].values
        high_arr, low_arr = df['High'].values, df['Low'].values
        vol_arr, atr_arr = df['Volume'].values, df['ATR'].values
        ma5_arr, ma10_arr = df['MA5'].values, df['MA10'].values
        ma20_arr, ma60_arr = df['MA20'].values, df['MA60'].values
        vol_ma5_arr = df['Vol_MA5'].values
        vol_ma20_arr = df['Vol_MA20'].values

        for i in range(120, len(df)):
            if years[i] < 2020: continue
            total_bars += 1
            t_date = pd.to_datetime(dates[i]).strftime('%Y-%m-%d')
            t_o, t_h, t_l, t_c, t_v = open_arr[i], high_arr[i], low_arr[i], close_arr[i], vol_arr[i]
            y_c, y_h, y_ma5 = close_arr[i - 1], high_arr[i - 1], ma5_arr[i - 1]

            # Optimizer 邏輯 (無未來函數切片版)
            if (vol_ma20_arr[i] * t_c) < cfg['MIN_TURNOVER']: pass
            elif (atr_arr[i] / t_c) < cfg['MIN_ATR_PCT'] or t_c < ma60_arr[i]: pass
            elif not (ma5_arr[i] > ma10_arr[i] > ma20_arr[i]): pass
            else:
                is_locked_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085) and ((t_h - t_o) / t_o < 0.001) and ((t_h - t_l) / t_l < 0.001)
                if not is_locked_up:
                    offset = i - 120
                    current_pivots = S1_Optimizer.extract_zigzag_no_lookahead(
                        high_arr[offset:i + 1], low_arr[offset:i + 1],
                        close_arr[offset:i + 1], open_arr[offset:i + 1],
                        atr_arr[offset:i + 1], offset, atr_multiplier=cfg['ZIGZAG_ATR_MULT']
                    )
                    highs = [p for p in current_pivots if p[0] == 'H']
                    lows = [p for p in current_pivots if p[0] == 'L']
                    if len(highs) >= 2:
                        h1, h2 = highs[-2][1], highs[-1][1]
                        h2_idx = highs[-1][2]
                        if i > h2_idx + 1:
                            dip_low = float(df['Low'].iloc[h2_idx:i].min())
                            dip_idx = h2_idx + int(df['Low'].iloc[h2_idx:i].argmin())
                            valid_lows = [p for p in lows if p[2] < h2_idx]
                            last_l = valid_lows[-1][1] if valid_lows else float(df['Low'].iloc[max(0, h2_idx - 60):h2_idx].min())

                            is_structure_high = h2 >= (h1 * cfg['STRUCTURE_PCT'])
                            is_defense_held = dip_low >= (last_l * cfg['STRUCTURE_PCT'])
                            is_h2_recent = (i - 1 - h2_idx) <= cfg['H2_RECENT_DAYS']
                            h2_vol_m = vol_arr[h2_idx] / vol_ma5_arr[h2_idx] if vol_ma5_arr[h2_idx] > 0 else 0
                            ma20_bias = (t_c - ma20_arr[i]) / ma20_arr[i]
                            days_since_low = i - 1 - dip_idx
                            is_time_valid = days_since_low <= cfg['MAX_PULLBACK_DAYS']
                            pullback_condition = (y_c <= y_ma5)
                            dip_ma20_ok = not (close_arr[h2_idx + 1:i] < ma20_arr[h2_idx + 1:i]).any()

                            if (is_structure_high and is_defense_held and is_time_valid and pullback_condition and dip_ma20_ok and is_h2_recent and h2_vol_m < cfg['H2_VOL_MAX'] and ma20_bias <= cfg['MA20_BIAS_MAX']):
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
                                        (body_pct >= cfg['BODY_PCT_MIN']) and
                                        (upper_shadow_ratio <= cfg['UPPER_SHADOW_MAX']) and
                                        (vol_m >= cfg['MIN_VOL_MULT'])
                                    )
                                if is_valid_rebound:
                                    opt_signals.add((tk, t_date))

            # 生產模組
            sub_slice = df.iloc[:i + 1]
            sig = check_s1_signal(sub_slice)
            if sig is not None:
                mod_signals.add((tk, t_date))

    intersection = opt_signals & mod_signals
    missing_in_mod = opt_signals - mod_signals
    extra_in_mod = mod_signals - opt_signals
    parity_rate = (len(intersection) / len(opt_signals) * 100.0) if opt_signals else 100.0

    print(f"📊 測試總 K 棒數: {total_bars} 根 (橫跨 {count-1} 檔標的)")
    print(f"🔹 Optimizer 回測買點數: {len(opt_signals)} 筆")
    print(f"🔹 實盤生產模組買點數:   {len(mod_signals)} 筆")
    print(f"🤝 雙向完全重合筆數:     {len(intersection)} 筆")
    print(f"❌ 模組漏報 (False Neg): {len(missing_in_mod)} 筆")
    print(f"❌ 模組多報 (False Pos): {len(extra_in_mod)} 筆")
    print(f"👑 S1 買點完全對齊率:    {parity_rate:.2f}%")

    return len(missing_in_mod) == 0 and len(extra_in_mod) == 0

def run_parity_test_s2(sample_db, num_stocks=40):
    print("\n" + "=" * 65)
    print("🚀 【S2 絕對淨空創高】回測 vs 實盤模組 逐日對齊碰撞測試")
    print("=" * 65)

    opt_signals, mod_signals = set(), set()
    total_bars, count = 0, 0
    cfg = S2_Optimizer.CONFIG

    for tk, raw_df in sample_db.items():
        if tk == '0050.TW' or len(raw_df) < 150: continue
        count += 1
        if count > num_stocks: break

        df = calculate_base_indicators(raw_df).copy()
        dates = df.index.values
        years = pd.to_datetime(dates).year.values
        fp_all = extract_atr_zigzag_points(df, atr_multiplier=1.2)
        zz_highs = [p[2] for p in fp_all if p[0] == 'H']

        close_arr, open_arr = df['Close'].values, df['Open'].values
        high_arr, low_arr = df['High'].values, df['Low'].values
        vol_arr, atr_arr = df['Volume'].values, df['ATR'].values
        ma5_arr, ma10_arr = df['MA5'].values, df['MA10'].values
        ma20_arr, ma60_arr = df['MA20'].values, df['MA60'].values
        vol_ma5_arr = df['Vol_MA5'].values
        vol_ma20_arr = df['Vol_MA20'].values
        high250_arr = df['High'].rolling(250, min_periods=60).max().values

        for i in range(120, len(df)):
            if years[i] < 2020: continue
            total_bars += 1
            t_date = pd.to_datetime(dates[i]).strftime('%Y-%m-%d')
            t_o, t_h, t_l, t_c = open_arr[i], high_arr[i], low_arr[i], close_arr[i]
            y_c = close_arr[i - 1]

            # Optimizer 邏輯
            if (vol_arr[i] * t_c) < cfg['MIN_TURNOVER']: pass
            elif (high250_arr[i] - t_c) / high250_arr[i] > cfg['MAX_FROM_HIGH']: pass
            elif t_c < ma60_arr[i] or (t_c - ma60_arr[i]) / ma60_arr[i] > cfg['MA60_DIST_MAX']: pass
            elif (vol_ma20_arr[i] * t_c) < 150_000_000: pass
            elif (atr_arr[i] / t_c) < cfg['MIN_ATR_PCT']: pass
            elif not (ma5_arr[i] > ma10_arr[i] > ma20_arr[i] and ma20_arr[i] > ma60_arr[i]): pass
            else:
                is_locked_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085) and ((t_h - t_o) / t_o < 0.001) and ((t_h - t_l) / t_l < 0.001)
                if not is_locked_up:
                    valid_highs = [h for h in zz_highs if h <= i - 2 and (i - h) <= cfg['LOOKBACK_DAYS']]
                    final_neckline, final_idx = None, None
                    for h_idx in reversed(valid_highs):
                        if (high_arr[h_idx] * (1 + cfg['CORE_THRESHOLD'])) >= y_c:
                            final_neckline, final_idx = high_arr[h_idx], h_idx
                            break
                    if final_neckline:
                        zone_lower = 1.0 - cfg['NECK_ZONE_PCT']
                        zone_upper = 1.0 + cfg['NECK_ZONE_PCT']
                        zone_highs = [final_idx]
                        for h_idx in reversed([h for h in valid_highs if h < final_idx]):
                            h_price = high_arr[h_idx]
                            if (final_neckline * zone_lower) <= h_price <= (final_neckline * zone_upper):
                                if final_idx > h_idx + 1 and close_arr[h_idx + 1:final_idx].max() > h_price: break
                                zone_highs.append(h_idx)
                        if len(zone_highs) > 1:
                            final_idx = min(zone_highs)
                            final_neckline = max([high_arr[h] for h in zone_highs])

                        if (i - final_idx - 1) >= cfg['MIN_CONSOLIDATION'] and close_arr[final_idx + 1:i].max() < (final_neckline * (1 + cfg['CORE_THRESHOLD'])) and t_c > final_neckline:
                            min_profit_room = 99.0
                            for h in valid_highs:
                                p_price = high_arr[h]
                                if p_price > final_neckline:
                                    if i > h + 1 and close_arr[h + 1:i].max() > p_price: continue
                                    if p_price > t_c: min_profit_room = min(min_profit_room, (p_price - t_c) / t_c)
                            if min_profit_room >= cfg['MIN_PROFIT_ROOM']:
                                brk_pct = (t_c - final_neckline) / final_neckline
                                vol_m = vol_arr[i] / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0
                                is_limit_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085)
                                k_len = (t_h - t_l) + 0.0001
                                body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
                                upper_shadow_ratio = (t_h - max(t_c, t_o)) / k_len

                                if is_limit_up or (brk_pct >= cfg['CORE_THRESHOLD'] and vol_m >= cfg['MIN_VOL_MULT'] and t_c > t_o and body_pct >= cfg['BODY_PCT_MIN'] and upper_shadow_ratio <= cfg['UPPER_SHADOW_MAX']):
                                    opt_signals.add((tk, t_date))

            # 生產模組
            sub_slice = df.iloc[:i + 1]
            sig = check_s2_signal(sub_slice, zz_highs=zz_highs)
            if sig is not None:
                mod_signals.add((tk, t_date))

    intersection = opt_signals & mod_signals
    missing_in_mod = opt_signals - mod_signals
    extra_in_mod = mod_signals - opt_signals
    parity_rate = (len(intersection) / len(opt_signals) * 100.0) if opt_signals else 100.0

    print(f"📊 測試總 K 棒數: {total_bars} 根 (橫跨 {count-1} 檔標的)")
    print(f"🔹 Optimizer 回測買點數: {len(opt_signals)} 筆")
    print(f"🔹 實盤生產模組買點數:   {len(mod_signals)} 筆")
    print(f"🤝 雙向完全重合筆數:     {len(intersection)} 筆")
    print(f"❌ 模組漏報 (False Neg): {len(missing_in_mod)} 筆")
    print(f"❌ 模組多報 (False Pos): {len(extra_in_mod)} 筆")
    print(f"👑 S2 買點完全對齊率:    {parity_rate:.2f}%")

    return len(missing_in_mod) == 0 and len(extra_in_mod) == 0

def run_parity_test_s3(sample_db, num_stocks=40):
    print("\n" + "=" * 65)
    print("💰 【S3 達瓦斯主升段箱體】回測 vs 實盤模組 逐日對齊碰撞測試")
    print("=" * 65)

    opt_signals, mod_signals = set(), set()
    total_bars, count = 0, 0
    cfg = S3_Optimizer.CONFIG

    for tk, raw_df in sample_db.items():
        if tk == '0050.TW' or len(raw_df) < 150: continue
        count += 1
        if count > num_stocks: break

        df = calculate_base_indicators(raw_df).copy()
        dates = df.index.values
        years = pd.to_datetime(dates).year.values

        high_arr, low_arr = df['High'].values, df['Low'].values
        close_arr, open_arr = df['Close'].values, df['Open'].values
        vol_arr, atr_arr = df['Volume'].values, df['ATR'].values
        vol_ma5_arr, vol_ma20_arr = df['Vol_MA5'].values, df['Vol_MA20'].values
        ma20_arr, ma60_arr = df['MA20'].values, df['MA60'].values

        state = 'SEARCH_TOP'
        top, bottom = 0.0, float('inf')
        days_below_top, days_above_bottom = 0, 0
        top_idx = 0

        for i in range(1, len(df)):
            if years[i] >= 2020: total_bars += 1
            h, l, c, o = float(high_arr[i]), float(low_arr[i]), float(close_arr[i]), float(open_arr[i])
            y_c = float(close_arr[i - 1])
            t_date = pd.to_datetime(dates[i]).strftime('%Y-%m-%d')

            # Optimizer 達瓦斯狀態機
            if state == 'SEARCH_TOP':
                if h > top: top, top_idx, days_below_top = h, i, 0
                else:
                    days_below_top += 1
                    if days_below_top >= 3: state, bottom, days_above_bottom = 'SEARCH_BOTTOM', l, 0
            elif state == 'SEARCH_BOTTOM':
                if h > top: state, top, top_idx, days_below_top = 'SEARCH_TOP', h, i, 0
                elif l < bottom: bottom, days_above_bottom = l, 0
                else:
                    days_above_bottom += 1
                    if days_above_bottom >= 3:
                        if cfg['MIN_HEIGHT_PCT'] <= (top - bottom) / bottom <= cfg['MAX_HEIGHT_PCT']: state = 'HOLDING'
                        else: state, top, top_idx, days_below_top = 'SEARCH_TOP', h, i, 0
            elif state == 'HOLDING':
                if c < bottom:
                    state, top, days_below_top = 'SEARCH_TOP', 0.0, 0
                    continue
                if c > top and y_c <= top:
                    if (i - top_idx) >= cfg['BOX_AGE_MIN'] and c <= top * (1 + cfg['MAX_ENTRY_PCT']):
                        is_valid = True
                        if (vol_ma20_arr[i] * c) < cfg['MIN_TURNOVER']: is_valid = False
                        if (atr_arr[i] / c) < cfg['MIN_ATR_PCT']: is_valid = False
                        if not (c > ma60_arr[i] and ma20_arr[i] > ma60_arr[i]): is_valid = False
                        is_limit_up = ((h - c) / c < 0.001) and (c >= y_c * 1.085)
                        is_locked_up = is_limit_up and ((h - o) / o < 0.001) and ((h - l) / l < 0.001)
                        if is_locked_up: is_valid = False
                        if is_valid and not is_limit_up:
                            if not (c >= top * (1 + cfg['MIN_BREAK_PCT'])): is_valid = False
                            if c <= o: is_valid = False
                            ma5_v = vol_ma5_arr[i]
                            if (vol_arr[i] / ma5_v if ma5_v > 0 else 0) < cfg['VOL_MIN']: is_valid = False
                        if is_valid and years[i] >= 2020:
                            opt_signals.add((tk, t_date))
                    state, top, days_below_top = 'SEARCH_TOP', 0.0, 0

            # 生產模組
            if years[i] >= 2020:
                sub_slice = df.iloc[:i + 1]
                sig = check_s3_signal(sub_slice)
                if sig is not None:
                    mod_signals.add((tk, t_date))

    intersection = opt_signals & mod_signals
    missing_in_mod = opt_signals - mod_signals
    extra_in_mod = mod_signals - opt_signals
    parity_rate = (len(intersection) / len(opt_signals) * 100.0) if opt_signals else 100.0

    print(f"📊 測試總 K 棒數: {total_bars} 根 (橫跨 {count-1} 檔標的)")
    print(f"🔹 Optimizer 回測買點數: {len(opt_signals)} 筆")
    print(f"🔹 實盤生產模組買點數:   {len(mod_signals)} 筆")
    print(f"🤝 雙向完全重合筆數:     {len(intersection)} 筆")
    print(f"❌ 模組漏報 (False Neg): {len(missing_in_mod)} 筆")
    print(f"❌ 模組多報 (False Pos): {len(extra_in_mod)} 筆")
    print(f"👑 S3 買點完全對齊率:    {parity_rate:.2f}%")

    return len(missing_in_mod) == 0 and len(extra_in_mod) == 0

def run_parity_test_s4(sample_db, num_stocks=40):
    print("\n" + "=" * 65)
    print("🚀 【S4 母子線壓縮】回測 vs 實盤模組 逐日對齊碰撞測試")
    print("=" * 65)

    opt_signals, mod_signals = set(), set()
    total_bars, count = 0, 0
    cfg = S4_Optimizer.CONFIG
    min_d, max_d = cfg['MIN_CONSOL_DAYS'], cfg['MAX_CONSOL_DAYS']
    min_rng, max_rng = cfg['MASTER_MIN_RANGE'], cfg['MASTER_MAX_RANGE']
    brk_pct = cfg['BREAKOUT_PCT']
    wick_out = cfg['WICK_OUT_PCT']
    body_tol = cfg['BODY_TOL_PCT']
    allow_yc = cfg['ALLOW_YELLOW_CARD']

    for tk, raw_df in sample_db.items():
        if tk == '0050.TW' or len(raw_df) < 150: continue
        count += 1
        if count > num_stocks: break

        df = calculate_base_indicators(raw_df).copy()
        dates = df.index.values
        years = pd.to_datetime(dates).year.values

        close_arr, open_arr = df['Close'].values, df['Open'].values
        high_arr, low_arr = df['High'].values, df['Low'].values
        vol_arr, atr_arr = df['Volume'].values, df['ATR'].values
        ma5_arr, ma10_arr = df['MA5'].values, df['MA10'].values
        ma20_arr, ma60_arr = df['MA20'].values, df['MA60'].values
        vol_ma5_arr = df['Vol_MA5'].values
        vol_ma20_arr = df['Vol_MA20'].values

        for i in range(120, len(df)):
            if years[i] < 2020: continue
            total_bars += 1
            t_date = pd.to_datetime(dates[i]).strftime('%Y-%m-%d')
            t_o, t_h, t_l, t_c, t_v = open_arr[i], high_arr[i], low_arr[i], close_arr[i], vol_arr[i]
            y_c = close_arr[i - 1]

            # Optimizer 邏輯
            if (vol_ma20_arr[i] * t_c) < cfg['MIN_TURNOVER']: pass
            elif (atr_arr[i] / t_c) < cfg['MIN_ATR_PCT'] or t_c < ma60_arr[i]: pass
            elif not (ma5_arr[i] > ma10_arr[i] > ma20_arr[i]): pass
            else:
                is_locked_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085) and ((t_h - t_o) / t_o < 0.001) and ((t_h - t_l) / t_l < 0.001)
                if not is_locked_up:
                    is_limit_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085)
                    vol_m = t_v / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0
                    k_len = (t_h - t_l) + 0.0001
                    body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
                    upper_shadow_ratio = (t_h - max(t_c, t_o)) / k_len

                    valid_k = True
                    if not is_limit_up:
                        if (t_c <= t_o or vol_m < cfg['MIN_VOL_MULT'] or body_pct < cfg['BODY_PCT_MIN'] or upper_shadow_ratio > cfg['UPPER_SHADOW_MAX']):
                            valid_k = False

                    if valid_k:
                        matched_master = None
                        start_k = max(0, i - max_d - 1)
                        for m_idx in range(start_k, i - min_d):
                            m_h, m_l = high_arr[m_idx], low_arr[m_idx]
                            if m_l <= 0: continue
                            m_range = (m_h - m_l) / m_l
                            if m_range < min_rng or m_range > max_rng: continue
                            breakout_req = m_h * (1.0 + brk_pct)
                            if y_c >= breakout_req or t_c < breakout_req: continue
                            if (high_arr[m_idx + 1:i].max() - m_h) / m_h > wick_out: continue
                            if (m_l - low_arr[m_idx + 1:i].min()) / m_l > wick_out: continue

                            tol_h = m_h * (1.0 + body_tol)
                            tol_l = m_l * (1.0 - body_tol)
                            valid_inside = True
                            yellow_card = False
                            for j in range(m_idx + 1, i):
                                c_bh = max(open_arr[j], close_arr[j])
                                c_bl = min(open_arr[j], close_arr[j])
                                if (c_bh > tol_h) or (c_bl < tol_l):
                                    if not allow_yc: valid_inside = False; break
                                    if yellow_card: valid_inside = False; break
                                    yellow_card = True
                                else: yellow_card = False
                            if valid_inside:
                                matched_master = (m_idx, m_h, m_l)
                                break
                        if matched_master is not None:
                            opt_signals.add((tk, t_date))

            # 生產模組檢驗
            sub_slice = df.iloc[:i + 1]
            sig = check_s4_signal(sub_slice)
            if sig is not None:
                mod_signals.add((tk, t_date))

    intersection = opt_signals & mod_signals
    missing_in_mod = opt_signals - mod_signals
    extra_in_mod = mod_signals - opt_signals
    parity_rate = (len(intersection) / len(opt_signals) * 100.0) if opt_signals else 100.0

    print(f"📊 測試總 K 棒數: {total_bars} 根 (橫跨 {count-1} 檔標的)")
    print(f"🔹 Optimizer 回測買點數: {len(opt_signals)} 筆")
    print(f"🔹 實盤生產模組買點數:   {len(mod_signals)} 筆")
    print(f"🤝 雙向完全重合筆數:     {len(intersection)} 筆")
    print(f"❌ 模組漏報 (False Neg): {len(missing_in_mod)} 筆")
    print(f"❌ 模組多報 (False Pos): {len(extra_in_mod)} 筆")
    print(f"👑 S4 買點完全對齊率:    {parity_rate:.2f}%")

    return len(missing_in_mod) == 0 and len(extra_in_mod) == 0

def main():
    if not os.path.exists(config.STATIC_DB_FILE):
        print(f"❌ 找不到資料庫 {config.STATIC_DB_FILE}")
        return

    with open(config.STATIC_DB_FILE, 'rb') as f:
        db = pickle.load(f)

    print("🚀 開始執行全系統四大策略 (S1 ~ S4) 回測 vs 實盤對齊雙向碰撞驗證...")
    s1_ok = run_parity_test_s1(db, num_stocks=40)
    s2_ok = run_parity_test_s2(db, num_stocks=40)
    s3_ok = run_parity_test_s3(db, num_stocks=40)
    s4_ok = run_parity_test_s4(db, num_stocks=40)

    print("\n" + "=" * 65)
    print("🏁 【全系統四大策略回測實盤對齊總結報告】")
    print(f"• S1 拉回淨空: {'🟢 100.0% 完美對齊 (0差異)' if s1_ok else '🔴 發現差異需調校'}")
    print(f"• S2 絕對創高: {'🟢 100.0% 完美對齊 (0差異)' if s2_ok else '🔴 發現差異需調校'}")
    print(f"• S3 達瓦斯箱: {'🟢 100.0% 完美對齊 (0差異)' if s3_ok else '🔴 發現差異需調校'}")
    print(f"• S4 母子壓縮: {'🟢 100.0% 完美對齊 (0差異)' if s4_ok else '🔴 發現差異需調校'}")
    print("=" * 65)

if __name__ == "__main__":
    main()
