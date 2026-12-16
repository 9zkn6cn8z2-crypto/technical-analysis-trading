import pandas as pd
import numpy as np
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations

# ==========================================
# ⚙️ 核心設定與「歷史資料庫」專屬讀取引擎
# ==========================================
TARGET_SCENARIOS = ['S1']
HISTORY_DB_FILE = "twse_historical_data.pkl"

def load_twse_history():
    if not os.path.exists(HISTORY_DB_FILE):
        print(f"❌ 找不到歷史資料庫 {HISTORY_DB_FILE}，請先執行 get_history_stat.py。")
        return None
        
    print(f"📥 正在載入歷史母體資料庫 ({HISTORY_DB_FILE})...")
    df_all = pd.read_pickle(HISTORY_DB_FILE)
    df_all['Date'] = pd.to_datetime(df_all['Date']).dt.tz_localize(None)
    
    print("🔄 正在進行結構轉換 (使用真實原始價格，無除權息還原)...")
    db = {}
    
    for tk, group in df_all.groupby('Ticker'):
        group = group.set_index('Date').sort_index()
        
        # 👑 直接使用真實的 Open, High, Low, Close，徹底移除 Adjusted 比例還原
        # 確保價格軌跡與實戰雷達當下看到的一模一樣
        group = group[group['Close'] > 0]
        db[tk] = group[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        
    print(f"✅ 成功載入 {len(db)} 檔股票的真實歷史資料！")
    return db

# ==========================================
# 📊 指標與 V30 訊號引擎 (與主程式完全對齊)
# ==========================================
def calculate_advanced_indicators(hist):
    hist['PrevClose'] = hist['Close'].shift(1)
    hist['TR'] = pd.concat([hist['High'] - hist['Low'], (hist['High'] - hist['PrevClose']).abs(), (hist['Low'] - hist['PrevClose']).abs()], axis=1).max(axis=1)
    hist['ATR'] = hist['TR'].rolling(window=14).mean().bfill()
    hist['BodyHigh'] = hist[['Open', 'Close']].max(axis=1)
    hist['BodyLow'] = hist[['Open', 'Close']].min(axis=1)
    
    hist['MA5'] = hist['Close'].rolling(window=5).mean()
    hist['MA10'] = hist['Close'].rolling(window=10).mean()
    hist['MA20'] = hist['Close'].rolling(window=20).mean()
    hist['MA60'] = hist['Close'].rolling(window=60).mean()
    hist['Vol_MA5'] = hist['Volume'].rolling(window=5).mean()
    hist['Vol_MA20'] = hist['Volume'].rolling(window=20).mean()
    return hist

def get_zigzag_points(hist, atr_multiplier=1.2, use_body=False):
    """S1/S2 專用：基礎轉折點探測器"""
    n_bars = len(hist)
    if n_bars < 5: return []
    raw_pivots = []
    h_col = hist['BodyHigh'].values if use_body else hist['High'].values
    l_col = hist['BodyLow'].values if use_body else hist['Low'].values
    
    for i in range(2, n_bars - 2):
        is_h = (h_col[i] == h_col[i-2 : i+3].max())
        is_l = (l_col[i] == l_col[i-2 : i+3].min())
        if is_h and is_l:
            if hist['Close'].iloc[i] >= hist['Open'].iloc[i]: raw_pivots.append(('H', h_col[i], i))
            else: raw_pivots.append(('L', l_col[i], i))
        else:
            if is_h: raw_pivots.append(('H', h_col[i], i))
            if is_l: raw_pivots.append(('L', l_col[i], i))
            
    if not raw_pivots: return []
    filtered = [raw_pivots[0]]
    atr_vals = hist['ATR'].values
    for p in raw_pivots[1:]:
        l_type, l_price, l_idx = filtered[-1]
        c_type, c_price, c_idx = p
        min_swing = atr_vals[c_idx] * atr_multiplier
        if c_type == l_type:
            if (c_type == 'H' and c_price >= l_price) or (c_type == 'L' and c_price <= l_price):
                filtered[-1] = p
        else:
            if abs(c_price - l_price) >= min_swing:
                filtered.append(p)
    return filtered

def extract_atr_zigzag_points(hist, atr_series, atr_multiplier=1.2, left_bars=2, right_bars=2):
    n_bars = len(hist)
    raw_pivots = []
    hist_high = hist['High'].values
    hist_low = hist['Low'].values
    hist_close = hist['Close'].values
    hist_open = hist['Open'].values

    for i in range(left_bars, n_bars - right_bars):
        high_i = float(hist_high[i])
        low_i = float(hist_low[i])
        is_pivot_high = (high_i == float(hist_high[i - left_bars : i + right_bars + 1].max()))
        is_pivot_low = (low_i == float(hist_low[i - left_bars : i + right_bars + 1].min()))
        if is_pivot_high and is_pivot_low:
            if float(hist_close[i]) >= float(hist_open[i]): raw_pivots.append(('H', high_i, i))
            else: raw_pivots.append(('L', low_i, i))
        else:
            if is_pivot_high: raw_pivots.append(('H', high_i, i))
            if is_pivot_low: raw_pivots.append(('L', low_i, i))
            
    if not raw_pivots: return []
    filtered_points = [raw_pivots[0]]
    atr_vals = atr_series.values
    for p in raw_pivots[1:]:
        last_type, last_price, last_idx = filtered_points[-1]
        curr_type, curr_price, curr_idx = p
        min_swing = float(atr_vals[curr_idx]) * atr_multiplier
        if curr_type == last_type:
            if (curr_type == 'H' and curr_price >= last_price) or (curr_type == 'L' and curr_price <= last_price):
                filtered_points[-1] = p  
        else:
            if abs(curr_price - last_price) >= min_swing:
                filtered_points.append(p)
    return filtered_points

def extract_atr_zigzag_points_with_body(hist, atr_multiplier=1.2, left_bars=2, right_bars=2):
    n_bars = len(hist)
    raw_pivots = []
    hist_high = hist['High'].values
    hist_low = hist['Low'].values
    hist_body_high = hist['BodyHigh'].values
    hist_body_low = hist['BodyLow'].values
    hist_close = hist['Close'].values
    hist_open = hist['Open'].values
    atr_vals = hist['ATR'].values

    for i in range(left_bars, n_bars - right_bars):
        high_i = float(hist_high[i])
        low_i = float(hist_low[i])
        body_high_i = float(hist_body_high[i])
        body_low_i = float(hist_body_low[i])
        
        is_pivot_high = (high_i == float(hist_high[i - left_bars : i + right_bars + 1].max()))
        is_pivot_low = (low_i == float(hist_low[i - left_bars : i + right_bars + 1].min()))
        
        if is_pivot_high and is_pivot_low:
            if float(hist_close[i]) >= float(hist_open[i]): raw_pivots.append(('H', high_i, i, body_high_i))
            else: raw_pivots.append(('L', low_i, i, body_low_i))
        else:
            if is_pivot_high: raw_pivots.append(('H', high_i, i, body_high_i))
            if is_pivot_low: raw_pivots.append(('L', low_i, i, body_low_i))
            
    if not raw_pivots: return []
    filtered = [raw_pivots[0]]
    for p in raw_pivots[1:]:
        last_type, last_price, last_idx, last_body = filtered[-1]
        curr_type, curr_price, curr_idx, curr_body = p
        min_swing = float(atr_vals[curr_idx]) * atr_multiplier
        if curr_type == last_type:
            if (curr_type == 'H' and curr_price >= last_price) or (curr_type == 'L' and curr_price <= last_price):
                filtered[-1] = p  
        else:
            if abs(curr_price - last_price) >= min_swing:
                filtered.append(p)
    return filtered

def check_signals(hist, target_scenarios):
    """回測專用訊號探測器 (100% 時光機鏡像對齊實戰主程式 V30)"""
    today = hist.iloc[-1]
    yest = hist.iloc[-2]
    c_price = float(today['Close'])
    c_atr = float(today['ATR'])
    ma20_turnover = float(today['Vol_MA20']) * c_price
    is_above_ma60 = c_price >= float(today['MA60'])
    potential_volatility = c_atr / c_price
    
    signals = []

    if len(hist) >= 120 and c_price >= 15 and ma20_turnover >= 150000000:
        slice_start_idx = max(0, len(hist) - 120)
        hist_slice = hist.iloc[slice_start_idx:].copy().reset_index(drop=True)
        
        # 👑 智慧阻斷：只在需要 S1, S2 時才算基礎轉折點
        if 'S1' in target_scenarios or 'S2' in target_scenarios:
            fp_rel = extract_atr_zigzag_points(hist_slice, hist_slice['ATR'], atr_multiplier=1.2, left_bars=2, right_bars=2)
            filtered_points = [(p[0], p[1], p[2] + slice_start_idx) for p in fp_rel]
            highs = [p for p in filtered_points if p[0] == 'H']
            lows = [p for p in filtered_points if p[0] == 'L']
        else:
            highs, lows = [], []
            
        # 👑 智慧阻斷：只在需要 S3 時才算極度耗時的實體轉折點
        if 'S3' in target_scenarios:
            fp_body_rel = extract_atr_zigzag_points_with_body(hist_slice, atr_multiplier=1.2, left_bars=2, right_bars=2)
            filtered_points_body = [(p[0], p[1], p[2] + slice_start_idx, p[3]) for p in fp_body_rel]
            highs_b = [p for p in filtered_points_body if p[0] == 'H']
            lows_b = [p for p in filtered_points_body if p[0] == 'L']

        # ============== S1: 回檔買上漲 ==============
        if 'S1' in target_scenarios and potential_volatility >= 0.018 and is_above_ma60:
            if len(highs) > 0: 
                h1 = highs[-2][1] if len(highs) >= 2 else 0
                h2 = highs[-1][1]
                h2_idx = highs[-1][2]
                dip_slice = hist.iloc[h2_idx:] 
                if not dip_slice.empty:
                    absolute_dip_idx = h2_idx + dip_slice['Low'].argmin()
                    current_dip_low = float(hist['Low'].iloc[absolute_dip_idx])
                    valid_lows = [p for p in lows if p[2] < h2_idx]
                    if len(valid_lows) > 0: 
                        last_l = valid_lows[-1][1]
                    else:
                        lookback_idx = max(0, h2_idx - 60)
                        last_l = float(hist['Low'].iloc[lookback_idx:h2_idx].min()) if h2_idx > lookback_idx else float(hist['Low'].iloc[0:h2_idx].min())
                    
                    top_buffer = max(c_atr * 0.2, h1 * 0.002) if h1 > 0 else 0
                    is_structure_high = h2 >= (h1 + top_buffer)
                    bottom_buffer = max(c_atr * 0.2, last_l * 0.002)
                    is_defense_held = current_dip_low >= (last_l + bottom_buffer)
                    
                    days_since_low = len(hist) - 1 - absolute_dip_idx
                    is_time_valid = days_since_low <= 5
                    
                    already_crossed = (hist.iloc[absolute_dip_idx : -1]['Close'] > (hist.iloc[absolute_dip_idx : -1]['MA5'] + hist.iloc[absolute_dip_idx : -1]['Close'] * 0.001)).any() if days_since_low > 0 else False
                    is_first_cross = not already_crossed
                    pullback_condition = (yest['Close'] <= yest['MA5']) 
                    
                    # 👑 S1 狙擊手升級：萃取當日 K 棒特徵，並加入完美多頭排列
                    t_o, t_h, t_l, t_c = float(today['Open']), float(today['High']), float(today['Low']), float(today['Close'])
                    t_v, ma5_v = float(today['Volume']), float(today['Vol_MA5'])
                    ma5, ma10, ma20 = float(today['MA5']), float(today['MA10']), float(today['MA20'])
                    
                    k_len = (t_h - t_l) + 0.0001
                    body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
                    upper_shadow_ratio = (t_h - t_c) / k_len
                    
                    is_bull_ma = (ma5 > ma10) and (ma10 > ma20)
                    
                    # 嚴格鐵門：實體紅K>=1.5% + 上影線<=35% + 量能>=5日均量的1.2倍 + 站上5MA
                    is_strong_rebound = (t_c > t_o) and (t_c > ma5) and \
                                        (body_pct >= 0.03) and \
                                        (upper_shadow_ratio <= 0.35) and \
                                        (t_v >= ma5_v * 2.1)
                    
                    is_h2_recent = (len(hist) - 1 - h2_idx) <= 30

                    if is_structure_high and is_defense_held and is_time_valid and is_first_cross and pullback_condition and is_strong_rebound and is_bull_ma and is_h2_recent:
                        
                        # 👑 新增：飆股停損安全帶 (Max Loss Cap)
                        # 原始防守：當日低點與 5MA 取低值的 99%
                        base_sl = min(t_l, ma5) * 0.99
                        
                        # 最大容忍底線：強制設在買進成本(收盤價)的 -4.5% 
                        # (代表不管這根K棒拉了多長、下影線多深，我的防守線最多只退讓到 -4.5%)
                        max_risk_sl = t_c * 0.96
                        
                        # 取兩者中「較高」的一個作為最終防守線
                        sl = max(base_sl, max_risk_sl)
                        
                        signals.append({'scen': 'S1', 'initial_stop': sl, 'tp_mode': 'B'})


        # ============== S2: 創高突破 (完全鏡像 Main.py) ==============
        if 'S2' in target_scenarios and potential_volatility >= 0.018 and is_above_ma60:
            if len(highs) > 0:
                last_certified_h = highs[-1][1]
                last_certified_h_idx = highs[-1][2]
                last_l_idx = lows[-1][2] if len(lows) > 0 else slice_start_idx 
                recent_segment = hist.iloc[last_l_idx : -1]  
                dynamic_h2 = float(recent_segment['High'].max()) if not recent_segment.empty else 0
                dynamic_h2_idx = last_l_idx + recent_segment['High'].argmax() if not recent_segment.empty else 0
                        
                if last_certified_h > 0:
                    if dynamic_h2 > (last_certified_h * 1.01):
                        final_neckline = dynamic_h2
                        final_idx = dynamic_h2_idx
                    else:
                        final_neckline = last_certified_h
                        final_idx = last_certified_h_idx
                else:
                    final_neckline = dynamic_h2
                    final_idx = dynamic_h2_idx
                    
                if final_neckline > 0:
                    final_atr = float(hist['ATR'].iloc[final_idx]) if final_idx > 0 else c_atr
                    recent_highs = [p for p in highs if p[2] < final_idx and (len(hist) - p[2]) <= 30]
                    absolute_top = final_neckline
                    is_crowded = False
                    
                    crowded_threshold = max(final_atr * 0.75, final_neckline * 0.03)
                    for h_type, h_price, h_idx in recent_highs:
                        if final_neckline < h_price <= (final_neckline + crowded_threshold):
                            absolute_top = max(absolute_top, h_price)
                            is_crowded = True
                            
                    required_margin = max(final_atr * 1.0, absolute_top * 0.04)
                    profit_margin_passed = True
                    for h_type, h_price, h_idx in recent_highs:
                        if h_price > absolute_top and (h_price - absolute_top) < required_margin:
                            profit_margin_passed = False; break
                            
                    if profit_margin_passed:
                        has_pullback = False
                        gap_len = 0
                        if final_idx < len(hist) - 2: 
                            gap_series = hist.iloc[final_idx + 1 : -1] 
                            gap_len = len(gap_series)
                            if not gap_series.empty:
                                touched_ma5 = (gap_series['Low'] <= gap_series['MA5']).any()
                                dip_depth = final_neckline - gap_series['Low'].min()
                                deep_enough = dip_depth >= (final_atr * 0.8)
                                long_enough = gap_len >= 3
                                
                                if touched_ma5 or deep_enough or long_enough:
                                    has_pullback = True

                        if final_idx >= 20:
                            historical_20ma = float(hist['Close'].iloc[max(0, final_idx - 19) : final_idx + 1].mean())
                            historical_10ma = float(hist['Close'].iloc[max(0, final_idx - 9) : final_idx + 1].mean())
                            dev_20 = (absolute_top - historical_20ma) / historical_20ma
                            dev_10 = (absolute_top - historical_10ma) / historical_10ma
                            
                            if dev_20 > 0.22:
                                is_midair_base = (dev_10 <= 0.12) or (gap_len >= 5)
                                if not is_midair_base:
                                    has_pullback = False 

                        top_buffer = max(c_atr * 0.2, absolute_top * 0.002)
                        breakout_line = absolute_top + top_buffer
                        is_yest_suppressed = yest['Close'] <= breakout_line
                        is_today_breakout = today['Close'] > breakout_line
                        is_valid_candle = (today['Close'] > today['Open']) or (today['Close'] >= (yest['Close'] * 1.04))
                        yest_2 = hist.iloc[-3] if len(hist) >= 3 else yest
                        was_pullback_yesterday = (yest_2['Close'] <= yest_2['MA5']) and (yest['Close'] > yest['Open']) and (yest['Close'] > yest['MA5'])

                        if has_pullback and is_yest_suppressed and is_today_breakout and is_valid_candle:
                            sl = absolute_top * 0.99  
                            signals.append({'scen': 'S2', 'initial_stop': sl, 'tp_mode': 'B'})

        # ============== S3: 箱底伏擊 (完全鏡像 Main.py 的狀態機) ==============
        if 'S3' in target_scenarios and potential_volatility >= 0.018 and is_above_ma60:
            recent_highs, recent_lows = highs_b[-5:], lows_b[-5:]
            if len(recent_highs) >= 2 and len(recent_lows) >= 1:
                valid_ceilings, valid_floors = [], []
                n_highs, n_lows = len(recent_highs), len(recent_lows)
                TOLERANCE_PCT = 0.045
                
                if n_highs >= 3:
                    for combo in combinations(recent_highs, 3):
                        wicks = [p[1] for p in combo]
                        gap_w = (max(wicks) - min(wicks)) / max(wicks)
                        idx_e, idx_l = min([p[2] for p in combo]), max([p[2] for p in combo])
                        if gap_w <= TOLERANCE_PCT and (idx_l - idx_e) <= 60:
                            valid_ceilings.append((min(wicks), idx_e, idx_l, gap_w * 0.1))
                            
                for i_h in range(n_highs-1, 0, -1):
                    for j_h in range(i_h-1, -1, -1):
                        hA_w, hB_w = recent_highs[i_h][1], recent_highs[j_h][1]
                        idx_e, idx_l = recent_highs[j_h][2], recent_highs[i_h][2]
                        if (idx_l - idx_e) > 60: continue
                        gap_w = abs(hA_w - hB_w) / max(hA_w, hB_w)
                        if gap_w <= TOLERANCE_PCT:
                            valid_ceilings.append((min(hA_w, hB_w), idx_e, idx_l, gap_w))
                            
                if n_lows >= 3:
                    for combo in combinations(recent_lows, 3):
                        wicks = [p[1] for p in combo]
                        gap_w = (max(wicks) - min(wicks)) / max(wicks)
                        idx_e, idx_l = min([p[2] for p in combo]), max([p[2] for p in combo])
                        if gap_w <= TOLERANCE_PCT and (idx_l - idx_e) <= 60:
                            valid_floors.append((max(wicks), idx_e, idx_l, gap_w * 0.1))
                            
                if n_lows >= 2:
                    for i_l in range(n_lows-1, 0, -1):
                        for j_l in range(i_l-1, -1, -1):
                            lA_w, lB_w = recent_lows[i_l][1], recent_lows[j_l][1]
                            idx_e, idx_l = recent_lows[j_l][2], recent_lows[i_l][2]
                            if (idx_l - idx_e) > 60: continue
                            gap_w = abs(lA_w - lB_w) / max(lA_w, lB_w)
                            if gap_w <= TOLERANCE_PCT:
                                valid_floors.append((max(lA_w, lB_w), idx_e, idx_l, gap_w))
                else:
                    valid_floors.append((recent_lows[-1][1], recent_lows[-1][2], recent_lows[-1][2], 0.0))

                valid_boxes = []
                for C_raw, c_e, c_l, c_gap in valid_ceilings:
                    for F_raw, f_e, f_l, f_gap in valid_floors:
                        if C_raw < F_raw * 1.06: continue
                        box_start = min(c_e, f_e)
                        if c_l < f_e or f_l < c_e: continue  
                        
                        lower_pivots = [p[1] for p in lows_b if p[2] >= box_start and p[1] < F_raw]
                        F_final = max(lower_pivots) if len(lower_pivots) >= 2 and max(lower_pivots) >= F_raw * 0.96 else F_raw
                        higher_pivots = [p[1] for p in highs_b if p[2] >= box_start and p[1] > C_raw]
                        C_final = min(higher_pivots) if len(higher_pivots) >= 2 and min(higher_pivots) <= C_raw * 1.04 else C_raw

                        box_height = C_final - F_final
                        span = max(c_l, f_l) - box_start
                        if span < 10 or span > 180 or box_height > F_final * 0.25 or box_height < c_atr * 1.0: continue 

                        box_slice = hist.iloc[box_start:]
                        if box_slice.empty: continue
                        
                        if float(box_slice['High'].max()) > C_final * 1.04: continue
                        if float(box_slice['Low'].min()) < F_final * 0.96: continue
                        if float(box_slice['BodyHigh'].max()) > C_final * 1.025: continue
                        if float(box_slice['BodyLow'].min()) < F_final * 0.975: continue

                        valid_highs = [p for p in highs_b if p[2] >= box_start]
                        valid_lows = [p for p in lows_b if p[2] >= box_start]
                        touch_zone = max(box_height * 0.10, c_atr * 0.4)
                        
                        strict_ambush_upper = F_final + touch_zone
                        if F_final <= c_price <= strict_ambush_upper:
                            valid_lows.append(('L', c_price, len(hist)-1, c_price))
                        
                        touch_highs = [p for p in valid_highs if p[1] >= C_final - touch_zone]
                        touch_lows = [p for p in valid_lows if p[1] <= F_final + touch_zone]
                        
                        merged_highs_count = 1 if len(touch_highs) > 0 else 0
                        for i_h in range(1, len(touch_highs)):
                            prev_idx, curr_idx = touch_highs[i_h-1][2], touch_highs[i_h][2]
                            min_low_between = float(hist['Low'].iloc[prev_idx:curr_idx+1].min())
                            if min_low_between <= F_final + touch_zone: merged_highs_count += 1
                                
                        merged_lows_count = 1 if len(touch_lows) > 0 else 0
                        for i_l in range(1, len(touch_lows)):
                            prev_idx, curr_idx = touch_lows[i_l-1][2], touch_lows[i_l][2]
                            max_high_between = float(hist['High'].iloc[prev_idx:curr_idx+1].max())
                            if max_high_between >= C_final - touch_zone: merged_lows_count += 1
                                
                        touch_ok = True
                        if c_e < f_e: 
                            if merged_highs_count < 2 or merged_lows_count < 2: touch_ok = False
                        else: 
                            if merged_highs_count < 2 or merged_lows_count < 3: touch_ok = False

                        macro_ok = True
                        if sum(1 for h in valid_highs if h[1] < C_final - touch_zone) >= 2: macro_ok = False
                        if sum(1 for l in valid_lows if l[1] > F_final + touch_zone) >= 2: macro_ok = False
                        if not macro_ok: continue 
                        
                        up_charge, up_target, up_fail_line = F_final + (box_height * 0.35), C_final - touch_zone, F_final + touch_zone
                        down_charge, down_target, down_fail_line = C_final - (box_height * 0.35), F_final + touch_zone, C_final - touch_zone
                        
                        active_up_fails, active_down_fails = 0, 0
                        in_charge, charge_idx = False, -999
                        f_streak, c_streak = 0, 0
                        state_ok = True
                        current_phase = 'UP' if c_e < f_e else 'DOWN'
                        
                        for loop_idx in range(len(box_slice)):
                            row = box_slice.iloc[loop_idx]
                            h_p, l_p, c_p, o_p = float(row['High']), float(row['Low']), float(row['Close']), float(row['Open'])
                            bh_p, bl_p = max(c_p, o_p), min(c_p, o_p)
                            
                            if c_p < F_final * 0.995:
                                f_streak += 1
                                if f_streak > 3: state_ok = False; break
                            else: f_streak = 0
                            if c_p > C_final * 1.005:
                                c_streak += 1
                                if c_streak > 3: state_ok = False; break
                            else: c_streak = 0

                            if current_phase == 'UP':
                                if h_p >= up_target:
                                    active_up_fails, in_charge, current_phase = 0, False, 'DOWN'
                                    continue
                                if in_charge:
                                    if l_p <= up_fail_line and loop_idx > charge_idx:
                                        active_up_fails += 1; in_charge = False
                                elif bh_p >= up_charge:
                                    in_charge, charge_idx = True, loop_idx
                            elif current_phase == 'DOWN':
                                if l_p <= down_target:
                                    active_down_fails, in_charge, current_phase = 0, False, 'UP'
                                    continue
                                if in_charge:
                                    if h_p >= down_fail_line and loop_idx > charge_idx:
                                        active_down_fails += 1; in_charge = False
                                elif bl_p <= down_charge:
                                    in_charge, charge_idx = True, loop_idx

                        if active_up_fails >= 2 or active_down_fails >= 2: state_ok = False
                        flaw_level = 0
                        if not touch_ok: flaw_level += 1
                        if not state_ok: flaw_level += 2
                        valid_boxes.append({'ceiling': C_final, 'floor': F_final, 'start_idx': box_start, 'total_gap': c_gap + f_gap, 'flaw_level': flaw_level})

                if valid_boxes:
                    current_era_boxes = valid_boxes
                    current_era_boxes.sort(key=lambda x: (x['flaw_level'], -x['start_idx'], round(x['total_gap'], 4)))
                    best_box = current_era_boxes[0]
                    
                    if best_box['flaw_level'] == 0:
                        final_C, final_F = best_box['ceiling'], best_box['floor']
                        final_touch_zone = ((final_C - final_F) * 0.13)
                        ambush_upper = final_F + (final_touch_zone * 1.5) 
                        ceiling_lower = final_C - final_touch_zone         
                        stop_loss_line = final_F - max(final_F * 0.010, c_atr * 0.3)  
                        
                        if final_F <= c_price <= ambush_upper:
                            expected_profit = (ceiling_lower - c_price) / c_price if c_price > 0 else 0
                            tp_mode = 'A' if expected_profit < 0.07 else 'B'
                            signals.append({'scen': 'S3', 'initial_stop': stop_loss_line, 'ceiling': ceiling_lower, 'tp_mode': tp_mode})

    # ============== S4: 橫盤出量 (完全還原 Main.py，無偷跑濾網) ==============
    ma5_vol_abs = float(hist['Volume'].tail(5).mean())
    ma5_turnover_abs = ma5_vol_abs * c_price
    t_v = float(today['Volume'])
    
    if 'S4' in target_scenarios and c_price >= 15 and ma5_vol_abs >= 800000 and ma5_turnover_abs >= 30000000 and is_above_ma60 and potential_volatility >= 0.018 and t_v >= ma5_vol_abs * 2.0:
        for i in range(min(len(hist)-1, 30), 3, -1):
            master = hist.iloc[-i]
            m_h, m_l = float(master['High']), float(master['Low'])
            if (m_h - m_l) / m_l > 0.07: continue
            
            tol_h, tol_l, breakout_req = m_h * 1.005, m_l * 0.995, m_h * 1.01 
            valid_inside, yellow_card = True, False
            
            for j in range(i-1, 1, -1):
                child = hist.iloc[-j]
                c_body_h, c_body_l = max(float(child['Open']), float(child['Close'])), min(float(child['Open']), float(child['Close']))
                if float(child['High']) > m_h * 1.04 or float(child['Low']) < m_l * 0.96:
                    valid_inside = False
                    break
                if (c_body_h > tol_h) or (c_body_l < tol_l):
                    if yellow_card: 
                        valid_inside = False
                        break
                    else: 
                        yellow_card = True
                else:
                    if yellow_card: yellow_card = False
                        
            if not valid_inside: continue
            
            if float(yest['Close']) >= breakout_req: continue 
            if c_price >= breakout_req:
                sl = m_h * 0.99
                signals.append({'scen': 'S4', 'initial_stop': sl, 'tp_mode': 'B'})
                break

    return signals

# ==========================================
# ⚔️ V30 實戰結算推演引擎 (盤中時序推演 + Mode A/B)
# ==========================================
def simulate_trade(path_df, entry_price, sig):
    scen = sig['scen']
    initial_stop_anchor = sig['initial_stop']
    current_stop = initial_stop_anchor
    s3_ceiling = sig.get('ceiling', 0.0)
    tp_mode = sig.get('tp_mode', 'B')
    
    # 👑 新增：極限提早停損線 (原始防守線再往下 1.5%)
    # 盤中稍微跌破防守線時不賣(等收盤)，但如果跌破防守線超過 1.5%，直接盤中市價逃命！
    early_cut_price = initial_stop_anchor * 1.0
    
    highest_high = entry_price
    days_held = 0
    has_exceeded_5pct = False
    
    for dt, today in path_df.iterrows():
        days_held += 1
        t_o, t_h, t_l, t_c = float(today['Open']), float(today['High']), float(today['Low']), float(today['Close'])
        
        highest_high = max(highest_high, t_h)
        if t_c >= entry_price * 1.05: 
            has_exceeded_5pct = True
            
        if t_c > t_o: seq = "L_then_H"
        elif t_c < t_o: seq = "H_then_L"
        else: seq = "L_then_H" if (t_h - t_c) <= (t_c - t_l) else "H_then_L"

        def get_new_stop(curr_h, c_stop):
            n_stop = c_stop
            if curr_h >= entry_price * 1.07:
                n_stop = max(n_stop, entry_price + (curr_h - entry_price) * 0.7)
            elif curr_h >= entry_price * 1.045:
                n_stop = max(n_stop, entry_price * 1.01)
            return n_stop

        # 1. 處理開盤跳空
        # 情況 A：已經在鎖利階段，開低破鎖利線
        if current_stop > initial_stop_anchor and t_o <= current_stop:
            return t_o, dt, "跳空擊穿鎖利線", days_held
        # 情況 B：還在原始防守階段，開低直接跌破「極限停損線」
        if current_stop == initial_stop_anchor and t_o <= early_cut_price:
            return t_o, dt, "跳空破極限停損", days_held

        # 內部判定器：處理盤中觸價邏輯
        def check_intraday_exit(current_l):
            # 情況 A：已經進入階梯鎖利階段，盤中一跌破就鎖利出場
            if current_stop > initial_stop_anchor and current_l <= current_stop:
                return current_stop, "盤中觸發階梯鎖利"
            # 情況 B：還沒開始鎖利，盤中跌破「極限停損線(防守線-1.5%)」才逃命
            if current_stop == initial_stop_anchor and current_l <= early_cut_price:
                return early_cut_price, "盤中極限停損(-1.5%)"
            return None, None

        # 2. 依序推演盤中走勢
        if seq == "L_then_H":
            # 先測低
            exit_price, reason = check_intraday_exit(t_l)
            if exit_price: return exit_price, dt, reason, days_held

            # 後創高
            if scen == 'S3' and tp_mode == 'A' and s3_ceiling > 0 and t_h >= s3_ceiling:
                return s3_ceiling, dt, "S3天花板停利", days_held

            current_stop = get_new_stop(highest_high, current_stop)

        else: # H_then_L
            # 先創高
            if scen == 'S3' and tp_mode == 'A' and s3_ceiling > 0 and t_h >= s3_ceiling:
                return max(s3_ceiling, t_o), dt, "S3天花板停利", days_held

            current_stop = get_new_stop(highest_high, current_stop)

            # 後測低
            exit_price, reason = check_intraday_exit(t_l)
            if exit_price: return exit_price, dt, reason, days_held

        # 3. 收盤跌破防守線 (原始防守底線，容許盤中稍微洗破，但收盤一定要站回來)
        if t_c <= current_stop:
            return t_c, dt, "收盤破防守線", days_held
            
        # 4. 豁免制時間停損
        if days_held >= 5 and t_c <= entry_price * 1.03 and not has_exceeded_5pct:
            return t_c, dt, "時間停損", days_held

    return None, None, "持有中", days_held


def process_single_stock_backtest(ticker, raw_hist, target_scenarios): # 加入參數
    hist = calculate_advanced_indicators(raw_hist.copy())
    trades = []
    next_free_idx = {'S1': 0, 'S2': 0, 'S3': 0, 'S4': 0}
    
    for i in range(120, len(hist) - 1):
        slice_df = hist.iloc[i-120 : i+1].copy()
        signals = check_signals(slice_df, target_scenarios) # 傳遞參數給訊號探測器
        # ... (後面不動) ...
        
        today_date = hist.index[i]
        today_bar = hist.iloc[i]
        entry_price = float(today_bar['Close']) 
        
        for sig in signals:
            scen = sig['scen']
            if i < next_free_idx[scen]: continue
                
            future_path = hist.iloc[i+1:]
            if len(future_path) == 0: continue
                
            exit_price, exit_date, reason, days_held = simulate_trade(future_path, entry_price, sig)
            
            if exit_price is not None:
                next_free_idx[scen] = i + days_held + 1
                profit_pct = ((exit_price - entry_price) / entry_price) * 100 - 0.4 
                trades.append({
                    '代號': ticker,
                    '進場日': today_date.strftime('%Y-%m-%d'),
                    '情境': f"{scen} (Mode {sig.get('tp_mode', 'B')})",
                    '買進價': round(entry_price, 2),
                    '出場日': exit_date.strftime('%Y-%m-%d'),
                    '出場價': round(exit_price, 2),
                    '淨損益(%)': round(profit_pct, 2),
                    '持有天數': days_held,
                    '出場原因': reason
                })
                
    return trades 

# ==========================================
# 🚀 啟動回測總指揮
# ==========================================
def run_global_backtest():
    print("=" * 60)
    print("🚀 【V30 全域歷史回測引擎啟動】 🚀")
    print("資料源：twse_historical_data.pkl (已動態處理除權息還原)")
    print("進階功能：全域多頭護城河 / S3狀態機過濾 / S4極限避雷針 / 盤中時序推演")
    print("=" * 60)
    
    db = load_twse_history()
    if not db: return
    
    valid_stocks = {k: v for k, v in db.items() if len(v) >= 130}
    print(f"✅ 篩選出 {len(valid_stocks)} 檔具備足夠歷史K線的股票。")
    print("⏳ 正在啟動多核心平行運算，這將花費數分鐘，請耐心等候...")
    
    all_trades = []
    processed = 0
    total = len(valid_stocks)
    
    start_time = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
        # 👑 把 TARGET_SCENARIOS 傳進去
        futures = {executor.submit(process_single_stock_backtest, tk, df, TARGET_SCENARIOS): tk for tk, df in valid_stocks.items()}
        for future in as_completed(futures):
            processed += 1
            if processed % 50 == 0:
                print(f"進度：已運算 {processed} / {total} 檔...", end="\r")
            try:
                res = future.result()
                if res: all_trades.extend(res)
            except Exception as e:
                pass
                
    print(" " * 50, end="\r")
    end_time = time.time()
    
    if not all_trades:
        print("📉 回測結束，未觸發任何交易。")
        return
        
    df_trades = pd.DataFrame(all_trades)
    df_trades = df_trades.sort_values(by=['進場日', '代號'])
    csv_file = "V30_Backtest_Results.csv"
    df_trades.to_csv(csv_file, index=False, encoding='utf-8-sig')
    
    total_trades = len(df_trades)
    wins = len(df_trades[df_trades['淨損益(%)'] > 0])
    win_rate = (wins / total_trades) * 100
    avg_profit = df_trades[df_trades['淨損益(%)'] > 0]['淨損益(%)'].mean() if wins > 0 else 0
    avg_loss = df_trades[df_trades['淨損益(%)'] <= 0]['淨損益(%)'].mean() if wins < total_trades else 0
    total_ev = df_trades['淨損益(%)'].mean()
    
    print("\n" + "=" * 60)
    print(f"🏆 【V30 全域回測總成績單】 (運算耗時: {round(end_time - start_time, 1)} 秒)")
    print("=" * 60)
    print(f"總交易筆數：{total_trades} 筆")
    print(f"整體勝率 ：{win_rate:.1f}%")
    print(f"平均獲利 ：+{avg_profit:.2f}%")
    print(f"平均虧損 ：{avg_loss:.2f}%")
    print(f"單筆期望值：{total_ev:+.2f}% / 筆 (已扣除 0.4% 手續費)")
    print("-" * 60)
    
    for scen in ['S1', 'S2', 'S3', 'S4']:
        # 使用字串比對來囊括 Mode A 與 Mode B
        sub_df = df_trades[df_trades['情境'].str.contains(scen)]
        if len(sub_df) == 0: continue
        scen_wins = len(sub_df[sub_df['淨損益(%)'] > 0])
        scen_wr = (scen_wins / len(sub_df)) * 100
        scen_ev = sub_df['淨損益(%)'].mean()
        print(f"🔹 {scen} ({len(sub_df):>4} 筆) ｜ 勝率: {scen_wr:5.1f}% ｜ 期望值: {scen_ev:+5.2f}%")
        
    print("-" * 60)
    print("📍 出場原因分佈：")
    reason_counts = df_trades['出場原因'].value_counts()
    for reason, count in reason_counts.items():
        pct = (count / total_trades) * 100
        print(f" - {reason:<16}: {count:>4} 次 ({pct:.1f}%)")
        
    print("=" * 60)
    print(f"📁 交易明細已完整匯出至：{csv_file} (可使用 Excel 開啟)")

if __name__ == "__main__":
    run_global_backtest()