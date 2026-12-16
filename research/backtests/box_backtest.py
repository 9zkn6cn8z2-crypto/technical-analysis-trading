import pandas as pd
import numpy as np
import time
import sys
import os
import warnings
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.stdout.write('\033[0m')
sys.stdout.flush()
warnings.filterwarnings("ignore")

DATA_PATH = "twse_historical_data.pkl"
START_TEST_DATE = pd.to_datetime("2025-01-01")

def calculate_atr(df, period=14):
    df['PrevClose'] = df['Adj_Close'].shift(1)
    tr = pd.concat([
        df['Adj_High'] - df['Adj_Low'],
        (df['Adj_High'] - df['PrevClose']).abs(),
        (df['Adj_Low'] - df['PrevClose']).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()

def extract_atr_zigzag_points_with_body(hist, atr_series, atr_multiplier=1.2, left_bars=2, right_bars=2):
    n_bars = len(hist)
    raw_pivots = []
    
    hist_high = hist['Adj_High'].values
    hist_low = hist['Adj_Low'].values
    hist_body_high = hist['Adj_BodyHigh'].values
    hist_body_low = hist['Adj_BodyLow'].values
    hist_close = hist['Adj_Close'].values
    hist_open = hist['Adj_Open'].values

    for i in range(left_bars, n_bars - right_bars):
        high_i = float(hist_high[i])
        low_i = float(hist_low[i])
        body_high_i = float(hist_body_high[i])
        body_low_i = float(hist_body_low[i])
        
        is_pivot_high = (high_i == float(hist_high[i - left_bars : i + right_bars + 1].max()))
        is_pivot_low = (low_i == float(hist_low[i - left_bars : i + right_bars + 1].min()))
        
        if is_pivot_high and is_pivot_low:
            if float(hist_close[i]) >= float(hist_open[i]):
                raw_pivots.append(('H', high_i, i, body_high_i))
            else:
                raw_pivots.append(('L', low_i, i, body_low_i))
        else:
            if is_pivot_high: raw_pivots.append(('H', high_i, i, body_high_i))
            if is_pivot_low: raw_pivots.append(('L', low_i, i, body_low_i))
            
    if not raw_pivots: return []

    filtered_points = [raw_pivots[0]]
    atr_vals = atr_series.values
    for p in raw_pivots[1:]:
        last_type, last_price, last_idx, last_body = filtered_points[-1]
        curr_type, curr_price, curr_idx, curr_body = p
        
        current_historical_atr = float(atr_vals[curr_idx])
        min_swing = current_historical_atr * atr_multiplier
        
        if curr_type == last_type:
            if (curr_type == 'H' and curr_price >= last_price) or (curr_type == 'L' and curr_price <= last_price):
                filtered_points[-1] = p  
        else:
            if abs(curr_price - last_price) >= min_swing:
                filtered_points.append(p)
    return filtered_points

def backtest_single_stock(ticker, stock_data, start_test_date):
    trades = []
    if len(stock_data) < 120: return trades
        
    in_position = False
    TOLERANCE_PCT = 0.045
    
    i = 120
    while i < len(stock_data):
        current_date = stock_data['Date'].iloc[i]
        
        if current_date < start_test_date:
            i += 1
            continue
            
        today = stock_data.iloc[i]
        yest = stock_data.iloc[i-1]
        
        if not in_position:
            if today['Adj_Close'] >= yest['Adj_Close'] * 1.095:
                i += 1; continue

            ma20_turnover = today['Vol_MA20'] * today['Adj_Close']
            potential_vol = today['ATR'] / today['Adj_Close']
            is_above_ma60 = today['Adj_Close'] >= today['MA60']
            
            if today['Adj_Close'] < 15 or ma20_turnover < 150000000 or potential_vol < 0.018 or not is_above_ma60:
                i += 1; continue

            hist = stock_data.iloc[i-120:i+1].reset_index(drop=True)
            current_atr = hist['ATR'].iloc[-1]
            current_price = today['Adj_Close']
            
            filtered_points_body = extract_atr_zigzag_points_with_body(hist, hist['ATR'], atr_multiplier=1.2, left_bars=2, right_bars=2)
            highs_b = [p for p in filtered_points_body if p[0] == 'H']
            lows_b = [p for p in filtered_points_body if p[0] == 'L']
            
            if len(highs_b) >= 2 and len(lows_b) >= 1:
                recent_highs, recent_lows = highs_b[-8:], lows_b[-8:]
                valid_ceilings, valid_floors = [], []
                n_highs, n_lows = len(recent_highs), len(recent_lows)
                
                if n_highs >= 3:
                    for combo in combinations(recent_highs, 3):
                        wicks, bodies = [p[1] for p in combo], [p[3] for p in combo]
                        gap_w, gap_b = (max(wicks) - min(wicks)) / max(wicks), (max(bodies) - min(bodies)) / max(bodies)
                        idx_e, idx_l = min([p[2] for p in combo]), max([p[2] for p in combo])
                        if gap_w <= TOLERANCE_PCT: valid_ceilings.append((min(wicks), idx_e, idx_l, gap_w * 0.1))
                        if gap_b <= TOLERANCE_PCT: valid_ceilings.append((min(bodies), idx_e, idx_l, gap_b * 0.1))
                for k in range(n_highs-1, 0, -1):
                    for j in range(k-1, -1, -1):
                        if k < n_highs - 2: continue
                        gap_wick = abs(recent_highs[k][1] - recent_highs[j][1]) / max(recent_highs[k][1], recent_highs[j][1])
                        gap_body = abs(recent_highs[k][3] - recent_highs[j][3]) / max(recent_highs[k][3], recent_highs[j][3])
                        idx_e, idx_l = recent_highs[j][2], recent_highs[k][2]
                        if (idx_l - idx_e) > 60: continue
                        if gap_wick <= TOLERANCE_PCT: valid_ceilings.append((min(recent_highs[k][1], recent_highs[j][1]), idx_e, idx_l, gap_wick))
                        if gap_body <= TOLERANCE_PCT: valid_ceilings.append((min(recent_highs[k][3], recent_highs[j][3]), idx_e, idx_l, gap_body))
                        
                if n_lows >= 3:
                    for combo in combinations(recent_lows, 3):
                        wicks, bodies = [p[1] for p in combo], [p[3] for p in combo]
                        gap_w, gap_b = (max(wicks) - min(wicks)) / max(wicks), (max(bodies) - min(bodies)) / max(bodies)
                        idx_e, idx_l = min([p[2] for p in combo]), max([p[2] for p in combo])
                        if gap_w <= TOLERANCE_PCT: valid_floors.append((max(wicks), idx_e, idx_l, gap_w * 0.1))
                        if gap_b <= TOLERANCE_PCT: valid_floors.append((max(bodies), idx_e, idx_l, gap_b * 0.1))
                if n_lows >= 2:
                    for k in range(n_lows-1, 0, -1):
                        for j in range(k-1, -1, -1):
                            if k < n_lows - 2: continue
                            gap_wick = abs(recent_lows[k][1] - recent_lows[j][1]) / max(recent_lows[k][1], recent_lows[j][1])
                            gap_body = abs(recent_lows[k][3] - recent_lows[j][3]) / max(recent_lows[k][3], recent_lows[j][3])
                            idx_e, idx_l = recent_lows[j][2], recent_lows[k][2]
                            if (idx_l - idx_e) > 60: continue
                            if gap_wick <= TOLERANCE_PCT: valid_floors.append((max(recent_lows[k][1], recent_lows[j][1]), idx_e, idx_l, gap_wick))
                            if gap_body <= TOLERANCE_PCT: valid_floors.append((max(recent_lows[k][3], recent_lows[j][3]), idx_e, idx_l, gap_body))
                else:
                    valid_floors.append((lows_b[-1][1], lows_b[-1][2], lows_b[-1][2], 0.0))

                valid_boxes = []
                for c_price, c_e, c_l, c_gap in valid_ceilings:
                    for f_price, f_e, f_l, f_gap in valid_floors:
                        if c_price < f_price * 1.06: continue
                        box_start = min(c_e, f_e)
                        box_end = max(c_l, f_l)
                        box_height = c_price - f_price
                        
                        if box_end - box_start < 10 or box_end - box_start > 180: continue
                        if box_height > f_price * 0.25: continue 
                        if box_height < current_atr * 1.0: continue 
                        
                        prior_lows = [p for p in lows_b if p[2] < box_start]
                        if len(prior_lows) > 0 and c_price <= prior_lows[-1][1] * 1.015: continue
                        lows_in_box = [p[1] for p in lows_b if box_start <= p[2] <= box_end]
                        if lows_in_box and max(lows_in_box) > f_price * 1.08: continue
                        
                        box_slice = hist.iloc[box_start:]
                        if box_slice.empty: continue
                        
                        # 👑 V26：靜態防波堤 (硬限)
                        if box_slice['Adj_High'].max() > c_price * 1.04: continue
                        if box_slice['Adj_Low'].min() < f_price * 0.96: continue
                        if box_slice['Adj_BodyHigh'].max() > c_price * 1.025: continue
                        if box_slice['Adj_BodyLow'].min() < f_price * 0.975: continue

                        valid_highs = [p for p in highs_b if p[2] >= box_start]
                        valid_lows = [p for p in lows_b if p[2] >= box_start]
                        
                        # 動態寬容區間 (MAX 10% 或是 0.4 ATR)
                        dynamic_touch = max(box_height * 0.10, current_atr * 0.4)
                        
                        strict_ambush_upper = f_price + dynamic_touch
                        if f_price <= current_price <= strict_ambush_upper:
                            valid_lows.append(('L', current_price, len(hist)-1, current_price))
                        
                        touch_highs = [p for p in valid_highs if p[1] >= c_price - dynamic_touch]
                        touch_lows = [p for p in valid_lows if p[1] <= f_price + dynamic_touch]

                        merged_highs_count = 1 if len(touch_highs) > 0 else 0
                        for idx_h in range(1, len(touch_highs)):
                            prev_idx, curr_idx = touch_highs[idx_h-1][2], touch_highs[idx_h][2]
                            min_low_between = hist['Adj_Low'].iloc[prev_idx:curr_idx+1].min()
                            if min_low_between <= f_price + dynamic_touch:
                                merged_highs_count += 1
                                
                        merged_lows_count = 1 if len(touch_lows) > 0 else 0
                        for idx_l in range(1, len(touch_lows)):
                            prev_idx, curr_idx = touch_lows[idx_l-1][2], touch_lows[idx_l][2]
                            max_high_between = hist['Adj_High'].iloc[prev_idx:curr_idx+1].max()
                            if max_high_between >= c_price - dynamic_touch:
                                merged_lows_count += 1
                                
                        if c_e < f_e: 
                            if merged_highs_count < 2 or merged_lows_count < 2: continue
                        else: 
                            if merged_highs_count < 2 or merged_lows_count < 3: continue

                        macro_ok = True
                        if len(valid_highs) >= 2:
                            weak_highs = sum(1 for h in valid_highs if h[1] < c_price - dynamic_touch)
                            if weak_highs >= 2: macro_ok = False
                        if len(valid_lows) >= 2:
                            weak_lows = sum(1 for l in valid_lows if l[1] > f_price + dynamic_touch)
                            if weak_lows >= 2: macro_ok = False
                        if not macro_ok: continue 

                        # 👑 V26：終極單向相位鎖定狀態機
                        up_charge = f_price + (box_height * 0.35)
                        up_target = c_price - dynamic_touch
                        up_fail_line = f_price + dynamic_touch
                        
                        down_charge = c_price - (box_height * 0.35)
                        down_target = f_price + dynamic_touch
                        down_fail_line = c_price - dynamic_touch
                        
                        active_up_fails = 0
                        active_down_fails = 0
                        in_charge = False
                        charge_idx = -999
                        f_streak, c_streak = 0, 0
                        
                        valid_structure = True
                        current_phase = 'UP' if c_e < f_e else 'DOWN'
                        
                        for loop_idx in range(len(box_slice)):
                            row = box_slice.iloc[loop_idx]
                            h_p, l_p, c_p, o_p = row['Adj_High'], row['Adj_Low'], row['Adj_Close'], row['Adj_Open']
                            bh_p = max(c_p, o_p) 
                            bl_p = min(c_p, o_p) 
                            
                            # 連續邊界滲透防呆
                            if c_p < f_price * 0.995:
                                f_streak += 1
                                if f_streak > 3: valid_structure = False; break
                            else: f_streak = 0
                                
                            if c_p > c_price * 1.005:
                                c_streak += 1
                                if c_streak > 3: valid_structure = False; break
                            else: c_streak = 0

                            if current_phase == 'UP':
                                if h_p >= up_target:
                                    active_up_fails = 0
                                    in_charge = False
                                    current_phase = 'DOWN'
                                    continue
                                    
                                if in_charge:
                                    if l_p <= up_fail_line and loop_idx > charge_idx:
                                        active_up_fails += 1
                                        in_charge = False
                                elif bh_p >= up_charge:
                                    in_charge = True
                                    charge_idx = loop_idx

                            elif current_phase == 'DOWN':
                                if l_p <= down_target:
                                    active_down_fails = 0
                                    in_charge = False
                                    current_phase = 'UP'
                                    continue

                                if in_charge:
                                    if h_p >= down_fail_line and loop_idx > charge_idx:
                                        active_down_fails += 1
                                        in_charge = False
                                elif bl_p <= down_charge:
                                    in_charge = True
                                    charge_idx = loop_idx

                        if active_up_fails >= 2 or active_down_fails >= 2:
                            valid_structure = False
                            
                        if valid_structure: 
                            valid_boxes.append({'ceiling': c_price, 'floor': f_price, 'start_idx': box_start, 'total_gap': c_gap + f_gap})

                if valid_boxes:
                    valid_boxes.sort(key=lambda x: (-x['start_idx'], round(x['total_gap'], 4), -(x['ceiling'] - x['floor'])))
                    best_box = valid_boxes[0]
                    box_h = best_box['ceiling'] - best_box['floor']
                    
                    final_touch_zone = max(box_h * 0.10, current_atr * 0.4)
                    
                    # 👑 嚴格停損：還原舊版的鐵血紀律 (1% 或 0.3ATR)
                    stop_loss = best_box['floor'] - max(best_box['floor'] * 0.010, current_atr * 0.3)
                    
                    ambush_lower = best_box['floor']
                    ambush_deep_touch = best_box['floor'] + final_touch_zone
                    ambush_buy_line = best_box['floor'] + final_touch_zone * 1.5 
                    
                    # 👑 條件A (深V反彈)：修復致命接刀 Bug，強制要求「收盤價」站回買進線
                    is_rebound = (today['Adj_Low'] <= ambush_deep_touch) and (today['Adj_Close'] >= ambush_buy_line)
                                 
                    # 👑 條件B (安全區伏擊)：純淨價格判斷，單純收盤價落在安全區內進場
                    is_solid_entry = (ambush_lower <= today['Adj_Close'] <= ambush_buy_line)
                                     
                    not_broken_close = today['Adj_Close'] > stop_loss 
                    
                    if (is_rebound or is_solid_entry) and not_broken_close:
                        in_position = True
                        entry_price = ambush_buy_line if is_rebound else today['Adj_Close']
                        entry_date = current_date
                        initial_stop = stop_loss
                        highest_close = today['Adj_Close']
                        days_held = 0
                        
                        target_ceiling = best_box['ceiling'] - final_touch_zone
                        expected_profit = (target_ceiling - entry_price) / entry_price
                        tp_mode = 'A' if expected_profit < 0.07 else 'B'
        
        else:
            days_held += 1
            exit_price = None
            exit_reason = ""
            
            is_limit_down = (today['Adj_Open'] <= yest['Adj_Close'] * 0.905) and (today['Adj_High'] == today['Adj_Low'])
            circuit_breaker = initial_stop 

            if not is_limit_down:
                if today['Adj_Open'] <= circuit_breaker:
                    exit_price = today['Adj_Open']
                    exit_reason = "💥 開盤跳空跌破結構底線 (停損)"
                elif today['Adj_Low'] <= circuit_breaker:
                    exit_price = circuit_breaker
                    exit_reason = "💥 盤中觸擊結構底線 (停損)"
                else:
                    if tp_mode == 'A':
                        if today['Adj_High'] >= target_ceiling:
                            exit_price = target_ceiling
                            if today['Adj_Open'] >= target_ceiling: exit_price = today['Adj_Open']
                            exit_reason = f"模式A: 觸及天花板 (+{round((exit_price-entry_price)/entry_price*100, 1)}%)"
                    else:
                        is_trailing = False
                        current_stop = initial_stop
                        
                        if highest_close >= entry_price * 1.07:
                            is_trailing = True
                            current_stop = max(initial_stop, entry_price + (highest_close - entry_price) * 0.7)
                        elif highest_close >= entry_price * 1.05:
                            is_trailing = True
                            current_stop = max(initial_stop, entry_price * 1.025)
                        elif highest_close >= entry_price * 1.035:
                            is_trailing = True
                            current_stop = max(initial_stop, entry_price * 1.01)
                        
                        if is_trailing:
                            if today['Adj_Open'] <= current_stop:
                                exit_price = today['Adj_Open']
                                exit_reason = "模式B: 跳空跌破移停區"
                            elif today['Adj_Low'] <= current_stop:
                                exit_price = current_stop
                                exit_reason = "模式B: 盤中觸發階梯鎖利"
            
            if exit_price is not None:
                raw_profit = (exit_price - entry_price) / entry_price * 100
                net_profit = raw_profit - 0.4 
                
                trades.append({
                    'Ticker': ticker,
                    'Name': stock_data['Name'].iloc[0], 
                    '進場日': entry_date.strftime('%Y-%m-%d'),
                    '出場日': current_date.strftime('%Y-%m-%d'),
                    '模式': f"模式{tp_mode}",
                    '持有天數': days_held,
                    '進場價': round(entry_price, 2),
                    '出場價': round(exit_price, 2),
                    '最高帳面': round((highest_close - entry_price)/entry_price*100, 1),
                    '淨報酬(%)': round(net_profit, 2),
                    '出場原因': exit_reason
                })
                in_position = False
            else:
                highest_close = max(highest_close, today['Adj_Close'])
        
        i += 1
    return trades

def run_backtest():
    print("⏳ 正在讀取本地資料庫...")
    try:
        df = pd.read_pickle(DATA_PATH)
    except FileNotFoundError:
        print(f"❌ 找不到 {DATA_PATH}，請確認檔案位置。")
        return

    df['Date'] = pd.to_datetime(df['Date'])
    
    print("⚙ 正在進行全市場價格還原與指標計算 (MA, ATR, Box Criteria)...")
    df['Adj_Ratio'] = np.where(df['Close'] != 0, df['Adj Close'] / df['Close'], 1)
    df['Adj_Open'] = df['Open'] * df['Adj_Ratio']
    df['Adj_High'] = df['High'] * df['Adj_Ratio']
    df['Adj_Low'] = df['Low'] * df['Adj_Ratio']
    df['Adj_Close'] = df['Adj Close']
    
    df['Adj_BodyHigh'] = df[['Adj_Open', 'Adj_Close']].max(axis=1)
    df['Adj_BodyLow'] = df[['Adj_Open', 'Adj_Close']].min(axis=1)

    df['MA5'] = df.groupby('Ticker')['Adj_Close'].transform(lambda x: x.rolling(5).mean())
    df['MA60'] = df.groupby('Ticker')['Adj_Close'].transform(lambda x: x.rolling(60).mean()) 
    df['Vol_MA20'] = df.groupby('Ticker')['Volume'].transform(lambda x: x.rolling(20).mean())
    df['ATR'] = df.groupby('Ticker', group_keys=False).apply(calculate_atr).bfill()
    
    df = df.dropna(subset=['MA5', 'MA60', 'Vol_MA20', 'ATR']).reset_index(drop=True)

    print(f"🚀 開始執行【情境 3：箱底伏擊 (V28 純淨價格進場版)】機構級實戰回測")
    print(f"📅 區間: 2025-01-01 至今 | 策略: 20日均量1.5億/單日ATR濾網/MA60護城河\n")
    
    tickers = df['Ticker'].unique()
    total_tickers = len(tickers)
    processed = 0
    all_trades = []

    stock_groups = {ticker: group.reset_index(drop=True) for ticker, group in df.groupby('Ticker')}
    max_cores = max(1, os.cpu_count() or 4)

    print(f"⚡ 啟動多核心並發運算引擎 (使用 {max_cores} 核心)...")
    with ProcessPoolExecutor(max_workers=max_cores) as executor:
        futures = {executor.submit(backtest_single_stock, t, stock_groups[t], START_TEST_DATE): t for t in tickers}
        for future in as_completed(futures):
            processed += 1
            if processed % 50 == 0:
                print(f"進度：已回測 {processed}/{total_tickers} 檔...", end="\r")
            try:
                res = future.result()
                if res:
                    all_trades.extend(res)
            except Exception as e:
                pass

    print(" " * 100, end="\r")
    
    if not all_trades:
        print("📉 在此區間內無任何符合條件的交易紀錄。")
        return
        
    trades_df = pd.DataFrame(all_trades)
    
    win_trades = trades_df[trades_df['淨報酬(%)'] > 0]
    loss_trades = trades_df[trades_df['淨報酬(%)'] <= 0]
    
    win_rate = len(win_trades) / len(trades_df) * 100
    avg_win = win_trades['淨報酬(%)'].mean() if not win_trades.empty else 0
    avg_loss = loss_trades['淨報酬(%)'].mean() if not loss_trades.empty else 0
    payoff_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    total_return = trades_df['淨報酬(%)'].sum()
    
    print("\n" + "="*65)
    print(" 📊 【情境 3：箱底伏擊 (V28 純淨價格進場版)】機構級實戰回測報告")
    print("="*65)
    print(f"🔹 回測期間: 2025-01-01 ~ {df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"🔹 總交易次數: {len(trades_df)} 次")
    print(f"🔹 交易勝率:   {win_rate:.2f}% (扣除 0.4% 成本後)")
    print(f"🔹 平均獲利:   {avg_win:.2f}%")
    print(f"🔹 平均虧損:   {avg_loss:.2f}%")
    print(f"🔹 賺賠比:     {payoff_ratio:.2f}")
    print(f"🔹 總累積報酬: {total_return:.2f}% (單利加總)")
    print("="*65)
    
    trades_df.to_csv("backtest_scenario3_report.csv", index=False, encoding='utf-8-sig')
    print(f"\n📂 完整 {len(trades_df)} 筆交易紀錄已存至 backtest_scenario3_report.csv")

if __name__ == "__main__":
    run_backtest()