import pandas as pd
import yfinance as yf
import requests
import warnings
import logging
import urllib3
import matplotlib
import matplotlib.pyplot as plt
import sys
from itertools import combinations

sys.stdout.write('\033[0m')
sys.stdout.flush()

warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
logging.getLogger('yfinance').setLevel(logging.CRITICAL) 

pd.set_option('display.unicode.east_asian_width', True) 
pd.set_option('display.width', 220)
plt.rcParams['font.sans-serif'] = ['PingFang TC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def fetch_all_market_tickers():
    print("📥 正在連線政府資料庫，取得全市場股票清單...")
    stock_list = []
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        res_twse = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", headers=headers, timeout=10)
        if res_twse.status_code == 200:
            stock_list.extend([(f"{i['Code']}.TW", i['Name']) for i in res_twse.json() if len(i['Code'])==4 and i['Code'].isdigit()])
    except: pass
    try:
        res_tpex = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", headers=headers, timeout=10, verify=False)
        if res_tpex.status_code == 200:
            stock_list.extend([(f"{i['SecuritiesCompanyCode']}.TWO", i['CompanyName']) for i in res_tpex.json() if len(i['SecuritiesCompanyCode'])==4 and i['SecuritiesCompanyCode'].isdigit()])
    except: pass
    return stock_list

def resolve_user_input(user_input, stock_list):
    user_input = user_input.strip().translate(str.maketrans('０１２３４５６７８９', '0123456789')).replace(" ", "")
    for full_ticker, stock_name in stock_list:
        clean_code = full_ticker.split('.')[0]
        if user_input == clean_code or user_input == stock_name:
            return full_ticker, stock_name
    return None, None

def extract_atr_zigzag_points_with_body(hist, atr_series, atr_multiplier=1.2, left_bars=2, right_bars=2):
    n_bars = len(hist)
    raw_pivots = []
    
    hist_high = hist['High'].values
    hist_low = hist['Low'].values
    hist_body_high = hist['BodyHigh'].values
    hist_body_low = hist['BodyLow'].values
    hist_close = hist['Close'].values
    hist_open = hist['Open'].values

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

def plot_diagnostic_chart(df, full_ticker, stock_name, filtered_points, box_info, current_atr, slice_start_idx):
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA60'] = df['Close'].rolling(window=60).mean()
    df['Vol_MA5'] = df['Volume'].rolling(window=5).mean() 

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9), gridspec_kw={'height_ratios': [5, 1]}, sharex=True)
    fig.subplots_adjust(hspace=0.05) 

    up, down = df[df['Close'] >= df['Open']], df[df['Close'] < df['Open']]
    width = 0.6 
    
    ax1.vlines(df['x_idx'], df['Low'], df['High'], color=df.apply(lambda x: 'red' if x['Close'] >= x['Open'] else 'green', axis=1), linewidth=1.5)
    ax1.bar(up['x_idx'], up['Close'] - up['Open'], width, bottom=up['Open'], color='red')
    ax1.bar(down['x_idx'], down['Open'] - down['Close'], width, bottom=down['Close'], color='green')
    
    ax1.plot(df['x_idx'], df['MA5'], label='5MA', color='#0000FF')
    ax1.plot(df['x_idx'], df['MA10'], label='10MA', color='#FF8C00')
    ax1.plot(df['x_idx'], df['MA20'], label='20MA', color='#800080')
    ax1.plot(df['x_idx'], df['MA60'], label='60MA', color='#008000', linestyle='--')

    ax1.text(0.01, 0.97, f'當前 14MA ATR: {current_atr:.2f}', transform=ax1.transAxes, fontsize=12, color='black',
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray', boxstyle='round,pad=0.5'))

    if box_info:
        start_idx_abs = box_info['start_idx'] + slice_start_idx
        start_idx_chart = max(0, start_idx_abs - 15) 
    else:
        start_idx_chart = max(0, len(df) - 130)

    if filtered_points:
        zz_x = [p[2] + slice_start_idx for p in filtered_points]
        zz_p = [p[1] for p in filtered_points]
        ax1.plot(zz_x, zz_p, color='gold', marker='o', linewidth=2)
        for i, p in enumerate(filtered_points):
            abs_idx = zz_x[i]
            if abs_idx >= start_idx_chart - 2:
                va = 'bottom' if p[0] == 'H' else 'top'
                ax1.text(abs_idx, p[1], f'{p[1]:.1f}', fontsize=10, color='black', ha='center', va=va, bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
                
    if box_info:
        start_idx = box_info['start_idx'] + slice_start_idx
        ceiling = box_info['ceiling']
        ceiling_upper = box_info['ceiling_upper']
        ceiling_lower = box_info['ceiling_lower']
        ax1.hlines(ceiling, xmin=start_idx, xmax=len(df), color='magenta', linestyle='--', linewidth=2, label='動態壓力天花板')
        ax1.fill_between(df['x_idx'].iloc[start_idx:], ceiling_lower, ceiling_upper, color='lightcoral', alpha=0.3, label='天花板停利區')
        
        floor = box_info['floor']
        ambush_upper = box_info['ambush_upper']
        ambush_lower = box_info['ambush_lower']
        stop_loss = box_info['stop_loss']
        ax1.hlines(floor, xmin=start_idx, xmax=len(df), color='darkgreen', linestyle='-', linewidth=2, label='動態下移支撐')
        ax1.fill_between(df['x_idx'].iloc[start_idx:], ambush_lower, ambush_upper, color='lightgreen', alpha=0.3, label='嚴格伏擊區(1.5倍)')
        ax1.hlines(stop_loss, xmin=start_idx, xmax=len(df), color='red', linestyle='-.', linewidth=1.5, label='絕對停損線')
        
        ax1.text(len(df)-1, floor, f" 支撐: {floor:.1f}", fontsize=10, color='darkgreen', va='bottom', ha='right', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
        ax1.text(len(df)-1, ceiling, f" 壓力: {ceiling:.1f}", fontsize=10, color='magenta', va='top', ha='right', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
        ax1.text(len(df)-1, stop_loss, f" 停損: {stop_loss:.1f}", fontsize=10, color='red', va='top', ha='right', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
        
        status = box_info.get('status_msg', '')
        if status:
            ax1.text(0.01, 0.90, f'狀態: {status}', transform=ax1.transAxes, fontsize=12, color='red',
                     bbox=dict(facecolor='yellow', alpha=0.8, edgecolor='red', boxstyle='round,pad=0.5'))

    ax1.legend(loc='upper right', ncol=2, fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax2.bar(up['x_idx'], up['Volume'], width, color='red', alpha=0.7)
    ax2.bar(down['x_idx'], down['Volume'], width, color='green', alpha=0.7)
    ax2.plot(df['x_idx'], df['Vol_MA5'], color='orange', linewidth=1.5) 
    ax2.grid(True, alpha=0.3)
    
    ax1.set_xlim(start_idx_chart, len(df) + 4)
    visible_df = df.iloc[start_idx_chart:]
    pad = (visible_df['High'].max() - visible_df['Low'].min()) * 0.1 
    ax1.set_ylim(visible_df['Low'].min() - pad, visible_df['High'].max() + pad)
    ax2.set_xticks(df['x_idx'].iloc[start_idx_chart::5])
    ax2.set_xticklabels([d.strftime('%m-%d') for d in df.index[start_idx_chart::5]], rotation=45)
    plt.show()

def run_visualizer():
    stock_list = fetch_all_market_tickers()
    if not stock_list: return
    
    print("✅ 全市場清單載入完成！")
    
    while True:
        target = input("\n請輸入股票代號或名稱 (輸入 q 離開): ").strip()
        if target.lower() == 'q': break
        
        full_ticker, stock_name = resolve_user_input(target, stock_list)
        if not full_ticker:
            print("❌ 找不到該股票，請重新輸入。")
            continue
            
        print(f"\n📊 正在抓取 {stock_name} ({full_ticker}) 的資料並計算...")
        try:
            stock = yf.Ticker(full_ticker)
            hist_df = stock.history(period="360d")
            
            if len(hist_df) < 120:
                print("❌ 資料不足 120 天，無法運算。")
                continue
                
            hist_df = hist_df.dropna(subset=['Open', 'High', 'Low', 'Close'])
            hist_df['x_idx'] = range(len(hist_df))
            hist_df['BodyHigh'] = hist_df[['Open', 'Close']].max(axis=1)
            hist_df['BodyLow'] = hist_df[['Open', 'Close']].min(axis=1)
            hist_df['PrevClose'] = hist_df['Close'].shift(1)
            hist_df['TR'] = pd.concat([
                hist_df['High'] - hist_df['Low'], 
                (hist_df['High'] - hist_df['PrevClose']).abs(), 
                (hist_df['Low'] - hist_df['PrevClose']).abs()
            ], axis=1).max(axis=1)
            
            hist_df['ATR'] = hist_df['TR'].rolling(window=14).mean().bfill()
            current_atr = float(hist_df['ATR'].iloc[-1]) 
            today_close = float(hist_df['Close'].iloc[-1])
            
            slice_start_idx = len(hist_df) - 120
            hist = hist_df.iloc[-120:].copy().reset_index(drop=True)
            
            filtered_points = extract_atr_zigzag_points_with_body(hist, hist['ATR'], atr_multiplier=1.2, left_bars=2, right_bars=2)

            highs_b = [p for p in filtered_points if p[0] == 'H']
            lows_b = [p for p in filtered_points if p[0] == 'L']
            if len(highs_b) < 2 or len(lows_b) < 1:
                print("⚠️ 波段資料不足，無法判定平頂平底結構。")
                plot_diagnostic_chart(hist_df, full_ticker, stock_name, filtered_points, None, current_atr, slice_start_idx)
                continue
                
            TOLERANCE_PCT = 0.045
            recent_highs, recent_lows = highs_b[-5:], lows_b[-5:]
            valid_ceilings = []
            n_highs = len(recent_highs)
            
            if n_highs >= 3:
                for combo in combinations(recent_highs, 3):
                    wicks = [p[1] for p in combo]
                    gap_w = (max(wicks) - min(wicks)) / max(wicks)
                    idx_early, idx_late = min([p[2] for p in combo]), max([p[2] for p in combo])
                    if gap_w <= TOLERANCE_PCT and (idx_late - idx_early) <= 60:
                        valid_ceilings.append((min(wicks), idx_early, idx_late, gap_w * 0.1))
                        
            for i in range(n_highs-1, 0, -1):
                for j in range(i-1, -1, -1):
                    hA_wick, hB_wick = recent_highs[i][1], recent_highs[j][1]
                    idx_early, idx_late = recent_highs[j][2], recent_highs[i][2]
                    if (idx_late - idx_early) > 60: continue
                    gap_wick = abs(hA_wick - hB_wick) / max(hA_wick, hB_wick)
                    if gap_wick <= TOLERANCE_PCT:
                        valid_ceilings.append((min(hA_wick, hB_wick), idx_early, idx_late, gap_wick))
                        
            valid_floors = []
            n_lows = len(recent_lows)
            if n_lows >= 3:
                for combo in combinations(recent_lows, 3):
                    wicks = [p[1] for p in combo]
                    gap_w = (max(wicks) - min(wicks)) / max(wicks)
                    idx_early, idx_late = min([p[2] for p in combo]), max([p[2] for p in combo])
                    if gap_w <= TOLERANCE_PCT and (idx_late - idx_early) <= 60:
                        valid_floors.append((max(wicks), idx_early, idx_late, gap_w * 0.1))
                        
            if n_lows >= 2:
                for i in range(n_lows-1, 0, -1):
                    for j in range(i-1, -1, -1):
                        lA_wick, lB_wick = recent_lows[i][1], recent_lows[j][1]
                        idx_early, idx_late = recent_lows[j][2], recent_lows[i][2]
                        if (idx_late - idx_early) > 60: continue
                        gap_wick = abs(lA_wick - lB_wick) / max(lA_wick, lB_wick)
                        if gap_wick <= TOLERANCE_PCT:
                            valid_floors.append((max(lA_wick, lB_wick), idx_early, idx_late, gap_wick))
            else:
                valid_floors.append((recent_lows[-1][1], recent_lows[-1][2], recent_lows[-1][2], 0.0))
                
            valid_boxes = []
            for C_raw, c_early, c_late, c_gap in valid_ceilings:
                for F_raw, f_early, f_late, f_gap in valid_floors:
                    if C_raw < F_raw * 1.06: continue
                    box_start = min(c_early, f_early)
                    
                    if c_late < f_early or f_late < c_early:
                        continue
                        
                    lower_pivots = [p[1] for p in lows_b if p[2] >= box_start and p[1] < F_raw]
                    if len(lower_pivots) >= 2 and max(lower_pivots) >= F_raw * 0.96:
                        F_final = max(lower_pivots)
                    else:
                        F_final = F_raw
                        
                    higher_pivots = [p[1] for p in highs_b if p[2] >= box_start and p[1] > C_raw]
                    if len(higher_pivots) >= 2 and min(higher_pivots) <= C_raw * 1.04:
                        C_final = min(higher_pivots)
                    else:
                        C_final = C_raw

                    box_height = C_final - F_final
                    span = max(c_late, f_late) - box_start
                    if span < 10 or span > 180: continue
                    if box_height > F_final * 0.25: continue 
                    if box_height < current_atr * 1.0: continue 

                    box_slice = hist.iloc[box_start:]
                    if box_slice.empty: continue
                    
                    if box_slice['High'].max() > C_final * 1.04: continue
                    if box_slice['Low'].min() < F_final * 0.96: continue
                    if box_slice['BodyHigh'].max() > C_final * 1.025: continue
                    if box_slice['BodyLow'].min() < F_final * 0.975: continue

                    valid_highs = [p for p in highs_b if p[2] >= box_start]
                    valid_lows = [p for p in lows_b if p[2] >= box_start]
                    
                    touch_zone = max(box_height * 0.10, current_atr * 0.4)
                    
                    strict_ambush_upper = F_final + touch_zone
                    if F_final <= today_close <= strict_ambush_upper:
                        valid_lows.append(('L', today_close, len(hist)-1, today_close))
                    
                    touch_highs = [p for p in valid_highs if p[1] >= C_final - touch_zone]
                    touch_lows = [p for p in valid_lows if p[1] <= F_final + touch_zone]

                    merged_highs_count = 1 if len(touch_highs) > 0 else 0
                    for i in range(1, len(touch_highs)):
                        prev_idx, curr_idx = touch_highs[i-1][2], touch_highs[i][2]
                        min_low_between = hist['Low'].iloc[prev_idx:curr_idx+1].min()
                        if min_low_between <= F_final + touch_zone:
                            merged_highs_count += 1
                            
                    merged_lows_count = 1 if len(touch_lows) > 0 else 0
                    for i in range(1, len(touch_lows)):
                        prev_idx, curr_idx = touch_lows[i-1][2], touch_lows[i][2]
                        max_high_between = hist['High'].iloc[prev_idx:curr_idx+1].max()
                        if max_high_between >= C_final - touch_zone:
                            merged_lows_count += 1
                            
                    touch_ok = True
                    touch_msg = ""
                    if c_early < f_early: 
                        if merged_highs_count < 2 or merged_lows_count < 2: 
                            touch_ok = False
                            touch_msg = f"等待第2底(現{merged_highs_count}高{merged_lows_count}低)"
                    else: 
                        if merged_highs_count < 2 or merged_lows_count < 3: 
                            touch_ok = False
                            touch_msg = f"等待第3底(現{merged_highs_count}高{merged_lows_count}低)"

                    macro_ok = True
                    if len(valid_highs) >= 2:
                        weak_highs = sum(1 for h in valid_highs if h[1] < C_final - touch_zone)
                        if weak_highs >= 2: macro_ok = False
                    if len(valid_lows) >= 2:
                        weak_lows = sum(1 for l in valid_lows if l[1] > F_final + touch_zone)
                        if weak_lows >= 2: macro_ok = False
                    if not macro_ok: continue 

                    up_charge = F_final + (box_height * 0.35)
                    up_target = C_final - touch_zone
                    up_fail_line = F_final + touch_zone
                    
                    down_charge = C_final - (box_height * 0.35)
                    down_target = F_final + touch_zone
                    down_fail_line = C_final - touch_zone
                    
                    active_up_fails = 0
                    active_down_fails = 0
                    in_charge = False
                    charge_idx = -999
                    charge_date = ""
                    charge_p = 0.0
                    f_streak, c_streak = 0, 0
                    state_ok = True
                    state_msg = ""
                    fail_logs = []
                    
                    current_phase = 'UP' if c_early < f_early else 'DOWN'
                    
                    for idx in range(len(box_slice)):
                        row = box_slice.iloc[idx]
                        h_p, l_p, c_p, o_p = row['High'], row['Low'], row['Close'], row['Open']
                        bh_p = max(c_p, o_p) 
                        bl_p = min(c_p, o_p) 
                        date_str = hist_df.index[slice_start_idx + box_start + idx].strftime('%m-%d')
                        
                        if c_p < F_final * 0.995:
                            f_streak += 1
                            if f_streak > 3: state_ok = False; state_msg = "邊界連續滲透"; break
                        else: f_streak = 0
                            
                        if c_p > C_final * 1.005:
                            c_streak += 1
                            if c_streak > 3: state_ok = False; state_msg = "邊界連續滲透"; break
                        else: c_streak = 0

                        if current_phase == 'UP':
                            if h_p >= up_target:
                                if active_up_fails > 0:
                                    fail_logs.append(f"✅ {date_str} 向上達標！歷史敗仗({active_up_fails}次)已赦免歸零")
                                active_up_fails = 0
                                in_charge = False
                                current_phase = 'DOWN'
                                continue
                                
                            if in_charge:
                                if l_p <= up_fail_line and idx > charge_idx:
                                    active_up_fails += 1
                                    fail_logs.append(f"向上無力: {charge_date} 實體衝鋒({charge_p:.2f})，於 {date_str} 遭打回(最低 {l_p:.2f})")
                                    in_charge = False
                            elif bh_p >= up_charge:
                                in_charge = True
                                charge_idx = idx
                                charge_date = date_str
                                charge_p = bh_p

                        elif current_phase == 'DOWN':
                            if l_p <= down_target:
                                if active_down_fails > 0:
                                    fail_logs.append(f"✅ {date_str} 向下探底！歷史敗仗({active_down_fails}次)已赦免歸零")
                                active_down_fails = 0
                                in_charge = False
                                current_phase = 'UP'
                                continue

                            if in_charge:
                                if h_p >= down_fail_line and idx > charge_idx:
                                    active_down_fails += 1
                                    fail_logs.append(f"向下無力: {charge_date} 實體跌破({charge_p:.2f})，於 {date_str} 遭拉回(最高 {h_p:.2f})")
                                    in_charge = False
                            elif bl_p <= down_charge:
                                in_charge = True
                                charge_idx = idx
                                charge_date = date_str
                                charge_p = bl_p

                    if active_up_fails >= 2 or active_down_fails >= 2:
                        state_ok = False
                        state_msg = "微觀波段無力"
                        
                    flaw_level = 0
                    if not touch_ok: flaw_level += 1
                    if not state_ok: flaw_level += 2
                            
                    valid_boxes.append({
                        'ceiling': C_final, 'floor': F_final,
                        'start_idx': box_start, 'total_gap': c_gap + f_gap,
                        'C_raw': C_raw, 'F_raw': F_raw,
                        'flaw_level': flaw_level,
                        'touch_msg': touch_msg,
                        'state_msg': state_msg,
                        'fail_logs': fail_logs
                    })
            
            print("\n" + "=" * 55)
            print(f"📊 【情境 3 箱底完美伏擊 (V28 視覺對齊版)】: {stock_name} ({full_ticker})")
            print("-" * 55)
            
            if not valid_boxes:
                print(f"❌ 判定失敗：圖表內無任何成型中或完成之幾何箱型。")
                print("=" * 55 + "\n")
                plot_diagnostic_chart(hist_df, full_ticker, stock_name, filtered_points, None, current_atr, slice_start_idx)
                continue

            current_era_boxes = valid_boxes
            current_era_boxes.sort(key=lambda x: (x['flaw_level'], -x['start_idx'], round(x['total_gap'], 4)))
            
            best_box = current_era_boxes[0]
            ceiling_price = best_box['ceiling']
            floor_price = best_box['floor']
            original_ceiling = best_box['C_raw']
            original_floor = best_box['F_raw']
            start_idx = best_box['start_idx']
            
            box_height = ceiling_price - floor_price
            
            # 👑 繪圖顯示參數與 V28 回測器完全對齊
            final_touch_zone = (box_height * 0.10)
            ambush_lower = floor_price
            ambush_upper = floor_price + (final_touch_zone * 1.5)  # 買進線對齊 1.5倍
            stop_loss_line = floor_price - max(floor_price * 0.010, current_atr * 0.3)  # 鐵血停損線對齊
            ceiling_upper = ceiling_price + final_touch_zone
            ceiling_lower = ceiling_price - final_touch_zone  # 停利線對齊
            
            if today_close > ceiling_upper: status_msg = "突破天花板 (追高區)"
            elif ceiling_lower <= today_close <= ceiling_upper: status_msg = "💰 抵達停利區"
            elif ambush_lower <= today_close <= ambush_upper: status_msg = "🔥 完美伏擊區"
            elif today_close < stop_loss_line: status_msg = "跌破防禦底線 (已損)"
            elif stop_loss_line <= today_close < ambush_lower: status_msg = "支撐跌破，觀望中"
            else: status_msg = "游走於箱型中段"
            
            if best_box['flaw_level'] == 1:
                status_msg = f"⏳ {best_box['touch_msg']}"
            elif best_box['flaw_level'] == 2:
                status_msg = f"⚠ {best_box['state_msg']}"
            elif best_box['flaw_level'] >= 3:
                status_msg = f"❌ 波段無力且{best_box['touch_msg']}"
                
            box_info = {
                'ceiling': ceiling_price, 'ceiling_upper': ceiling_upper, 'ceiling_lower': ceiling_lower,
                'floor': floor_price, 'ambush_upper': ambush_upper, 'ambush_lower': ambush_lower,
                'stop_loss': stop_loss_line, 'start_idx': start_idx, 'status_msg': status_msg
            }
            
            print(f"🔹 [箱型緊湊結構參數]")
            print(f"   ↳ 箱型總高度: {box_height:.2f} 點 ({(box_height/floor_price)*100:.1f}%)")
            print(f"   ↳ 動態判定區寬度 (MAX 10%或0.4ATR): {final_touch_zone:.2f} 點")
            print("-" * 55)
            print(f"🔹 [天花板停利區]")
            print(f"   ↳ 原始偵測實體天花板: {original_ceiling:.2f}")
            print(f"   ↳ 動態上移壓力天花板: {ceiling_price:.2f}")
            print(f"   ↳ 停利下限 (起算點): {ceiling_lower:.2f}")
            print("-" * 55)
            print(f"🔹 [地板伏擊區與停損]")
            print(f"   ↳ 原始偵測實體地板: {original_floor:.2f}")
            print(f"   ↳ 動態下移防禦地板: {floor_price:.2f}")
            print(f"   ↳ 嚴格伏擊上限 (1.5倍): {ambush_upper:.2f}")
            print(f"   ↳ 絕對停損線: {stop_loss_line:.2f}")
            print(f"   ↳ 今日收盤: {today_close:.2f} ({status_msg})")
            
            if best_box['fail_logs']:
                print("-" * 55)
                print(f"⚠ [波段動能偵測紀錄]")
                for log in best_box['fail_logs']:
                    print(f"   - {log}")
                    
            print("=" * 55 + "\n")

            plot_diagnostic_chart(hist_df, full_ticker, stock_name, filtered_points, box_info, current_atr, slice_start_idx)
        except Exception as e:
            print(f"⚠ 發生錯誤: {e}")

if __name__ == "__main__":
    run_visualizer()