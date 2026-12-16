import yfinance as yf
import pandas as pd
import requests
import urllib3
import warnings
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations

sys.stdout.write('\033[0m')
sys.stdout.flush()

warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

def fetch_all_market_tickers():
    print("📥 正在取得全市場股票清單...")
    stock_list = []
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        res_twse = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", headers=headers, timeout=10)
        if res_twse.status_code == 200:
            stock_list.extend([(f"{i['Code']}.TW", i['Name']) for i in res_twse.json() if len(i['Code'])==4 and i['Code'].isdigit()])
            
        res_tpex = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", headers=headers, timeout=10, verify=False)
        if res_tpex.status_code == 200:
            stock_list.extend([(f"{i['SecuritiesCompanyCode']}.TWO", i['CompanyName']) for i in res_tpex.json() if len(i['SecuritiesCompanyCode'])==4 and i['SecuritiesCompanyCode'].isdigit()])
    except Exception:
        pass
    return stock_list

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

def check_box_bottom_setup(ticker, name, max_retries=3):
    hist_raw = None
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            hist_raw = stock.history(period="360d")
            if hist_raw is None or hist_raw.empty: raise ValueError("API")
            if len(hist_raw) < 120: return None
            break
        except Exception:
            if attempt < max_retries - 1: time.sleep(2 ** attempt); continue
            else: return None
                
    try:
        hist_raw = hist_raw.dropna(subset=['Open', 'High', 'Low', 'Close'])
        current_price = float(hist_raw['Close'].iloc[-1])
        
        hist_raw['BodyHigh'] = hist_raw[['Open', 'Close']].max(axis=1)
        hist_raw['BodyLow'] = hist_raw[['Open', 'Close']].min(axis=1)
        hist_raw['MA60'] = hist_raw['Close'].rolling(window=60).mean()
        
        hist_raw['PrevClose'] = hist_raw['Close'].shift(1)
        hist_raw['TR'] = pd.concat([
            hist_raw['High'] - hist_raw['Low'], 
            (hist_raw['High'] - hist_raw['PrevClose']).abs(), 
            (hist_raw['Low'] - hist_raw['PrevClose']).abs()
        ], axis=1).max(axis=1)
        
        hist_raw['ATR'] = hist_raw['TR'].rolling(window=14).mean().bfill()
        current_atr = float(hist_raw['ATR'].iloc[-1])
        vol_ma20 = float(hist_raw['Volume'].rolling(window=20).mean().iloc[-1])
        ma20_turnover = vol_ma20 * current_price 
        
        potential_volatility = current_atr / current_price
        is_above_ma60 = current_price >= float(hist_raw['MA60'].iloc[-1])
        
        # 嚴格基礎門檻
        if current_price < 15 or ma20_turnover < 150000000 or potential_volatility < 0.018 or not is_above_ma60:
            return None 
            
        hist = hist_raw.iloc[-120:].copy().reset_index(drop=True)
            
        filtered_points_body = extract_atr_zigzag_points_with_body(hist, hist['ATR'], atr_multiplier=1.2, left_bars=2, right_bars=2)
        
        highs_b = [p for p in filtered_points_body if p[0] == 'H']
        lows_b = [p for p in filtered_points_body if p[0] == 'L']
        
        recent_highs, recent_lows = highs_b[-5:], lows_b[-5:]
        if len(recent_highs) < 2 or len(recent_lows) < 1: return None
            
        TOLERANCE_PCT = 0.045
        valid_ceilings = []
        n_highs = len(recent_highs)
        
        if n_highs >= 3:
            for combo in combinations(recent_highs, 3):
                wicks = [p[1] for p in combo]
                gap_w = (max(wicks) - min(wicks)) / max(wicks)
                idx_e, idx_l = min([p[2] for p in combo]), max([p[2] for p in combo])
                if gap_w <= TOLERANCE_PCT and (idx_l - idx_e) <= 60:
                    valid_ceilings.append((min(wicks), idx_e, idx_l, gap_w * 0.1))
                    
        for i in range(n_highs-1, 0, -1):
            for j in range(i-1, -1, -1):
                hA_w, hB_w = recent_highs[i][1], recent_highs[j][1]
                idx_e, idx_l = recent_highs[j][2], recent_highs[i][2]
                if (idx_l - idx_e) > 60: continue
                gap_w = abs(hA_w - hB_w) / max(hA_w, hB_w)
                if gap_w <= TOLERANCE_PCT:
                    valid_ceilings.append((min(hA_w, hB_w), idx_e, idx_l, gap_w))
                    
        valid_floors = []
        n_lows = len(recent_lows)
        if n_lows >= 3:
            for combo in combinations(recent_lows, 3):
                wicks = [p[1] for p in combo]
                gap_w = (max(wicks) - min(wicks)) / max(wicks)
                idx_e, idx_l = min([p[2] for p in combo]), max([p[2] for p in combo])
                if gap_w <= TOLERANCE_PCT and (idx_l - idx_e) <= 60:
                    valid_floors.append((max(wicks), idx_e, idx_l, gap_w * 0.1))
                    
        if n_lows >= 2:
            for i in range(n_lows-1, 0, -1):
                for j in range(i-1, -1, -1):
                    lA_w, lB_w = recent_lows[i][1], recent_lows[j][1]
                    idx_e, idx_l = recent_lows[j][2], recent_lows[i][2]
                    if (idx_l - idx_e) > 60: continue
                    gap_w = abs(lA_w - lB_w) / max(lA_w, lB_w)
                    if gap_w <= TOLERANCE_PCT:
                        valid_floors.append((max(lA_w, lB_w), idx_e, idx_l, gap_w))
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
                if F_final <= current_price <= strict_ambush_upper:
                    valid_lows.append(('L', current_price, len(hist)-1, current_price))
                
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
                f_streak, c_streak = 0, 0
                
                state_ok = True
                state_msg = ""
                
                current_phase = 'UP' if c_early < f_early else 'DOWN'
                
                for idx in range(len(box_slice)):
                    row = box_slice.iloc[idx]
                    h_p, l_p, c_p, o_p = row['High'], row['Low'], row['Close'], row['Open']
                    bh_p = max(c_p, o_p) 
                    bl_p = min(c_p, o_p) 
                    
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
                            active_up_fails = 0
                            in_charge = False
                            current_phase = 'DOWN'
                            continue
                            
                        if in_charge:
                            if l_p <= up_fail_line and idx > charge_idx:
                                active_up_fails += 1
                                in_charge = False
                        elif bh_p >= up_charge:
                            in_charge = True
                            charge_idx = idx

                    elif current_phase == 'DOWN':
                        if l_p <= down_target:
                            active_down_fails = 0
                            in_charge = False
                            current_phase = 'UP'
                            continue

                        if in_charge:
                            if h_p >= down_fail_line and idx > charge_idx:
                                active_down_fails += 1
                                in_charge = False
                        elif bl_p <= down_charge:
                            in_charge = True
                            charge_idx = idx

                if active_up_fails >= 2 or active_down_fails >= 2:
                    state_ok = False
                    state_msg = "微觀波段無力"
                        
                flaw_level = 0
                if not touch_ok: flaw_level += 1
                if not state_ok: flaw_level += 2
                        
                valid_boxes.append({
                    'ceiling': C_final, 'floor': F_final,
                    'start_idx': box_start, 'total_gap': c_gap + f_gap,
                    'flaw_level': flaw_level,
                    'touch_msg': touch_msg,
                    'state_msg': state_msg
                })
                
        if not valid_boxes: return None
            
        current_era_boxes = valid_boxes
        current_era_boxes.sort(key=lambda x: (x['flaw_level'], -x['start_idx'], round(x['total_gap'], 4)))
        
        best_box = current_era_boxes[0]
        final_C = best_box['ceiling']
        final_F = best_box['floor']
        final_H = final_C - final_F

        # 👑 標籤判定參數與 V28 回測器完全對齊
        final_touch_zone = (final_H * 0.13)
        ambush_upper = final_F + (final_touch_zone * 1.5)  # 買進線對齊 1.5倍
        ceiling_lower = final_C - final_touch_zone         # 停利線對齊
        stop_loss_line = final_F - max(final_F * 0.010, current_atr * 0.3)  # 鐵血停損線對齊
        
        if current_price > final_C: status_msg = "突破天花板 (追高區)"
        elif ceiling_lower <= current_price <= final_C: status_msg = "💰 抵達停利區"
        elif final_F <= current_price <= ambush_upper: status_msg = "🔥 完美伏擊區"
        elif current_price < stop_loss_line: status_msg = "跌破防禦底線 (已損)"
        elif stop_loss_line <= current_price < final_F: status_msg = "支撐跌破，觀望中"
        else: status_msg = "游走於箱型中段"
        
        if best_box['flaw_level'] == 1:
            status_msg = f"⏳ {best_box['touch_msg']}"
        elif best_box['flaw_level'] == 2:
            status_msg = f"⚠️ {best_box['state_msg']}"
        elif best_box['flaw_level'] >= 3:
            status_msg = f"❌ 破壞且{best_box['touch_msg']}"
            
        return {
            "代號": ticker.split('.')[0],
            "名稱": name,
            "現價": round(current_price, 2),
            "停利下限": round(ceiling_lower, 2),
            "最終天花板": round(final_C, 2),
            "伏擊上限": round(ambush_upper, 2),
            "最終支撐": round(final_F, 2),
            "絕對停損": round(stop_loss_line, 2),
            "目前位置": status_msg,
            "FlawLevel": best_box['flaw_level']
        }
    except Exception:
        return None

def run_scanner():
    stock_list = fetch_all_market_tickers()
    if not stock_list: return
    
    print("\n🔍 開始執行【情境 3：箱底完美伏擊 (V28 標籤對齊版)】...\n")
    results = []
    processed, total = 0, len(stock_list)
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(check_box_bottom_setup, t, n): (t, n) for t, n in stock_list}
        for future in as_completed(futures):
            processed += 1
            if processed % 50 == 0:
                print(f"進度：已掃描 {processed}/{total} 檔...", end="\r" + " " * 100 + "\r")
            res = future.result()
            if res:
                results.append(res)
                
    print(" " * 100, end="\r")
        
    if results:
        df = pd.DataFrame(results)
        status_order = {
            "🔥 完美伏擊區": 1,
            "💰 抵達停利區": 2,
            "游走於箱型中段": 3,
            "突破天花板 (追高區)": 4,
            "支撐跌破，觀望中": 5,
            "跌破防禦底線 (已損)": 6
        }
        df['SortKey'] = df['目前位置'].apply(lambda x: status_order.get(x, 99))
        df = df.sort_values(by=['FlawLevel', 'SortKey', '代號']).drop(columns=['SortKey', 'FlawLevel'])
        
        print(f"🎉 掃描完成！今日共有 {len(df)} 檔箱型標的 (含成型中)：\n")
        print(df.to_string(index=False))
    else: 
        print("📉 今日無任何標的符合幾何箱型條件 (全部遭絕對極限截斷)。")

if __name__ == "__main__":
    run_scanner()