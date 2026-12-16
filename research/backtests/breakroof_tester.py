import yfinance as yf
import pandas as pd
import requests
import urllib3
import warnings
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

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
    except Exception as e:
        print(f"⚠️ 資料庫連線失敗: {e}")
    return stock_list

def extract_atr_zigzag_points(hist, atr_series, atr_multiplier=1.2, left_bars=2, right_bars=2):
    n_bars = len(hist)
    raw_pivots = []
    
    for i in range(left_bars, n_bars - right_bars):
        high_i = float(hist['High'].iloc[i])
        low_i = float(hist['Low'].iloc[i])
        
        is_pivot_high = (high_i == float(hist['High'].iloc[i - left_bars : i + right_bars + 1].max()))
        is_pivot_low = (low_i == float(hist['Low'].iloc[i - left_bars : i + right_bars + 1].min()))
        
        if is_pivot_high and is_pivot_low:
            if float(hist['Close'].iloc[i]) >= float(hist['Open'].iloc[i]):
                raw_pivots.append(('H', high_i, i))
            else:
                raw_pivots.append(('L', low_i, i))
        else:
            if is_pivot_high: raw_pivots.append(('H', high_i, i))
            if is_pivot_low: raw_pivots.append(('L', low_i, i))
            
    if not raw_pivots: return []

    filtered_points = [raw_pivots[0]]
    
    for p in raw_pivots[1:]:
        last_type, last_price, last_idx = filtered_points[-1]
        curr_type, curr_price, curr_idx = p
        
        current_historical_atr = float(atr_series.iloc[curr_idx])
        min_swing = current_historical_atr * atr_multiplier
        
        if curr_type == last_type:
            if (curr_type == 'H' and curr_price >= last_price) or \
               (curr_type == 'L' and curr_price <= last_price):
                filtered_points[-1] = p  
        else:
            if abs(curr_price - last_price) >= min_swing:
                filtered_points.append(p)
                
    return filtered_points

def check_breakout_setup(ticker, name, max_retries=3):
    hist_raw = None
    
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            # 抓取 360 天確保指標暖機
            hist_raw = stock.history(period="360d")  
            
            if hist_raw is None or hist_raw.empty:
                raise ValueError("API 暫時回傳空值")
            if len(hist_raw) < 120:
                return None
            break 
            
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            else:
                return None

    try:
        hist_raw = hist_raw.dropna(subset=['Open', 'High', 'Low', 'Close'])
        current_price = float(hist_raw['Close'].iloc[-1])
        
        # 1. 在全視角下計算所有指標
        hist_raw['MA5'] = hist_raw['Close'].rolling(window=5).mean()
        hist_raw['PrevClose'] = hist_raw['Close'].shift(1)
        hist_raw['TR'] = pd.concat([
            hist_raw['High'] - hist_raw['Low'], 
            (hist_raw['High'] - hist_raw['PrevClose']).abs(), 
            (hist_raw['Low'] - hist_raw['PrevClose']).abs()
        ], axis=1).max(axis=1)
        hist_raw['ATR'] = hist_raw['TR'].rolling(window=14).mean().bfill() 
        current_atr = float(hist_raw['ATR'].iloc[-1])
        
        # 👑 統一體質濾網：20日均量 1.5 億與當日 ATR >= 0.018
        vol_ma20 = float(hist_raw['Volume'].rolling(window=20).mean().iloc[-1])
        ma20_turnover = vol_ma20 * current_price 
        potential_volatility = current_atr / current_price
        
        if current_price < 15 or ma20_turnover < 150000000 or potential_volatility < 0.018:
            return None 
            
        # 👑 2. 強制切片：將視窗嚴格鎖定在近 120 天，送交 ZigZag 引擎
        hist = hist_raw.iloc[-120:].copy().reset_index(drop=True)
        
        filtered_points = extract_atr_zigzag_points(hist, hist['ATR'], atr_multiplier=1.2, left_bars=2, right_bars=2)

        highs = [p for p in filtered_points if p[0] == 'H']
        lows = [p for p in filtered_points if p[0] == 'L']
        last_l_idx = lows[-1][2] if len(lows) > 0 else 0
            
        if len(highs) > 0:
            last_certified_h = highs[-1][1]
            last_certified_h_idx = highs[-1][2]
        else:
            last_certified_h = 0
            last_certified_h_idx = 0

        recent_segment = hist.iloc[last_l_idx : -1]  
            
        if not recent_segment.empty:
            dynamic_h2 = float(recent_segment['High'].max())
            dynamic_h2_idx = last_l_idx + recent_segment['High'].argmax()
        else:
            dynamic_h2 = 0
            dynamic_h2_idx = 0
                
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
            
        if final_neckline == 0:
            return None

        final_atr = float(hist['ATR'].iloc[final_idx]) if final_idx > 0 else current_atr

        recent_highs = [p for p in highs if p[2] < final_idx and (len(hist) - p[2]) <= 30]
        absolute_top = final_neckline
        is_crowded = False
        
        crowded_threshold = max(final_atr * 0.75, final_neckline * 0.03)
        for h_type, h_price, h_idx in recent_highs:
            if final_neckline < h_price <= (final_neckline + crowded_threshold):
                absolute_top = max(absolute_top, h_price)
                is_crowded = True
                
        required_margin = max(final_atr * 1.0, absolute_top * 0.04)
        for h_type, h_price, h_idx in recent_highs:
            if h_price > absolute_top:
                if (h_price - absolute_top) < required_margin:
                    return None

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
            # 加入 max(0) 防止 index 越界
            historical_20ma = float(hist['Close'].iloc[max(0, final_idx - 19) : final_idx + 1].mean())
            historical_10ma = float(hist['Close'].iloc[max(0, final_idx - 9) : final_idx + 1].mean())
            
            dev_20 = (absolute_top - historical_20ma) / historical_20ma
            dev_10 = (absolute_top - historical_10ma) / historical_10ma
            
            if dev_20 > 0.22:
                is_midair_base = (dev_10 <= 0.12) or (gap_len >= 5)
                if not is_midair_base:
                    return None 
            
        today = hist.iloc[-1]
        yest = hist.iloc[-2]
        yest_2 = hist.iloc[-3] if len(hist) >= 3 else yest

        top_buffer = max(current_atr * 0.2, absolute_top * 0.002)
        breakout_line = absolute_top + top_buffer
        
        is_yest_suppressed = yest['Close'] <= breakout_line
        is_today_breakout = today['Close'] > breakout_line
        
        is_red_candle = today['Close'] > today['Open']
        is_strong_gap_up = today['Close'] >= (yest['Close'] * 1.04)
        is_valid_candle = is_red_candle or is_strong_gap_up

        was_pullback_yesterday = (yest_2['Close'] <= yest_2['MA5']) and (yest['Close'] > yest['Open']) and (yest['Close'] > yest['MA5'])
        
        if is_crowded and is_today_breakout:
            combo_tag = "🚀雙頂貫穿"
        elif was_pullback_yesterday:
            combo_tag = "🔥昨回檔+今突破"
        else:
            combo_tag = "強勢創高"

        if has_pullback and is_yest_suppressed and is_today_breakout and is_valid_candle:
            return {
                "代號": ticker.split('.')[0],
                "名稱": name,
                "現價": round(current_price, 2),
                "5日均": round(today['MA5'], 2),
                "突破基準": round(absolute_top, 2),
                "型態亮點": combo_tag
            }
        return None
    except Exception as e:
        return None

def run_scanner():
    stock_list = fetch_all_market_tickers()
    if not stock_list: return
    
    print("\n🔍 開始執行【情境 2：創高突破 (邏輯統一版)】掃描...\n")
    results = []
    processed = 0
    total = len(stock_list)
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(check_breakout_setup, t, n): (t, n) for t, n in stock_list}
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
        df = df.sort_values(by='代號')
        print(f"🎉 掃描完成！今日共有 {len(df)} 檔符合條件：\n")
        print(df.to_string(index=False))
    else:
        print("📉 今日無任何標的符合條件。")

if __name__ == "__main__":
    run_scanner()