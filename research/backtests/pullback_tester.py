# pullback_tester_2.py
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

def extract_atr_zigzag_points(hist, atr_series, atr_multiplier=1.3, left_bars=1, right_bars=1):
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

def check_pullback_setup(ticker, name, max_retries=3):
    hist_raw = None
    
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            # 抓取 360 天以確保 MA 與 ATR 等指標能精準暖機
            hist_raw = stock.history(period="360d")
            
            if hist_raw is None or hist_raw.empty:
                raise ValueError("API 暫時回傳空值")
            if len(hist_raw) < 120:  # 至少需要 120 天供切片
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
        
        # 1. 於全視角 (360天) 計算技術指標
        hist_raw['MA5'] = hist_raw['Close'].rolling(window=5).mean()
        # 👑 新增：為判斷不破月線與成交量條件，計算 MA20 與 Vol_MA5
        hist_raw['MA20'] = hist_raw['Close'].rolling(window=20).mean()
        hist_raw['Vol_MA5'] = hist_raw['Volume'].rolling(window=5).mean()
        
        hist_raw['PrevClose'] = hist_raw['Close'].shift(1)
        hist_raw['TR'] = pd.concat([
            hist_raw['High'] - hist_raw['Low'], 
            (hist_raw['High'] - hist_raw['PrevClose']).abs(), 
            (hist_raw['Low'] - hist_raw['PrevClose']).abs()
        ], axis=1).max(axis=1)
        hist_raw['ATR'] = hist_raw['TR'].rolling(window=14).mean().bfill()
        
        # 統一體質門檻 (20日均值 1.5 億) 與 (最新 ATR 0.018)
        vol_ma20 = float(hist_raw['Volume'].rolling(window=20).mean().iloc[-1])
        ma20_turnover = vol_ma20 * current_price 
        current_atr = float(hist_raw['ATR'].iloc[-1])
        potential_volatility = current_atr / current_price
        
        if current_price < 15 or ma20_turnover < 150000000 or potential_volatility < 0.018:
            return None

        # 2. 核心對齊：將視角嚴格切片至最近 120 天，送交 ZigZag 引擎
        hist = hist_raw.iloc[-120:].copy().reset_index(drop=True)
        
        filtered_points = extract_atr_zigzag_points(hist, hist['ATR'], atr_multiplier=1.3, left_bars=1, right_bars=1)
        
        lows = [p for p in filtered_points if p[0] == 'L']
        highs = [p for p in filtered_points if p[0] == 'H']
        
        if len(highs) >= 2:
            h1, h2 = highs[-2][1], highs[-1][1]
            h2_idx = highs[-1][2]
        elif len(highs) == 1:
            h1, h2 = 0, highs[-1][1]
            h2_idx = highs[-1][2]
        else:
            return None
            
        dip_slice = hist.iloc[h2_idx:] 
        if dip_slice.empty: return None
        
        # 👑 條件 4：回檔絕對不破月線 MA20
        if (dip_slice['Close'] < dip_slice['MA20']).any():
            return None
        
        relative_min_idx = dip_slice['Low'].argmin()
        absolute_dip_idx = h2_idx + relative_min_idx
        current_dip_low = float(hist['Low'].iloc[absolute_dip_idx])
        
        valid_lows = [p for p in lows if p[2] < h2_idx]
        
        # 3. 統一 L0 防呆回溯深度：60天
        if len(valid_lows) > 0:
            last_l = valid_lows[-1][1]
        else:
            lookback_idx = max(0, h2_idx - 60)
            last_l = float(hist['Low'].iloc[lookback_idx:h2_idx].min()) if h2_idx > lookback_idx else float(hist['Low'].iloc[0:h2_idx].min())
        
        today = hist.iloc[-1]
        yest = hist.iloc[-2]

        if h1 > 0:
            top_buffer = max(current_atr * 0.2, h1 * 0.002)
            is_structure_high = h2 >= (h1 + top_buffer)
        else:
            is_structure_high = True
            
        bottom_buffer = max(current_atr * 0.2, last_l * 0.002)
        is_defense_held = current_dip_low >= (last_l + bottom_buffer)
        
        days_since_low = len(hist) - 1 - absolute_dip_idx
        is_time_valid = days_since_low <= 5
        
        if days_since_low > 0:
            path_from_low = hist.iloc[absolute_dip_idx : -1] 
            already_crossed = (path_from_low['Close'] > (path_from_low['MA5'] + path_from_low['Close'] * 0.001)).any()
        else:
            already_crossed = False
            
        is_first_cross = not already_crossed
            
        pullback_condition = (yest['Close'] <= yest['MA5']) 
        rebound_action = (today['Close'] > today['Open']) and (today['Close'] > today['MA5'])
        
        is_h2_recent = (len(hist) - 1 - h2_idx) <= 30

        # ==========================================
        # 👑 新增 4 大核心防假突破濾網
        # ==========================================
        t_o, t_h, t_l, t_c = float(today['Open']), float(today['High']), float(today['Low']), float(today['Close'])
        
        # 條件 1：主力點火爆量 (>= 1.3倍 5日均量)
        t_v, ma5_v = float(today['Volume']), float(today['Vol_MA5'])
        is_vol_surge = (ma5_v > 0) and (t_v >= ma5_v * 1.3)
        
        # 條件 2：收盤必須過昨高
        is_over_yest_high = (t_c > float(yest['High']))
        
        # 條件 3：K 棒純度 (實體 >= 2%, 上影線 <= 35%)
        body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
        upper_shadow_ratio = (t_h - max(t_c, t_o)) / ((t_h - t_l) + 0.0001)
        is_kline_pure = (body_pct >= 0.02) and (upper_shadow_ratio <= 0.35)

        if is_structure_high and is_defense_held and is_time_valid and is_first_cross and pullback_condition and rebound_action and is_h2_recent and is_vol_surge and is_over_yest_high and is_kline_pure:
            return {
                "代號": ticker.split('.')[0],
                "名稱": name,
                "現價": round(current_price, 2),
                "5日均": round(today['MA5'], 2),
                "波段高(H2)": round(h2, 2),
                "起漲低(L0)": round(last_l, 2),
                "本次回檔(L1)": round(current_dip_low, 2)
            }
        return None
    except Exception as e:
        return None

def run_scanner():
    stock_list = fetch_all_market_tickers()
    if not stock_list: return
    
    print("\n🔍 開始執行【情境 1：回後買上漲 (邏輯統一版)】掃描...\n")
    results = []
    processed = 0
    total = len(stock_list)
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(check_pullback_setup, t, n): (t, n) for t, n in stock_list}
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
