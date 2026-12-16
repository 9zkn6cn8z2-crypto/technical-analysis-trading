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
        res = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", headers=headers, timeout=10)
        if res.status_code == 200:
            stock_list.extend([(f"{i['Code']}.TW", i['Name']) for i in res.json() if len(i['Code'])==4 and i['Code'].isdigit()])
        res2 = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", headers=headers, timeout=10, verify=False)
        if res2.status_code == 200:
            stock_list.extend([(f"{i['SecuritiesCompanyCode']}.TWO", i['CompanyName']) for i in res2.json() if len(i['SecuritiesCompanyCode'])==4 and i['SecuritiesCompanyCode'].isdigit()])
    except: pass
    return stock_list

def check_master_candle_breakout(ticker, name, max_retries=3):
    hist = None
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="120d") 
            if hist is None or hist.empty: raise ValueError("API 空值")
            if len(hist) < 60: return None
            break
        except Exception:
            if attempt < max_retries - 1: time.sleep(2 ** attempt); continue
            else: return "API_ERROR"

    try:
        hist = hist.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
        current_price = float(hist['Close'].iloc[-1])
        
        hist['PrevClose'] = hist['Close'].shift(1)
        hist['TR'] = pd.concat([
            hist['High'] - hist['Low'], 
            (hist['High'] - hist['PrevClose']).abs(), 
            (hist['Low'] - hist['PrevClose']).abs()
        ], axis=1).max(axis=1)
        hist['ATR'] = hist['TR'].rolling(window=14).mean().bfill()
        
        hist['MA60'] = hist['Close'].rolling(window=60).mean()
        is_above_ma60 = current_price >= float(hist['MA60'].iloc[-1])
        
        ma5_vol = float(hist['Volume'].tail(5).mean())
        ma5_turnover = ma5_vol * current_price
        
        today_vol = float(hist['Volume'].iloc[-1])
        
        # 👑 修正：對齊主程式的 "大於 5日均量 2 倍" 爆量限制
        if current_price < 15 or ma5_vol < 800000 or ma5_turnover < 30000000 or not is_above_ma60 or today_vol < ma5_vol * 2.0:
            return None 

        today = hist.iloc[-1]
        yesterday = hist.iloc[-2]
        t_c = float(today['Close'])
        y_c = float(yesterday['Close'])

        for i in range(min(len(hist)-1, 30), 3, -1): 
            master = hist.iloc[-i]
            m_h, m_l = float(master['High']), float(master['Low'])
            
            if (m_h - m_l) / m_l > 0.07:
                continue
                
            tol_h = m_h * 1.005
            tol_l = m_l * 0.995
            breakout_req = m_h * 1.01
                
            valid_inside = True
            yellow_card = False   
            survived_fakeouts = 0 
            
            for j in range(i-1, 1, -1):
                child = hist.iloc[-j]
                c_o, c_c = float(child['Open']), float(child['Close'])
                c_h, c_l = float(child['High']), float(child['Low'])
                c_body_h = max(c_o, c_c)
                c_body_l = min(c_o, c_c)
                
                if c_h > m_h * 1.04 or c_l < m_l * 0.96:
                    valid_inside = False; break
                
                is_out_of_bounds = (c_body_h > tol_h) or (c_body_l < tol_l)
                
                if is_out_of_bounds:
                    if yellow_card:
                        valid_inside = False; break
                    else:
                        yellow_card = True
                else:
                    if yellow_card:
                        survived_fakeouts += 1
                        yellow_card = False
                    
            if not valid_inside:
                continue
                
            if y_c >= breakout_req:
                continue  
                
            t_o, t_h, t_l = float(today['Open']), float(today['High']), float(today['Low'])
            is_red = t_c > t_o
            
            if t_c < breakout_req:
                continue
                
            body_pct = (t_c - t_o) / t_o if is_red else 0
            today_range = t_h - t_l
            wick_ratio = ((t_h - t_c) / today_range) if today_range > 0 else 0
            
            score = 0
            details = []
            
            if body_pct >= 0.02: score += 3; details.append("長紅突破(+3)")
            elif body_pct >= 0.015: score += 2; details.append("標準紅K(+2)")
            elif is_red: score += 1; details.append("弱勢紅K(+1)")
            else: score -= 1; details.append("收黑K出貨(-1)")
                
            if wick_ratio <= 0.1: score += 3; details.append("光頭強勢(+3)")
            elif wick_ratio <= 0.3: score += 2; details.append("短影線(+2)")
            elif wick_ratio <= 0.4: score += 1; details.append("中等影線(+1)")
            else: score -= 2; details.append("避雷針警告(-2)")
                
            days = i - 1
            if days >= 10: score += 3; details.append("長天期壓縮(+3)")
            elif days >= 5: score += 2; details.append("中天期壓縮(+2)")
            else: score += 1; details.append("短天期壓縮(+1)")
                
            if survived_fakeouts > 0:
                score += 2
                details.append(f"撐過{survived_fakeouts}次洗盤(+2)")
                
            risk_pct = (t_c - m_l) / t_c * 100
            
            return {
                "綜合評分": score,
                "代號": ticker.split('.')[0],
                "名稱": name,
                "突破收盤": round(t_c, 2),
                "盤整天數": f"{days} 天",
                "+1%門檻": round(breakout_req, 2),
                "停損底線": round(m_l, 2),
                "潛在風險": f"-{round(risk_pct, 1)}%",
                "加減分明細": " | ".join(details)
            }
        return None
    except: return "API_ERROR"

def run_scanner():
    stock_list = fetch_all_market_tickers()
    if not stock_list: return
    
    print("\n🔍 開始執行【情境 4：基準母子線 (邏輯與主程式對齊版)】掃描...\n")
    results, api_errors, total = [], 0, len(stock_list)
    processed = 0
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(check_master_candle_breakout, t, n): (t, n) for t, n in stock_list}
        for future in as_completed(futures):
            processed += 1
            res = future.result()
            if res == "API_ERROR": api_errors += 1
            elif res: results.append(res)
            if processed % 50 == 0:
                print(f"進度：已掃描 {processed}/{total} 檔 (發現 {len(results)} 檔) | 異常: {api_errors}", end="\r" + " "*20 + "\r")
                
    print(" " * 100, end="\r")
    if results:
        df = pd.DataFrame(results)
        df['排序天數'] = df['盤整天數'].apply(lambda x: int(x.split(' ')[0]))
        df = df.sort_values(by=['綜合評分', '排序天數'], ascending=[False, False]).drop(columns=['排序天數'])
        
        print(f"🎉 掃描完成！今日共有 {len(df)} 檔符合條件：\n")
        print(df.to_string(index=False))
    else:
        print("📉 今日無標的符合條件。")

if __name__ == "__main__":
    run_scanner()