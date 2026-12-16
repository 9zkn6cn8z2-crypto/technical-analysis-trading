import pandas as pd
import numpy as np
import time
import sys
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.stdout.write('\033[0m')
sys.stdout.flush()
warnings.filterwarnings("ignore")

DATA_PATH = "twse_historical_data.pkl"
START_TEST_DATE = pd.to_datetime("2025-01-01")

def backtest_single_stock(ticker, stock_data, start_test_date):
    trades = []
    if len(stock_data) < 60: return trades
        
    in_position = False
    
    i = 30
    while i < len(stock_data):
        current_date = stock_data['Date'].iloc[i]
        
        if current_date < start_test_date:
            i += 1
            continue
            
        today = stock_data.iloc[i]
        yesterday = stock_data.iloc[i-1]
        
        if not in_position:
            current_price = today['Adj_Close']
            
            ma5_vol = stock_data['Volume'].iloc[i-4:i+1].mean()
            ma5_turnover = ma5_vol * current_price
            is_above_ma60 = current_price >= today['MA60']
            
            if current_price < 15 or ma5_vol < 800000 or ma5_turnover < 30000000 or not is_above_ma60:
                i += 1; continue

            # 🔥 實驗室改動：突破當日成交量必須 >= 5日均量的 2 倍
            if today['Volume'] < ma5_vol * 2.0:
                i += 1; continue

            hist = stock_data.iloc[i-30:i+1].reset_index(drop=True)
            
            t_c = float(today['Adj_Close'])
            y_c = float(yesterday['Adj_Close'])
            
            breakout_found = False
            best_master = None
            
            for j in range(min(len(hist)-1, 30), 3, -1): 
                master = hist.iloc[-j]
                m_h, m_l = float(master['Adj_High']), float(master['Adj_Low'])
                
                if (m_h - m_l) / m_l > 0.07:
                    continue
                    
                tol_h = m_h * 1.005
                tol_l = m_l * 0.995
                breakout_req = m_h * 1.01
                    
                valid_inside = True
                yellow_card = False   
                
                for k in range(j-1, 1, -1):
                    child = hist.iloc[-k]
                    c_o, c_c = float(child['Adj_Open']), float(child['Adj_Close'])
                    c_h, c_l = float(child['Adj_High']), float(child['Adj_Low'])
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
                            yellow_card = False
                        
                if not valid_inside:
                    continue
                    
                if y_c >= breakout_req:
                    continue  
                    
                if t_c < breakout_req:
                    continue
                    
                breakout_found = True
                best_master = {'m_h': m_h, 'm_l': m_l, 'days': j - 1}
                break 
            
            if breakout_found:
                in_position = True
                entry_price = t_c  
                entry_date = current_date
                
                initial_stop = best_master['m_h'] * 0.99
                highest_close = t_c
                days_held = 0
                
        else:
            days_held += 1
            exit_price = None
            exit_reason = ""
            
            is_limit_down = (today['Adj_Open'] <= yesterday['Adj_Close'] * 0.905) and (today['Adj_High'] == today['Adj_Low'])
            
            circuit_breaker = initial_stop 

            if not is_limit_down:
                if today['Adj_Open'] <= circuit_breaker:
                    exit_price = today['Adj_Open']
                    exit_reason = "💥 開盤跌破母線底點 (停損)"
                elif today['Adj_Low'] <= circuit_breaker:
                    exit_price = circuit_breaker
                    exit_reason = "💥 盤中觸及母線底點 (停損)"
                else:
                    is_trailing = False
                    current_stop = initial_stop
                    
                    if highest_close >= entry_price * 1.10:
                        is_trailing = True
                        current_stop = max(initial_stop, entry_price + (highest_close - entry_price) * 0.7)
                    elif highest_close >= entry_price * 1.07:
                        is_trailing = True
                        current_stop = max(initial_stop, entry_price * 1.03)
                    elif highest_close >= entry_price * 1.04:
                        is_trailing = True
                        current_stop = max(initial_stop, entry_price * 1.01) 
                    
                    if is_trailing:
                        if today['Adj_Open'] <= current_stop:
                            exit_price = today['Adj_Open']
                            exit_reason = "🏆 跳空跌破移停區"
                        elif today['Adj_Low'] <= current_stop:
                            exit_price = current_stop
                            exit_reason = "🏆 盤中觸發階梯鎖利"
            
            if exit_price is not None:
                raw_profit = (exit_price - entry_price) / entry_price * 100
                net_profit = raw_profit - 0.4 
                
                trades.append({
                    'Ticker': ticker,
                    'Name': stock_data['Name'].iloc[0], 
                    '進場日': entry_date.strftime('%Y-%m-%d'),
                    '出場日': current_date.strftime('%Y-%m-%d'),
                    '盤整天數': best_master['days'],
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
    
    print("⚙️ 正在進行全市場價格還原與指標計算 (MA)...")
    df['Adj_Ratio'] = np.where(df['Close'] != 0, df['Adj Close'] / df['Close'], 1)
    df['Adj_Open'] = df['Open'] * df['Adj_Ratio']
    df['Adj_High'] = df['High'] * df['Adj_Ratio']
    df['Adj_Low'] = df['Low'] * df['Adj_Ratio']
    df['Adj_Close'] = df['Adj Close']
    
    df['MA60'] = df.groupby('Ticker')['Adj_Close'].transform(lambda x: x.rolling(60).mean()) 
    df = df.dropna(subset=['MA60']).reset_index(drop=True)

    print(f"🚀 開始執行【情境 4：基準母子線突破 (爆量 5MA_2倍版)】機構級實戰回測")
    print(f"📅 區間: 2025-01-01 至今 | 策略: 7%母線壓縮 / 爆量5均2倍 / MA60護城河\n")
    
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
    print(" 📊 【情境 4：基準母子線突破 (爆量 5MA_2倍版)】機構級實戰回測報告")
    print("="*65)
    print(f"🔹 回測期間: 2025-01-01 ~ {df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"🔹 總交易次數: {len(trades_df)} 次")
    print(f"🔹 交易勝率:   {win_rate:.2f}% (扣除 0.4% 成本後)")
    print(f"🔹 平均獲利:   {avg_win:.2f}%")
    print(f"🔹 平均虧損:   {avg_loss:.2f}%")
    print(f"🔹 賺賠比:     {payoff_ratio:.2f}")
    print(f"🔹 總累積報酬: {total_return:.2f}% (單利加總)")
    print("="*65)
    
    trades_df.to_csv("backtest_scenario4_report.csv", index=False, encoding='utf-8-sig')
    print(f"\n📂 完整 {len(trades_df)} 筆交易紀錄已存至 backtest_scenario4_report.csv")

if __name__ == "__main__":
    run_backtest()