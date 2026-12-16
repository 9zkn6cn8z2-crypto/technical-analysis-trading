import pandas as pd
import numpy as np
import time
import sys
import warnings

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

def extract_atr_zigzag_points(hist, atr_series, atr_multiplier=1.2, left_bars=2, right_bars=2):
    n_bars = len(hist)
    raw_pivots = []
    
    for i in range(left_bars, n_bars - right_bars):
        high_i = float(hist['Adj_High'].iloc[i])
        low_i = float(hist['Adj_Low'].iloc[i])
        
        is_pivot_high = (high_i == float(hist['Adj_High'].iloc[i - left_bars : i + right_bars + 1].max()))
        is_pivot_low = (low_i == float(hist['Adj_Low'].iloc[i - left_bars : i + right_bars + 1].min()))
        
        if is_pivot_high and is_pivot_low:
            if float(hist['Adj_Close'].iloc[i]) >= float(hist['Adj_Open'].iloc[i]):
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

def run_backtest():
    print("⏳ 正在讀取本地資料庫...")
    try:
        df = pd.read_pickle(DATA_PATH)
    except FileNotFoundError:
        print(f"❌ 找不到 {DATA_PATH}，請確認檔案位置。")
        return

    df['Date'] = pd.to_datetime(df['Date'])
    
    print("⚙️ 正在進行全市場價格還原與指標計算 (MA, ATR)...")
    df['Adj_Ratio'] = np.where(df['Close'] != 0, df['Adj Close'] / df['Close'], 1)
    df['Adj_Open'] = df['Open'] * df['Adj_Ratio']
    df['Adj_High'] = df['High'] * df['Adj_Ratio']
    df['Adj_Low'] = df['Low'] * df['Adj_Ratio']
    df['Adj_Close'] = df['Adj Close']

    df['MA5'] = df.groupby('Ticker')['Adj_Close'].transform(lambda x: x.rolling(5).mean())
    df['MA10'] = df.groupby('Ticker')['Adj_Close'].transform(lambda x: x.rolling(10).mean())
    df['MA20'] = df.groupby('Ticker')['Adj_Close'].transform(lambda x: x.rolling(20).mean()) # 為空中加油防護準備
    # 👑 統一改用 Vol_MA20
    df['Vol_MA20'] = df.groupby('Ticker')['Volume'].transform(lambda x: x.rolling(20).mean())
    df['ATR'] = df.groupby('Ticker', group_keys=False).apply(calculate_atr)
    df = df.dropna(subset=['MA5', 'MA10', 'MA20', 'Vol_MA20', 'ATR']).reset_index(drop=True)

    print(f"🚀 開始執行【情境 2：創高突破】機構級實戰回測")
    print(f"📅 區間: 2025-01-01 至今 | 策略: 20日均量1.5億/ATR 0.018/空中加油防護\n")
    
    trades = []
    tickers = df['Ticker'].unique()
    total_tickers = len(tickers)
    processed = 0

    for ticker in tickers:
        processed += 1
        if processed % 50 == 0:
            print(f"進度：已回測 {processed}/{total_tickers} 檔...", end="\r")
            
        stock_data = df[df['Ticker'] == ticker].reset_index(drop=True)
        if len(stock_data) < 120: continue
            
        in_position = False
        
        i = 120
        while i < len(stock_data):
            current_date = stock_data['Date'].iloc[i]
            
            if current_date < START_TEST_DATE:
                i += 1
                continue
                
            today = stock_data.iloc[i]
            yest = stock_data.iloc[i-1]
            
            if not in_position:
                if today['Adj_Close'] >= yest['Adj_Close'] * 1.095:
                    i += 1; continue

                # 👑 統一體質門檻：20日均量 1.5 億
                if (today['Vol_MA20'] * today['Adj_Close']) < 150000000 or today['Adj_Close'] < 15:
                    i += 1; continue
                # 👑 統一 ATR 濾網：0.018
                if (today['ATR'] / today['Adj_Close']) < 0.018:
                    i += 1; continue

                hist = stock_data.iloc[i-120:i+1].copy().reset_index(drop=True)
                current_atr = hist['ATR'].iloc[-1]
                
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
                    dynamic_h2 = float(recent_segment['Adj_High'].max())
                    dynamic_h2_idx = last_l_idx + recent_segment['Adj_High'].argmax()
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
                    i += 1; continue

                final_atr = float(hist['ATR'].iloc[final_idx]) if final_idx > 0 else current_atr

                recent_highs = [p for p in highs if p[2] < final_idx and (len(hist) - p[2]) <= 30]
                absolute_top = final_neckline
                
                crowded_threshold = max(final_atr * 0.75, final_neckline * 0.03)
                for h_type, h_price, h_idx in recent_highs:
                    if final_neckline < h_price <= (final_neckline + crowded_threshold):
                        absolute_top = max(absolute_top, h_price)
                        
                required_margin = max(final_atr * 1.0, absolute_top * 0.04)
                profit_margin_passed = True
                for h_type, h_price, h_idx in recent_highs:
                    if h_price > absolute_top and (h_price - absolute_top) < required_margin:
                        profit_margin_passed = False
                        break
                        
                if not profit_margin_passed:
                    i += 1; continue

                has_pullback = False
                gap_len = 0
                if final_idx < len(hist) - 2:  
                    gap_series = hist.iloc[final_idx + 1 : -1] 
                    gap_len = len(gap_series)
                    if not gap_series.empty:
                        touched_ma5 = (gap_series['Adj_Low'] <= gap_series['MA5']).any()
                        dip_depth = final_neckline - gap_series['Adj_Low'].min()
                        deep_enough = dip_depth >= (final_atr * 0.8)
                        long_enough = gap_len >= 3
                        
                        if touched_ma5 or deep_enough or long_enough:
                            has_pullback = True

                # 👑 新增：高空拋物線防護 + 空中加油豁免機制 (完美同步掃描檔)
                if final_idx >= 20:
                    historical_20ma = float(hist['MA20'].iloc[final_idx])
                    historical_10ma = float(hist['MA10'].iloc[final_idx])
                    
                    dev_20 = (absolute_top - historical_20ma) / historical_20ma
                    dev_10 = (absolute_top - historical_10ma) / historical_10ma
                    
                    if dev_20 > 0.22:
                        is_midair_base = (dev_10 <= 0.12) or (gap_len >= 5)
                        if not is_midair_base:
                            i += 1; continue 
                            
                top_buffer = max(current_atr * 0.2, absolute_top * 0.002)
                breakout_line = absolute_top + top_buffer
                
                is_yest_suppressed = yest['Adj_Close'] <= breakout_line
                is_today_breakout = today['Adj_Close'] > breakout_line
                is_valid_candle = (today['Adj_Close'] > today['Adj_Open']) or (today['Adj_Close'] >= yest['Adj_Close'] * 1.04)
                
                if has_pullback and is_yest_suppressed and is_today_breakout and is_valid_candle:
                    in_position = True
                    entry_price = today['Adj_Close']
                    entry_date = current_date
                    
                    initial_stop = absolute_top * 0.99
                    highest_close = entry_price
                    days_held = 0
            
            else:
                days_held += 1
                is_trailing = False
                current_stop = initial_stop
                
                if highest_close >= entry_price * 1.07:
                    is_trailing = True
                    trailing_stop = entry_price + (highest_close - entry_price) * 0.7
                    current_stop = max(initial_stop, trailing_stop)
                    
                elif highest_close >= entry_price * 1.045:
                    is_trailing = True
                    lock_profit_stop = entry_price * 1.01
                    current_stop = max(initial_stop, lock_profit_stop)

                exit_price = None
                exit_reason = ""
                
                is_limit_down = (today['Adj_Open'] <= yest['Adj_Close'] * 0.905) and (today['Adj_High'] == today['Adj_Low'])

                if not is_limit_down:
                    if today['Adj_Open'] <= current_stop:
                        exit_price = today['Adj_Open'] 
                        exit_reason = "跳空開低 (市價停損/停利)"
                    else:
                        if is_trailing:
                            if today['Adj_Low'] <= current_stop:
                                exit_price = current_stop
                                exit_reason = "盤中觸發移動停利"
                        else:
                            if today['Adj_Close'] <= current_stop:
                                exit_price = today['Adj_Close']
                                exit_reason = "收盤確認跌破初始停損"
                    
                    if exit_price is None and days_held == 5:
                        if today['Adj_Close'] <= entry_price * 1.03:
                            exit_price = today['Adj_Close']
                            exit_reason = "5天未達3% (時間停損)"
                
                if exit_price is not None:
                    raw_profit = (exit_price - entry_price) / entry_price * 100
                    net_profit = raw_profit - 0.4 
                    
                    trades.append({
                        'Ticker': ticker,
                        'Name': stock_data['Name'].iloc[0], 
                        '進場日': entry_date.strftime('%Y-%m-%d'),
                        '出場日': current_date.strftime('%Y-%m-%d'),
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

    print(" " * 100, end="\r")
    
    if not trades:
        print("📉 在此區間內無任何符合條件的交易紀錄。")
        return
        
    trades_df = pd.DataFrame(trades)
    
    win_trades = trades_df[trades_df['淨報酬(%)'] > 0]
    loss_trades = trades_df[trades_df['淨報酬(%)'] <= 0]
    
    win_rate = len(win_trades) / len(trades_df) * 100
    avg_win = win_trades['淨報酬(%)'].mean() if not win_trades.empty else 0
    avg_loss = loss_trades['淨報酬(%)'].mean() if not loss_trades.empty else 0
    payoff_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    total_return = trades_df['淨報酬(%)'].sum()
    
    print("\n" + "="*65)
    print(" 📊 【情境 2：創高突破 (邏輯統一版)】機構級實戰回測報告")
    print("="*65)
    print(f"🔹 回測期間: 2025-01-01 ~ {df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"🔹 總交易次數: {len(trades_df)} 次")
    print(f"🔹 交易勝率:   {win_rate:.2f}% (扣除 0.4% 成本後)")
    print(f"🔹 平均獲利:   {avg_win:.2f}%")
    print(f"🔹 平均虧損:   {avg_loss:.2f}%")
    print(f"🔹 賺賠比:     {payoff_ratio:.2f}")
    print(f"🔹 總累積報酬: {total_return:.2f}% (單利加總)")
    print("="*65)
    
    trades_df.to_csv("backtest_scenario2_report.csv", index=False, encoding='utf-8-sig')
    print(f"\n📂 完整交易紀錄已存至 backtest_scenario2_report.csv")

if __name__ == "__main__":
    run_backtest()