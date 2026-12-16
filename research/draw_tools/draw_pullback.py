import pandas as pd
import yfinance as yf
import requests
import warnings
import logging
import urllib3
import matplotlib
import matplotlib.pyplot as plt
import sys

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

def plot_diagnostic_chart(df, full_ticker, stock_name, filtered_points, l1_info):
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA60'] = df['Close'].rolling(window=60).mean()
    df['Vol_MA5'] = df['Volume'].rolling(window=5).mean() 

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9), gridspec_kw={'height_ratios': [5, 1]}, sharex=True)
    fig.subplots_adjust(hspace=0.05) 

    up, down = df[df['Close'] > df['Open']], df[df['Close'] < df['Open']]
    flat = df[df['Close'] == df['Open']] 
    width = 0.6 
    
    ax1.vlines(df['x_idx'], df['Low'], df['High'], color=df.apply(lambda x: 'red' if x['Close'] >= x['Open'] else 'green', axis=1), linewidth=1.5)
    ax1.bar(up['x_idx'], up['Close'] - up['Open'], width, bottom=up['Open'], color='red')
    ax1.bar(down['x_idx'], down['Open'] - down['Close'], width, bottom=down['Close'], color='green')
    
    if not flat.empty:
        ax1.hlines(flat['Close'], flat['x_idx'] - width/2, flat['x_idx'] + width/2, color='black', linewidth=1.5)
    
    ax1.plot(df['x_idx'], df['MA5'], label='5MA', color='#0000FF')
    ax1.plot(df['x_idx'], df['MA10'], label='10MA', color='#FF8C00')
    ax1.plot(df['x_idx'], df['MA20'], label='20MA', color='#800080')
    ax1.plot(df['x_idx'], df['MA60'], label='60MA', color='#008000', linestyle='--')

    if filtered_points:
        zz_x, zz_p = [p[2] for p in filtered_points], [p[1] for p in filtered_points]
        ax1.plot(zz_x, zz_p, color='gold', marker='o', linewidth=2)
        
        start_idx = max(0, len(df) - 30)
        for p in filtered_points:
            if p[2] >= start_idx - 2:
                va = 'bottom' if p[0] == 'H' else 'top'
                ax1.text(p[2], p[1], f'{p[1]:.1f}', fontsize=10, color='black', ha='center', va=va, bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
                
        if l1_info and l1_info['idx'] >= start_idx - 2:
            ax1.plot(l1_info['idx'], l1_info['val'], color='magenta', marker='*', markersize=12)
            ax1.text(l1_info['idx'], l1_info['val'], f"L1防守: {l1_info['val']:.1f}", fontsize=10, color='magenta', ha='center', va='top', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    ax1.legend(loc='upper left', ncol=4, fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax2.bar(up['x_idx'], up['Volume'], width, color='red', alpha=0.7)
    ax2.bar(down['x_idx'], down['Volume'], width, color='green', alpha=0.7)
    ax2.plot(df['x_idx'], df['Vol_MA5'], color='orange', linewidth=1.5) 
    ax2.grid(True, alpha=0.3)
    
    start_idx_chart = max(0, len(df) - 45) 
    ax1.set_xlim(start_idx_chart, len(df) + 3)
    visible_df = df.iloc[start_idx_chart:]
    pad = (visible_df['High'].max() - visible_df['Low'].min()) * 0.1 
    ax1.set_ylim(visible_df['Low'].min() - pad, visible_df['High'].max() + pad)
    ax2.set_xticks(df['x_idx'].iloc[start_idx_chart::3])
    ax2.set_xticklabels([d.strftime('%m-%d') for d in df.index[start_idx_chart::3]], rotation=45)
    
    plt.title(f"{stock_name} ({full_ticker}) - 診斷線圖", fontsize=14, fontweight='bold')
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
            hist_df = stock.history(period="150d")
            
            if len(hist_df) < 60:
                print("❌ 資料不足 60 天，無法繪圖。")
                continue
                
            hist_df = hist_df.dropna(subset=['Open', 'High', 'Low', 'Close'])
            hist_df['x_idx'] = range(len(hist_df))
            
            hist_df['PrevClose'] = hist_df['Close'].shift(1)
            hist_df['TR'] = pd.concat([
                hist_df['High'] - hist_df['Low'], 
                (hist_df['High'] - hist_df['PrevClose']).abs(), 
                (hist_df['Low'] - hist_df['PrevClose']).abs()
            ], axis=1).max(axis=1)
            
            # 👑 強制使用 bfill() 填補 ATR 漏洞
            hist_df['ATR'] = hist_df['TR'].rolling(window=14).mean().bfill()
            current_atr = float(hist_df['ATR'].iloc[-1]) 
            
            # 👑 呼叫與選股程式相同的 ATR ZigZag 引擎
            filtered_points = extract_atr_zigzag_points(hist_df, hist_df['ATR'], atr_multiplier=1.3, left_bars=1, right_bars=1)

            lows = [p for p in filtered_points if p[0] == 'L']
            highs = [p for p in filtered_points if p[0] == 'H']
            
            l1_info = None
            h1, h2, last_l, current_dip_low = 0, 0, 0, 0
            
            if len(highs) >= 2:
                h1, h2 = highs[-2][1], highs[-1][1]
                h2_idx = highs[-1][2]
                
                dip_slice = hist_df.iloc[h2_idx:] 
                
                # 👑 改用絕對 Index 切片
                relative_min_idx = dip_slice['Low'].argmin()
                absolute_dip_idx = h2_idx + relative_min_idx
                current_dip_low = float(hist_df['Low'].iloc[absolute_dip_idx])
                l1_info = {'val': current_dip_low, 'idx': absolute_dip_idx}
                
                valid_lows = [p for p in lows if p[2] < h2_idx]
                
                # 👑 若找不到近期 L0，改抓近 60 天最低價
                if len(valid_lows) > 0:
                    last_l = valid_lows[-1][1]
                else:
                    lookback_idx = max(0, len(hist_df) - 60)
                    last_l = float(hist_df['Low'].iloc[lookback_idx:h2_idx].min()) if h2_idx > lookback_idx else float(hist_df['Low'].iloc[0:h2_idx].min())
                    
            elif len(highs) == 1:
                h1, h2 = 0, highs[-1][1]
                h2_idx = highs[-1][2]
                
                dip_slice = hist_df.iloc[h2_idx:] 
                
                relative_min_idx = dip_slice['Low'].argmin()
                absolute_dip_idx = h2_idx + relative_min_idx
                current_dip_low = float(hist_df['Low'].iloc[absolute_dip_idx])
                l1_info = {'val': current_dip_low, 'idx': absolute_dip_idx}
                
                valid_lows = [p for p in lows if p[2] < h2_idx]
                if len(valid_lows) > 0:
                    last_l = valid_lows[-1][1]
                else:
                    lookback_idx = max(0, len(hist_df) - 60)
                    last_l = float(hist_df['Low'].iloc[lookback_idx:h2_idx].min()) if h2_idx > lookback_idx else float(hist_df['Low'].iloc[0:h2_idx].min())

            hist_df['MA5'] = hist_df['Close'].rolling(window=5).mean()
            today = hist_df.iloc[-1]
            yest = hist_df.iloc[-2]
            
            is_scenario_1 = False
            days_since_h2 = 0
            
            if h2 > 0:
                if h1 > 0:
                    top_buffer = max(current_atr * 0.2, h1 * 0.002)
                    is_structure_high = h2 >= (h1 + top_buffer)
                else:
                    top_buffer = 0
                    is_structure_high = True
                
                bottom_buffer = max(current_atr * 0.2, last_l * 0.002)
                is_defense_held = current_dip_low >= (last_l + bottom_buffer)
                
                # 👑 使用絕對 Index 計算距離
                days_since_low = len(hist_df) - 1 - absolute_dip_idx
                is_time_valid = days_since_low <= 5
                
                if days_since_low > 0:
                    path_from_low = hist_df.iloc[absolute_dip_idx : -1] # 嚴格切片到昨天
                    already_crossed = (path_from_low['Close'] > (path_from_low['MA5'] + path_from_low['Close'] * 0.001)).any()
                else:
                    already_crossed = False
                is_first_cross = not already_crossed
                
                pullback_condition = (yest['Close'] <= yest['MA5']) 
                rebound_action = (today['Close'] > today['Open']) and (today['Close'] > today['MA5'])
                
                days_since_h2 = len(hist_df) - 1 - h2_idx
                is_h2_recent = days_since_h2 <= 30
                
                is_scenario_1 = is_structure_high and is_defense_held and is_time_valid and is_first_cross and pullback_condition and rebound_action and is_h2_recent
            
            print("\n" + "=" * 55)
            print(f"📊 【系統判斷依據明細 (ATR 濾網法)】: {stock_name} ({full_ticker})")
            print("-" * 55)
            
            print(f"🔹 [波段轉折點 (ZigZag) 歷史明細]")
            if not filtered_points:
                print("   ↳ ⚠️ 近期無明顯波段轉折")
            else:
                for p in filtered_points:
                    p_type = "高點(H)" if p[0] == 'H' else "低點(L)"
                    p_price = p[1]
                    p_date = hist_df.index[p[2]].strftime('%Y-%m-%d')
                    print(f"   ↳ {p_date} | {p_type}: {p_price:.2f}")
            print("-" * 55)
            
            if h2 > 0:
                print(f"🔹 [高低對稱護城河檢驗]")
                print(f"   ↳ H2({h2:.2f}) > H1({h1:.2f}) + 護城河({top_buffer:.2f}) ➜ {'✅ 通過' if is_structure_high else '❌ 失敗 (未過前高)'}")
                print(f"   ↳ L1({current_dip_low:.2f}) > L0({last_l:.2f}) + 護城河({bottom_buffer:.2f}) ➜ {'✅ 通過' if is_defense_held else '❌ 失敗 (跌破防守)'}")
                
                print(f"\n🔹 [時序與假突破檢驗]")
                print(f"   ↳ H2 發生在 {days_since_h2} 天前 (要求 <= 30) ➜ {'✅ 通過' if is_h2_recent else '❌ 失敗 (H2過於久遠)'}")
                print(f"   ↳ 距離 L1 低點天數: {days_since_low} 天 (要求 <= 5) ➜ {'✅ 通過' if is_time_valid else '❌ 失敗 (盤整過久/時間衰減)'}")
                print(f"   ↳ 中途曾站上 5MA(容忍0.1%刺穿): {'是' if already_crossed else '否'} ➜ {'✅ 通過' if is_first_cross else '❌ 失敗 (曾反彈失敗/假突破)'}")
                
                print(f"\n🔹 [表態檢驗]")
                print(f"   ↳ 昨收被 5MA 壓制 ➜ {'✅ 通過' if pullback_condition else '❌ 失敗'}")
                print(f"   ↳ 今收紅且站上 5MA ➜ {'✅ 通過' if rebound_action else '❌ 失敗'}")
            else:
                print("⚠️ 無法定位 H2，無法執行檢驗。")
                
            print("-" * 55)
            if is_scenario_1:
                print(f"🔥 【最終判定】: 完全符合「情境 1：多頭回後買上漲」！")
            else:
                print(f"💤 【最終判定】: 尚未觸發情境 1。")
            print("=" * 55 + "\n")

            plot_diagnostic_chart(hist_df, full_ticker, stock_name, filtered_points, l1_info)
            
        except Exception as e:
            print(f"⚠️ 發生錯誤: {e}")

if __name__ == "__main__":
    run_visualizer()