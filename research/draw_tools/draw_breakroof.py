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

# 👑 升級版：歷史動態 ATR ZigZag 引擎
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
        
        # 讀取「發生轉折點當下」的歷史 ATR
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

def plot_diagnostic_chart(df, full_ticker, stock_name, filtered_points, h2_info):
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
                
    if h2_info and h2_info['idx'] is not None:
        breakout_line = h2_info['val'] + h2_info['buffer']
        ax1.hlines(breakout_line, xmin=h2_info['idx'], xmax=len(df), color='magenta', linestyle='--', linewidth=2, label='突破基準線 (+護城河)')
        ax1.text(len(df)-1, breakout_line, f" 突破線: {breakout_line:.1f}", fontsize=10, color='magenta', va='bottom', ha='right', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    ax1.legend(loc='upper left', ncol=5, fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax2.bar(up['x_idx'], up['Volume'], width, color='red', alpha=0.7)
    ax2.bar(down['x_idx'], down['Volume'], width, color='green', alpha=0.7)
    ax2.plot(df['x_idx'], df['Vol_MA5'], color='orange', linewidth=1.5) 
    ax2.grid(True, alpha=0.3)
    
    start_idx = max(0, len(df) - 30)
    ax1.set_xlim(start_idx, len(df) + 4)
    visible_df = df.iloc[start_idx:]
    pad = (visible_df['High'].max() - visible_df['Low'].min()) * 0.1 
    ax1.set_ylim(visible_df['Low'].min() - pad, visible_df['High'].max() + pad)
    ax2.set_xticks(df['x_idx'].iloc[start_idx::3])
    ax2.set_xticklabels([d.strftime('%m-%d') for d in df.index[start_idx::3]], rotation=45)
    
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
            
            hist_df['MA5'] = hist_df['Close'].rolling(window=5).mean()
            
            hist_df['PrevClose'] = hist_df['Close'].shift(1)
            hist_df['TR'] = pd.concat([
                hist_df['High'] - hist_df['Low'], 
                (hist_df['High'] - hist_df['PrevClose']).abs(), 
                (hist_df['Low'] - hist_df['PrevClose']).abs()
            ], axis=1).max(axis=1)
            
            # 🛡️ 補齊 NaN 防止前期資料漏抓
            hist_df['ATR'] = hist_df['TR'].rolling(window=14).mean().bfill()
            current_atr = float(hist_df['ATR'].iloc[-1]) 
            
            # 👑 呼叫最新版的歷史動態 ATR ZigZag 引擎
            filtered_points = extract_atr_zigzag_points(hist_df, hist_df['ATR'], atr_multiplier=1.2, left_bars=2, right_bars=2)

            highs = [p for p in filtered_points if p[0] == 'H']
            lows = [p for p in filtered_points if p[0] == 'L']
            last_l_idx = lows[-1][2] if len(lows) > 0 else 0
                
            # ==========================================
            # 👑 階段零：動態近高 + 1.2 ATR 嚴格檢定版
            # ==========================================
            if len(highs) > 0:
                last_certified_h = highs[-1][1]
                last_certified_h_idx = highs[-1][2]
            else:
                last_certified_h = 0
                last_certified_h_idx = 0

            recent_segment = hist_df.iloc[last_l_idx : -1] 
            
            if not recent_segment.empty:
                # 動態近高就是這段期間的絕對最高價
                dynamic_h2 = float(recent_segment['High'].max())
                dynamic_h2_idx = last_l_idx + recent_segment['High'].argmax()
                
                # 直接認定為頸線基準，洗盤夠不夠深交給後面的 0.8 ATR 去煩惱
                final_neckline = dynamic_h2
                final_idx = dynamic_h2_idx
                final_atr = float(hist_df['ATR'].iloc[dynamic_h2_idx]) 
            else:
                final_neckline = last_certified_h
                final_idx = last_certified_h_idx
                final_atr = float(hist_df['ATR'].iloc[last_certified_h_idx]) if last_certified_h_idx > 0 else current_atr
                
            if final_neckline == 0:
                print("⚠️ 波段資料不足，找不到近期高點頸線。")
                continue
            
            recent_highs = [p for p in highs if p[2] < final_idx and (len(hist_df) - p[2]) <= 30]
            
            absolute_top = final_neckline
            is_crowded = False
            
            # 👑 密集高點判斷：使用頸線當天的 final_atr
            crowded_threshold = max(final_atr * 0.75, final_neckline * 0.03)
            for h_type, h_price, h_idx in recent_highs:
                if final_neckline < h_price <= (final_neckline + crowded_threshold):
                    absolute_top = max(absolute_top, h_price)
                    is_crowded = True
                    
            # 👑 肉量空間判斷：使用頸線當天的 final_atr
            required_margin = max(final_atr * 1.0, absolute_top * 0.04)
            profit_margin_passed = True
            failed_high_price = 0
            for h_type, h_price, h_idx in recent_highs:
                if h_price > absolute_top:
                    if (h_price - absolute_top) < required_margin:
                        profit_margin_passed = False
                        failed_high_price = h_price
                        break

            has_pullback = False
            touched_ma5 = False
            deep_enough = False
            long_enough = False
            
            # 👑 修正：使用確立後的 final_idx 作為起點，避免測量基準跑掉
            if final_idx < len(hist_df) - 2:  
                gap_series = hist_df.iloc[final_idx + 1 : -1] 
                
                touched_ma5 = (gap_series['Low'] <= gap_series['MA5']).any()
                dip_depth = final_neckline - gap_series['Low'].min()
                # 👑 洗盤夠深判斷：使用頸線當天的 final_atr
                deep_enough = dip_depth >= (final_atr * 0.8)
                long_enough = len(gap_series) >= 3
                
                if touched_ma5 or deep_enough or long_enough:
                    has_pullback = True
                
            today = hist_df.iloc[-1]
            yest = hist_df.iloc[-2]
            yest_2 = hist_df.iloc[-3] if len(hist_df) >= 3 else yest
            
            # 突破護城河因為是要克服今日的動能，所以保留使用 current_atr
            top_buffer = max(current_atr * 0.2, absolute_top * 0.002)
            breakout_line = absolute_top + top_buffer
            
            h2_info = {'val': absolute_top, 'buffer': top_buffer, 'idx': final_idx}
            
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
            
            is_scenario_2 = profit_margin_passed and has_pullback and is_yest_suppressed and is_today_breakout and is_valid_candle
            
            print("\n" + "=" * 55)
            print(f"📊 【情境 2 突破判定明細】: {stock_name} ({full_ticker})")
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
            
            print(f"🔹 [頸線與洗盤檢驗]")
            print(f"   ↳ 動態近高(初始頸線): {final_neckline:.2f} (基準 ATR: {final_atr:.2f})")
            if is_crowded:
                print(f"   ↳ ⚠️ 偵測密集前高，突破基準拉升至: {absolute_top:.2f}")
                
            print(f"   ↳ 突破門檻 (加計護城河): {breakout_line:.2f}")
            
            print(f"   ↳ 利潤空間檢驗 (>= 4%或1ATR): ", end="")
            if not profit_margin_passed:
                print(f"❌ 失敗 (上方前高 {failed_high_price:.2f} 距離太近，封死肉量)")
            else:
                print("✅ 通過")

            print(f"   ↳ 實質回檔洗盤檢驗: ", end="")
            if not has_pullback:
                # 這裡也要改成 final_idx
                if final_idx >= len(hist_df) - 2:
                    print("❌ 失敗 (高點離今天太近，根本無回檔)")
                else:
                    print("❌ 失敗 (沿均線碎步上漲，屬滾動創高雜訊，無實質洗盤)")
            else:
                reason = "✅ 通過 ("
                if touched_ma5: reason += "曾破5MA洗盤"
                elif deep_enough: reason += "回檔夠深>0.8ATR"
                elif long_enough: reason += "橫盤沉澱>=3天"
                reason += ")"
                print(reason)
            
            print(f"   ↳ 昨收壓制: {yest['Close']:.2f} <= {breakout_line:.2f} ➜ {'✅ 通過' if is_yest_suppressed else '❌ 失敗 (昨天已突破)'}")
            print(f"   ↳ 今收過高: {today['Close']:.2f} > {breakout_line:.2f} ➜ {'✅ 通過' if is_today_breakout else '❌ 失敗 (未實質突破)'}")
            
            if is_valid_candle:
                print(f"   ↳ 實體表態: {'紅 K' if is_red_candle else '跳空大漲 > 4%'} ➜ ✅ 通過")
            else:
                print(f"   ↳ 實體表態: 今收 {today['Close']:.2f} <= 今開 {today['Open']:.2f} 且未大漲 ➜ ❌ 失敗 (非實體紅K或強勢跳空)")
            
            print("-" * 55)
            if is_scenario_2:
                print(f"🔥 【最終判定】: 完全符合「情境 2：底部型態創高突破」！")
                print(f"💡 【型態亮點】: {combo_tag}")
            else:
                print(f"💤 【最終判定】: 尚未觸發情境 2。")
            print("=" * 55 + "\n")

            plot_diagnostic_chart(hist_df, full_ticker, stock_name, filtered_points, h2_info)
            
        except Exception as e:
            print(f"⚠️ 發生錯誤: {e}")

if __name__ == "__main__":
    run_visualizer()