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

def plot_diagnostic_chart(df, full_ticker, stock_name, box_info):
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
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
    ax1.plot(df['x_idx'], df['MA20'], label='20MA', color='#800080')
                
    if box_info:
        start_idx = box_info['start_idx']
        end_idx = box_info['end_idx'] 
        m_high = box_info['master_high']
        m_low = box_info['master_low']
        tol_h = box_info['tol_high']
        tol_l = box_info['tol_low']
        breakout_req = box_info['breakout_req']
        days = box_info['days']
        
        ax1.fill_between(df['x_idx'].iloc[start_idx:end_idx], m_low, m_high, color='gold', alpha=0.3, label=f'基準區間 ({days}天)')
        
        ax1.hlines(m_high, xmin=start_idx, xmax=len(df), color='magenta', linestyle='-', linewidth=2, label='基準高點(壓)')
        ax1.hlines(tol_h, xmin=start_idx, xmax=len(df), color='magenta', linestyle=':', linewidth=1, alpha=0.5, label='上容錯邊緣(0.5%)')
        
        ax1.hlines(breakout_req, xmin=start_idx, xmax=len(df), color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='+1% 突破門檻')
        
        ax1.hlines(m_low, xmin=start_idx, xmax=len(df), color='darkgreen', linestyle='-', linewidth=2, label='基準低點(撐)')
        ax1.hlines(tol_l, xmin=start_idx, xmax=len(df), color='darkgreen', linestyle=':', linewidth=1, alpha=0.5, label='下容錯邊緣(0.5%)')
        
        ax1.text(len(df)-1, breakout_req, f" 突破門檻: {breakout_req:.2f}", fontsize=11, color='red', va='bottom', ha='right', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
        ax1.text(len(df)-1, m_low, f" 停損底線: {m_low:.2f}", fontsize=11, color='darkgreen', va='top', ha='right', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    ax1.legend(loc='upper left', ncol=6, fontsize=9)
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
    
    plt.title(f"{stock_name} ({full_ticker}) - 母子線洗盤容錯診斷", fontsize=14, fontweight='bold')
    plt.show()

def run_visualizer():
    stock_list = fetch_all_market_tickers()
    if not stock_list: return
    
    while True:
        target = input("\n請輸入股票代號或名稱 (輸入 q 離開): ").strip()
        if target.lower() == 'q': break
        
        full_ticker, stock_name = resolve_user_input(target, stock_list)
        if not full_ticker:
            print("❌ 找不到該股票。")
            continue
            
        print(f"\n📊 正在抓取 {stock_name} ({full_ticker})...")
        
        try:
            stock = yf.Ticker(full_ticker)
            hist = stock.history(period="90d")
            if len(hist) < 15: continue
            hist = hist.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
            hist['x_idx'] = range(len(hist))
            
            found_box = None
            
            for i in range(min(len(hist)-1, 30), 3, -1):
                master = hist.iloc[-i]
                m_h, m_l = float(master['High']), float(master['Low'])
                
                if (m_h - m_l) / m_l > 0.07:
                    continue
                    
                tol_h = m_h * 1.005
                tol_l = m_l * 0.995
                breakout_target = m_h * 1.01 
                    
                valid_inside = True
                yellow_card = False
                survived_fakeouts = 0
                
                for j in range(i-1, 1, -1):
                    child = hist.iloc[-j]
                    c_o, c_c = float(child['Open']), float(child['Close'])
                    c_h, c_l = float(child['High']), float(child['Low'])
                    
                    c_body_h = max(c_o, c_c)
                    c_body_l = min(c_o, c_c)
                    
                    # 1. 絕對死刑線 (防破壞：上下 4% 直接出局)
                    if c_h > m_h * 1.04 or c_l < m_l * 0.96:
                        valid_inside = False
                        break
                        
                    # 2. 判定實體出界與黃牌容錯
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
                    
                today = hist.iloc[-1]
                t_o, t_c, t_h, t_l = float(today['Open']), float(today['Close']), float(today['High']), float(today['Low'])
                
                yesterday = hist.iloc[-2]
                y_c = float(yesterday['Close'])
                
                # 🔥 防追高核心邏輯：昨天是否已經 > 1%？
                chasing_high = (y_c >= breakout_target)
                
                found_box = {
                    'master_high': m_h,
                    'master_low': m_l,
                    'tol_high': tol_h,
                    'tol_low': tol_l,
                    'breakout_req': breakout_target,
                    'days': i - 1,
                    'start_idx': int(master['x_idx']),
                    'end_idx': int(today['x_idx']),
                    't_c': t_c,
                    'is_breakout': (t_c >= breakout_target) and not chasing_high,
                    'chasing_high': chasing_high,
                    'survived_fakeouts': survived_fakeouts,
                    'yellow_card_active': yellow_card
                }
                break 
                
            print("\n" + "=" * 55)
            print(f"📊 【Master Candle 1日容錯策略】: {stock_name} ({full_ticker})")
            print("-" * 55)
            
            if found_box:
                print(f"🔹 [橫盤區間成立 (反向抓取最大基底)]")
                print(f"   ↳ 盤整天數: {found_box['days']} 天")
                print(f"   ↳ 基準高低點: {found_box['master_high']:.2f} ~ {found_box['master_low']:.2f}")
                print(f"   ↳ 實體容錯區: {found_box['tol_high']:.2f} ~ {found_box['tol_low']:.2f} (±0.5%)")
                if found_box['survived_fakeouts'] > 0:
                    print(f"   ↳ 🛡️ 歷史洗盤: 成功撐過 {found_box['survived_fakeouts']} 次「1日出界洗盤 (破底翻/誘多)」")
                print("-" * 55)
                
                print(f"🔹 [今日狀態檢驗]")
                print(f"   ↳ 今日收盤: {found_box['t_c']:.2f}")
                
                if found_box['chasing_high'] and found_box['t_c'] >= found_box['breakout_req']:
                    print(f"   ↳ 🚫 昨日已發動！昨日收盤已達 1% 門檻，今日為第二天追高點，不予採納！")
                elif found_box['is_breakout']:
                    print(f"   ↳ 🔥 突破成功！今日強勢越過 1% 門檻 ({found_box['breakout_req']:.2f})，絕佳起漲點！")
                elif found_box['yellow_card_active']:
                    print(f"   ↳ ⚠️ 洗盤警告 (黃牌)：今日實體已出界，明日必須拉回容錯區間內！")
                else:
                    print(f"   ↳ 💤 蓄力盤整中 (收盤乖乖待在容錯區間內)")
            else:
                print(f"❌ 近期無符合條件的壓縮區間 (可能超出 7% 震幅，或連續出界導致破局)。")
            print("=" * 55 + "\n")

            plot_diagnostic_chart(hist, full_ticker, stock_name, found_box)
            
        except Exception as e:
            print(f"⚠️ 錯誤: {e}")

if __name__ == "__main__":
    run_visualizer()