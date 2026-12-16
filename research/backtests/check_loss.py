import pandas as pd

try:
    df = pd.read_csv("backtest_scenario4_report.csv")
except FileNotFoundError:
    print("找不到 backtest_scenario4_report.csv，請確認檔案位置。")
    exit()

df['進場日'] = pd.to_datetime(df['進場日'])
df['出場日'] = pd.to_datetime(df['出場日'])
df = df.sort_values(['Ticker', '進場日'])

clusters = []
current_cluster = []

# 叢集演算法：將「同一個盤整突破區」的交易綁定在一起
for _, row in df.iterrows():
    if not current_cluster:
        current_cluster.append(row)
    else:
        prev_row = current_cluster[-1]
        same_ticker = row['Ticker'] == prev_row['Ticker']
        
        # 定義 S4 的「同一區間」：因為母線最長是 30 天，如果 30 天內在同一檔股票再度觸發買進，
        # 在技術線型上極高機率是撞在同一個「壓力區/假突破區」
        time_gap = (row['進場日'] - prev_row['出場日']).days
        
        if same_ticker and time_gap <= 30:
            current_cluster.append(row)
        else:
            clusters.append(current_cluster)
            current_cluster = [row]

if current_cluster:
    clusters.append(current_cluster)

# 統計數據
first_trades = []
reentry_trades = []

for c in clusters:
    first_trades.append(c[0])
    if len(c) > 1:
        reentry_trades.extend(c[1:])

total_first = len(first_trades)
total_reentry = len(reentry_trades)

def calc_stats(trade_list, name):
    if not trade_list:
        return
    win_trades = [t for t in trade_list if t['淨報酬(%)'] > 0]
    loss_trades = [t for t in trade_list if t['淨報酬(%)'] <= 0]
    
    win_rate = len(win_trades) / len(trade_list) * 100
    avg_win = sum(t['淨報酬(%)'] for t in win_trades) / len(win_trades) if win_trades else 0
    avg_loss = sum(t['淨報酬(%)'] for t in loss_trades) / len(loss_trades) if loss_trades else 0
    payoff = abs(avg_win / avg_loss) if avg_loss != 0 else 0
    
    print(f"[{name}] 總筆數: {len(trade_list)} 筆 | 勝率: {win_rate:.2f}% | 賺賠比: {payoff:.2f} | 平均獲利: {avg_win:.2f}% | 平均虧損: {avg_loss:.2f}%")

print("\n=======================================================")
print(" 🔍 【S4 橫盤突破】重複進場 vs 首次點火 實戰數據對決")
print("=======================================================")
calc_stats(first_trades, "🥇 首次點火單 (First Breakout)")
print("-" * 55)
calc_stats(reentry_trades, "♻️ 重複進場單 (Re-entry Fakeouts)")
print("=======================================================\n")