import pandas as pd
import sys

def run_analysis():
    # 讀取回測報表
    try:
        df = pd.read_csv("backtest_scenario1_report.csv")
    except FileNotFoundError:
        print("❌ 找不到 backtest_scenario1_report.csv 檔案，請確認是否與腳本在同一目錄。")
        sys.exit()

    print("\n" + "="*55)
    print(" 🕵️‍♂️ 【情境 1：回測數據深度驗屍報告】")
    print("="*55)

    # ---------------------------------------------------------
    # 1. 出場原因分佈：抓出拖垮勝率的元兇
    # ---------------------------------------------------------
    print("\n📊 1. 出場原因佔比分佈：")
    reason_counts = df['出場原因'].value_counts()
    reason_pcts = df['出場原因'].value_counts(normalize=True) * 100
    reason_df = pd.DataFrame({'次數': reason_counts, '佔比(%)': reason_pcts.round(1)})
    print(reason_df.to_string())

    # ---------------------------------------------------------
    # 2. 極端大賠單抓漏：檢查防護網的破洞 (淨報酬 < -8%)
    # ---------------------------------------------------------
    print("\n🚨 2. 極端大賠單 (淨報酬 < -8%)：")
    big_loss_df = df[df['淨報酬(%)'] <= -8].sort_values(by='淨報酬(%)')
    
    if not big_loss_df.empty:
        pct_of_total = (len(big_loss_df) / len(df)) * 100
        print(f"發現 {len(big_loss_df)} 筆極端虧損單，佔總交易 {pct_of_total:.1f}%。前 10 大慘案：")
        cols_to_show = ['Ticker', 'Name', '進場日', '出場日', '最高帳面', '淨報酬(%)', '出場原因']
        print(big_loss_df[cols_to_show].head(10).to_string(index=False))
    else:
        print("恭喜！沒有任何一筆交易虧損超過 8%，停損機制防禦完美。")

    # ---------------------------------------------------------
    # 3. 獲利回吐痛點分析：測試 7% 移停門檻是否太高
    # ---------------------------------------------------------
    print("\n💔 3. 獲利回吐痛點分析 (曾經帳面獲利，最後卻虧損出場)：")
    
    # 篩選出最終賠錢，但曾經賺錢的單
    loss_trades = df[df['淨報酬(%)'] <= 0]
    
    missed_3_to_5 = len(loss_trades[(loss_trades['最高帳面'] >= 3) & (loss_trades['最高帳面'] < 5)])
    missed_5_to_7 = len(loss_trades[(loss_trades['最高帳面'] >= 5) & (loss_trades['最高帳面'] < 7)])
    
    print(f"曾經獲利 3% ~ 5%，但最後抱到虧損的次數：{missed_3_to_5} 次")
    print(f"曾經獲利 5% ~ 7%，差一點啟動移停卻倒賠：{missed_5_to_7} 次")
    
    print("-" * 55)
    # 動態給出優化建議
    if missed_5_to_7 > (len(df) * 0.05):
        print("💡 建議：5%~7% 區間的獲利回吐比例偏高。市場波段可能偏短，")
        print("         可以考慮將移動停利啟動門檻從 7% 降到 5% 測試勝率變化。")
    elif len(big_loss_df) > (len(df) * 0.05):
        print("💡 建議：大賠單比例偏高，可能遇到太多跳空開低。")
        print("         需要檢查是否買到了剛爆發重大利空或營收衰退的地雷股。")
    else:
        print("💡 建議：目前的 7% 門檻設定合理，大賠單也控制得當，模型健康度高。")
    print("="*55 + "\n")

if __name__ == "__main__":
    run_analysis()