#!/bin/zsh
# 開盤日單日全自動執行腳本 (由 macOS launchd 於週一至週五 08:30 觸發)

PROJECT_DIR="/Users/user/Desktop/Program Trading"
PYTHON_BIN="/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"
LOG_DIR="$PROJECT_DIR/logs"
TODAY_STR="$(date +%Y-%m-%d)"

mkdir -p "$LOG_DIR"
source "$HOME/.zshrc" 2>/dev/null

cd "$PROJECT_DIR" || exit 1

echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Launchd 啟動開盤日監控 ===" >> "$LOG_DIR/autoday_${TODAY_STR}.log"
exec /usr/bin/caffeinate -i "$PYTHON_BIN" main.py --auto-day >> "$LOG_DIR/autoday_${TODAY_STR}.log" 2>&1
