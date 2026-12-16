#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
輕量 LINE Bot Webhook 伺服器（使用官方免費 reply_message，不消耗每月 200 則推播額度）
支援指令：
- /stats 或 勝率 / 報告：回覆簡易版實盤勝率與大盤對比報告
- /status 或 持倉：回覆目前持有中部位風控摘要
- /help 或 指令：回覆可用指令清單
"""

import os
import re
import json
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from linebot import LineBotApi, WebhookHandler
from linebot.exceptions import InvalidSignatureError
from linebot.models import MessageEvent, TextMessage, TextSendMessage, ImageSendMessage

from config import LINE_CHANNEL_ACCESS_TOKEN, LINE_CHANNEL_SECRET, STATIC_DIR
from core.risk_manager import generate_performance_stats, generate_portfolio_health_report
from core.notifier import upload_image_to_catbox, _truncate_line_text

_REQ_CTX = threading.local()


def run_line_webhook_server(port: int = 5000):
    if not LINE_CHANNEL_ACCESS_TOKEN or not LINE_CHANNEL_SECRET:
        print("❌ 請先設定 LINE_CHANNEL_ACCESS_TOKEN 與 LINE_CHANNEL_SECRET 環境變數。")
        return

    line_bot_api = LineBotApi(LINE_CHANNEL_ACCESS_TOKEN)
    handler = WebhookHandler(LINE_CHANNEL_SECRET)

    @handler.add(MessageEvent, message=TextMessage)
    def handle_text_message(event):
        raw_txt = event.message.text.strip()
        txt = raw_txt.lower()
        if txt in ("/stats", "stats", "勝率", "報告", "績效"):
            reply_txt = _truncate_line_text(generate_performance_stats(compact=True)) or "ℹ️ 尚無績效資料。"
            line_bot_api.reply_message(event.reply_token, TextSendMessage(text=reply_txt))
        elif txt in ("/status", "status", "持倉", "部位"):
            _, reply_txt = generate_portfolio_health_report()
            reply_txt = _truncate_line_text(reply_txt) or "ℹ️ 目前無任何持有中部位。"
            line_bot_api.reply_message(event.reply_token, TextSendMessage(text=reply_txt))
        elif txt.startswith("/ai ") or txt.startswith("診斷 ") or re.fullmatch(r"\d{4}(\.two?)?", txt):
            target = raw_txt.split(None, 1)[-1].strip() if " " in raw_txt else raw_txt
            from main import build_ai_diagnosis_result
            chart_path, ai_text, _ = build_ai_diagnosis_result(target, unique_chart=True)
            msgs = []
            if chart_path and os.path.exists(chart_path):
                host = getattr(_REQ_CTX, "host", "") or ""
                is_public_host = bool(host) and not any(h in host for h in ("localhost", "127.0.0.1", "0.0.0.0"))
                if is_public_host:
                    img_url = f"https://{host}/charts/{os.path.basename(chart_path)}"
                else:
                    img_url = upload_image_to_catbox(chart_path)
                if img_url:
                    msgs.append(ImageSendMessage(original_content_url=img_url, preview_image_url=img_url))
                else:
                    print("⚠️ [Webhook] 圖片上傳失敗，僅回覆文字分析")
            clean_ai = _truncate_line_text(ai_text) or "⚠️ AI 分析暫無輸出，請稍後再試。"
            msgs.append(TextSendMessage(text=clean_ai))
            line_bot_api.reply_message(event.reply_token, msgs)
        elif txt in ("/help", "help", "指令", "說明"):
            reply_txt = (
                "🤖 【量化系統免費查詢指令】\n"
                "• /stats (或 勝率 / 報告)：查看實盤勝率與 0050 對比\n"
                "• /status (或 持倉)：查看目前持有部位與防守線\n"
                "• /ai 2480 (或直接輸入 4 碼代號)：免費回傳 K 線診斷圖與 AI 分析\n"
                "• /help：顯示此指令說明\n"
                "*(使用 LINE reply_message，不消耗每月 200 則推播額度)*"
            )
            line_bot_api.reply_message(event.reply_token, TextSendMessage(text=reply_txt))

    class WebhookRequestHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8")
            signature = self.headers.get("X-Line-Signature", "")
            _REQ_CTX.host = self.headers.get("X-Forwarded-Host") or self.headers.get("Host") or ""
            try:
                handler.handle(body, signature)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"OK")
            except InvalidSignatureError:
                self.send_response(400)
                self.end_headers()
            except Exception as e:
                print(f"⚠️ Webhook 處理異常: {e}")
                self.send_response(500)
                self.end_headers()
            finally:
                _REQ_CTX.host = ""

        def do_GET(self):
            if self.path.startswith("/charts/"):
                fname = os.path.basename(self.path.split("?", 1)[0])
                fpath = os.path.join(STATIC_DIR, fname)
                if fname.endswith(".png") and os.path.exists(fpath):
                    try:
                        with open(fpath, "rb") as fp:
                            data = fp.read()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    except Exception:
                        pass
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok"}).encode("utf-8"))

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), WebhookRequestHandler)
    print(f"🌐 LINE Webhook 伺服器已啟動於 http://0.0.0.0:{port}/callback (免費 reply_message 模式)")
    print("💡 若要從手機 LINE 觸發，請另開終端機執行 ngrok http", port, "或 cloudflared tunnel --url http://localhost:" + str(port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 LINE Webhook 伺服器已安全關閉。")
        server.server_close()
