# app.py
import os
import time
import math
from flask import Flask, jsonify, render_template_string
import ccxt
import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange
import openai
from telegram import Bot

# === CONFIG: set these as env vars ===
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")     # OpenAI API key
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")  # your chat id or channel id
EXCHANGE_ID = os.getenv("EXCHANGE_ID", "binance") # e.g. binance
SYMBOL = os.getenv("SYMBOL", "BTC/USDT")
TIMEFRAME = os.getenv("TIMEFRAME", "5m")   # candle timeframe for analysis
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "1000"))  # for position sizing
RISK_PCT = float(os.getenv("RISK_PCT", "0.01"))  # risk per trade, default 1%

openai.api_key = OPENAI_API_KEY
bot = Bot(token=TELEGRAM_BOT_TOKEN) if TELEGRAM_BOT_TOKEN else None

app = Flask(__name__)

# helper: fetch OHLCV via ccxt
def fetch_ohlcv(symbol=SYMBOL, timeframe=TIMEFRAME, limit=200):
    exchange = getattr(ccxt, EXCHANGE_ID)()
    bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(bars, columns=["ts","open","high","low","close","vol"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    return df

# ATR and basic indicators
def add_indicators(df):
    atr = AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14)
    df['atr'] = atr.average_true_range()
    df['ma50'] = df['close'].rolling(50).mean()
    df['ma200'] = df['close'].rolling(200).mean()
    return df

# Simple SMC heuristics
def smc_analysis(df):
    last = df.iloc[-1]
    close = last['close']
    look = df.iloc[-40:-1]
    swing_high = look['high'].max()
    swing_low = look['low'].min()

    last_candle = df.iloc[-1]
    sweep_up = last_candle['high'] > swing_high
    sweep_down = last_candle['low'] < swing_low

    ob = None
    for i in range(len(df)-5, len(df)-1):
        window = df.iloc[i:i+3]
        if window['close'].iloc[0] < window['open'].iloc[0] and window['close'].iloc[1] > window['open'].iloc[1] and window['close'].iloc[2] > window['open'].iloc[2]:
            ob = {
                'index': i,
                'type': 'bearish-ob',
                'price': window['open'].iloc[0]
            }
            break

    bias = "neutral"
    if close > df['ma50'].iloc[-1]:
        bias = "bullish"
    elif close < df['ma50'].iloc[-1]:
        bias = "bearish"

    return {
        "close": float(close),
        "swing_high": float(swing_high),
        "swing_low": float(swing_low),
        "sweep_up": bool(sweep_up),
        "sweep_down": bool(sweep_down),
        "order_block": ob,
        "bias": bias,
        "atr": float(df['atr'].iloc[-1])
    }

# Position sizing
def position_size(account_balance, risk_pct, entry, stop):
    risk_amount = account_balance * risk_pct
    if entry == stop:
        return 0
    qty = risk_amount / abs(entry - stop)
    return qty

# Build prompt for OpenAI
def build_openai_prompt(smc, df_tail):
    prompt = f"""
You are an experienced crypto market analyst. Given the following concise market facts, produce:
1) A clear trade suggestion (LONG/SHORT/NO TRADE) with entry, stop, and target levels.
2) Short reasoning referencing Smart Money Concepts (liquidity sweep, order block, structure).
3) Risk management: suggested position size (USD), and risk percent explanation.

Market facts:
- Symbol: {SYMBOL}
- Close: {smc['close']:.2f}
- Bias: {smc['bias']}
- ATR: {smc['atr']:.2f}
- Last swing high: {smc['swing_high']:.2f}
- Last swing low: {smc['swing_low']:.2f}
- Liquidity sweep up: {smc['sweep_up']}
- Liquidity sweep down: {smc['sweep_down']}
- Order block: {smc['order_block']}

Recent closes: {', '.join([f'{c:.2f}' for c in df_tail['close'].tolist()[-10:]])}

Constraints:
- Use ATR to determine a sensible stop loss distance (e.g., 1.0-2.5 * ATR).
- Use risk_pct={RISK_PCT} and account={ACCOUNT_BALANCE} for sizing.
- If market structure unclear, recommend NO TRADE.
Be concise and produce JSON with fields: decision, entry, stop, target, qty_usd, reasoning.
"""
    return prompt

def query_openai(prompt):
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role":"user", "content": prompt}],
        max_tokens=350,
        temperature=0.0
    )
    text = resp['choices'][0]['message']['content']
    return text

def format_signal_for_telegram(signal_text):
    header = f"📊 BTC Signal — {time.strftime('%Y-%m-%d %H:%M:%S')}
"
    return header + signal_text

@app.route("/")
def index():
    df = fetch_ohlcv()
    df = add_indicators(df)
    smc = smc_analysis(df)
    prompt = build_openai_prompt(smc, df)
    try:
        openai_text = query_openai(prompt)
    except Exception as e:
        openai_text = f"OpenAI error: {e}"

    entry = smc['close']
    if smc['bias'] == "bullish":
        stop_price = entry - 1.5 * smc['atr']
        target_price = entry + 3.0 * smc['atr']
        decision = "LONG"
    elif smc['bias'] == "bearish":
        stop_price = entry + 1.5 * smc['atr']
        target_price = entry - 3.0 * smc['atr']
        decision = "SHORT"
    else:
        decision = "NO TRADE"
        stop_price = None
        target_price = None

    if decision != "NO TRADE":
        qty = position_size(ACCOUNT_BALANCE, RISK_PCT, entry, stop_price)
        qty_usd = round(qty * entry, 2)
    else:
        qty_usd = 0.0

    signal = {
        "decision": decision,
        "entry": round(entry,2),
        "stop": round(stop_price,2) if stop_price else None,
        "target": round(target_price,2) if target_price else None,
        "qty_usd": qty_usd,
        "analysis": openai_text
    }

    msg = format_signal_for_telegram(openai_text + "\n\n" + str(signal))

    try:
        if bot and TELEGRAM_CHAT_ID:
            bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=msg)
    except Exception as e:
        print("Telegram send error:", e)

    html = """
    <html><body>
      <h2>BTC Signal</h2>
      <pre>{{signal}}</pre>
      <p>Refresh the page to generate a new analysis & send to Telegram.</p>
    </body></html>
    """
    return render_template_string(html, signal=signal)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
