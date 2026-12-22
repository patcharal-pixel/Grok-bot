"""
Grok-style multi-agent trading bot — PAPER TRADING ONLY (Alpaca)

ทีม AI 6 ตัวทำงานต่อกันเป็นทอด:
  SCAN    -> หาหุ้นที่โมเมนตัมแรงจากรายชื่อที่กำหนด
  FUND    -> ให้คะแนนแนวโน้ม (ค่าเฉลี่ยเคลื่อนที่ + ความผันผวน)
  BOOK    -> ดูช่วงห่างราคาเสนอซื้อ/ขาย (spread) ว่าซื้อขายคล่องไหม
  SKEPTIC -> ค้าน: ตรวจกฎความเสี่ยง (+ ถาม Claude ได้ถ้าตั้ง ANTHROPIC_API_KEY)
  SIZER   -> คำนวณขนาดไม้ แล้วส่งคำสั่งซื้อ
  UNLOAD  -> ปิดสถานะเมื่อถึงเป้ากำไร / จุดตัดขาดทุน

วิธีใช้:
  pip install alpaca-py pandas anthropic
  export APCA_API_KEY_ID=...        # คีย์ของบัญชี Paper
  export APCA_API_SECRET_KEY=...
  export ANTHROPIC_API_KEY=...      # ไม่ใส่ก็ได้ SKEPTIC จะใช้กฎอย่างเดียว
  python bot.py           # รันวนตลอด (เซิร์ฟเวอร์)
  python bot.py --once    # รัน 1 รอบ (GitHub Actions)
"""
import os, time, json, datetime as dt

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

# ---------------- ตั้งค่า ----------------
WATCHLIST     = ["TSLA", "NVDA", "AAPL", "EWZ", "URNM", "GDX", "SMCI", "PLTR"]
MAX_POSITIONS = 3        # ถือพร้อมกันไม่เกินกี่ตัว
POSITION_PCT  = 0.10     # ใช้เงินกี่ % ของพอร์ตต่อไม้
TAKE_PROFIT   = 0.03     # +3% ขายทำกำไร
STOP_LOSS     = -0.02    # -2% ตัดขาดทุน
MIN_SCORE     = 55       # คะแนน FUND ขั้นต่ำ
MAX_SPREAD    = 0.002    # spread เกิน 0.2% ไม่เข้า
LOOP_SECONDS  = 60
LOG_FILE      = "bot_log.jsonl"   # ไว้ต่อเข้ากับหน้า Dashboard ภายหลัง

KEY, SECRET = os.environ["APCA_API_KEY_ID"], os.environ["APCA_API_SECRET_KEY"]
trade = TradingClient(KEY, SECRET, paper=True)          # ล็อกไว้ที่ paper เสมอ
data  = StockHistoricalDataClient(KEY, SECRET)

def say(agent, msg, **extra):
    row = {"t": dt.datetime.now().isoformat(timespec="seconds"), "agent": agent, "msg": msg, **extra}
    print(f"[{row['t']}] {agent:<8} {msg}")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def bars(symbols):
    req = StockBarsRequest(symbol_or_symbols=symbols,
                           timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                           start=dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=5),
                           feed=DataFeed.IEX)
    return data.get_stock_bars(req).df   # index: (symbol, timestamp)

# ---------------- AGENTS ----------------
def scan(df, held):
    best = None
    for s in WATCHLIST:
        if s in held or s not in df.index.get_level_values(0):
            continue
        c = df.loc[s]["close"]
        if len(c) < 40:
            continue
        mom = c.iloc[-1] / c.iloc[-20] - 1
        if best is None or mom > best["mom"]:
            best = {"symbol": s, "mom": mom, "close": c}
    if best:
        say("SCAN", f"เลือก {best['symbol']} โมเมนตัม {best['mom']:+.2%}")
    else:
        say("SCAN", "ไม่พบหุ้นที่เข้าเงื่อนไข")
    return best

def fund(c):
    c = c["close"]
    ma_fast, ma_slow = c.tail(10).mean(), c.tail(40).mean()
    vol = c.pct_change().tail(40).std()
    score = 50 + (ma_fast / ma_slow - 1) * 2000 - vol * 1000
    score = max(0, min(100, round(score)))
    c_ = {"score": score, "vol": vol}
    say("FUND", f"คะแนนแนวโน้ม {score}/100 (ความผันผวน {vol:.3%})")
    return c_

def book(symbol):
    q = data.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))[symbol]
    mid = (q.ask_price + q.bid_price) / 2 or 1
    spread = (q.ask_price - q.bid_price) / mid
    say("BOOK", f"bid {q.bid_price} / ask {q.ask_price} spread {spread:.3%}")
    return spread

def skeptic(cand, f, spread, n_held):
    reasons = []
    if n_held >= MAX_POSITIONS: reasons.append("ถือครบจำนวนแล้ว")
    if f["score"] < MIN_SCORE:  reasons.append(f"คะแนน {f['score']} ต่ำกว่า {MIN_SCORE}")
    if spread > MAX_SPREAD:     reasons.append("spread กว้างเกิน")
    if cand["mom"] <= 0:        reasons.append("โมเมนตัมไม่เป็นบวก")
    if not reasons and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            msg = anthropic.Anthropic().messages.create(
                model="claude-haiku-5-5", max_tokens=150,
                messages=[{"role": "user", "content":
                    f"You are a skeptical risk reviewer. Candidate long {cand['symbol']}: "
                    f"20-bar momentum {cand['mom']:+.2%}, trend score {f['score']}/100, "
                    f"volatility {f['vol']:.3%}, spread {spread:.3%}. "
                    "Reply exactly APPROVE or REJECT: <short reason>."}])
            text = msg.content[0].text.strip()
            say("SKEPTIC", f"Claude: {text}")
            if text.upper().startswith("REJECT"):
                reasons.append("Claude ค้าน")
        except Exception as e:
            say("SKEPTIC", f"เรียก Claude ไม่ได้ ใช้กฎอย่างเดียว ({e})")
    if reasons:
        say("SKEPTIC", "ไม่ผ่าน: " + ", ".join(reasons))
        return False
    say("SKEPTIC", "ผ่าน")
    return True

def sizer(symbol):
    equity = float(trade.get_account().equity)
    notional = round(equity * POSITION_PCT, 2)
    trade.submit_order(MarketOrderRequest(symbol=symbol, notional=notional,
                                          side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
    say("SIZER", f"ส่งคำสั่งซื้อ {symbol} มูลค่า ${notional}", action="buy", symbol=symbol, notional=notional)

def unload():
    for p in trade.get_all_positions():
        r = float(p.unrealized_plpc)
        if r >= TAKE_PROFIT or r <= STOP_LOSS:
            trade.close_position(p.symbol)
            say("UNLOAD", f"ปิด {p.symbol} {r:+.2%} (${float(p.unrealized_pl):+.2f})",
                action="sell", symbol=p.symbol, pnl=float(p.unrealized_pl))
        else:
            say("UNLOAD", f"ถือ {p.symbol} ต่อ {r:+.2%}")

# ---------------- LOOP ----------------
def cycle():
    unload()
    held = {p.symbol for p in trade.get_all_positions()}
    df = bars(WATCHLIST)
    cand = scan(df, held)
    if not cand:
        return
    f = fund(df.loc[cand["symbol"]])
    spread = book(cand["symbol"])
    if skeptic(cand, f, spread, len(held)):
        sizer(cand["symbol"])

if __name__ == "__main__":
    import sys
    if "--once" in sys.argv:          # โหมดสำหรับ GitHub Actions: ทำ 1 รอบแล้วจบ
        if trade.get_clock().is_open:
            cycle()
            a = trade.get_account()
            say("SYSTEM", f"จบรอบ equity ${float(a.equity):,.2f}")
        else:
            say("SYSTEM", "ตลาดปิด ข้ามรอบนี้")
        sys.exit(0)
    say("SYSTEM", f"เริ่มบอท (paper) equity ${float(trade.get_account().equity):,.2f}")
    while True:
        try:
            if trade.get_clock().is_open:
                cycle()
            else:
                say("SYSTEM", "ตลาดปิด รอ…")
        except Exception as e:
            say("SYSTEM", f"error: {e}")
        time.sleep(LOOP_SECONDS)
