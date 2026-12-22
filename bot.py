"""
Grok-style multi-agent trading bot v2 — PAPER TRADING ONLY (Alpaca)

ทีม AI 6 ตัว:
  SCAN    -> ดึงหุ้นที่ซื้อขายมากที่สุดของวันจาก Alpaca แล้วคัดตัวไม่เข้าเกณฑ์ออก
  FUND    -> ให้คะแนนแนวโน้มจากกราฟรายวัน (ต้องอยู่เหนือเส้น 200 วัน)
  BOOK    -> เช็กสภาพคล่อง (spread)
  SKEPTIC -> ด่านความเสี่ยง: กฎในโค้ด + (ถ้ามี ANTHROPIC_API_KEY) ถาม Claude
  SIZER   -> คำนวณขนาดไม้ให้เสี่ยง 1% ของพอร์ต แล้วส่งคำสั่งแบบ bracket
             (ตั้ง stop-loss และ take-profit ไว้ที่ Alpaca เลย ทำงานแม้บอทหลับ)
  UNLOAD  -> ติดตามสถานะ เลื่อน stop มาที่ทุนเมื่อกำไรถึง 2R บันทึกไม้ที่ปิดแล้ว

ทุกรอบจะเขียน state.json ให้หน้า Dashboard (index.html) อ่าน

รัน:
  python bot.py --once    # 1 รอบ (GitHub Actions)
  python bot.py           # วนทุก 60 วินาที (เซิร์ฟเวอร์)
"""
import os, sys, json, math, time, datetime as dt

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (MarketOrderRequest, TakeProfitRequest, StopLossRequest,
                                     GetOrdersRequest, ReplaceOrderRequest)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, QueryOrderStatus, OrderType
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest, MostActivesRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# ---------------- ตั้งค่า ----------------
RISK_PCT       = 0.01   # เสี่ยงไม่เกิน 1% ของพอร์ตต่อไม้ (Van Tharp)
MAX_POS_PCT    = 0.20   # ถือตัวเดียวไม่เกิน 20% ของพอร์ต
MAX_POSITIONS  = 3
ATR_MULT       = 2.0    # stop = ราคาเข้า - 2 x ATR
MAX_STOP_PCT   = 0.08   # stop ห่างไม่เกิน 8% (Minervini / O'Neil)
REWARD_RISK    = 3.0    # เป้ากำไร = 3 เท่าของความเสี่ยง
BREAKEVEN_R    = 2.0    # กำไรถึง 2R เลื่อน stop มาที่ทุน
MIN_PRICE      = 10.0
MAX_SPREAD     = 0.002
MIN_SCORE      = 55
SCAN_TOP       = 40
TRY_PER_RUN    = 3      # ลองเข้าได้สูงสุดกี่ตัวต่อรอบ
FALLBACK       = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV"]  # ใช้เมื่อดึง Most Actives ไม่ได้
LEVERAGED      = ["2X", "3X", "ULTRA", "BULL", "BEAR", "LEVERAGED", "INVERSE", "-1X", "DAILY TARGET", "VOLATILITY"]
STATE_FILE     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state.json")
CLAUDE_MODEL   = "claude-haiku-5-5"

SKEPTIC_PROMPT = """You are SKEPTIC, the risk gatekeeper of a trading bot.
Your job is to protect capital, not to find trades. You do not predict prices. When in doubt, REJECT.

Reject if ANY rule is broken:
1. Trend: long only if price > 200-day moving average.
2. Never add to a losing position. No re-entry in a symbol that hit its stop today.
3. Risk per trade <= 1% of equity (shares x distance to stop).
4. Stop is set before entry, <= 8% below entry, and never moved further away.
5. Reward-to-risk to target >= 3:1.
6. No entry if earnings are within 2 trading days, or within 30 min of CPI / FOMC / jobs reports.
   If earnings date is "unknown", allow HALF size only.
7. Last 3 closed trades all losses, or drawdown from peak > 5% -> HALF size at most.
   Drawdown > 10% -> reject everything.
8. Spread <= 0.2%. Max 3 open positions.
If data for rules 1, 3, 4 or 5 is missing, REJECT. Never invent data you were not given.

Input: {data}

Reply with exactly one line:
APPROVE: <reason, max 15 words>
APPROVE_HALF: <reason>
REJECT: <rule number> <reason>"""

KEY, SECRET = os.environ["APCA_API_KEY_ID"], os.environ["APCA_API_SECRET_KEY"]
trade = TradingClient(KEY, SECRET, paper=True)          # ล็อกไว้ที่ paper เสมอ
data = StockHistoricalDataClient(KEY, SECRET)
screener = ScreenerClient(KEY, SECRET)

now = lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
RUN = []   # บันทึกของรอบนี้

def say(agent, msg, kind=""):
    RUN.append({"t": now(), "agent": agent, "msg": msg, "kind": kind})
    print(f"[{RUN[-1]['t']}] {agent:<8} {msg}")

def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def save_state(s):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, separators=(",", ":"))

# ---------------- AGENTS ----------------
def scan(held):
    try:
        ma = screener.get_most_actives(MostActivesRequest(top=SCAN_TOP))
        syms = [a.symbol for a in ma.most_actives]
        src = "Most Actives"
    except Exception as e:
        syms, src = list(FALLBACK), f"รายชื่อสำรอง ({e.__class__.__name__})"
    ok = []
    for s in syms:
        if s in held or not s.isalpha():
            continue
        try:
            a = trade.get_asset(s)
        except Exception:
            continue
        name = (a.name or "").upper()
        if not a.tradable or "OTC" in str(a.exchange) or any(w in name for w in LEVERAGED):
            continue
        ok.append(s)
    say("SCAN", f"ดึงจาก {src} {len(syms)} ตัว ผ่านเกณฑ์เบื้องต้น {len(ok)} ตัว")
    return ok

def fund(symbols):
    if not symbols:
        return []
    req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Day,
                           start=dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=330),
                           feed=DataFeed.IEX)
    df = data.get_stock_bars(req).df
    out = []
    for s in symbols:
        if s not in df.index.get_level_values(0):
            continue
        d = df.loc[s]
        if len(d) < 210:
            continue
        c, h, l = d["close"], d["high"], d["low"]
        prev = c.shift(1)
        tr = (h - l).combine((h - prev).abs(), max).combine((l - prev).abs(), max)
        atr = float(tr.tail(14).mean())
        close, sma50, sma200 = float(c.iloc[-1]), float(c.tail(50).mean()), float(c.tail(200).mean())
        ret20 = close / float(c.iloc[-21]) - 1
        atr_pct = atr / close * 100
        heat = [round((float(c.iloc[i]) / float(c.iloc[i - 1]) - 1) * 100, 2) for i in range(-12, 0)]
        if close < MIN_PRICE:
            continue
        score = 0
        if close > sma200:
            score = 50 + max(-30, min(30, ret20 * 300)) + (10 if close > sma50 else -10) \
                    + (5 if sma50 > sma200 else -5) - max(0, atr_pct - 4) * 3
        out.append({"symbol": s, "price": round(close, 2), "sma50": round(sma50, 2), "sma200": round(sma200, 2),
                    "ret20": round(ret20 * 100, 2), "atr": round(atr, 3), "atr_pct": round(atr_pct, 2),
                    "score": int(round(score)), "heat": heat, "status": ""})
    out.sort(key=lambda x: -x["score"])
    top = ", ".join(f"{x['symbol']} {x['score']}" for x in out[:5])
    say("FUND", f"ให้คะแนน {len(out)} ตัว สูงสุด: {top or '-'}")
    return out

def book(symbol):
    q = data.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))[symbol]
    mid = (q.ask_price + q.bid_price) / 2 or 1
    spread = (q.ask_price - q.bid_price) / mid if q.bid_price else 1
    say("BOOK", f"{symbol} bid {q.bid_price} / ask {q.ask_price} spread {spread:.3%}")
    return spread, float(q.ask_price or mid)

def plan(c, ask, equity):
    entry = ask
    stop = max(entry - ATR_MULT * c["atr"], entry * (1 - MAX_STOP_PCT))
    risk_sh = entry - stop
    return {"entry": round(entry, 2), "stop": round(stop, 2),
            "target": round(entry + REWARD_RISK * risk_sh, 2),
            "risk_per_share": round(risk_sh, 2), "risk_dollars_at_1pct": round(equity * RISK_PCT, 2)}

def skeptic(c, spread, p, ctx):
    """คืนค่า 1 = เข้าเต็ม, 0.5 = ครึ่งไม้, 0 = ไม่เข้า"""
    rej = []
    if ctx["drawdown_pct"] > 10:       rej.append("8: drawdown เกิน 10%")
    if ctx["open_positions"] >= MAX_POSITIONS: rej.append("8: ถือครบแล้ว")
    if spread > MAX_SPREAD:            rej.append("8: spread กว้างเกิน")
    if c["price"] <= c["sma200"]:      rej.append("1: ต่ำกว่าเส้น 200 วัน")
    if c["score"] < MIN_SCORE:         rej.append(f"คะแนน {c['score']} ต่ำกว่า {MIN_SCORE}")
    if c["symbol"] in ctx["stopped_today"]: rej.append("2: เพิ่งโดน stop วันนี้")
    if rej:
        say("SKEPTIC", f"{c['symbol']} ไม่ผ่าน: " + ", ".join(rej), "dn")
        return 0
    factor = 0.5 if (ctx["drawdown_pct"] > 5 or ctx["losing_streak"] >= 3) else 1
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            payload = {"symbol": c["symbol"], "side": "long", "price": c["price"], "sma200": c["sma200"],
                       "sma50": c["sma50"], "return_20d_pct": c["ret20"], "atr_pct": c["atr_pct"],
                       "spread_pct": round(spread * 100, 3), **p, "earnings_date": "unknown",
                       "equity": ctx["equity"], "drawdown_from_peak_pct": ctx["drawdown_pct"],
                       "last_3_trades_pnl": ctx["last3"], "open_positions": ctx["open_positions"]}
            msg = anthropic.Anthropic().messages.create(
                model=CLAUDE_MODEL, max_tokens=120,
                messages=[{"role": "user", "content": SKEPTIC_PROMPT.replace("{data}", json.dumps(payload))}])
            text = msg.content[0].text.strip().splitlines()[0]
            say("SKEPTIC", f"Claude: {text}")
            up = text.upper()
            if up.startswith("REJECT"):
                return 0
            if up.startswith("APPROVE_HALF"):
                factor = min(factor, 0.5)
        except Exception as e:
            say("SKEPTIC", f"เรียก Claude ไม่ได้ ใช้กฎในโค้ดอย่างเดียว ({e.__class__.__name__})")
    say("SKEPTIC", f"{c['symbol']} ผ่าน" + (" แต่ให้ครึ่งไม้" if factor < 1 else ""), "up")
    return factor

def sizer(c, p, factor, acct, meta):
    equity, bp = float(acct.equity), float(acct.buying_power)
    risk_dollars = equity * RISK_PCT * factor
    qty = math.floor(risk_dollars / max(p["risk_per_share"], 0.01))
    qty = min(qty, math.floor(equity * MAX_POS_PCT / p["entry"]), math.floor(bp * 0.95 / p["entry"]))
    if qty < 1:
        say("SIZER", f"{c['symbol']} ขนาดไม้ไม่ถึง 1 หุ้น ข้าม")
        return False
    trade.submit_order(MarketOrderRequest(
        symbol=c["symbol"], qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC,
        order_class=OrderClass.BRACKET,
        take_profit=TakeProfitRequest(limit_price=p["target"]),
        stop_loss=StopLossRequest(stop_price=p["stop"])))
    meta[c["symbol"]] = {"entry": p["entry"], "stop": p["stop"], "target": p["target"], "qty": qty,
                         "opened": now(), "last": p["entry"], "be": False}
    say("SIZER", f"ซื้อ {c['symbol']} {qty} หุ้น ~${qty * p['entry']:,.0f} stop {p['stop']} เป้า {p['target']} "
                 f"(เสี่ยง ${qty * p['risk_per_share']:,.0f})", "up")
    return True

def exit_price(sym, fallback):
    try:
        orders = trade.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[sym], limit=20, nested=False))
        sells = [o for o in orders if o.side == OrderSide.SELL and o.filled_at and o.filled_avg_price]
        if sells:
            sells.sort(key=lambda o: o.filled_at, reverse=True)
            return float(sells[0].filled_avg_price)
    except Exception:
        pass
    return fallback

def unload(state, positions):
    meta = state.setdefault("meta", {})
    trades = state.setdefault("trades", [])
    cur = {p.symbol: p for p in positions}
    today = dt.date.today().isoformat()
    for sym in list(meta):
        if sym not in cur:
            m = meta.pop(sym)
            px = exit_price(sym, m["last"])
            pnl = (px - m["entry"]) * m["qty"]
            trades.append({"t": now(), "symbol": sym, "entry": m["entry"], "exit": round(px, 2),
                           "qty": m["qty"], "pnl": round(pnl, 2)})
            if pnl < 0:
                state.setdefault("stopped", {})[sym] = today
            say("UNLOAD", f"{sym} ปิดแล้วที่ {px:.2f} ({'+' if pnl >= 0 else ''}${pnl:,.2f})", "up" if pnl >= 0 else "dn")
    for sym, p in cur.items():
        price, entry = float(p.current_price), float(p.avg_entry_price)
        m = meta.setdefault(sym, {"entry": entry, "stop": round(entry * (1 - MAX_STOP_PCT), 2),
                                  "target": round(entry * 1.2, 2), "qty": int(float(p.qty)),
                                  "opened": now(), "last": price, "be": False})
        m["last"] = price
        risk = max(m["entry"] - m["stop"], 0.01)
        r = (price - m["entry"]) / risk
        if r >= BREAKEVEN_R and not m.get("be"):
            try:
                legs = trade.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym], nested=False))
                for o in legs:
                    if o.side == OrderSide.SELL and o.type == OrderType.STOP:
                        trade.replace_order_by_id(o.id, ReplaceOrderRequest(stop_price=round(m["entry"], 2)))
                        m["stop"], m["be"] = round(m["entry"], 2), True
                        say("UNLOAD", f"{sym} กำไร {r:.1f}R เลื่อน stop มาที่ทุน {m['entry']}", "up")
            except Exception as e:
                say("UNLOAD", f"{sym} เลื่อน stop ไม่สำเร็จ ({e.__class__.__name__})", "dn")
        else:
            say("UNLOAD", f"ถือ {sym} ต่อ {float(p.unrealized_plpc):+.2%} ({r:+.1f}R)")
    trades[:] = trades[-200:]

# ---------------- ROUND ----------------
def run_once():
    state = load_state()
    clock = trade.get_clock()
    acct = trade.get_account()
    equity = float(acct.equity)
    state.setdefault("start_equity", equity)
    state["peak"] = max(state.get("peak", equity), equity)
    state["market_open"] = bool(clock.is_open)

    if clock.is_open:
        positions = trade.get_all_positions()
        unload(state, positions)
        positions = trade.get_all_positions()
        held = {p.symbol for p in positions} | set(state.get("meta", {}))
        if len(held) < MAX_POSITIONS:
            cands = fund(scan(held))
            trades = state.get("trades", [])
            today = dt.date.today().isoformat()
            ctx = {"equity": round(equity, 2),
                   "drawdown_pct": round((1 - equity / state["peak"]) * 100, 2),
                   "losing_streak": sum(1 for t in trades[-3:] if t["pnl"] < 0) if len(trades) >= 3 else 0,
                   "last3": [t["pnl"] for t in trades[-3:]],
                   "open_positions": len(held),
                   "stopped_today": [s for s, d in state.get("stopped", {}).items() if d == today]}
            tried = 0
            for c in cands:
                if tried >= TRY_PER_RUN or ctx["open_positions"] >= MAX_POSITIONS:
                    break
                if c["score"] < MIN_SCORE:
                    c["status"] = "คะแนนต่ำ"
                    continue
                tried += 1
                spread, ask = book(c["symbol"])
                p = plan(c, ask, equity)
                f = skeptic(c, spread, p, ctx)
                if f and sizer(c, p, f, acct, state.setdefault("meta", {})):
                    c["status"] = "ซื้อแล้ว"
                    ctx["open_positions"] += 1
                    acct = trade.get_account()
                else:
                    c["status"] = "ไม่ผ่าน"
            state["universe"] = cands[:15]
        else:
            say("SCAN", f"ถือครบ {MAX_POSITIONS} ตัวแล้ว ไม่หาหุ้นเพิ่ม")
        acct = trade.get_account()
        equity = float(acct.equity)
        hist = state.setdefault("equity_hist", [])
        hist.append([now(), round(equity, 2)])
        state["equity_hist"] = hist[-3000:]
    else:
        say("SYSTEM", "ตลาดปิด ข้ามรอบนี้")

    positions = trade.get_all_positions()
    meta = state.get("meta", {})
    state["positions"] = [{"symbol": p.symbol, "qty": float(p.qty), "entry": round(float(p.avg_entry_price), 2),
                           "price": round(float(p.current_price), 2), "pnl": round(float(p.unrealized_pl), 2),
                           "pnl_pct": round(float(p.unrealized_plpc) * 100, 2),
                           "stop": meta.get(p.symbol, {}).get("stop"), "target": meta.get(p.symbol, {}).get("target")}
                          for p in positions]
    state.update({"updated": now(), "equity": round(equity, 2), "cash": round(float(acct.cash), 2),
                  "next_open": clock.next_open.isoformat() if clock.next_open else None})
    state["run"] = RUN
    state["log"] = (list(reversed(RUN)) + state.get("log", []))[:200]
    save_state(state)
    say("SYSTEM", f"จบรอบ equity ${equity:,.2f}")

if __name__ == "__main__":
    if "--once" in sys.argv:
        run_once()
        sys.exit(0)
    while True:
        try:
            RUN.clear()
            run_once()
        except Exception as e:
            print("error:", e)
        time.sleep(60)
