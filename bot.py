"""
Grok-style multi-agent trading bot v3 — PAPER TRADING ONLY (Alpaca)
กฎแบบ D จาก Backtest: ถือได้ 8 ตัว, กรองตลาดด้วย SPY > เส้น 200 วัน, trailing stop 3×ATR

ทีม AI 6 ตัว:
  SCAN    -> คัดจากรายชื่อหุ้นชุดเดียวกับที่ Backtest (หรือ Most Actives ถ้าเปิด USE_MOST_ACTIVES)
  FUND    -> ให้คะแนนแนวโน้มจากกราฟรายวัน (ต้องอยู่เหนือเส้น 200 วัน)
  BOOK    -> เช็กสภาพคล่อง (spread)
  SKEPTIC -> ด่านความเสี่ยง: กฎในโค้ด + (ถ้ามี ANTHROPIC_API_KEY) ถาม Claude
  SIZER   -> คำนวณขนาดไม้ให้เสี่ยง 1% ของพอร์ต แล้วส่งคำสั่งซื้อพร้อม stop-loss ที่ Alpaca
  UNLOAD  -> ขยับ trailing stop ขึ้นตามราคา (สูงสุดตั้งแต่ซื้อ - 3×ATR) บันทึกไม้ที่ปิดแล้ว

ทุกรอบจะเขียน state.json ให้หน้า Dashboard (index.html) อ่าน

รัน:
  python bot.py --once    # 1 รอบ (GitHub Actions)
  python bot.py           # วนทุก 60 วินาที (เซิร์ฟเวอร์)
"""
import os, sys, json, math, time, datetime as dt

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (MarketOrderRequest, TakeProfitRequest, StopLossRequest,
                                     GetOrdersRequest, ReplaceOrderRequest, StopOrderRequest)
import pandas as pd
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, QueryOrderStatus, OrderType
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest, MostActivesRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# ---------------- ตั้งค่า ----------------
RISK_PCT       = 0.01   # เสี่ยงไม่เกิน 1% ของพอร์ตต่อไม้ (Van Tharp)
MAX_POS_PCT    = 0.20   # ถือตัวเดียวไม่เกิน 20% ของพอร์ต
MAX_POSITIONS  = 8      # แบบ D
ATR_MULT       = 2.0    # stop = ราคาเข้า - 2 x ATR
MAX_STOP_PCT   = 0.08   # stop ห่างไม่เกิน 8% (Minervini / O'Neil)
REWARD_RISK    = 3.0    # เป้ากำไร = 3 เท่าของความเสี่ยง
BREAKEVEN_R    = 2.0    # ใช้เฉพาะ EXIT_MODE = "target"
EXIT_MODE      = "trail" # "trail" = trailing stop (แบบ D), "target" = เป้า 3R แบบเดิม
TRAIL_ATR      = 3.0
USE_REGIME     = True   # ซื้อเฉพาะตอน SPY อยู่เหนือเส้น 200 วัน
DD_LIMIT       = 10.0   # พอร์ตลงเกินนี้ พักซื้อ
DD_PAUSE_DAYS  = 14     # พักกี่วัน (ปฏิทิน ≈ 10 วันทำการ) แล้วเริ่มนับจุดสูงสุดใหม่
USE_MOST_ACTIVES = False
UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD", "NFLX",
            "JPM", "V", "MA", "BAC", "WMT", "COST", "HD", "UNH", "LLY", "JNJ",
            "XOM", "CVX", "PG", "KO", "PEP", "DIS", "INTC", "CSCO", "ORCL", "CRM",
            "ADBE", "QCOM", "TXN", "MU", "PLTR", "UBER", "SHOP", "COIN", "SMCI", "BA",
            "CAT", "GE", "F", "GM", "T", "VZ", "PFE", "MRK", "NKE", "SBUX",
            "SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "GLD", "TLT"]
MIN_PRICE      = 10.0
MAX_SPREAD     = 0.01    # 1% เพราะราคาเสนอซื้อขายจาก IEX (บัญชีฟรี) มักห่างผิดปกติ; ถ้าใช้ข้อมูล SIP ลดเหลือ 0.002 ได้
MIN_SCORE      = 55
SCAN_TOP       = 40
TRY_PER_RUN    = 3      # ลองเข้าได้สูงสุดกี่ตัวต่อรอบ
FALLBACK       = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV"]  # ใช้เมื่อดึง Most Actives ไม่ได้
LEVERAGED      = ["2X", "3X", "ULTRA", "BULL", "BEAR", "LEVERAGED", "INVERSE", "-1X", "DAILY TARGET", "VOLATILITY"]
STATE_FILE     = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("BOT_STATE", "state.json"))
# บัญชี A = กฎล้วน (BOT_USE_CLAUDE=0), บัญชี B = กฎ + Claude เป็นด่าน SKEPTIC (BOT_USE_CLAUDE=1)
# ด่าน SKEPTIC ใช้ AI ตัวไหน: ถ้ามี ANTHROPIC_API_KEY ใช้ Claude, ถ้าไม่มีแต่มี GEMINI_API_KEY ใช้ Gemini
LLM_ON         = os.environ.get("BOT_USE_CLAUDE", "1") == "1"
LLM            = ("claude" if os.environ.get("ANTHROPIC_API_KEY") else
                  "gemini" if os.environ.get("GEMINI_API_KEY") else None) if LLM_ON else None
LLM            = os.environ.get("BOT_LLM", LLM) if LLM_ON else None   # บังคับเลือกได้ด้วย BOT_LLM=claude/gemini
USE_CLAUDE     = LLM is not None
GEMINI_MODEL   = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite"
BOT_LABEL      = os.environ.get("BOT_LABEL", "")
if LLM == "gemini" and "Claude" in BOT_LABEL:
    BOT_LABEL = BOT_LABEL.replace("Claude", "Gemini")
CLAUDE_MODEL   = "claude-haiku-5-5"

SKEPTIC_PROMPT = """You are SKEPTIC, the risk gatekeeper of a trading bot.
Your job is to protect capital, not to find trades. You do not predict prices.
Position size is decided by the bot's own rules; you only decide whether this entry is allowed.

REJECT if ANY rule is broken:
1. Trend: long only if price > 200-day moving average.
2. Risk per trade <= 1% of equity (shares x distance to stop).
3. Stop is set before entry and is <= 8% below entry.
4. The data looks inconsistent or implausible (for example price far from its moving averages for no reason, or a negative or zero value).
Do not reject because of information you were not given (such as earnings dates or news). Never invent data.

Input: {data}

Reply with exactly one line:
APPROVE: <reason, max 15 words>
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
    if not USE_MOST_ACTIVES:
        ok = [s for s in UNIVERSE if s not in held]
        say("SCAN", f"รายชื่อชุด Backtest {len(UNIVERSE)} ตัว ว่างให้พิจารณา {len(ok)} ตัว")
        return ok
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

def daily_bars(symbols, days=330):
    req = StockBarsRequest(symbol_or_symbols=list(symbols), timeframe=TimeFrame.Day,
                           start=dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days), feed=DataFeed.IEX)
    return data.get_stock_bars(req).df

def regime_ok():
    d = daily_bars(["SPY"]).loc["SPY"]["close"]
    ok = len(d) >= 200 and float(d.iloc[-1]) > float(d.tail(200).mean())
    say("FUND", f"สภาพตลาด: SPY {float(d.iloc[-1]):.2f} {'เหนือ' if ok else 'ต่ำกว่า'}เส้น 200 วัน {float(d.tail(200).mean()):.2f}",
        "up" if ok else "dn")
    return ok

def fund(symbols, quiet=False):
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
    if not quiet:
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

def ask_gemini(prompt):
    import requests
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                      headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"},
                      json={"contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0, "maxOutputTokens": 1024}}, timeout=30)
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    lines = [l for l in text.splitlines() if l.strip().upper().startswith(("APPROVE", "REJECT"))]
    return (lines[0] if lines else text.splitlines()[0] if text else "REJECT: empty reply").strip()

def skeptic(c, spread, p, ctx):
    """คืนค่า 1 = เข้าเต็ม, 0.5 = ครึ่งไม้, 0 = ไม่เข้า"""
    rej = []
    if ctx["open_positions"] >= MAX_POSITIONS: rej.append("8: ถือครบแล้ว")
    if spread > MAX_SPREAD:            rej.append("8: spread กว้างเกิน")
    if c["price"] <= c["sma200"]:      rej.append("1: ต่ำกว่าเส้น 200 วัน")
    if c["score"] < MIN_SCORE:         rej.append(f"คะแนน {c['score']} ต่ำกว่า {MIN_SCORE}")
    if c["symbol"] in ctx["stopped_today"]: rej.append("2: เพิ่งโดน stop วันนี้")
    if rej:
        say("SKEPTIC", f"{c['symbol']} ไม่ผ่าน: " + ", ".join(rej), "dn")
        return 0
    factor = 0.5 if (ctx["drawdown_pct"] > 5 or ctx["losing_streak"] >= 3) else 1
    if USE_CLAUDE:
        try:
            if LLM == "claude":
                import anthropic
            payload = {"symbol": c["symbol"], "side": "long", "price": c["price"], "sma200": c["sma200"],
                       "sma50": c["sma50"], "return_20d_pct": c["ret20"], "atr_pct": c["atr_pct"],
                       "spread_pct": round(spread * 100, 3), **p,
                       "equity": ctx["equity"], "drawdown_from_peak_pct": ctx["drawdown_pct"],
                       "last_3_trades_pnl": ctx["last3"], "open_positions": ctx["open_positions"]}
            prompt = SKEPTIC_PROMPT.replace("{data}", json.dumps(payload))
            if LLM == "gemini":
                text, who = ask_gemini(prompt), "Gemini"
            else:
                msg = anthropic.Anthropic().messages.create(
                    model=CLAUDE_MODEL, max_tokens=120, messages=[{"role": "user", "content": prompt}])
                text, who = msg.content[0].text.strip().splitlines()[0], "Claude"
            say("SKEPTIC", f"{who}: {text}")
            up = text.upper()
            if up.startswith("REJECT"):
                return 0
            # ขนาดไม้ไม่ขึ้นกับ AI: AI ทำได้แค่ผ่าน / ไม่ผ่าน
        except Exception as e:
            say("SKEPTIC", f"เรียก {LLM} ไม่ได้ ใช้กฎในโค้ดอย่างเดียว ({e.__class__.__name__}: {str(e)[:80]})")
    say("SKEPTIC", f"{c['symbol']} ผ่าน" + (" แต่ให้ครึ่งไม้" if factor < 1 else ""), "up")
    return factor

def sizer(c, p, factor, acct, meta):
    equity, bp = float(acct.equity), float(acct.buying_power)
    risk_dollars = equity * RISK_PCT * factor
    qty = math.floor(risk_dollars / max(p["risk_per_share"], 0.01))
    qty = min(qty, math.floor(equity * MAX_POS_PCT / p["entry"]), math.floor(min(bp, float(acct.cash)) * 0.95 / p["entry"]))
    if qty < 1:
        say("SIZER", f"{c['symbol']} ขนาดไม้ไม่ถึง 1 หุ้น ข้าม")
        return False
    if EXIT_MODE == "trail":
        trade.submit_order(MarketOrderRequest(
            symbol=c["symbol"], qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC,
            order_class=OrderClass.OTO, stop_loss=StopLossRequest(stop_price=p["stop"])))
        target = None
    else:
        trade.submit_order(MarketOrderRequest(
            symbol=c["symbol"], qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC,
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfitRequest(limit_price=p["target"]),
            stop_loss=StopLossRequest(stop_price=p["stop"])))
        target = p["target"]
    meta[c["symbol"]] = {"entry": p["entry"], "stop": p["stop"], "target": target, "qty": qty,
                         "opened": now(), "last": p["entry"], "be": False, "hi": p["entry"]}
    say("SIZER", f"ซื้อ {c['symbol']} {qty} หุ้น ~${qty * p['entry']:,.0f} stop {p['stop']}"
                 + (f" เป้า {target}" if target else " (trailing)") + f" (เสี่ยง ${qty * p['risk_per_share']:,.0f})", "up")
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

def set_stop(sym, qty, new_stop):
    legs = trade.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym], nested=False))
    stops = [o for o in legs if o.side == OrderSide.SELL and o.type == OrderType.STOP]
    if stops:
        trade.replace_order_by_id(stops[0].id, ReplaceOrderRequest(stop_price=round(new_stop, 2)))
    else:
        trade.submit_order(StopOrderRequest(symbol=sym, qty=qty, side=OrderSide.SELL,
                                            time_in_force=TimeInForce.GTC, stop_price=round(new_stop, 2)))

def trail(sym, p, m, bars, r):
    try:
        if bars is None or sym not in bars.index.get_level_values(0):
            say("UNLOAD", f"ถือ {sym} ต่อ {float(p.unrealized_plpc):+.2%} stop {m['stop']}")
            return
        d = bars.loc[sym]
        idx = pd.to_datetime(d.index).tz_convert("America/New_York")
        today = dt.datetime.now(dt.timezone.utc).astimezone(idx.tz).date()
        done = d[[x.date() < today for x in idx]]          # ใช้เฉพาะวันที่ปิดตลาดแล้ว เหมือน Backtest
        opened = pd.Timestamp(m["opened"]).tz_convert("America/New_York").date()
        since = done[[x.date() >= opened for x in pd.to_datetime(done.index).tz_convert("America/New_York")]]
        if len(done) < 15:
            return
        c, h, l = done["close"], done["high"], done["low"]
        prev = c.shift(1)
        atr = float(pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1).tail(14).mean())
        hi = max(m.get("hi", m["entry"]), float(since["close"].max()) if len(since) else m["entry"])
        m["hi"] = round(hi, 2)
        new_stop = round(hi - TRAIL_ATR * atr, 2)
        if new_stop > m["stop"] + 0.01:
            set_stop(sym, int(float(p.qty)), new_stop)
            say("UNLOAD", f"{sym} ขยับ trailing stop {m['stop']} → {new_stop} (สูงสุด {hi:.2f}, {r:+.1f}R)", "up")
            m["stop"] = new_stop
        else:
            say("UNLOAD", f"ถือ {sym} ต่อ {float(p.unrealized_plpc):+.2%} ({r:+.1f}R) stop {m['stop']}")
    except Exception as e:
        say("UNLOAD", f"{sym} ขยับ stop ไม่สำเร็จ ({e.__class__.__name__}: {str(e)[:80]})", "dn")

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
    bars = None
    if EXIT_MODE == "trail" and cur:
        try:
            bars = daily_bars(cur.keys(), days=60)
        except Exception as e:
            say("UNLOAD", f"ดึงกราฟรายวันไม่ได้ ({e.__class__.__name__}) ไม่ขยับ stop รอบนี้", "dn")
    for sym, p in cur.items():
        price, entry = float(p.current_price), float(p.avg_entry_price)
        m = meta.setdefault(sym, {"entry": entry, "stop": round(entry * (1 - MAX_STOP_PCT), 2),
                                  "target": round(entry * 1.2, 2), "qty": int(float(p.qty)),
                                  "opened": now(), "last": price, "be": False})
        m["last"] = price
        risk = max(m["entry"] - m["stop"], 0.01)
        r = (price - m["entry"]) / risk
        if EXIT_MODE == "trail":
            trail(sym, p, m, bars, r)
            continue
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
        today_s = dt.date.today().isoformat()
        dd_now = (1 - equity / state["peak"]) * 100
        pause = state.get("pause_until")
        if pause and today_s >= pause:
            state["peak"] = equity
            state.pop("pause_until", None)
            pause = None
            say("SKEPTIC", "ครบช่วงพักแล้ว เริ่มนับจุดสูงสุดใหม่ กลับมาเทรด", "up")
        elif not pause and dd_now > DD_LIMIT:
            pause = (dt.date.today() + dt.timedelta(days=DD_PAUSE_DAYS)).isoformat()
            state["pause_until"] = pause
            say("SKEPTIC", f"พอร์ตลง {dd_now:.1f}% จากจุดสูงสุด พักซื้อถึง {pause}", "dn")
        if pause:
            say("SKEPTIC", f"อยู่ในช่วงพักถึง {pause} ไม่ซื้อเพิ่ม (stop ยังทำงาน)")
        elif USE_REGIME and not regime_ok():
            say("SKEPTIC", "ตลาดรวมเป็นขาลง ไม่ซื้อเพิ่มรอบนี้")
            # สแกนและให้คะแนนไว้ดูใน Dashboard เท่านั้น ไม่ส่งต่อให้ BOOK / SKEPTIC / SIZER
            try:
                watch = fund(scan(held))
                for c in watch:
                    c["status"] = "รอตลาดขาขึ้น" if c["score"] >= MIN_SCORE else "คะแนนต่ำ"
                state["universe"] = watch[:15]
            except Exception as e:
                say("SCAN", f"สแกนเพื่อแสดงผลไม่สำเร็จ ({e.__class__.__name__})", "dn")
        elif len(held) < MAX_POSITIONS:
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
    # ข้อมูลกราฟ/คะแนนของหุ้นที่ถืออยู่ ไว้แสดงใน Dashboard เท่านั้น ไม่มีผลต่อการซื้อขาย
    if positions:
        try:
            info = {x["symbol"]: x for x in fund(list(dict.fromkeys(p.symbol for p in positions)), quiet=True)}
            for sp in state["positions"]:
                if sp["symbol"] in info:
                    sp["info"] = info[sp["symbol"]]
        except Exception as e:
            print("dashboard info skipped:", e.__class__.__name__, str(e)[:200])
    state.update({"label": BOT_LABEL, "use_claude": USE_CLAUDE, "updated": now(), "equity": round(equity, 2), "cash": round(float(acct.cash), 2),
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
