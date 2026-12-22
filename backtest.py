"""
Backtest ย้อนหลังของ Grok Bot v2 (ใช้กฎเดียวกับ bot.py บนกราฟรายวัน)

รัน:  python backtest.py            # ย้อนหลัง 1 ปี
      python backtest.py --years 2  # ย้อนหลัง 2 ปี
ผลลัพธ์: backtest.json (หน้า backtest.html อ่านไฟล์นี้)

สมมติฐาน (ต่างจากของจริงตรงไหนบ้าง):
- ใช้รายชื่อหุ้นใหญ่สภาพคล่องสูงชุดคงที่ แทน Most Actives รายวัน (ซึ่งดึงย้อนหลังไม่ได้)
  ทำให้มี survivorship bias คือเลือกจากบริษัทที่ยังอยู่และยังใหญ่ในวันนี้
- ตัดสินใจตอนปิดตลาด เข้าซื้อที่ราคาเปิดวันถัดไป + slippage 0.05%
- stop / เป้า เช็กจาก high-low รายวัน ถ้าโดนทั้งคู่ในวันเดียว ถือว่าโดน stop ก่อน (มองแง่ร้าย)
- ราคาเปิดกระโดดข้าม stop จะขายที่ราคาเปิด
- ไม่คิดค่าคอมมิชชัน (Alpaca ไม่เก็บ) และไม่ใช้ Claude ในด่าน SKEPTIC
"""
import os, sys, json, math, datetime as dt
import pandas as pd

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment

# ใช้ค่าเดียวกับ bot.py
RISK_PCT, MAX_POS_PCT, MAX_POSITIONS = 0.01, 0.20, 3
ATR_MULT, MAX_STOP_PCT, REWARD_RISK, BREAKEVEN_R = 2.0, 0.08, 3.0, 2.0
MIN_PRICE, MIN_SCORE, SLIPPAGE, START_EQUITY = 10.0, 55, 0.0005, 100_000.0

UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD", "NFLX",
            "JPM", "V", "MA", "BAC", "WMT", "COST", "HD", "UNH", "LLY", "JNJ",
            "XOM", "CVX", "PG", "KO", "PEP", "DIS", "INTC", "CSCO", "ORCL", "CRM",
            "ADBE", "QCOM", "TXN", "MU", "PLTR", "UBER", "SHOP", "COIN", "SMCI", "BA",
            "CAT", "GE", "F", "GM", "T", "VZ", "PFE", "MRK", "NKE", "SBUX",
            "SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "GLD", "TLT"]
BENCH = "SPY"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest.json")

def fetch(years):
    key, sec = os.environ["APCA_API_KEY_ID"], os.environ["APCA_API_SECRET_KEY"]
    client = StockHistoricalDataClient(key, sec)
    end = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)
    start = end - dt.timedelta(days=int(years * 365) + 330)
    for feed in (DataFeed.SIP, DataFeed.IEX):
        try:
            req = StockBarsRequest(symbol_or_symbols=UNIVERSE, timeframe=TimeFrame.Day,
                                   start=start, end=end, feed=feed, adjustment=Adjustment.ALL)
            df = client.get_stock_bars(req).df
            print(f"ดึงข้อมูลจาก feed {feed.value}: {len(df)} แท่ง")
            return df, feed.value
        except Exception as e:
            print(f"feed {feed.value} ใช้ไม่ได้: {e}")
    raise SystemExit("ดึงข้อมูลย้อนหลังไม่ได้")

def indicators(df):
    out = {}
    for s in df.index.get_level_values(0).unique():
        d = df.loc[s][["open", "high", "low", "close"]].copy()
        d.index = pd.to_datetime(d.index).tz_convert("America/New_York").normalize().tz_localize(None)
        c = d["close"]; prev = c.shift(1)
        tr = pd.concat([d["high"] - d["low"], (d["high"] - prev).abs(), (d["low"] - prev).abs()], axis=1).max(axis=1)
        d["atr"] = tr.rolling(14).mean()
        d["sma50"] = c.rolling(50).mean()
        d["sma200"] = c.rolling(200).mean()
        d["ret20"] = c / c.shift(20) - 1
        atr_pct = d["atr"] / c * 100
        sc = 50 + (d["ret20"] * 300).clip(-30, 30) + ((c > d["sma50"]) * 20 - 10) \
             + ((d["sma50"] > d["sma200"]) * 10 - 5) - ((atr_pct - 4).clip(lower=0) * 3)
        d["score"] = sc.where(c > d["sma200"], 0).round()
        out[s] = d
    return out

def run(years):
    raw, feed = fetch(years)
    D = indicators(raw)
    if BENCH not in D:
        raise SystemExit("ไม่มีข้อมูล SPY")
    days = D[BENCH].index
    first = days[-1] - pd.Timedelta(days=int(years * 365))
    days = [d for d in days if d >= first]

    cash, pos, trades, curve = START_EQUITY, {}, [], []
    peak, pending, stopped = START_EQUITY, [], {}
    bench0 = None

    def px(s, d, col):
        t = D.get(s)
        return float(t.at[d, col]) if t is not None and d in t.index and not math.isnan(t.at[d, col]) else None

    for i, d in enumerate(days):
        # 1) เข้าซื้อตามสัญญาณเมื่อวาน ที่ราคาเปิดวันนี้
        for s, factor in pending:
            o = px(s, d, "open")
            if o is None or s in pos or len(pos) >= MAX_POSITIONS:
                continue
            entry = o * (1 + SLIPPAGE)
            atr = px(s, days[i - 1], "atr")
            stop = max(entry - ATR_MULT * atr, entry * (1 - MAX_STOP_PCT))
            risk = entry - stop
            equity = cash + sum(p["qty"] * (px(k, days[i - 1], "close") or p["entry"]) for k, p in pos.items())
            qty = math.floor(equity * RISK_PCT * factor / risk)
            qty = min(qty, math.floor(equity * MAX_POS_PCT / entry), math.floor(cash / entry))
            if qty < 1:
                continue
            cash -= qty * entry
            pos[s] = {"entry": entry, "stop": stop, "risk": risk, "target": entry + REWARD_RISK * risk,
                      "qty": qty, "opened": d, "be": False}
        pending = []

        # 2) เช็ก stop / เป้า ด้วย high-low ของวันนี้
        for s in list(pos):
            p = pos[s]
            o, h, l, c = (px(s, d, k) for k in ("open", "high", "low", "close"))
            if o is None:
                continue
            exit_px, why = None, ""
            if p["opened"] != d and o <= p["stop"]:
                exit_px, why = o, "gap ผ่าน stop"
            elif l <= p["stop"]:
                exit_px, why = p["stop"], "stop" if not p["be"] else "stop ที่ทุน"
            elif h >= p["target"]:
                exit_px, why = max(o, p["target"]) if p["opened"] != d else p["target"], "ถึงเป้า"
            if exit_px is not None:
                exit_px *= (1 - SLIPPAGE)
                cash += p["qty"] * exit_px
                pnl = (exit_px - p["entry"]) * p["qty"]
                trades.append({"symbol": s, "in": str(p["opened"].date()), "out": str(d.date()),
                               "entry": round(p["entry"], 2), "exit": round(exit_px, 2), "qty": p["qty"],
                               "pnl": round(pnl, 2), "r": round((exit_px - p["entry"]) / p["risk"], 2), "why": why,
                               "days": (d - p["opened"]).days})
                if pnl < 0:
                    stopped[s] = d
                del pos[s]
            elif not p["be"] and c >= p["entry"] + BREAKEVEN_R * p["risk"]:
                p["stop"], p["be"] = p["entry"], True

        # 3) มูลค่าพอร์ตตอนปิดตลาด
        equity = cash + sum(p["qty"] * (px(s, d, "close") or p["entry"]) for s, p in pos.items())
        peak = max(peak, equity)
        b = px(BENCH, d, "close")
        bench0 = bench0 or b
        curve.append([str(d.date()), round(equity, 2), round(START_EQUITY * b / bench0, 2), len(pos)])

        # 4) หาสัญญาณสำหรับพรุ่งนี้ (FUND + SKEPTIC แบบกฎในโค้ด)
        dd = (1 - equity / peak) * 100
        if dd > 10 or len(pos) >= MAX_POSITIONS:
            continue
        last3 = [t["pnl"] for t in trades[-3:]]
        factor = 0.5 if (dd > 5 or (len(last3) == 3 and all(x < 0 for x in last3))) else 1.0
        cands = []
        for s, t in D.items():
            if s in pos or d not in t.index or stopped.get(s) == d:
                continue
            r = t.loc[d]
            if any(math.isnan(r[k]) for k in ("sma200", "atr", "ret20")) or r["close"] < MIN_PRICE:
                continue
            if r["score"] >= MIN_SCORE and r["close"] > r["sma200"]:
                cands.append((r["score"], s))
        cands.sort(reverse=True)
        pending = [(s, factor) for _, s in cands[: MAX_POSITIONS - len(pos)]]

    # ปิดสถานะที่เหลือเพื่อคำนวณผล (mark to market)
    last = days[-1]
    open_pos = [{"symbol": s, "entry": round(p["entry"], 2), "price": round(px(s, last, "close"), 2), "qty": p["qty"],
                 "pnl": round((px(s, last, "close") - p["entry"]) * p["qty"], 2)} for s, p in pos.items()]

    eq = pd.Series([c[1] for c in curve]); bn = pd.Series([c[2] for c in curve])
    def mdd(x): return float(((x / x.cummax()) - 1).min() * 100)
    def sharpe(x):
        r = x.pct_change().dropna()
        return float(r.mean() / r.std() * math.sqrt(252)) if r.std() > 0 else 0.0
    wins = [t for t in trades if t["pnl"] > 0]; losses = [t for t in trades if t["pnl"] <= 0]
    gross_w, gross_l = sum(t["pnl"] for t in wins), -sum(t["pnl"] for t in losses)
    monthly = {}
    for date, e, _, _ in curve:
        monthly.setdefault(date[:7], [e, e])[1] = e
    months, prev = [], START_EQUITY
    for m, (_, e_end) in monthly.items():
        months.append([m, round((e_end / prev - 1) * 100, 2)]); prev = e_end
    res = {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "period": [curve[0][0], curve[-1][0]], "years": years, "feed": feed,
        "universe": UNIVERSE, "start_equity": START_EQUITY,
        "final_equity": round(float(eq.iloc[-1]), 2),
        "return_pct": round((eq.iloc[-1] / START_EQUITY - 1) * 100, 2),
        "bench_return_pct": round((bn.iloc[-1] / START_EQUITY - 1) * 100, 2),
        "max_dd_pct": round(mdd(eq), 2), "bench_max_dd_pct": round(mdd(bn), 2),
        "sharpe": round(sharpe(eq), 2), "bench_sharpe": round(sharpe(bn), 2),
        "trades_n": len(trades), "win_rate": round(len(wins) / len(trades) * 100, 1) if trades else 0,
        "avg_win": round(gross_w / len(wins), 2) if wins else 0,
        "avg_loss": round(-gross_l / len(losses), 2) if losses else 0,
        "profit_factor": round(gross_w / gross_l, 2) if gross_l else None,
        "avg_r": round(sum(t["r"] for t in trades) / len(trades), 2) if trades else 0,
        "exposure_pct": round(sum(1 for c in curve if c[3] > 0) / len(curve) * 100, 1),
        "curve": curve, "months": months, "trades": trades, "open": open_pos,
        "settings": {"risk_pct": RISK_PCT, "max_positions": MAX_POSITIONS, "atr_mult": ATR_MULT,
                     "max_stop_pct": MAX_STOP_PCT, "reward_risk": REWARD_RISK, "min_score": MIN_SCORE,
                     "slippage": SLIPPAGE},
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, separators=(",", ":"))
    print(f"ช่วง {res['period'][0]} ถึง {res['period'][1]}")
    print(f"บอท: {res['return_pct']:+.2f}%  max DD {res['max_dd_pct']:.2f}%  เทรด {res['trades_n']} ไม้  ชนะ {res['win_rate']}%")
    print(f"SPY: {res['bench_return_pct']:+.2f}%  max DD {res['bench_max_dd_pct']:.2f}%")

if __name__ == "__main__":
    yrs = float(sys.argv[sys.argv.index("--years") + 1]) if "--years" in sys.argv else 1.0
    run(yrs)
