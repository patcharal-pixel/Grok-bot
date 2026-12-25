"""
Backtest v2 ของ Grok Bot: เทียบกฎหลายแบบในรอบเดียว พร้อมแบ่งช่วงทดลอง / ช่วงทดสอบ

รัน:  python backtest.py --years 5
ผลลัพธ์: backtest.json (หน้า backtest.html อ่านไฟล์นี้)

วิธีกันการ "ปรับให้เข้ากับอดีต":
- 60% แรกของช่วงเวลา = ช่วงทดลอง (ใช้เลือกกฎ)
- 40% หลัง = ช่วงทดสอบ (ไม่ได้ใช้เลือก ดูว่ากฎที่เลือกยังใช้ได้กับข้อมูลที่ไม่เคยเห็นไหม)
- กฎที่ "ถูกเลือก" คือแบบที่ Sharpe ดีที่สุดในช่วงทดลองเท่านั้น

สมมติฐาน:
- ใช้หุ้นใหญ่ 60 ตัวชุดคงที่ (มี survivorship bias: เป็นบริษัทที่ยังรอดและยังใหญ่ในวันนี้)
- ตัดสินใจตอนปิดตลาด เข้าที่ราคาเปิดวันถัดไป + slippage 0.05% ต่อขา
- stop / เป้า เช็กจาก high-low รายวัน โดนทั้งคู่วันเดียวถือว่าโดน stop ก่อน
- ราคาเปิดกระโดดข้าม stop จะขายที่ราคาเปิด
- ไม่คิดค่าคอมมิชชัน ไม่ใช้ Claude ในด่าน SKEPTIC
"""
import os, sys, json, math, datetime as dt
import pandas as pd

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment

UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD", "NFLX",
            "JPM", "V", "MA", "BAC", "WMT", "COST", "HD", "UNH", "LLY", "JNJ",
            "XOM", "CVX", "PG", "KO", "PEP", "DIS", "INTC", "CSCO", "ORCL", "CRM",
            "ADBE", "QCOM", "TXN", "MU", "PLTR", "UBER", "SHOP", "COIN", "SMCI", "BA",
            "CAT", "GE", "F", "GM", "T", "VZ", "PFE", "MRK", "NKE", "SBUX",
            "SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "GLD", "TLT"]
EXTRA = ["EFA", "AGG", "BIL"]   # ใช้เฉพาะแบบ G (Dual Momentum) ไม่อยู่ในรายชื่อหุ้นที่บอทเลือกซื้อ
BENCH = "SPY"
START_EQUITY, SLIPPAGE, SPLIT = 100_000.0, 0.0005, 0.6
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest.json")

BASE = dict(risk_pct=0.01, max_pos_pct=0.20, max_positions=3, atr_mult=2.0, max_stop_pct=0.08,
            exit="target", reward_risk=3.0, breakeven_r=2.0, trail_atr=3.0,
            regime=False, min_score=55, min_price=10.0,
            dd_limit=10.0, dd_pause_days=10, dd_half=5.0,
            size_mode="full")   # full = 1% ของพอร์ตปัจจุบัน, lag = นับกำไรครึ่งเดียว, taper = ลดความเสี่ยงตามกำไร

VARIANTS = [
    ("A", "กฎเดิม (แก้บั๊กหยุดถาวร)", "ถือ 3 ตัว เป้า 3R", {}),
    ("B", "A + กรองตลาด", "ซื้อเฉพาะตอน SPY อยู่เหนือเส้น 200 วัน", {"regime": True}),
    ("C", "B + trailing stop", "ไม่มีเป้าตายตัว ขยับ stop ตามราคา 3×ATR", {"regime": True, "exit": "trail"}),
    ("D", "C + ถือ 8 ตัว", "เหมือน C แต่ถือได้สูงสุด 8 ตัว", {"regime": True, "exit": "trail", "max_positions": 8}),
    ("D1", "D + ไม้ตามหลังพอร์ต", "คิดขนาดไม้จากพอร์ตที่นับกำไรใหม่แค่ครึ่งเดียว",
     {"regime": True, "exit": "trail", "max_positions": 8, "size_mode": "lag"}),
    ("D2", "D + ลดความเสี่ยงตามกำไร", "เสี่ยง 1% → 0.75% เมื่อพอร์ต +20% → 0.5% เมื่อ +50%",
     {"regime": True, "exit": "trail", "max_positions": 8, "size_mode": "taper"}),
    ("E", "B + ถือ 8 ตัว", "กรองตลาด เป้า 3R ถือได้ 8 ตัว", {"regime": True, "max_positions": 8}),
]
OTHER = [
    ("F", "Momentum รายเดือน", "ทุกต้นเดือนถือ 8 ตัวที่ขึ้นแรงสุดรอบ 12 เดือน (ไม่นับเดือนล่าสุด) เมื่อ SPY เหนือเส้น 200 วัน", "mom"),
    ("G", "Dual Momentum", "ทุกต้นเดือนถือ SPY หรือ EFA ตัวที่แรงกว่าในรอบ 12 เดือน ถ้าแพ้เงินสด (BIL) ย้ายไปพันธบัตร AGG", "gem"),
    ("H", "RSI(2) ซื้อตอนย่อ", "ซื้อหุ้นเหนือเส้น 200 วันที่ RSI(2) < 10 และต่ำกว่าเส้น 5 วัน ขายเมื่อปิดเหนือเส้น 5 วัน ถือได้ 8 ตัว", "rsi"),
]

def fetch(years):
    key, sec = os.environ["APCA_API_KEY_ID"], os.environ["APCA_API_SECRET_KEY"]
    client = StockHistoricalDataClient(key, sec)
    end = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)
    start = end - dt.timedelta(days=int(years * 365) + 330)
    for feed in (DataFeed.SIP, DataFeed.IEX):
        try:
            req = StockBarsRequest(symbol_or_symbols=UNIVERSE + EXTRA, timeframe=TimeFrame.Day,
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
        idx = pd.to_datetime(d.index)
        if idx.tz is not None:
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        d.index = idx.normalize()
        c = d["close"]; prev = c.shift(1)
        tr = pd.concat([d["high"] - d["low"], (d["high"] - prev).abs(), (d["low"] - prev).abs()], axis=1).max(axis=1)
        d["atr"] = tr.rolling(14).mean()
        d["sma50"] = c.rolling(50).mean()
        d["sma200"] = c.rolling(200).mean()
        d["ret20"] = c / c.shift(20) - 1
        d["sma5"] = c.rolling(5).mean()
        d["mom12_1"] = c.shift(21) / c.shift(252) - 1
        d["ret12"] = c / c.shift(252) - 1
        ch = c.diff()
        up = ch.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
        dn = (-ch.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
        d["rsi2"] = 100 - 100 / (1 + up / dn.replace(0, 1e-9))
        atr_pct = d["atr"] / c * 100
        sc = 50 + (d["ret20"] * 300).clip(-30, 30) + ((c > d["sma50"]) * 20 - 10) \
             + ((d["sma50"] > d["sma200"]) * 10 - 5) - ((atr_pct - 4).clip(lower=0) * 3)
        d["score"] = sc.where(c > d["sma200"], 0).round()
        out[s] = d
    return out

def simulate(P, D, days):
    cash, pos, trades, curve = START_EQUITY, {}, [], []
    peak, pending, stopped, pause = START_EQUITY, [], {}, 0

    def px(s, d, col):
        t = D.get(s)
        if t is None or d not in t.index:
            return None
        v = t.at[d, col]
        return None if pd.isna(v) else float(v)

    for i, d in enumerate(days):
        # 1) เข้าซื้อตามสัญญาณเมื่อวาน
        for s, factor in pending:
            o = px(s, d, "open"); atr = px(s, days[i - 1], "atr")
            if o is None or atr is None or s in pos or len(pos) >= P["max_positions"]:
                continue
            entry = o * (1 + SLIPPAGE)
            stop = max(entry - P["atr_mult"] * atr, entry * (1 - P["max_stop_pct"]))
            risk = entry - stop
            equity = cash + sum(p["qty"] * (px(k, days[i - 1], "close") or p["entry"]) for k, p in pos.items())
            base, rp = equity, P["risk_pct"]
            if P["size_mode"] == "lag" and equity > START_EQUITY:
                base = START_EQUITY + 0.5 * (equity - START_EQUITY)
            elif P["size_mode"] == "taper":
                g = equity / START_EQUITY
                rp = P["risk_pct"] * (0.5 if g >= 1.5 else 0.75 if g >= 1.2 else 1.0)
            qty = math.floor(base * rp * factor / risk)
            qty = min(qty, math.floor(equity * P["max_pos_pct"] / entry), math.floor(cash / entry))
            if qty < 1:
                continue
            cash -= qty * entry
            pos[s] = {"entry": entry, "stop": stop, "risk": risk, "qty": qty, "opened": d, "be": False,
                      "target": entry + P["reward_risk"] * risk if P["exit"] == "target" else None, "hi": entry}
        pending = []

        # 2) เช็กการออก
        for s in list(pos):
            p = pos[s]
            o, h, l, c, atr = (px(s, d, k) for k in ("open", "high", "low", "close", "atr"))
            if o is None:
                continue
            exit_px, why = None, ""
            if p["opened"] != d and o <= p["stop"]:
                exit_px, why = o, "gap ผ่าน stop"
            elif l <= p["stop"]:
                exit_px = p["stop"]
                why = "trailing stop" if (P["exit"] == "trail" and p["stop"] > p["entry"]) else ("stop ที่ทุน" if p["be"] else "stop")
            elif p["target"] and h >= p["target"]:
                exit_px, why = (max(o, p["target"]) if p["opened"] != d else p["target"]), "ถึงเป้า"
            if exit_px is not None:
                exit_px *= (1 - SLIPPAGE)
                cash += p["qty"] * exit_px
                pnl = (exit_px - p["entry"]) * p["qty"]
                trades.append({"symbol": s, "in": str(p["opened"].date()), "out": str(d.date()),
                               "entry": round(p["entry"], 2), "exit": round(exit_px, 2), "qty": p["qty"],
                               "pnl": round(pnl, 2), "r": round((exit_px - p["entry"]) / p["risk"], 2), "why": why})
                if pnl < 0:
                    stopped[s] = d
                del pos[s]
                continue
            if P["exit"] == "trail":
                p["hi"] = max(p["hi"], c)
                if atr:
                    p["stop"] = max(p["stop"], p["hi"] - P["trail_atr"] * atr)
            elif not p["be"] and c >= p["entry"] + P["breakeven_r"] * p["risk"]:
                p["stop"], p["be"] = p["entry"], True

        # 3) มูลค่าพอร์ต
        equity = cash + sum(p["qty"] * (px(s, d, "close") or p["entry"]) for s, p in pos.items())
        peak = max(peak, equity)
        curve.append([str(d.date()), round(equity, 2), len(pos)])

        # 4) ตัวตัดวงจรเมื่อพอร์ตลงหนัก: พักแล้วเริ่มนับใหม่ (แก้บั๊กหยุดถาวร)
        dd = (1 - equity / peak) * 100
        if pause > 0:
            pause -= 1
            if pause == 0:
                peak = equity
            continue
        if dd > P["dd_limit"]:
            pause = P["dd_pause_days"]
            continue
        if len(pos) >= P["max_positions"]:
            continue
        if P["regime"]:
            sc, s200 = px(BENCH, d, "close"), px(BENCH, d, "sma200")
            if sc is None or s200 is None or sc <= s200:
                continue
        last3 = [t["pnl"] for t in trades[-3:]]
        factor = 0.5 if (dd > P["dd_half"] or (len(last3) == 3 and all(x < 0 for x in last3))) else 1.0
        cands = []
        for s, t in D.items():
            if s not in UNIVERSE or s in pos or d not in t.index or stopped.get(s) == d:
                continue
            r = t.loc[d]
            if pd.isna(r["sma200"]) or pd.isna(r["atr"]) or pd.isna(r["ret20"]) or r["close"] < P["min_price"]:
                continue
            if r["score"] >= P["min_score"] and r["close"] > r["sma200"]:
                cands.append((r["score"], s))
        cands.sort(reverse=True)
        pending = [(s, factor) for _, s in cands[: P["max_positions"] - len(pos)]]
    return curve, trades, pos

def simulate_target(kind, D, days):
    """พอร์ตแบบถือตามรายชื่อเป้าหมาย: ตัดสินใจตอนปิดตลาด ทำรายการที่ราคาเปิดวันถัดไป"""
    cash, hold, trades, curve, pending = START_EQUITY, {}, [], [], None

    def px(s, d, col):
        t = D.get(s)
        if t is None or d not in t.index:
            return None
        v = t.at[d, col]
        return None if pd.isna(v) else float(v)

    weight = {"mom": 1 / 8, "rsi": 1 / 8, "gem": 0.995}[kind]
    for i, d in enumerate(days):
        if pending is not None:
            for s in [s for s in hold if s not in pending]:          # ขายตัวที่ไม่อยู่ในรายชื่อใหม่
                o = px(s, d, "open")
                if o is None:
                    continue
                h = hold.pop(s); ex = o * (1 - SLIPPAGE)
                cash += h["qty"] * ex
                trades.append({"symbol": s, "in": str(h["opened"].date()), "out": str(d.date()), "entry": round(h["entry"], 2),
                               "exit": round(ex, 2), "qty": h["qty"], "pnl": round((ex - h["entry"]) * h["qty"], 2),
                               "r": None, "pct": round((ex / h["entry"] - 1) * 100, 2), "why": pending_why})
            equity = cash + sum(h["qty"] * (px(s, d, "open") or h["entry"]) for s, h in hold.items())
            for s in pending:
                if s in hold:
                    continue
                o = px(s, d, "open")
                if o is None:
                    continue
                en = o * (1 + SLIPPAGE)
                qty = math.floor(min(equity * weight, cash) / en)
                if qty < 1:
                    continue
                cash -= qty * en
                hold[s] = {"qty": qty, "entry": en, "opened": d}
            pending = None
        equity = cash + sum(h["qty"] * (px(s, d, "close") or h["entry"]) for s, h in hold.items())
        curve.append([str(d.date()), round(equity, 2), len(hold)])

        month_end = i + 1 < len(days) and days[i + 1].month != d.month
        if kind in ("mom", "gem") and not month_end:
            continue
        if kind == "mom":
            sc, s200 = px(BENCH, d, "close"), px(BENCH, d, "sma200")
            pending_why = "หมุนรายเดือน"
            if sc is None or s200 is None or sc <= s200:
                pending = []
                pending_why = "SPY ต่ำกว่าเส้น 200 วัน"
                continue
            ranks = []
            for s in UNIVERSE:
                m, c, a = px(s, d, "mom12_1"), px(s, d, "close"), px(s, d, "sma200")
                if m is not None and c is not None and a is not None and c > a:
                    ranks.append((m, s))
            ranks.sort(reverse=True)
            pending = [s for _, s in ranks[:8]]
        elif kind == "gem":
            us, intl, cashr = px("SPY", d, "ret12"), px("EFA", d, "ret12"), px("BIL", d, "ret12")
            pending_why = "สลับรายเดือน"
            if us is None:
                continue
            if us > (cashr if cashr is not None else 0):
                pending = ["SPY"] if (intl is None or us >= intl) else ["EFA"]
            else:
                pending = ["AGG"]
        else:  # rsi
            pending_why = "ปิดเหนือเส้น 5 วัน"
            keep = [s for s in hold if not ((px(s, d, "close") or 0) > (px(s, d, "sma5") or 1e18))]
            cands = []
            for s in UNIVERSE:
                if s in hold:
                    continue
                c, a, r2, s5 = px(s, d, "close"), px(s, d, "sma200"), px(s, d, "rsi2"), px(s, d, "sma5")
                if None in (c, a, r2, s5) or c < 10:
                    continue
                if c > a and r2 < 10 and c < s5:
                    cands.append((r2, s))
            cands.sort()
            pending = keep + [s for _, s in cands[: max(0, 8 - len(keep))]]
            if set(pending) == set(hold):
                pending = None
    return curve, trades

def metrics(values, trades=None):
    x = pd.Series(values, dtype=float)
    if len(x) < 2:
        return {}
    r = x.pct_change().dropna()
    yrs = len(x) / 252
    m = {"return_pct": round((x.iloc[-1] / x.iloc[0] - 1) * 100, 2),
         "cagr_pct": round(((x.iloc[-1] / x.iloc[0]) ** (1 / yrs) - 1) * 100, 2) if yrs > 0 else 0,
         "max_dd_pct": round(float(((x / x.cummax()) - 1).min() * 100), 2),
         "sharpe": round(float(r.mean() / r.std() * math.sqrt(252)), 2) if r.std() > 0 else 0.0}
    if trades is not None:
        w = [t for t in trades if t["pnl"] > 0]; lo = [t for t in trades if t["pnl"] <= 0]
        gw, gl = sum(t["pnl"] for t in w), -sum(t["pnl"] for t in lo)
        m.update({"trades_n": len(trades), "win_rate": round(len(w) / len(trades) * 100, 1) if trades else 0,
                  "avg_r": (round(sum(t["r"] for t in trades if t.get("r") is not None) / len(trades), 2)
                            if trades and all(t.get("r") is not None for t in trades) else None),
                  "avg_pct": round(sum(t.get("pct", 0) or 0 for t in trades) / len(trades), 2) if trades else 0,
                  "profit_factor": round(gw / gl, 2) if gl else None,
                  "avg_win": round(gw / len(w), 2) if w else 0, "avg_loss": round(-gl / len(lo), 2) if lo else 0})
    return m

def run(years):
    raw, feed = fetch(years)
    D = indicators(raw)
    if BENCH not in D:
        raise SystemExit("ไม่มีข้อมูล SPY")
    all_days = D[BENCH].index
    first = all_days[-1] - pd.Timedelta(days=int(years * 365))
    days = [d for d in all_days if d >= first]
    cut = int(len(days) * SPLIT)
    split_date = str(days[cut].date())

    b = [float(D[BENCH].at[d, "close"]) for d in days]
    bench_curve = [round(START_EQUITY * v / b[0], 2) for v in b]
    bench = {"full": metrics(bench_curve), "ins": metrics(bench_curve[:cut + 1]), "oos": metrics(bench_curve[cut:]),
             "curve": bench_curve}

    out = []
    for key, name, desc, over in VARIANTS:
        P = {**BASE, **over}
        curve, trades, pos = simulate(P, D, days)
        eq = [c[1] for c in curve]
        t_in = [t for t in trades if t["out"] < split_date]; t_out = [t for t in trades if t["out"] >= split_date]
        v = {"key": key, "name": name, "desc": desc, "params": P,
             "full": metrics(eq, trades), "ins": metrics(eq[:cut + 1], t_in), "oos": metrics(eq[cut:], t_out),
             "exposure_pct": round(sum(1 for c in curve if c[2] > 0) / len(curve) * 100, 1),
             "curve": eq, "trades": trades[-40:]}
        out.append(v)
        f = v["full"]
        print(f"{key} {name}: {f['return_pct']:+.2f}% DD {f['max_dd_pct']:.2f}% Sharpe {f['sharpe']} "
              f"เทรด {f['trades_n']} ชนะ {f['win_rate']}% | ช่วงทดลอง {v['ins']['return_pct']:+.2f}% ช่วงทดสอบ {v['oos']['return_pct']:+.2f}%")
    for key, name, desc, kind in OTHER:
        curve, trades = simulate_target(kind, D, days)
        eq = [c[1] for c in curve]
        t_in = [t for t in trades if t["out"] < split_date]; t_out = [t for t in trades if t["out"] >= split_date]
        v = {"key": key, "name": name, "desc": desc, "params": {"kind": kind},
             "full": metrics(eq, trades), "ins": metrics(eq[:cut + 1], t_in), "oos": metrics(eq[cut:], t_out),
             "exposure_pct": round(sum(1 for c in curve if c[2] > 0) / len(curve) * 100, 1),
             "curve": eq, "trades": trades[-40:]}
        out.append(v)
        f = v["full"]
        print(f"{key} {name}: {f['return_pct']:+.2f}% DD {f['max_dd_pct']:.2f}% Sharpe {f['sharpe']} "
              f"เทรด {f['trades_n']} ชนะ {f['win_rate']}% | ช่วงทดลอง {v['ins']['return_pct']:+.2f}% ช่วงทดสอบ {v['oos']['return_pct']:+.2f}%")
    chosen = max(range(len(out)), key=lambda i: out[i]["ins"].get("sharpe", -99))
    print(f"SPY: {bench['full']['return_pct']:+.2f}% DD {bench['full']['max_dd_pct']:.2f}% | "
          f"ช่วงทดลอง {bench['ins']['return_pct']:+.2f}% ช่วงทดสอบ {bench['oos']['return_pct']:+.2f}%")
    print(f"แบบที่เลือกจากช่วงทดลอง: {out[chosen]['key']} {out[chosen]['name']}")

    res = {"version": 2, "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "period": [str(days[0].date()), str(days[-1].date())], "split_date": split_date, "years": years,
           "feed": feed, "start_equity": START_EQUITY, "dates": [str(d.date()) for d in days],
           "bench": bench, "variants": out, "chosen": chosen, "universe": UNIVERSE}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, separators=(",", ":"))

if __name__ == "__main__":
    yrs = float(sys.argv[sys.argv.index("--years") + 1]) if "--years" in sys.argv else 5.0
    run(yrs)
