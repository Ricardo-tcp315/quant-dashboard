"""纸面交易记录：每天自动运行一次，严格按规则模拟买卖，积累真实可追溯的业绩。

为什么必须严格 T+1：
  T 日收盘才能算出信号，而成交只能发生在 T+1 的开盘。
  若用 T 日收盘价成交，等于"用当天收盘价算信号又用当天收盘价买"，
  是最典型也最隐蔽的未来函数 —— 回测能凭空多出几十个点收益。

执行规则（与 output/plan.html 完全一致）：
  1. T 日收盘后生成信号 → 写入 pending
  2. T+1 日开盘：BUY 仅当开盘价 ≤ 买入限价才成交；SELL 按开盘价成交（跌停则挂到次日）
  3. T+1 日收盘：按收盘价盯市，记入净值曲线
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src import data as D  # noqa: E402
from src import fundamentals as F  # noqa: E402
from src import plan as P  # noqa: E402
from src.portfolio import Portfolio  # noqa: E402
from src.strategy import latest_features, prepare, prob_up, risk_level, score_frame  # noqa: E402

PAPER_DIR = os.environ.get("PAPER_DIR") or os.path.join(ROOT, "data", "paper")


# ------------------------------------------------------------------ 状态
def paths():
    return {
        "ledger": os.path.join(PAPER_DIR, "ledger.json"),
        "pending": os.path.join(PAPER_DIR, "pending.json"),
        "nav": os.path.join(PAPER_DIR, "nav.csv"),
        "trades": os.path.join(PAPER_DIR, "trades.csv"),
        "picks": os.path.join(PAPER_DIR, "picks.csv"),
    }


def load_json(p, default):
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default


def save_json(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_csv(p, row: dict):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    df = pd.DataFrame([row])
    header = not os.path.exists(p)
    df.to_csv(p, mode="a", header=header, index=False)


# ------------------------------------------------------------------ 数据
def load_all(cfg):
    idx = cfg["data"]["index"]
    uni = D.get_universe(idx)
    rt = D.realtime_batch(uni["symbol"].tolist())
    uni = uni.drop(columns=["name"]).merge(rt, on="symbol", how="inner")
    uni = uni.drop_duplicates("symbol").sort_values("amount", ascending=False).reset_index(drop=True)

    hist = D.load_histories(uni["symbol"].tolist(), cfg["data"]["cache_dir"],
                            cfg["data"]["history_days"], cfg["data"]["max_workers"])

    fund_by_code, hist_raw = {}, {}
    if cfg.get("fundamentals", {}).get("enabled"):
        panel = F.build_fund_panel(cfg["fundamentals"]["start"], cfg["fundamentals"]["cache_dir"])
        if len(panel):
            fund_by_code = {c: g for c, g in panel.groupby("code")}
        hist_raw = D.load_histories(uni["symbol"].tolist(), cfg["data"]["cache_dir"],
                                    cfg["data"]["history_days"], cfg["data"]["max_workers"],
                                    adjust="")

    prepared, rows, meta_map = {}, {}, {}
    for s, df in hist.items():
        code = s[2:]
        d = prepare(df, hist_raw.get(s), fund_by_code.get(code))
        prepared[s] = d
        r = latest_features(d)
        if r is None:
            continue
        rows[s] = r
        meta_map[s] = prob_up(d, cfg["probability"]["horizons"], cfg["probability"]["min_sample"])
    feat = pd.DataFrame(rows).T.astype(float)

    any_df = next(iter(prepared.values()))
    feat.attrs["trade_dates"] = [str(x)[:10] for x in any_df["date"].tolist()]

    liq = feat["amount_ma20"].dropna().sort_values(ascending=False)
    pool = liq.head(int(cfg["universe"]["prefilter_top_n"])).index.tolist()
    feat = feat.loc[pool]
    feat["score"] = score_frame(feat, cfg["strategy"]["weights"])

    info = uni.set_index("symbol")
    recs = []
    for s in feat.index:
        if s not in info.index:
            continue
        r = feat.loc[s]
        lvl, rsc = risk_level(r, cfg)
        pr = meta_map[s]
        recs.append({
            "code": info.loc[s, "code"], "name": info.loc[s, "name"], "symbol": s,
            "price": float(info.loc[s, "price"]), "pct": float(info.loc[s, "pct"]),
            "score": float(r["score"]), "risk_level": lvl, "risk_score": rsc,
            "p5": pr[5]["p"], "p10": pr[10]["p"], "p20": pr[20]["p"],
        })
    recs = pd.DataFrame(recs).sort_values("score", ascending=False).reset_index(drop=True)

    idx_df = load_index(cfg)
    regime = P.market_regime(idx_df, cfg)
    quotes = {r.symbol: r for r in uni.itertuples(index=False)}
    return dict(uni=uni, feat=feat, prepared=prepared, recs=recs, regime=regime, quotes=quotes)


def load_index(cfg=None):
    return D.load_index(cfg)


def to_sina(code):
    return D.to_sina_symbol(code)


# ------------------------------------------------------------------ 主流程
def main(dry: bool = False):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    os.chdir(ROOT)
    ps = paths()
    os.makedirs(PAPER_DIR, exist_ok=True)

    print("[1/5] 拉取数据…")
    b = load_all(cfg)
    recs, regime, feat, quotes = b["recs"], b["regime"], b["feat"], b["quotes"]
    today = max(q.date for q in quotes.values()) if quotes else datetime.now().strftime("%Y-%m-%d")
    print(f"      行情日期 {today}  大盘 {regime['regime']}（目标仓位 {regime['factor']*100:.0f}%）")

    ledger = Portfolio(ps["ledger"], cfg["account"]["total_cash"], cfg)
    pending = load_json(ps["pending"], {})
    trade_rows = []

    # ---------- 1. 执行上一交易日生成的信号（用今日开盘价，严格 T+1）----------
    print("[2/5] 执行昨日挂单（T+1 开盘成交）…")
    tds = feat.attrs.get("trade_dates", [])
    prev_day = None
    if today in tds:
        i = tds.index(today)
        prev_day = tds[i - 1] if i > 0 else None
    fresh = bool(pending.get("signals")) and prev_day is not None and pending.get("generated") == prev_day
    if pending.get("signals") and not fresh:
        print(f"      丢弃过期信号（生成于 {pending.get('generated')}，非上一交易日）")

    if fresh:
        for sig in pending["signals"]:
            code, sym = sig["code"], sig["symbol"]
            q = quotes.get(sym)
            if q is None:
                continue
            o = float(q.open or 0)
            if o <= 0:
                continue
            if sig["action"] == "BUY":
                if o > float(sig["limit"]):
                    print(f"      跳过 {code} {sig['name']}：开盘 {o:.2f} 高于限价 {sig['limit']:.2f}")
                    continue
                try:
                    r = ledger.buy(code, sig["name"], round(o, 2), int(sig["shares"]),
                                   date=today, stop_loss=sig.get("stop"),
                                   target_days=sig.get("days"))
                    print(f"      买入 {code} {sig['name']} {sig['shares']}股 @{o:.2f}")
                    trade_rows.append(dict(date=today, code=code, name=sig["name"], action="BUY",
                                           shares=int(sig["shares"]), price=round(o, 2),
                                           amount=r["amount"], fee=r["fee"], reason="信号成交"))
                except Exception as e:
                    print(f"      买入失败 {code}: {e}")
            elif sig["action"] == "SELL":
                pos = ledger.get(code)
                if not pos:
                    continue
                try:
                    r = ledger.sell(code, round(o, 2), date=today, reason=sig.get("reason", ""))
                    print(f"      卖出 {code} {sig['name']} @{o:.2f}  盈亏 {r['pnl']:+.0f}元")
                    trade_rows.append(dict(date=today, code=code, name=sig["name"], action="SELL",
                                           shares=pos["shares"], price=round(o, 2),
                                           amount=r["amount"], fee=r["fee"],
                                           reason=sig.get("reason", "")))
                except Exception as e:
                    print(f"      卖出失败 {code}: {e}")
    else:
        print("      无待执行信号（首次运行或非交易日）")

    # ---------- 2. 盯市 ----------
    px_map = {c: float(q.price) for c, q in quotes.items()}
    code2sym = {c: s for c, s in zip(b["uni"]["code"], b["uni"]["symbol"])}
    ledger.mark({code: px_map.get(sym, 0) for code, sym in code2sym.items()})
    summary = ledger.summary()

    # ---------- 3. 记净值 ----------
    if not dry:
        nav = pd.read_csv(ps["nav"]) if os.path.exists(ps["nav"]) else pd.DataFrame(
            columns=["date", "equity", "cash", "mv", "positions"])
        row = dict(date=today, equity=round(summary["total"], 2), cash=round(summary["cash"], 2),
                   mv=round(summary["market_value"], 2), positions=summary["position_n"])
        if len(nav) == 0 or str(nav["date"].iloc[-1]) != today:
            append_csv(ps["nav"], row)
            print(f"[3/5] 净值记录：¥{summary['total']:,.0f}（仓位 {summary['exposure']*100:.0f}%）")
        else:
            # 同日重复运行 → 覆盖当天记录，避免留下"成交前"的旧净值
            for k, v in row.items():
                nav.loc[nav.index[-1], k] = v
            nav.to_csv(ps["nav"], index=False)
            print(f"[3/5] 净值已更新：¥{summary['total']:,.0f}（仓位 {summary['exposure']*100:.0f}%）")
        for tr in trade_rows:
            append_csv(ps["trades"], tr)

    # ---------- 4. 生成今日信号（明日开盘执行）----------
    print("[4/5] 生成明日信号…")
    keep_n = int(cfg["strategy"]["top_k"]) * 2
    keep_codes = set(recs.head(keep_n)["code"].tolist())

    class _PF:  # 轻量适配器，让 plan 里的决策函数可直接复用
        def __init__(self, p):
            self.positions = p.positions
            self.cash = p.cash
            self.codes = lambda: p.codes()
            self.summary = p.summary

    pf = _PF(ledger)
    sells = P.sell_decisions(pf, feat, None, keep_codes, cfg, regime)
    sell_codes = {s["code"] for s in sells}
    holds = [p for p in ledger.positions if p["code"] not in sell_codes]
    buys = P.buy_decisions(recs, feat, pf, cfg, regime, sells)

    signals = []
    for s in sells:
        signals.append(dict(action="SELL", code=s["code"], symbol=to_sina(s["code"]),
                            name=s["name"], reason=f"{s['action']}：{s['reason']}"))
    for bd in buys:
        signals.append(dict(action="BUY", code=bd["code"], symbol=to_sina(bd["code"]),
                            name=bd["name"], shares=bd["shares"], limit=bd["buy_max"],
                            stop=bd["stop"], days=bd["days"]))
    save_json(ps["pending"], dict(generated=today, signals=signals))
    print(f"      明日待执行 {len(signals)} 条（买 {len(buys)} / 卖 {len(sells)}）")

    # ---------- 5. 存档今日推荐（用于事后评估信号质量）----------
    if not dry:
        # 同日重复运行先清掉旧记录，避免重复追加
        if os.path.exists(ps["picks"]):
            pk = pd.read_csv(ps["picks"], dtype={"code": str})
            pk = pk[pk["date"].astype(str) != today]
            pk.to_csv(ps["picks"], index=False)
        for i, r in enumerate(recs.head(int(cfg["strategy"]["top_k"]) * 2).itertuples(index=False), 1):
            append_csv(ps["picks"], dict(date=today, rank=i, code=r.code, name=r.name,
                                         score=round(float(r.score), 3), risk=r.risk_level,
                                         price=float(r.price), p10=r.p10))

    # ---------- 输出 ----------
    from src.paper_report import build_paper_page
    out = build_paper_page(cfg, ledger, ps, regime, today, buys, sells, holds, signals)
    print(f"[5/5] 纸面账户页：{out}")
    print(f"\n纸面账户：总资产 ¥{summary['total']:,.0f}  现金 ¥{summary['cash']:,.0f}  "
          f"仓位 {summary['exposure']*100:.0f}%  累计 {summary['total_ret']*100:+.2f}%")
    return out


if __name__ == "__main__":
    main()
