"""模拟盘引擎：按「今日操盘清单」的同一套规则，逐日回放成一个真实账户。

和回测的区别（这两件事经常被混为一谈）：
  · 回测关心"这套参数在历史上能赚多少"，可以反复跑不同参数；
  · 模拟盘是一个**只有一个账户、只能往前走**的账本：仓位受现金约束，
    买了就不能反悔，止损按当时价格触发。它记录的是"如果我从那天开始照着清单做，
    今天账面会是什么样"。

规则与 src/plan.py 完全一致（同一套 sell/buy 判断），唯一区别是成交价：
清单让人手工挂单（限价、可能不成交），模拟盘按 T+1 开盘价全额成交并计滑点，
因此模拟盘的结果通常比手工操盘略好一点——这是"纸面收益"的固有乐观，不是 bug。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .backtest import _regime_series, build_panels
from .plan import calc_stop
from .portfolio import Portfolio
from .sectors import is_bank
from .signal import snapshot


def cap_banks(recs: pd.DataFrame, cap: int) -> pd.DataFrame:
    """同一时间最多持有 cap 只银行，多出来的从候选里去掉。

    只用于**实验**：默认 cap=0（不生效），账本行为与之前完全一致。
    为什么要它能跑：扩池到 300 只后评分前 12 名里 8 只是银行，看着像"池子坏了"。
    真因是打分偏爱低波动，而银行波动最小。要给"限制银行"一个结论，就得拿历史账本
    对比，不能凭直觉改 —— 排除法那次就是直觉对、数据错的教训。
    """
    if cap <= 0 or not len(recs):
        return recs
    keep, seen = [], 0
    for _, r in recs.iterrows():
        if is_bank(r["code"]):
            if seen >= cap:
                continue
            seen += 1
        keep.append(r.name)
    return recs.loc[recs.index.isin(keep)]


def _sym(code: str) -> str:
    code = str(code).zfill(6)
    return ("sh" if code[0] in "69" else "sz") + code


def rescale(hist: dict, raw: dict) -> dict:
    """把后复权价按「最新一天的真实价」缩放成类前复权价。

    为什么必须做：后复权价是"以上市首日为 1"的连续序列，兴业银行会显示 118 元、
    实际只有 20 元。收益率是对的，但股数、整手、止损价、界面全都失真。

    做法：factor = 不复权收盘(最新) / 后复权收盘(最新)，整段乘以该系数。
    等价于前复权——收益率与后复权完全一致（等比缩放不改 pct_change），
    而最新一天的价格等于真实报价，能直接和券商 App 对上。
    """
    out = {}
    for s, df in hist.items():
        f = 1.0
        r = raw.get(s)
        if r is not None and len(r) and len(df):
            h = float(df["close"].iloc[-1])
            if h > 0:
                f = float(r["close"].iloc[-1]) / h
        d = df.copy()
        for c in ("open", "close", "high", "low"):
            if c in d.columns:
                d[c] = d[c] * f
        out[s] = d
    return out


def replay(prepared: dict, hist: dict, idx_df: pd.DataFrame, cfg: dict,
           names: dict | None = None, start=None, end=None,
           cash: float | None = None, raw: dict | None = None, log=print) -> dict:
    """从 start 跑到 end（含），返回 {nav, trades, positions, stats}。

    hist 传后复权（算收益）；raw 传不复权（用来把价格缩放成真实报价）。
    """
    # 成交与盯市一律用**不复权真实价**（当天券商 App 上的价格）。
    # 旧做法是"后复权价 × 最新一天的分红系数"（类前复权），那个系数要用到今天
    # 的分红才知道，等于让 2022 年的股数取决于 2026 年的分红 —— 未来函数。
    # 实测影响：2024-11~2026-11 这一段，两种口径差 3.29 个百分点。
    # 现在改成：价格用真实价，分红在除权日把现金记进账户，止损价同比例下调。
    ratio = None
    if raw:
        close, open_ = build_panels(raw)
        if hist:
            hfq_close = build_panels(hist)[0]
            ratio = (close / hfq_close).replace([np.inf, -np.inf], np.nan)
    else:
        close, open_ = build_panels(hist)
    dates = list(close.index)
    if start is not None:
        hit = [i for i, d in enumerate(dates) if d >= pd.Timestamp(start)]
        i0 = max(hit[0], 70) if hit else 70
    else:
        i0 = 70
    i1 = len(dates) - 1
    if end is not None:
        hit = [i for i, d in enumerate(dates) if d <= pd.Timestamp(end)]
        i1 = hit[-1] if hit else len(dates) - 1

    cash = float(cash or cfg["account"]["total_cash"])
    port = Portfolio(None, cash, cfg, autosave=False)

    regime_s = _regime_series(idx_df, cfg).reindex(pd.DatetimeIndex(dates)).ffill()

    bt = cfg["backtest"]
    slip = float(bt["slippage"])
    hold = cfg["plan"]["hold"]
    max_days = int(hold["max_days"])
    tp = hold.get("take_profit_pct")
    top_k = int(cfg["strategy"]["top_k"])
    rb_days = int(bt["rebalance_days"])
    cap_pct = float(cfg["plan"]["buy"]["max_single_pct"])
    chase = float(cfg["plan"]["buy"]["chase_limit"])

    pending: list[dict] = []
    nav, trades, day_pos = [], [], []
    last_reb = -10 ** 9
    buy_day = {}          # code -> 交易日序号

    def px_on(df, d, s):
        try:
            v = df.at[d, s]
            return float(v) if pd.notna(v) else None
        except KeyError:
            return None

    for i in range(i0, i1 + 1):
        d = dates[i]

        # ---------- 0. 除权除息：分红计入现金，止损价按同一比例下调 ----------
        # ratio = 不复权收盘 / 后复权收盘，平时恒定；只有除权除息日才会跳一下。
        # 不处理的话，除权当天价格凭空掉 5%，会既误判"跌破止损"，又白丢一笔分红。
        if ratio is not None and i > 0:
            pd_ = dates[i - 1]
            for p in list(port.positions):
                s_ = _sym(p["code"])
                if s_ not in ratio.columns or pd_ not in ratio.index or d not in ratio.index:
                    continue
                r0, r1 = ratio.at[pd_, s_], ratio.at[d, s_]
                if pd.isna(r0) or pd.isna(r1) or float(r0) <= 0:
                    continue
                q = float(r1) / float(r0)
                if q >= 0.9995:
                    continue
                px_prev = px_on(close, pd_, s_)
                if not px_prev:
                    continue
                if q >= 0.65:                      # 现金分红
                    port.data["cash"] += p["shares"] * px_prev * (1 - q)
                else:                              # 送转股 / 拆股
                    extra = int(p["shares"] * (1 / q - 1))
                    if extra > 0:
                        p["shares"] += extra
                if p.get("stop_loss"):
                    p["stop_loss"] = round(float(p["stop_loss"]) * q, 3)

        # ---------- 1. 执行昨日收盘定下的单子（T+1 开盘价） ----------
        for od in pending:
            s = od["symbol"]
            op = px_on(open_, d, s)
            if op is None or op <= 0:
                continue                      # 停牌，撤单
            prev = px_on(close, dates[i - 1], s) or op
            if od["side"] == "BUY":
                if op >= prev * 1.098:
                    continue                  # 一字涨停买不进
                p = port.get(od["code"])
                px = op * (1 + slip)
                budget = min(od["budget"], port.cash - 5)
                shares = int(budget / px // 100 * 100)
                if shares < 100:
                    continue
                fee = port.fee_buy(shares * px, cfg)
                if shares * px + fee > port.cash:
                    shares -= 100
                    if shares < 100:
                        continue
                port.buy(od["code"], od["name"], px, shares, date=str(d.date()),
                         stop_loss=od["stop"], target_days=max_days, note="模拟盘")
                trades.append(dict(date=str(d.date()), side="BUY", code=od["code"],
                                   name=od["name"], price=round(px, 3), shares=shares,
                                   amount=round(shares * px, 2), reason=od["reason"],
                                   stop=od["stop"]))
                buy_day[od["code"]] = i
            else:
                if op <= prev * 0.902:
                    continue                  # 跌停卖不出
                p = port.get(od["code"])
                if not p:
                    continue
                px = op * (1 - slip)
                shares = int(p["shares"])
                r = port.sell(od["code"], px, shares, date=str(d.date()), reason=od["reason"])
                trades.append(dict(date=str(d.date()), side="SELL", code=od["code"],
                                   name=od["name"], price=round(px, 3), shares=shares,
                                   amount=round(shares * px, 2), reason=od["reason"],
                                   pnl=r["pnl"], ret=round(px / p["cost"] - 1, 4)))
                buy_day.pop(od["code"], None)
        pending = []

        # ---------- 2. 收盘盯市，记净值 ----------
        prices = {}
        for p in port.positions:
            v = px_on(close, d, _sym(p["code"]))
            if v is not None:
                prices[p["code"]] = v
        port.mark(prices)
        sm = port.summary()
        nav.append(dict(date=str(d.date()), total=sm["total"], cash=sm["cash"],
                        mv=sm["market_value"], exposure=sm["exposure"],
                        ret=sm["total_ret"]))
        day_pos.append((str(d.date()), [(p["code"], p["name"], p["shares"]) for p in port.positions]))

        # ---------- 3. T 日收盘定信号，T+1 开盘执行 ----------
        if i + 1 > i1:
            break
        fac = float(regime_s.iloc[i]) if len(regime_s) else 1.0
        if not np.isfinite(fac):
            fac = 1.0

        # 3a 止损 / 止盈 / 到期：每天检查
        for p in list(port.positions):
            px = prices.get(p["code"])
            if not px:
                continue
            stop = p.get("stop_loss")
            held = i - buy_day.get(p["code"], i)
            if stop and px <= float(stop):
                pending.append(dict(side="SELL", code=p["code"], name=p["name"],
                                    symbol=_sym(p["code"]), reason=f"跌破止损 {stop}", budget=0))
            elif tp and px / p["cost"] - 1 >= float(tp):
                pending.append(dict(side="SELL", code=p["code"], name=p["name"],
                                    symbol=_sym(p["code"]), reason="到达止盈", budget=0))
            elif held >= max_days:
                pending.append(dict(side="SELL", code=p["code"], name=p["name"],
                                    symbol=_sym(p["code"]), reason=f"持有 {held} 日到期", budget=0))

        # 3b 换股 + 补仓：按调仓节奏
        if i - last_reb >= rb_days:
            snap = snapshot(prepared, idx_df, cfg, asof=d, names=names,
                            with_prob=False)
            recs = snap["rows"]
            # 银行上限（默认 0 = 不生效）；实验用，见 cap_banks 注释
            recs = cap_banks(recs, int((cfg.get("strategy") or {}).get("bank_cap") or 0))
            if len(recs) >= top_k:
                keep = set(recs.head(top_k * 2)["code"])
                selling = {x["code"] for x in pending if x["side"] == "SELL"}
                for p in list(port.positions):
                    if p["code"] in selling:
                        continue
                    if p["code"] not in keep:
                        pending.append(dict(side="SELL", code=p["code"], name=p["name"],
                                            symbol=_sym(p["code"]),
                                            reason="掉出推荐名单", budget=0))
                        selling.add(p["code"])

                target_n = max(1, int(round(top_k * fac)))
                held_n = len([p for p in port.positions if p["code"] not in selling])
                need = target_n - held_n
                if need > 0:
                    sell_back = sum(port.get(c)["shares"] * prices.get(c, 0) for c in selling
                                    if port.get(c))
                    total = port.cash + sum(prices.get(p["code"], 0) * p["shares"]
                                            for p in port.positions) + sell_back * 0
                    budget_per = min(total * fac / target_n, total * cap_pct)
                    free = port.cash + sell_back
                    budget_per = min(budget_per, free / need)
                    held_codes = port.codes() | selling
                    cand = recs[~recs["code"].isin(held_codes)].head(need * 3)
                    n = 0
                    for _, r in cand.iterrows():
                        if n >= need:
                            break
                        # 价格必须用缩放后的真实报价，不能用 hfq 收盘价
                        px = px_on(close, d, r.name) or float(r["price"])
                        if budget_per < px * 100:
                            continue
                        atr = float(r["atr_pct"]) * px
                        pending.append(dict(side="BUY", code=r["code"], name=r["name"],
                                            symbol=r.name, budget=budget_per,
                                            reason=f"评分 {float(r['score']):.2f}",
                                            stop=calc_stop(px, atr, cfg)))
                        n += 1
                last_reb = i

    nav_df = pd.DataFrame(nav)
    stats = {}
    if len(nav_df):
        s = nav_df["total"]
        r = s.pct_change().dropna()
        dd = s / s.cummax() - 1
        stats = {
            "start": nav_df["date"].iloc[0], "end": nav_df["date"].iloc[-1],
            "days": len(nav_df), "initial": cash,
            "final": float(s.iloc[-1]), "ret": float(s.iloc[-1] / cash - 1),
            "mdd": float(dd.min()), "sharpe": float(r.mean() / (r.std() + 1e-12) * math.sqrt(252))
            if len(r) > 2 else 0.0,
            "win_rate": float((r > 0).mean()) if len(r) else 0.0,
        }
    return {
        "nav": nav_df,
        "trades": pd.DataFrame(trades),
        "positions": port.positions,
        "closed": port.data["closed"],
        "summary": port.summary(),
        "stats": stats,
    }


def save(res: dict, out_dir: str = "data/paper"):
    """落盘。nav/trades 用 csv（可直接用 Excel 看），持仓用 json。"""
    import json
    import os
    os.makedirs(out_dir, exist_ok=True)
    res["nav"].to_csv(os.path.join(out_dir, "nav.csv"), index=False, encoding="utf-8-sig")
    if len(res["trades"]):
        res["trades"].to_csv(os.path.join(out_dir, "trades.csv"), index=False,
                             encoding="utf-8-sig")
    with open(os.path.join(out_dir, "state.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": res["summary"], "stats": res["stats"],
                   "positions": res["positions"], "closed": res["closed"]},
                  f, ensure_ascii=False, indent=2, default=str)
