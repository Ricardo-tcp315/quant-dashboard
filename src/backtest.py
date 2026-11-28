"""回测 / 模拟撮合层：SimBroker

防未来函数的关键规则：
1. T 日收盘后用「截至 T 日」的数据算信号；
2. 统一在 T+1 日「开盘价」成交（不使用 T 日收盘价成交）；
3. 涨停无法买入、跌停无法卖出、停牌跳过；
4. 计佣金、最低佣金、印花税、滑点；
5. 全程使用后复权价（由 data 层保证）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .strategy import add_features, score_frame


def build_panels(histories: dict):
    closes, opens = {}, {}
    for s, df in histories.items():
        d = df.set_index("date")
        closes[s] = d["close"]
        opens[s] = d["open"]
    close = pd.DataFrame(closes).sort_index()
    open_ = pd.DataFrame(opens).sort_index()
    return close, open_


def _fees(amount: float, side: str, bt: dict) -> float:
    fee = max(amount * bt["commission"], bt["min_commission"])
    if side == "sell":
        fee += amount * bt["stamp_duty"]
    return fee


def _regime_series(index_df: pd.DataFrame, cfg: dict) -> pd.Series:
    """逐日计算目标仓位系数（只用当日及以前的数据，无未来函数）。"""
    if index_df is None or len(index_df) == 0:
        return pd.Series(dtype=float)
    d = index_df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)
    c = d["close"]
    mkt = cfg.get("plan", {}).get("market", {})
    ma_f = int(mkt.get("ma_fast", 20))
    ma_s = int(mkt.get("ma_slow", 60))
    exp = mkt.get("exposure", {"强势": 1.0, "修复": 0.7, "调整": 0.5, "弱势": 0.3})
    ma20 = c.rolling(ma_f).mean()
    ma60 = c.rolling(ma_s).mean()
    out = []
    for i in range(len(d)):
        px, a, b = c.iloc[i], ma20.iloc[i], ma60.iloc[i]
        if pd.isna(a) or pd.isna(b):
            out.append(1.0)
        elif px > a and a > b:
            out.append(float(exp.get("强势", 1.0)))
        elif px > a:
            out.append(float(exp.get("修复", 0.7)))
        elif a > b:
            out.append(float(exp.get("调整", 0.5)))
        else:
            out.append(float(exp.get("弱势", 0.3)))
    return pd.Series(out, index=d["date"])


def run_backtest(histories: dict, cfg: dict, feats: dict | None = None,
                 index_df: pd.DataFrame | None = None,
                 trade_start=None, trade_end=None,
                 weights: dict | None = None, top_k: int | None = None):
    """feats: 可选，预先 prepare() 好的特征表（含财务因子）。不传则只算技术因子。
    index_df: 可选，大盘指数日线。传入后按趋势动态调整仓位（与实盘清单一致）。
    trade_start / trade_end: 只在该区间内交易（walk-forward 用）。区间外数据仅作因子预热，
        因为每个调仓日只取 `f.loc[:d]`，天然不会用到未来数据。
    weights / top_k: 覆盖配置，用于参数搜索。
    """
    bt = cfg["backtest"]
    weights = weights if weights is not None else cfg["strategy"]["weights"]
    top_k = int(top_k) if top_k is not None else int(cfg["strategy"]["top_k"])

    close, open_ = build_panels(histories)
    dates = list(close.index)
    if len(dates) < 120:
        raise RuntimeError("历史数据不足，无法回测")

    if feats is None:
        feats = {s: add_features(df).set_index("date") for s, df in histories.items()}
    else:
        feats = {s: f.set_index("date") for s, f in feats.items()}

    regime = _regime_series(index_df, cfg) if index_df is not None else pd.Series(dtype=float)

    # ---- 交易区间：区间外只作因子预热，不产生成交 ----
    if trade_start is not None:
        hit = [k for k, dt in enumerate(dates) if dt >= pd.Timestamp(trade_start)]
        start_i = max(hit[0], 70) if hit else len(dates)
    else:
        start_i = max(70, len(dates) - int(bt["lookback_days"]))

    if trade_end is not None:
        hit = [k for k, dt in enumerate(dates) if dt <= pd.Timestamp(trade_end)]
        end_i = (hit[-1] + 1) if hit else len(dates)
    else:
        end_i = len(dates)
    end_i = min(end_i, len(dates))
    if start_i >= end_i:
        raise RuntimeError(f"交易区间为空：{trade_start} ~ {trade_end}")

    # 指数覆盖必须早于回测起点：否则前段 regime 缺失，`.get(d, 1.0)` 会静默按满仓处理，
    # 等于在一段区间内悄悄关掉择时，结论会被污染。宁可报错，不要降级。
    if len(regime) and regime.index[0] > dates[start_i]:
        raise ValueError(
            f"指数数据起点 {regime.index[0].date()} 晚于回测起点 {dates[start_i].date()}，"
            f"regime 将缺失；请加大 data.history_days（当前指数仅 {len(regime)} 日）")
    if len(regime):
        regime = regime.reindex(pd.DatetimeIndex(dates)).ffill()   # ffill 只用过去值，无未来函数

    cash = float(bt["start_cash"])
    positions = {}          # symbol -> shares
    equity, trades = [], []
    last_reb = -10 ** 9

    for i in range(start_i, end_i):
        d = dates[i]
        # ---- 按收盘价盯市 ----
        mv = 0.0
        for s, sh in positions.items():
            px = close.loc[d, s] if s in close.columns else np.nan
            if pd.isna(px):
                px = close[s].loc[:d].dropna().iloc[-1] if s in close.columns else 0
            mv += sh * float(px)
        equity.append((d, cash + mv))

        # ---- 调仓：T 日收盘算信号，T+1 开盘成交 ----
        if (i - last_reb >= int(bt["rebalance_days"])) and (i + 1 < end_i):
            rows = {}
            for s, f in feats.items():
                sub = f.loc[:d]
                if len(sub) < 70:
                    continue
                r = sub.iloc[-1]
                if pd.isna(r.get("mom20")) or pd.isna(r.get("mom60")) or pd.isna(r.get("vol20")):
                    continue
                rows[s] = r
            if len(rows) >= top_k:
                rows = pd.DataFrame(rows).T
                # ---- 关键：按"截至 T 日的 20 日均成交额"动态选池（point-in-time）----
                rows = rows.dropna(subset=["amount_ma20"])
                rows = rows.sort_values("amount_ma20", ascending=False).head(int(cfg["universe"]["prefilter_top_n"]))
                if len(rows) < top_k:
                    continue
                sc = score_frame(rows, weights)
                target = sc.sort_values(ascending=False).head(top_k).index.tolist()

                nd = dates[i + 1]
                # ---- 先全部卖出（T+1 已满足：持仓至少隔日） ----
                for s in list(positions):
                    px = open_.loc[nd, s] if s in open_.columns else np.nan
                    if pd.isna(px) or px <= 0:
                        continue  # 停牌，卖不出，保留
                    prev = close[s].loc[:dates[i]].dropna()
                    if len(prev) > 0 and px <= float(prev.iloc[-1]) * 0.902:
                        continue  # 跌停附近，卖不出
                    shs = positions.pop(s)
                    sell_px = float(px) * (1 - bt["slippage"])
                    amt = shs * sell_px
                    fee = _fees(amt, "sell", bt)
                    cash += amt - fee
                    trades.append((nd, "SELL", s, shs, sell_px, amt, fee))

                # ---- 等权买入目标（按大盘趋势系数控制总投入，与实盘口径一致）----
                if target:
                    fac = float(regime.get(pd.Timestamp(d), np.nan)) if len(regime) else 1.0
                    if not np.isfinite(fac):
                        fac = 1.0
                    per = cash * fac / len(target)
                    for s in target:
                        px = open_.loc[nd, s] if s in open_.columns else np.nan
                        if pd.isna(px) or px <= 0:
                            continue
                        prev = close[s].loc[:dates[i]].dropna()
                        if len(prev) > 0 and px >= float(prev.iloc[-1]) * 1.098:
                            continue  # 涨停附近，买不进
                        buy_px = float(px) * (1 + bt["slippage"])
                        shs = int(per / buy_px // 100 * 100)
                        if shs <= 0:
                            continue
                        amt = shs * buy_px
                        fee = _fees(amt, "buy", bt)
                        if amt + fee <= cash:
                            cash -= amt + fee
                            positions[s] = positions.get(s, 0) + shs
                            trades.append((nd, "BUY", s, shs, buy_px, amt, fee))
                last_reb = i

    eq = pd.DataFrame(equity, columns=["date", "equity"]).set_index("date")

    # ---- 基准：同池等权买入持有（严格限定在交易区间内，避免区间外数据混入）----
    sub = close.loc[eq.index[0]:eq.index[-1], [s for s in histories if s in close.columns]]
    norm = sub.ffill() / sub.ffill().iloc[0]
    bench = norm.mean(axis=1) * bt["start_cash"]

    metrics = compute_metrics(eq["equity"])
    metrics["bench_return"] = float(bench.iloc[-1] / bench.iloc[0] - 1)
    metrics["excess"] = metrics["total_return"] - metrics["bench_return"]
    return eq, bench, pd.DataFrame(trades, columns=["date", "side", "symbol", "shares", "price", "amount", "fee"]), metrics


def compute_metrics(eq: pd.Series) -> dict:
    eq = eq.dropna()
    ret = eq.pct_change().dropna()
    total = float(eq.iloc[-1] / eq.iloc[0] - 1)
    n = len(eq)
    ann = float((1 + total) ** (252 / max(n, 1)) - 1)
    roll_max = eq.cummax()
    dd = eq / roll_max - 1
    mdd = float(dd.min())
    sharpe = float(ret.mean() / (ret.std() + 1e-12) * np.sqrt(252))
    win = float((ret > 0).mean())
    vol = float(ret.std() * np.sqrt(252))
    return {
        "total_return": total,
        "annual_return": ann,
        "max_drawdown": mdd,
        "sharpe": sharpe,
        "win_rate": win,
        "annual_vol": vol,
        "days": n,
        "start": str(eq.index[0].date()),
        "end": str(eq.index[-1].date()),
        "final_equity": float(eq.iloc[-1]),
    }
