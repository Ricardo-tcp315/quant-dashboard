"""信号快照：给定「截至哪一天」，产出那一天的完整决策输入。

为什么单独抽一层：
  实盘（今天）和模拟盘回放（历史某天）必须是**同一套代码**，否则两边规则一旦分叉，
  回放出来的净值就不能代表实盘会怎样。这个模块唯一的职责就是把
  「某天收盘时能看到的一切」整理成一张表。

防未来函数的三道闸：
  1. 所有 DataFrame 先按 date <= asof 截断，再算特征/评分；
  2. 概率统计（prob_up）用截断后的序列，shift(-h) 只会落在已实现的区间内；
  3. 大盘 regime 同样只取 asof 及以前。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .plan import market_regime
from .strategy import (latest_features, prob_up, risk_level, score_frame,
                       select_pool)

NEED = ["mom20", "mom60", "vol20", "vol_ratio", "dd60", "trend"]


def compact(prepared: dict) -> dict:
    """把 prepare() 的输出压成「只保留因子有效行 + 日期数组」。

    回放 1000 天、每天对 289 只做布尔过滤 + dropna，会把扫描变成 O(天数×股票数×行数)。
    预先算好有效行，之后用 searchsorted 二分定位，单次取数从毫秒级降到微秒级。
    """
    out = {}
    for s, df in prepared.items():
        d = df.dropna(subset=NEED)
        if len(d) < 70:
            continue
        num = d.drop(columns=["date"], errors="ignore")
        num = num[[c for c in num.columns if pd.api.types.is_numeric_dtype(num[c])]]
        out[s] = (d["date"].values.astype("datetime64[ns]"), num.reset_index(drop=True))
    return out


def _cut(df: pd.DataFrame, asof) -> pd.DataFrame:
    if asof is None:
        return df
    return df[df["date"] <= pd.Timestamp(asof)]


def snapshot(prepared: dict, idx_df: pd.DataFrame, cfg: dict, asof=None,
             names: dict | None = None, quotes: dict | None = None,
             with_prob: bool = True, prob_top: int = 25) -> dict:
    """prepared 需先经 compact() 处理（回放路径）；实盘也可直接传原始 df。"""
    """返回某日收盘的信号快照。

    prepared: {symbol: prepare() 输出}（含 date 列）
    idx_df  : 指数日线
    asof    : 截止日；None 表示用最新一根 K 线（实盘）
    quotes  : {symbol: {name, price, pct}} 实时行情；回放时传 None，用当日收盘价
    with_prob: 是否计算 5/10/20 日上涨概率（只对评分前列计算，控制耗时）

    → dict(asof, rows=DataFrame(index=symbol), regime=dict, trade_dates=list)
    """
    rows, meta, stale, hist_up, bars = {}, {}, {}, {}, {}

    # ---- 先定「评估基准日」，再逐只对齐 ----
    # 以前 asof=None 时直接拿 prepared 里第一只股票的最后一根 K 线当日期：
    #   ① dict 顺序是随机的，那只有停牌，整个系统就认为「今天是那一天」；
    #   ② 每只票的 gap 硬写成 0，于是「行情停更多少天」这条硬约束在实盘路径永远不触发。
    # 结果是：页头写着某个日期，价格却是另一个日期的盘口价，两个日期混在一行里。
    asof64 = pd.Timestamp(asof).to_datetime64() if asof is not None else None

    def _last_date(item) -> pd.Timestamp | None:
        if isinstance(item, tuple):
            dv, _ = item
            if asof64 is None:
                return pd.Timestamp(dv[-1]) if len(dv) else None
            k = int(np.searchsorted(dv, asof64, side="right")) - 1
            return pd.Timestamp(dv[k]) if k >= 0 else None
        d = _cut(item, asof)
        return pd.Timestamp(d["date"].iloc[-1]) if len(d) else None

    bar_dates = {s: _last_date(it) for s, it in prepared.items()}
    bar_dates = {s: d for s, d in bar_dates.items() if d is not None}

    # 交易日历：优先用指数（不受个股停牌影响），没有就退化到个股日期并集
    if idx_df is not None and len(idx_df):
        cal = np.sort(pd.to_datetime(_cut(idx_df, asof)["date"]).values.astype("datetime64[D]"))
    else:
        cal = np.array([], dtype="datetime64[D]")
    max_bar = max(bar_dates.values()) if bar_dates else None

    if asof is not None:
        ref = pd.Timestamp(asof)
    else:
        # 实盘：基准日 = 指数最后一根 K 线 与 个股最新 K 线 的较晚者（谁新用谁，但绝不取随机一只）
        idx_last = pd.Timestamp(cal[-1]) if len(cal) else None
        cands = [x for x in (idx_last, max_bar) if x is not None]
        ref = max(cands) if cands else None
    if ref is None:
        return {"asof": "", "rows": pd.DataFrame(), "regime": {}, "trade_dates": []}

    if not len(cal):
        cal = np.sort(np.array([np.datetime64(x, "D") for x in bar_dates.values()]))

    def _gap_td(d0: pd.Timestamp) -> int:
        """d0 之后到基准日之间隔了几个交易日（0 = 基准日当天有 K 线）。"""
        a = np.searchsorted(cal, np.datetime64(d0.date(), "D"), side="right")
        b = np.searchsorted(cal, np.datetime64(ref.date(), "D"), side="right")
        return int(max(0, b - a))

    for s, item in prepared.items():
        if isinstance(item, tuple):
            dv, d = item
            k = len(dv) - 1 if asof64 is None else int(
                np.searchsorted(dv, asof64, side="right")) - 1
            if k < 69:
                continue
            r = d.iloc[k]
            bar = pd.Timestamp(dv[k])
        else:
            d = _cut(item, asof)
            if len(d) < 70:
                continue
            rr = latest_features(d)
            if rr is None:
                continue
            r = rr
            bar = pd.Timestamp(d["date"].iloc[-1])
        rows[s] = r
        bars[s] = bar
        stale[s] = _gap_td(bar)
        if with_prob:
            hist_up[s] = (d, k) if isinstance(item, tuple) else (d, len(d) - 1)

    if not rows:
        return {"asof": str(ref.date()), "rows": pd.DataFrame(), "regime": {},
                "trade_dates": [], "data_date": str(ref.date())}

    feat = pd.DataFrame(rows).T.astype(float)
    feat["stale_days"] = pd.Series(stale)
    feat["bar_date"] = pd.Series({s: str(b.date()) for s, b in bars.items()})

    # ---- 数据陈旧的一律剔除，不参与评分、不下单 ----
    # 以前「抓取失败就用旧缓存」是静默的：停牌/接口挂了，旧价照样当今日价用。
    # 现在超过 max_stale_days 个交易日没有新 K 线的，直接出局，并记录剔除了几只。
    max_stale = int((cfg.get("universe") or {}).get("max_stale_days", 5) or 5)
    n_stale = int((feat["stale_days"] > max_stale).sum())
    if n_stale:
        feat = feat[feat["stale_days"] <= max_stale]
    if len(feat) == 0:
        return {"asof": str(ref.date()), "rows": pd.DataFrame(), "regime": {},
                "trade_dates": [], "dropped_stale": n_stale, "data_date": str(ref.date())}

    # point-in-time 选池：价格上限（可选）+ 截至 asof 的 20 日均成交额前 N
    feat = select_pool(feat, cfg).copy()
    if len(feat) == 0:
        return {"asof": str(ref.date()), "rows": pd.DataFrame(), "regime": {},
                "trade_dates": [], "dropped_stale": n_stale, "data_date": str(ref.date())}

    feat["score"] = score_frame(feat, cfg["strategy"]["weights"])

    # 概率只对评分前列算：全量算几百只没有意义，也拖慢回放
    if with_prob:
        top = feat["score"].sort_values(ascending=False).head(prob_top).index
        for s in top:
            d, k = hist_up.get(s, (None, None))
            if d is None:
                continue
            meta[s] = prob_up(d.iloc[:k + 1], cfg["probability"]["horizons"],
                              cfg["probability"]["min_sample"])

    # 名称与价格：**价格必须与评估基准日同期**。
    # 以前的写法是「有盘口价就用盘口价」——盘中跑一次，页面上价格是今天的实时价，
    # 而评分、止损、买入上限全是上一交易日收盘算出来的，两个日期混在同一行里。
    # 现在只有盘口日期 == 基准日 才采用盘口价（此时它就是当日收盘价），
    # 否则一律用基准日的不复权收盘价；盘口价另存 live_price，只作展示参考。
    out = []
    for s, r in feat.iterrows():
        q = (quotes or {}).get(s, {})
        qd = str(q.get("date") or "")[:10]
        bd = str(r.get("bar_date") or str(ref.date()))[:10]
        same_day = bool(q.get("price")) and qd == bd
        # 没有同期报价时，必须退回**不复权价**。直接退回 r["close"] 是后复权价，
        # 兴业银行会显示成 118 元 —— 这个坑踩过一次。
        _rc = r.get("raw_close")
        close_px = float(_rc) if _rc is not None and pd.notna(_rc) else float(r["close"])
        price = float(q["price"]) if same_day else close_px
        lvl, rsc = risk_level(r, cfg)
        pr = meta.get(s, {})
        h = cfg["probability"]["horizons"]
        out.append({
            "symbol": s,
            "code": s[2:] if len(s) > 2 else s,
            "name": q.get("name") or (names or {}).get(s, ""),
            "price": price,
            "price_date": bd,
            "price_src": "quote" if same_day else "close",
            "live_price": float(q["price"]) if q.get("price") else None,
            "quote_date": qd or None,
            "quote_time": (str(q.get("time") or "")[:8] or None),
            "close": float(r["close"]),
            # 涨跌幅一律取盘口口径：盘中就是「相对昨收」，收盘后就是当日涨跌。
            # 以前只在 same_day 时才填，导致盘中这一列全是 0，看起来像"今天没动"。
            "pct": float(q.get("pct") or 0.0) if q.get("price") else 0.0,
            "score": float(r["score"]),
            "risk_level": lvl,
            "risk_score": int(rsc),
            "vol20": float(r.get("vol20") or 0),
            "dd60": float(r.get("dd60") or 0),
            "mom20": float(r.get("mom20") or 0),
            "amount_ma20": float(r.get("amount_ma20") or 0),
            "atr_pct": float(r.get("atr_pct") or 0),
            "stale_days": int(r.get("stale_days") or 0),
            "p5": (pr.get(h[0], {}) or {}).get("p"),
            "p10": (pr.get(h[1], {}) or {}).get("p"),
            "p20": (pr.get(h[2], {}) or {}).get("p"),
            "n20": (pr.get(h[2], {}) or {}).get("n"),
        })
    df = pd.DataFrame(out).set_index("symbol").sort_values("score", ascending=False)

    ix = _cut(idx_df, asof) if idx_df is not None else None
    regime = market_regime(ix, cfg) if ix is not None and len(ix) >= 61 else {}

    # 交易日序列：以基准日为准，不再随机取 prepared 里的第一只
    tdates = [str(x)[:10] for x in cal if x <= np.datetime64(ref.date(), "D")]
    last_date = str(ref.date())

    return {
        "asof": last_date,
        "data_date": last_date,
        "rows": df,
        "regime": regime,
        "trade_dates": tdates,
        "dropped_stale": n_stale,
    }
