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
    rows, meta, stale, hist_up = {}, {}, {}, {}
    asof64 = pd.Timestamp(asof).to_datetime64() if asof is not None else None
    for s, item in prepared.items():
        if isinstance(item, tuple):
            dv, d = item
            k = len(dv) - 1 if asof64 is None else int(
                np.searchsorted(dv, asof64, side="right")) - 1
            if k < 69:
                continue
            r = d.iloc[k]
            gap = 0 if asof64 is None else int((pd.Timestamp(asof) - pd.Timestamp(dv[k])).days)
        else:
            d = _cut(item, asof)
            if len(d) < 70:
                continue
            rr = latest_features(d)
            if rr is None:
                continue
            r = rr
            gap = 0 if asof is None else int(
                (pd.Timestamp(asof) - pd.Timestamp(d["date"].iloc[-1])).days)
        rows[s] = r
        stale[s] = gap
        if with_prob:
            hist_up[s] = (d, k) if isinstance(item, tuple) else (d, len(d) - 1)

    if not rows:
        return {"asof": str(asof), "rows": pd.DataFrame(), "regime": {}, "trade_dates": []}

    feat = pd.DataFrame(rows).T.astype(float)
    feat["stale_days"] = pd.Series(stale)

    # point-in-time 选池：价格上限（可选）+ 截至 asof 的 20 日均成交额前 N
    feat = select_pool(feat, cfg).copy()
    if len(feat) == 0:
        return {"asof": str(asof), "rows": pd.DataFrame(), "regime": {}, "trade_dates": []}

    feat["score"] = score_frame(feat, cfg["strategy"]["weights"])

    # 概率只对评分前列算：全量算 289 只没有意义，也拖慢回放
    if with_prob:
        top = feat["score"].sort_values(ascending=False).head(prob_top).index
        for s in top:
            d, k = hist_up.get(s, (None, None))
            if d is None:
                continue
            meta[s] = prob_up(d.iloc[:k + 1], cfg["probability"]["horizons"],
                              cfg["probability"]["min_sample"])

    # 名称与现价：实盘用实时行情，回放用当日收盘价
    out = []
    for s, r in feat.iterrows():
        q = (quotes or {}).get(s, {})
        # 没有实时报价时（离线/静态构建/接口抖动），必须退回**不复权价**。
        # 直接退回 r["close"] 是后复权价，兴业银行会显示成 118 元 —— 这个坑踩过一次。
        _p = q.get("price")
        if not _p:
            _rc = r.get("raw_close")
            _p = float(_rc) if _rc is not None and pd.notna(_rc) else float(r["close"])
        price = float(_p)
        lvl, rsc = risk_level(r, cfg)
        pr = meta.get(s, {})
        h = cfg["probability"]["horizons"]
        out.append({
            "symbol": s,
            "code": s[2:] if len(s) > 2 else s,
            "name": q.get("name") or (names or {}).get(s, ""),
            "price": price,
            "close": float(r["close"]),
            "pct": float(q.get("pct") or 0.0),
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

    first = next(iter(prepared.values()))
    if isinstance(first, tuple):
        dv0 = first[0]
        k0 = len(dv0) - 1 if asof64 is None else int(np.searchsorted(dv0, asof64, side="right")) - 1
        tdates = [str(x)[:10] for x in dv0[:max(k0 + 1, 0)]]
        last_date = str(pd.Timestamp(dv0[k0]).date()) if k0 >= 0 else ""
    else:
        cut0 = _cut(first, asof)
        tdates = [str(x)[:10] for x in cut0["date"].tolist()]
        last_date = str(cut0["date"].iloc[-1])[:10] if len(cut0) else ""

    return {
        "asof": str(pd.Timestamp(asof).date()) if asof is not None else last_date,
        "rows": df,
        "regime": regime,
        "trade_dates": tdates,
    }
