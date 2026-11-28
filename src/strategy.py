"""策略层：因子计算、可调评分、风险等级、条件概率估计。

严格防未来函数的做法：
- 所有特征只用"当前及更早"的数据滚动计算（rolling / shift 只向过去看）。
- 概率估计的"状态"用 t 时刻可得数据构造，"结果"是 t 之后 h 日的涨跌，
  二者不重叠，因此不存在用到未来信息的问题。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """给单只股票的日线加上因子列（全部为 point-in-time）。"""
    d = df.copy()
    c = d["close"]
    d["ret1"] = c.pct_change()
    d["ma20"] = c.rolling(20).mean()
    d["ma60"] = c.rolling(60).mean()
    d["mom20"] = c / c.shift(20) - 1
    d["mom60"] = c / c.shift(60) - 1
    d["vol20"] = d["ret1"].rolling(20).std() * np.sqrt(252)
    d["vol_ratio"] = d["volume"].rolling(5).mean() / d["volume"].rolling(20).mean()
    d["dd60"] = c / c.rolling(60).max() - 1
    d["amount_ma20"] = d["amount"].rolling(20).mean()
    d["trend"] = ((c > d["ma20"]).astype(float) + (d["ma20"] > d["ma60"]).astype(float)) / 2
    d["atr_pct"] = (d["high"] - d["low"]).rolling(20).mean() / c
    return d


FEATURE_MAP = {
    "momentum_20": "mom20",
    "momentum_60": "mom60",
    "trend": "trend",
    "volume": "vol_ratio",
    "volatility": "vol20",
    "drawdown": "dd60",
    # —— 估值/财务因子（point-in-time，见 fundamentals.py）——
    "value_pb": "pb",
    "value_ep": "ep",
    "quality_roe": "roe",
    "quality_margin": "gross_margin",
    "growth": "profit_yoy",
}


def attach_fundamentals(df: pd.DataFrame, panel_code: pd.DataFrame) -> pd.DataFrame:
    """把 PIT 对齐后的财务数据与估值接到日线上。

    估值必须用**不复权价**：df 应含 raw_close 列（不复权收盘），
    否则后复权价会把 PB 系统性放大。
    """
    from . import fundamentals as F

    if panel_code is None or len(panel_code) == 0:
        d = df.copy()
        for c in ("pb", "ep", "roe", "gross_margin", "rev_yoy", "profit_yoy"):
            d[c] = np.nan
        return d

    d = df.copy()
    f = F.pit_attach(d["date"], panel_code)
    for c in ("eps", "bps", "roe", "gross_margin", "rev_yoy", "profit_yoy", "report_date", "avail_date"):
        d[c] = f[c].values if c in f.columns else np.nan

    px = d["raw_close"] if "raw_close" in d.columns else d["close"]
    pb, ep = F.valuation(px, d["bps"], d["eps"], d["report_date"])
    d["pb"], d["ep"] = pb, ep
    return d


def score_frame(rows: pd.DataFrame, weights: dict) -> pd.Series:
    """对一组股票的最新特征做横截面 z-score 加权。缺失因子按中性(0)处理。"""
    z = {}
    for k, col in FEATURE_MAP.items():
        if col not in rows.columns:
            continue
        v = pd.to_numeric(rows[col], errors="coerce")
        # 极端值先裁剪，避免个别异常值把 z-score 拉爆
        if len(v.dropna()) >= 5:
            lo, hi = v.quantile(0.02), v.quantile(0.98)
            v = v.clip(lo, hi)
        mu, sd = v.mean(), v.std()
        z[k] = (v - mu) / (sd + 1e-9) if sd and sd > 0 else pd.Series(0.0, index=rows.index)
        z[k] = z[k].fillna(0.0)  # 财务数据缺失 → 中性，不给额外奖惩
    s = pd.Series(0.0, index=rows.index)
    for k, w in weights.items():
        if k in z:
            s = s + float(w) * z[k]
    return s


def risk_level(row, cfg: dict):
    """返回 (等级 A-E, 风险分 1-5)。波动与回撤各占权重。"""
    rk = cfg["risk"]
    vol = float(row["vol20"])
    dd = abs(float(row["dd60"]))

    if vol <= rk["vol_low"]:
        s1 = 1.0
    elif vol >= rk["vol_high"]:
        s1 = 5.0
    else:
        s1 = 1 + 4 * (vol - rk["vol_low"]) / (rk["vol_high"] - rk["vol_low"])

    lo, hi = abs(rk["dd_low"]), abs(rk["dd_high"])
    if dd <= lo:
        s2 = 1.0
    elif dd >= hi:
        s2 = 5.0
    else:
        s2 = 1 + 4 * (dd - lo) / (hi - lo)

    score = 0.6 * s1 + 0.4 * s2
    level = "A" if score < 1.8 else "B" if score < 2.6 else "C" if score < 3.4 else "D" if score < 4.2 else "E"
    return level, round(score, 2)


def wilson_ci(p: float, n: int, z: float = 1.96):
    """二项比例的 Wilson 置信区间。"""
    if n == 0:
        return (0.0, 1.0)
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def prob_up(df: pd.DataFrame, horizons, min_sample: int = 20) -> dict:
    """条件概率：在当前"趋势/动量"状态下，历史上未来 h 日上涨的频率。

    状态 = (收盘>MA20, MA20>MA60, 20日动量>0) 三个布尔值 → 8 种组合。
    返回 {h: {p, n, ci_low, ci_high, enough}}
    """
    d = df.copy()
    c = d["close"]
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60).mean()
    mom20 = c / c.shift(20) - 1
    state = (c > ma20).astype(int) * 4 + (ma20 > ma60).astype(int) * 2 + (mom20 > 0).astype(int)
    cur_state = state.iloc[-1]

    res = {}
    for h in horizons:
        fwd = c.shift(-h) / c - 1
        mask = (state == cur_state) & fwd.notna()
        n = int(mask.sum())
        if n == 0:
            res[h] = {"p": None, "n": 0, "ci_low": None, "ci_high": None, "enough": False}
            continue
        p = float((fwd[mask] > 0).mean())
        lo, hi = wilson_ci(p, n)
        res[h] = {"p": p, "n": n, "ci_low": lo, "ci_high": hi, "enough": n >= min_sample}
    return res


def select_pool(feat: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """point-in-time 选池：先按价格上限过滤，再取成交额前 N。

    价格必须用**不复权价**（raw_close）。后复权价把历年分红再投资算了进去，
    工商银行的 hfq 收盘可能是真实价的十倍以上，拿它筛「10 元以下」
    会筛出一堆真实价格三四十元的股票，等于没筛。

    过滤用的是 T 日收盘价，T+1 才成交，不构成未来函数。
    """
    uni = cfg.get("universe", {}) or {}
    d = feat
    cap = float(uni.get("max_price") or 0)
    if cap > 0:
        col = "raw_close" if "raw_close" in d.columns else "close"
        if col in d.columns:
            d = d[d[col].notna() & (d[col] <= cap)]
    if len(d) == 0:
        return d
    liq = d["amount_ma20"].dropna().sort_values(ascending=False)
    return d.loc[liq.head(int(uni["prefilter_top_n"])).index]


def prepare(df: pd.DataFrame, raw_df: pd.DataFrame | None = None,
            panel_code: pd.DataFrame | None = None) -> pd.DataFrame:
    """统一的特征准备：技术因子 + 财务/估值因子。实盘与回测共用，保证口径一致。"""
    d = df.copy()
    if raw_df is not None and "close" in raw_df.columns:
        d = d.merge(
            raw_df[["date", "close"]].rename(columns={"close": "raw_close"}),
            on="date", how="left",
        )
    if panel_code is not None and len(panel_code):
        d = attach_fundamentals(d, panel_code)
    return add_features(d)


def latest_features(f: pd.DataFrame):
    """取最后一根 K 线的特征（要求技术因子非空）。仅返回数值型因子列。

    入参应是 prepare() 的输出。财务因子缺失时不丢弃该股，只在评分时按中性处理。
    """
    need = ["mom20", "mom60", "vol20", "vol_ratio", "dd60", "trend"]
    f = f.dropna(subset=need)
    if len(f) == 0:
        return None
    r = f.iloc[-1]
    num_cols = [c for c in f.columns if pd.api.types.is_numeric_dtype(f[c])]
    return r[num_cols]
