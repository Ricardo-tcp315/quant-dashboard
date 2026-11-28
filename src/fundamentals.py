"""财务与估值因子（严格 point-in-time，杜绝财报未来函数）。

核心难点：财报有「报告期」和「公告日」两个时间，用错就是未来函数。
  例：2026 三季报的报告期是 2026-09-30，但直到 2026-10-29 才公告。
      若在 10 月初就用这份数据，等于偷看了未来。

本模块的对齐规则：
  可用日 = min(法定披露截止日, 最新公告日期)
  - 法定截止日：Q1→4/30、半年报→8/31、Q3→10/31、年报→次年4/30（证监会规定的最晚时限）
  - 取 min 的原因：公告日通常早于截止日（更精确）；但历史期的"最新公告日期"
    可能被后续财报修正污染成很晚的日期，此时用法定截止日兜底，既不丢信息也不会偷看未来。

估值因子必须用**不复权价**计算：后复权价被历次分红送股放大，
用它除以每股净资产得到的不是真实 PB。因此单独加载不复权日线。
"""
from __future__ import annotations

import os
import time
import warnings
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import akshare as ak
import numpy as np
import pandas as pd

# 报告期 → 法定披露截止日（月/日）
DEADLINE = {(3, 31): (4, 30), (6, 30): (8, 31), (9, 30): (10, 31), (12, 31): (4, 30)}


def legal_deadline(report_date: str) -> str:
    """报告期 → 法定最晚披露日。年报是次年 4 月 30 日。"""
    y, m, d = int(report_date[:4]), int(report_date[4:6]), int(report_date[6:8])
    mm, dd = DEADLINE.get((m, d), (m + 3, 30))
    if (m, d) == (12, 31):
        return f"{y + 1}-04-30"
    return f"{y}-{mm:02d}-{dd:02d}"


def quarter_list(start: str = "20230101", end: str | None = None) -> list[str]:
    """生成季度报告期列表（YYYYMMDD）。"""
    end = end or pd.Timestamp.today().strftime("%Y%m%d")
    qs = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        for md in ("0331", "0630", "0930", "1231"):
            d = f"{y}{md}"
            if start <= d <= end:
                qs.append(d)
    return qs


def fetch_quarter(report_date: str, cache_dir: str = "cache/fund") -> pd.DataFrame | None:
    """拉取某报告期的全市场财务快照（带缓存）。"""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"yjbb_{report_date}.csv")
    if os.path.exists(path):
        try:
            return pd.read_csv(path, dtype={"code": str})
        except Exception:
            pass
    try:
        buf = StringIO()
        with redirect_stdout(buf), redirect_stderr(buf), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = ak.stock_yjbb_em(date=report_date)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    keep = {
        "股票代码": "code", "每股收益": "eps", "每股净资产": "bps",
        "净资产收益率": "roe", "销售毛利率": "gross_margin",
        "营业总收入-同比增长": "rev_yoy", "净利润-同比增长": "profit_yoy",
        "最新公告日期": "notice", "所处行业": "industry",
    }
    df = df.rename(columns={k: v for k, v in keep.items() if k in df.columns})
    cols = [c for c in keep.values() if c in df.columns]
    df = df[cols].copy()
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["report_date"] = report_date
    for c in ("eps", "bps", "roe", "gross_margin", "rev_yoy", "profit_yoy"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # 可用日：min(法定截止日, 公告日)
    legal = legal_deadline(report_date)
    if "notice" in df:
        notice = pd.to_datetime(df["notice"], errors="coerce")
        legal_ts = pd.Timestamp(legal)
        avail = notice.where(notice.notna() & (notice < legal_ts), legal_ts)
        df["avail_date"] = avail.dt.strftime("%Y-%m-%d")
        df["notice"] = notice.dt.strftime("%Y-%m-%d")
    else:
        df["avail_date"] = legal
        df["notice"] = None
    df = df.drop_duplicates("code")
    df.to_csv(path, index=False)
    return df


def build_fund_panel(start: str = "20230101", cache_dir: str = "cache/fund",
                     sleep: float = 0.15) -> pd.DataFrame:
    """拼接多个季度的财务面板，长表格式：code, report_date, avail_date, eps, bps, roe..."""
    frames = []
    for q in quarter_list(start):
        df = fetch_quarter(q, cache_dir)
        if df is not None and len(df):
            frames.append(df)
        time.sleep(sleep)
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    panel["avail_ts"] = pd.to_datetime(panel["avail_date"], errors="coerce")
    return panel.dropna(subset=["avail_ts"]).sort_values(["code", "avail_ts"])


def pit_attach(dates: pd.Series, panel_code: pd.DataFrame) -> pd.DataFrame:
    """把某只股票的财务数据按 point-in-time 对齐到每个交易日。

    dates: 交易日序列（升序，datetime）
    panel_code: 该股票在该时段内的财务面板（需含 avail_ts 与指标列）
    返回与 dates 等长的 DataFrame，每行是"当日已知的最新一份财报"。
    """
    cols = ["eps", "bps", "roe", "gross_margin", "rev_yoy", "profit_yoy",
            "avail_date", "avail_ts", "report_date"]
    use = panel_code[[c for c in cols if c in panel_code.columns]].copy()
    # 统一时间精度，避免 merge_asof 的 dtype 不匹配（s vs us vs ns）
    use["avail_ts"] = pd.to_datetime(use["avail_ts"]).astype("datetime64[ns]")
    left = pd.DataFrame({"date": pd.to_datetime(dates).astype("datetime64[ns]")}).sort_values("date")
    if len(use) == 0:
        out = left.copy()
        for c in cols[:-1]:
            out[c] = np.nan
        return out.reset_index(drop=True)
    # 只保留"在样本区间内可用"的记录，避免把太早的财报带进来
    use = use[(use["avail_ts"] <= left["date"].max())]
    out = pd.merge_asof(left, use.sort_values("avail_ts"), left_on="date",
                        right_on="avail_ts", direction="backward")
    return out.reset_index(drop=True)


def valuation(close_raw: pd.Series, bps: pd.Series, eps: pd.Series, report_date: pd.Series) -> tuple:
    """用不复权价算 PB 与年化 EP（盈利收益率）。

    EP 的年化：按报告期在年内的位置放大（Q1×4、半年×2、Q3×4/3、年报×1）。
    """
    px = pd.to_numeric(close_raw, errors="coerce")
    pb = px / bps.replace(0, np.nan)
    # 年内进度 → 年化系数
    months = pd.to_numeric(report_date.astype(str).str[4:6], errors="coerce")
    factor = {3: 4.0, 6: 2.0, 9: 4 / 3, 12: 1.0}
    k = months.map(lambda m: factor.get(int(m) if pd.notna(m) else 12, 1.0))
    eps_annual = pd.to_numeric(eps, errors="coerce") * k
    ep = eps_annual / px.replace(0, np.nan)
    # 极端值裁剪，防止负净资产/微利导致爆炸
    pb = pb.clip(0, 50)
    ep = ep.clip(-0.5, 0.5)
    return pb, ep
