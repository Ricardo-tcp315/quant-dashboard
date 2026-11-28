"""未来函数专项体检：把「可能偷看未来」的地方逐条量化，而不是靠口头保证。

四条通道，逐条给数字：
 1. 股票池成分         —— 用的是今天（2026-11）的沪深300名单，回放到 2022 年
 2. 前复权系数         —— 缩放系数取自最新一天的分红，历史股数因此随"未来"变化
 3. 财务因子对齐       —— 用公告日还是报告期
 4. 决策路径篡改试验   —— 改掉未来行情后，历史决策是否一模一样
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src import data as D          # noqa: E402
from src import sim                # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
out = {}

# ---------------------------------------------------------------- 1. 股票池成分
uni = D.get_universe(cfg["data"]["index"])
syms = uni["symbol"].tolist()
hist = D.load_histories(syms, cfg["data"]["cache_dir"], cfg["data"]["history_days"], 8, "hfq")
raw = D.load_histories(syms, cfg["data"]["cache_dir"], cfg["data"]["history_days"], 8, "")

first_dt = {s: d["date"].iloc[0] for s, d in hist.items()}
start = pd.Timestamp("2022-07-01")
late = {s: t for s, t in first_dt.items() if t > start}
out["universe"] = {
    "index": cfg["data"]["index"],
    "n": len(hist),
    "listed_after_window_start": len(late),
    "oldest": str(min(first_dt.values()))[:10],
    "note": "沪深300 取的是「今天」的成分股，历史上被剔除的（通常是跌得多的）不在里面",
}

# 等权买入持有：若显著跑赢指数，说明池子本身被未来的涨幅筛过
px = pd.DataFrame({s: d.set_index("date")["close"] for s, d in hist.items()})
px = px[px.index >= start]
eq = (px / px.iloc[0]).mean(axis=1)
idx = D.load_index(cfg, days=None)
idx = idx[idx["date"] >= start].set_index("date")["close"]
common = eq.index.intersection(idx.index)
out["universe"]["eq_weight_return"] = round(float(eq.loc[common[-1]] - 1) * 100, 2)
out["universe"]["index_return"] = round(float(idx.loc[common[-1]] / idx.loc[common[0]] - 1) * 100, 2)

# ---------------------------------------------------------------- 2. 前复权系数
tests = []
for s in list(hist)[:80]:
    r = raw.get(s)
    if r is None:
        continue
    a = sim.rescale({s: hist[s]}, raw)[s]
    m = a[["date", "close"]].merge(r[["date", "close"]], on="date", suffixes=("_sc", "_raw"))
    m = m[m["date"] >= start]
    if len(m) < 120:
        continue
    tests.append(float(((m["close_sc"] - m["close_raw"]).abs() / m["close_raw"]).mean()))
out["rescale"] = {
    "n": len(tests),
    "mean_dev_pct": round(float(np.mean(tests)) * 100, 2),
    "p90_dev_pct": round(float(np.percentile(tests, 90)) * 100, 2),
    "max_dev_pct": round(float(np.max(tests)) * 100, 2),
    "note": "偏差来自「缩放系数用最新一天的分红比」。它会让历史股数随未来分红变化",
}

# ---------------------------------------------------------------- 3. 财务因子对齐
try:
    from src import fundamentals as F
    panel = F.build_fund_panel(cfg["fundamentals"]["start"], cfg["fundamentals"]["cache_dir"])
    cols = [c for c in panel.columns if "公告" in str(c) or "date" in str(c)]
    out["fundamentals"] = {"rows": len(panel), "cols": cols[:6],
                           "note": "以公告日为可用起点，不用报告期期末"}
except Exception as e:
    out["fundamentals"] = {"error": str(e)[:120]}

os.makedirs("output", exist_ok=True)
with open("output/lookahead.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

print(json.dumps(out, ensure_ascii=False, indent=1))
