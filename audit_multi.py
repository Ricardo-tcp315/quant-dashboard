"""未来函数审计（多检查日版）：一次跑 6 个检查日，逐个证明"改掉未来不影响历史决策"。

比单点审计强的地方：
  · 6 个检查日覆盖不同市况，避免"恰好那天没问题"
  · 同时验证两条路径：回放引擎（replay）与实盘信号（snapshot）
  · 篡改幅度更大（价格 ×1.5、成交量 ×3），并同步篡改不复权价与指数
"""
from __future__ import annotations

import json
import os
import sys
import time

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src import data as D          # noqa: E402
from src import fundamentals as F  # noqa: E402
from src import sim                # noqa: E402
from src.signal import compact, snapshot  # noqa: E402
from src.strategy import prepare   # noqa: E402

CUTOFFS = ["2024-12-31", "2025-03-31", "2025-06-30",
           "2025-09-30", "2026-03-31", "2026-06-30"]


def build(hist, raw, fb):
    out = {}
    for s, df in hist.items():
        code = s[2:]
        out[s] = prepare(df, raw.get(s), fb.get(code))
    return compact(out)


def seq(res):
    t = res["trades"]
    if t is None or len(t) == 0:
        return []
    return [(str(r.date)[:10], r.side, r.code) for r in t.itertuples(index=False)]


def tamper(hist, idx, raw, cut):
    cut = pd.Timestamp(cut)

    def one(df):
        d = df.copy()
        m = d["date"] > cut
        for c in ("open", "close", "high", "low"):
            if c in d.columns:
                d.loc[m, c] = d.loc[m, c] * 1.5
        if "volume" in d.columns:
            d.loc[m, "volume"] = d.loc[m, "volume"] * 3
        if "amount" in d.columns:
            d.loc[m, "amount"] = d.loc[m, "amount"] * 3
        return d

    i2 = idx.copy()
    mm = i2["date"] > cut
    i2.loc[mm, "close"] = i2.loc[mm, "close"] * 1.5
    return ({s: one(d) for s, d in hist.items()},
            i2,
            {s: one(d) for s, d in raw.items()})


def main():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    start = cfg.get("paper", {}).get("start", "2024-11-01")

    print("[1/3] 加载数据 ...", flush=True)
    uni = D.get_universe(cfg["data"]["index"])
    syms = uni["symbol"].tolist()
    names = dict(zip(uni["symbol"], uni["name"]))
    hist = D.load_histories(syms, cfg["data"]["cache_dir"], cfg["data"]["history_days"], 8)
    raw = D.load_histories(syms, cfg["data"]["cache_dir"], cfg["data"]["history_days"], 8, adjust="")
    panel = F.build_fund_panel(cfg["fundamentals"]["start"], cfg["fundamentals"]["cache_dir"])
    fb = {c: g for c, g in panel.groupby("code")}
    idx = D.load_index(cfg)
    print(f"      {len(hist)} 只 · 指数 {len(idx)} 根", flush=True)

    rows = []
    for i, cut in enumerate(CUTOFFS, 1):
        t0 = time.time()
        comp0 = build(hist, raw, fb)
        base = sim.replay(comp0, hist, idx, cfg, names=names, start=start,
                          end=cut, raw=raw, log=lambda *a, **k: None)
        s0 = seq(base)
        top0 = list(snapshot(comp0, idx, cfg, asof=cut, names=names,
                             with_prob=True, prob_top=12)["rows"].head(4)["code"])

        h2, i2, r2 = tamper(hist, idx, raw, cut)
        comp2 = build(h2, r2, fb)
        again = sim.replay(comp2, h2, i2, cfg, names=names, start=start,
                           end=cut, raw=r2, log=lambda *a, **k: None)
        s1 = seq(again)
        top1 = list(snapshot(comp2, i2, cfg, asof=cut, names=names,
                             with_prob=True, prob_top=12)["rows"].head(4)["code"])

        ok_tr, ok_sig = s0 == s1, top0 == top1
        rows.append({"cutoff": cut, "trades": len(s0), "trades_identical": ok_tr,
                     "signal_identical": ok_sig, "top": top0, "secs": round(time.time() - t0, 1)})
        print(f"  [{i}/{len(CUTOFFS)}] {cut}  成交 {len(s0):3d} 笔  回放{'✅' if ok_tr else '❌'}  "
              f"信号{'✅' if ok_sig else '❌'}  {rows[-1]['secs']}s", flush=True)

    passed = all(r["trades_identical"] and r["signal_identical"] for r in rows)
    out = {"cutoffs": rows, "passed": passed,
           "method": "检查日之后价格×1.5、成交量×3（含不复权价与指数），重算因子后重跑"}
    with open("data/paper/audit_multi.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n  结论：{'✅ 6 个检查日全部通过' if passed else '❌ 存在不一致'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
