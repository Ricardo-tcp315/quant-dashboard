"""影子验证：打分选出来的第一名，和排除法留下来的第一名，谁更靠谱。

这是「假设 → 验证 → 调整」里那个验证环节。不参与交易，只做事后对照。

方法：
  对最近 N 个交易日，每天重算一次候选池，
  分别取「分数最高」和「排除法幸存者中分数最高」两只，
  看它们 T+5 / T+10 的真实收益。

注意：收益只用于评估，不回流到选股，所以不构成未来函数。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import app as A  # noqa: E402
from src.eliminate import corr_matrix, screen  # noqa: E402
from src.signal import snapshot  # noqa: E402


def _sym(code: str) -> str:
    c = str(code).zfill(6)
    return ("sh" if c[0] in "56" else "sz") + c


def fwd_return(raw: dict, sym: str, dates: list, i: int, h: int) -> float | None:
    """以 T 日收盘买入、T+h 日收盘卖出的收益（不复权价，含分红除权跳变会失真，仅作横向比较）。"""
    j = i + h
    if j >= len(dates):
        return None
    d = raw.get(sym)
    if d is None:
        return None
    px = d.set_index("date")["close"] if "date" in d.columns else None
    if px is None:
        return None
    try:
        a, b = float(px.loc[dates[i]]), float(px.loc[dates[j]])
    except KeyError:
        return None
    return b / a - 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=40, help="回看多少个交易日")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--topk", type=int, default=2, help="组合里放几只（1 只时排除法必然无差异）")
    ap.add_argument("--out", default="output/shadow_eval.json")
    args = ap.parse_args()

    A.ensure_loaded()
    S = A.S
    cfg = S["cfg"]
    idx = S["idx"]
    dates = [d for d in idx["date"].tolist()]

    # 只取有足够历史、且留出 forward 窗口的日期
    end = len(dates) - args.horizon - 1
    start = max(120, end - args.days)
    probe = dates[start:end]

    rows_out = []
    for asof in probe:
        snap = snapshot(S["comp"], idx, cfg, asof=asof,
                        names=S["names"], with_prob=False)
        if len(snap["rows"]) == 0:
            continue
        r = snap["rows"]
        # 单只预算按满仓 1 只算：验证的是"选股能力"，不是仓位管理
        budget = float(cfg["account"]["total_cash"])

        base = r.sort_values("score", ascending=False)
        base_syms = [str(x) for x in base.index[:args.topk]]

        syms = list(r.index)
        corr = corr_matrix(S["hist"], asof, syms)
        res = screen(r, budget, cfg, S["names"], corr=corr, anchors=[])
        surv = [it for it in res["items"] if it["hard_pass"]]
        if len(surv) < args.topk:
            continue
        elim_syms = [it["symbol"] for it in surv[:args.topk]]

        i = dates.index(pd.Timestamp(asof))

        def port(syms_):
            rets = [fwd_return(S["raw"], s_, dates, i, args.horizon) for s_ in syms_]
            rets = [x for x in rets if x is not None]
            return (sum(rets) / len(rets)) if len(rets) == len(syms_) else None

        # 组合内部相关性：越低说明越分散，这是排除法唯一想改善的东西
        def avgcorr(syms_):
            if corr is None or corr.empty:
                return None
            vals = [float(corr.at[a, b]) for i1, a in enumerate(syms_)
                    for b in syms_[i1 + 1:] if a in corr.index and b in corr.index]
            return sum(vals) / len(vals) if vals else None

        rows_out.append({
            "asof": str(asof)[:10],
            "base": {"syms": base_syms,
                     "names": [S["names"].get(x, "") for x in base_syms],
                     "ret": port(base_syms), "corr": avgcorr(base_syms)},
            "elim": {"syms": elim_syms,
                     "names": [S["names"].get(x, "") for x in elim_syms],
                     "ret": port(elim_syms), "corr": avgcorr(elim_syms)},
            "same": base_syms == elim_syms,
            "n_pool": res["n_total"],
            "n_surv": res["n_survivor"],
        })

    df = pd.DataFrame([
        {"asof": x["asof"], "same": x["same"],
         "base_ret": x["base"]["ret"], "elim_ret": x["elim"]["ret"],
         "base_corr": x["base"]["corr"], "elim_corr": x["elim"]["corr"],
         "base_name": "、".join(x["base"]["names"]),
         "elim_name": "、".join(x["elim"]["names"]),
         "n_pool": x["n_pool"], "n_surv": x["n_surv"]}
        for x in rows_out
    ]).dropna(subset=["base_ret", "elim_ret"])

    if len(df) == 0:
        print("没有可比较的样本")
        return 1

    def stat(col):
        v = df[col].dropna()
        return {"mean": round(float(v.mean()) * 100, 2),
                "median": round(float(v.median()) * 100, 2),
                "win": round(float((v > 0).mean()) * 100, 1),
                "std": round(float(v.std()) * 100, 2),
                "n": int(len(v))}

    b, e = stat("base_ret"), stat("elim_ret")
    bc = round(float(df["base_corr"].dropna().mean()), 3) if df["base_corr"].notna().any() else None
    ec = round(float(df["elim_corr"].dropna().mean()), 3) if df["elim_corr"].notna().any() else None
    out = {
        "horizon_days": args.horizon, "samples": int(len(df)),
        "base_score": b, "elimination": e,
        "same_pick_pct": round(float(df["same"].mean()) * 100, 1),
        "base_avg_corr": bc, "elim_avg_corr": ec, "topk": args.topk,
        "avg_pool": round(float(df["n_pool"].mean()), 1),
        "avg_survivor": round(float(df["n_surv"].mean()), 1),
        "detail": df.head(50).to_dict("records"),
    }
    os.makedirs("output", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)

    print(f"样本 {out['samples']} 天 · 组合 {args.topk} 只 · 持有 {args.horizon} 日\n")
    print(f"{'':<12}{'平均':>8}{'中位':>8}{'胜率':>7}{'波动':>8}{'组内相关':>9}")
    print(f"{'打分组合':<11}{b['mean']:>7.2f}%{b['median']:>7.2f}%{b['win']:>6.1f}%{b['std']:>7.2f}%{bc if bc is not None else 0:>9.2f}")
    print(f"{'排除法组合':<10}{e['mean']:>7.2f}%{e['median']:>7.2f}%{e['win']:>6.1f}%{e['std']:>7.2f}%{ec if ec is not None else 0:>9.2f}")
    print(f"\n两者选中同一组：{out['same_pick_pct']}%")
    print(f"平均候选 {out['avg_pool']} 只 → 排除后剩 {out['avg_survivor']} 只")
    return 0


if __name__ == "__main__":
    sys.exit(main())
