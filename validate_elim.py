"""排除法有效性验证（严谨版）。

回答四个问题，每个都给出可复算的数字：

  Q1 收益：排除法组合比打分组合多赚的那点，是不是噪声？
     → 配对 bootstrap 95% 置信区间 + 符号检验
  Q2 误杀：被划掉的票，后面真的更差吗？还是被冤枉了？
     → 按「判死原因」分组，比较各组的前向收益
  Q3 稳定：排除法让持仓更稳定吗？换手降了没有？
     → 相邻两日选股集合的重合率（换手越低，省下的手续费越多）
  Q4 边界：只买 1 只时，它到底有没有用？
     → topk=1 单独跑一遍

设计要点：
  * 一次 snapshot 循环，缓存每日候选与相关系数，供所有 (topk, horizon) 复用
  * 前向收益用「不复权收盘价」矩阵一次性向量化算出，避免逐票 set_index
  * 预算用实际单只上限（总资金 × max_single_pct），不是全部资金 ——
    否则「买不起一手」这条约束会被高估成永远为真
  * 收益只用于事后评估，不回流到选股，不构成未来函数

用法：
  python3 validate_elim.py --days 120
  python3 validate_elim.py --days 120 --json output/validate_elim.json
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
from src.eliminate import HARD, corr_matrix, screen  # noqa: E402

LABEL = dict(HARD)
from src.signal import snapshot  # noqa: E402

BANNER = "=" * 74


# ------------------------------------------------------------------ 前向收益
def build_fwd(raw: dict, dates: list, horizons: list[int]) -> dict[int, pd.DataFrame]:
    """{h: DataFrame(index=date, columns=symbol) of 前向 h 日收益}。

    用不复权价：除权日会有一次向下的跳变，5~10 日窗口内遇到分红的概率很低，
    且两套方法受同一影响，横向比较仍然成立。
    """
    cols = {}
    for s, d in raw.items():
        if d is None or "date" not in d.columns or "close" not in d.columns:
            continue
        cols[s] = d.set_index("date")["close"]
    if not cols:
        return {}
    px = pd.DataFrame(cols).reindex(pd.Index(dates))
    out = {}
    for h in horizons:
        out[h] = px.shift(-h) / px - 1.0
    return out


def _ret(fwd: pd.DataFrame, asof, syms: list[str]) -> float | None:
    try:
        row = fwd.loc[pd.Timestamp(asof)]
    except KeyError:
        return None
    vals = []
    for s in syms:
        if s in row.index:
            v = row[s]
            if pd.notna(v):
                vals.append(float(v))
    if not vals:
        return None
    return sum(vals) / len(vals)


# ------------------------------------------------------------------ 统计工具
def boot_ci(x: np.ndarray, n: int = 10000, alpha: float = 0.05, seed: int = 42):
    """配对差值的 bootstrap 置信区间。样本少时比 t 检验更可信。"""
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) < 5:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def desc(x) -> dict:
    v = np.asarray([t for t in x if t is not None and np.isfinite(t)], dtype=float)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "win": float((v > 0).mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())}


# ------------------------------------------------------------------ 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120, help="回看多少个交易日")
    ap.add_argument("--segments", type=int, default=0,
                    help="把样本切成 N 段，逐段检验方向是否一致（稳定性）")
    ap.add_argument("--corr", type=float, default=None,
                    help="覆盖 max_corr，做阈值敏感性（1.01 = 关掉相关性去重）")
    ap.add_argument("--json", default="output/validate_elim.json")
    args = ap.parse_args()

    A.ensure_loaded()
    S = A.S
    cfg = S["cfg"]
    if args.corr is not None:
        cfg = {**cfg, "eliminate": {**(cfg.get("eliminate") or {}), "max_corr": args.corr}}
    idx = S["idx"]
    names = S["names"]
    dates = idx["date"].tolist()

    total_cash = float(cfg["account"]["total_cash"])
    max_single = float((cfg.get("plan", {}).get("buy", {}) or {}).get("max_single_pct", 0.35))
    per_budget = total_cash * max_single

    horizons = [5, 10, 20]
    hmax = max(horizons)
    end = len(dates) - hmax - 1
    if end <= 130:
        print(f"历史不足：只有 {len(dates)} 个交易日")
        return 1
    start = max(120, end - args.days)
    probe = dates[start:end]

    print(BANNER)
    print(f"排除法有效性验证 · {len(probe)} 个交易日 · {str(probe[0])[:10]} → {str(probe[-1])[:10]}")
    print(f"本金 {total_cash:,.0f} · 单只预算 {per_budget:,.0f} · 池子上限 ¥{(cfg.get('universe') or {}).get('max_price')}")
    print(BANNER)

    fwd = build_fwd(S["raw"], dates, horizons)

    cache = []
    for n, asof in enumerate(probe, 1):
        snap = snapshot(S["comp"], idx, cfg, asof=asof, names=names, with_prob=False)
        rows = snap["rows"]
        if len(rows) == 0:
            continue
        syms = list(rows.index)
        corr = corr_matrix(S["hist"], asof, syms)
        res = screen(rows, per_budget, cfg, names, corr=corr, anchors=[])

        by_sym = {}
        for it in res["items"]:
            by_sym[it["symbol"]] = {
                "code": it["code"], "name": it["name"], "score": it["score"],
                "hard_pass": it["hard_pass"], "reasons": list(it["hard_notes"]),
                "killed_by": [k for k, _ in HARD if not it["cells"][k]],
            }
        ordered = sorted(res["items"], key=lambda x: -x["score"])
        ranked = [it["symbol"] for it in ordered]
        surv = [it["symbol"] for it in ordered if it["hard_pass"]]

        # 每条硬约束的「单独否决者」（只这一条没过），用于归因
        single = {}
        for it in res["items"]:
            if not it["hard_pass"] and len(it["hard_notes"]) == 1:
                single[it["symbol"]] = it["hard_notes"][0]

        cache.append({
            "asof": asof, "ranked": ranked, "surv": surv, "by_sym": by_sym,
            "single": single, "corr": corr,
            "n_pool": res["n_total"], "n_surv": res["n_survivor"],
            "kill_reasons": res["kill_reasons"],
        })
        if n % 20 == 0 or n == len(probe):
            print(f"  已重算 {n}/{len(probe)} 天…", flush=True)

    if not cache:
        print("没有可用的样本")
        return 1

    # ---------------------------------------------------------------- 评估函数
    def evaluate(sub: list, topk: int, h: int) -> dict | None:
        """在一段交易日上比较两套方法。样本不足返回 None。"""
        recs = []
        for c in sub:
            base, elim = c["ranked"][:topk], c["surv"][:topk]
            if len(base) < topk or len(elim) < topk:
                continue
            rb, re_ = _ret(fwd[h], c["asof"], base), _ret(fwd[h], c["asof"], elim)
            if rb is None or re_ is None:
                continue
            cb = ec = None
            cm = c["corr"]
            if cm is not None and not cm.empty:
                def _avg(xs):
                    v = [float(cm.at[a, b]) for i_, a in enumerate(xs)
                         for b in xs[i_ + 1:] if a in cm.index and b in cm.index]
                    return sum(v) / len(v) if v else None
                cb, ec = _avg(base), _avg(elim)
            recs.append({"asof": c["asof"], "base": rb, "elim": re_, "cb": cb, "ce": ec,
                         "same": set(base) == set(elim),
                         "overlap": len(set(base) & set(elim)) / topk})
        if not recs:
            return None
        df = pd.DataFrame(recs)
        d = (df["elim"] - df["base"]).to_numpy(dtype=float)
        lo, hi = boot_ci(d)
        b, e = desc(df["base"]), desc(df["elim"])
        return {
            "topk": topk, "horizon": h, "n": len(df), "base": b, "elim": e,
            "diff_mean": float(np.nanmean(d)), "diff_lo": lo, "diff_hi": hi,
            "win_diff": (float("nan") if np.allclose(d, 0) else float(np.nanmean(d > 0))),
            "diff_p10": float(np.nanpercentile(d, 10)),
            "diff_p50": float(np.nanpercentile(d, 50)),
            "diff_p90": float(np.nanpercentile(d, 90)),
            "diff_worst": float(np.nanmin(d)), "diff_best": float(np.nanmax(d)),
            "base_worst": b.get("min"), "elim_worst": e.get("min"),
            "same_pct": float(df["same"].mean()),
            "overlap": float(df["overlap"].mean()),
            "base_corr": float(np.nanmean(df["cb"])) if df["cb"].notna().any() else None,
            "elim_corr": float(np.nanmean(df["ce"])) if df["ce"].notna().any() else None,
        }

    grid = []
    for topk in (1, 2, 3):
        for h in horizons:
            g = evaluate(cache, topk, h)
            if g:
                grid.append(g)

    # ---------------------------------------------------------------- 分段稳定性
    segs: list[dict] = []
    if args.segments and args.segments >= 2:
        size = max(1, len(cache) // args.segments)
        print("\n" + BANNER)
        print(f"Q0 分段稳定性：{len(cache)} 天切成 {args.segments} 段，每段各算一遍")
        print(BANNER)
        cols = [(2, 5), (2, 20), (3, 5), (3, 20)]
        print(f"{'段':<4}{'区间':<25}" + "".join(f"{f'{a}只/{b}日':>12}" for a, b in cols))
        for k in range(args.segments):
            a0 = k * size
            a1 = (k + 1) * size if k < args.segments - 1 else len(cache)
            sub = cache[a0:a1]
            if len(sub) < 20:
                continue
            rng = f"{str(sub[0]['asof'])[:10]}→{str(sub[-1]['asof'])[:10]}"
            cells, row = [], {"seg": k + 1, "from": str(sub[0]["asof"])[:10],
                              "to": str(sub[-1]["asof"])[:10], "values": {}}
            for topk, h in cols:
                g = evaluate(sub, topk, h)
                if g is None:
                    cells.append("—")
                    continue
                cells.append(f"{g['diff_mean'] * 100:+.2f}")
                row["values"][f"{topk}/{h}"] = round(g["diff_mean"] * 100, 3)
            segs.append(row)
            print(f"{k + 1:<4}{rng:<25}" + "".join(f"{c:>12}" for c in cells))
        # 符号一致性：真有效的规则，各段方向应当大体朝同一侧
        for topk, h in ((2, 20), (2, 5)):
            vs = [r["values"].get(f"{topk}/{h}") for r in segs]
            vs = [v for v in vs if v is not None]
            if not vs:
                continue
            pos = sum(1 for v in vs if v > 0.001)
            neg = sum(1 for v in vs if v < -0.001)
            zero = len(vs) - pos - neg
            verdict = "符号来回翻，属噪声" if (pos and neg) else "方向一致"
            print(f"  {topk}只/{h}日：{pos} 段为正、{neg} 段为负、{zero} 段无差异 —— {verdict}")
        print("  这一栏比总平均值重要：总平均会被某一段的大行情决定，分段才看得出是不是规律。")

    print("\n" + BANNER)
    print("Q1 组合收益：排除法 vs 纯打分（配对，同一交易日同一池子）")
    print(BANNER)
    print(f"{'组合':<6}{'持有':>5}{'样本':>6}{'打分':>9}{'排除法':>9}{'差':>8}"
          f"{'95%置信区间':>20}{'差>0占比':>10}{'组内相关':>12}")
    for g in grid:
        bc = f"{g['base_corr']:.2f}" if g["base_corr"] is not None else "—"
        ec = f"{g['elim_corr']:.2f}" if g["elim_corr"] is not None else "—"
        lo = g["diff_lo"] * 100 if g["diff_lo"] is not None else float("nan")
        hi = g["diff_hi"] * 100 if g["diff_hi"] is not None else float("nan")
        print(f"{g['topk']}只{'':<3}{g['horizon']:>4}日{g['n']:>6}"
              f"{g['base']['mean'] * 100:>8.2f}%{g['elim']['mean'] * 100:>8.2f}%"
              f"{g['diff_mean'] * 100:>7.2f}%"
              f"{f'[{lo:+.2f}, {hi:+.2f}]':>20}"
              f"{(g['win_diff'] * 100 if np.isfinite(g['win_diff']) else float('nan')):>9.1f}%"
              f"{bc + '→' + ec:>12}")
    print("  注：差值的 95% 置信区间若跨越 0，说明这点优势在统计上分不清是本事还是运气。")

    print("\n  差值分布（排除法 − 打分）。均值会被少数大赢拉偏，所以要看中位数和尾部：")
    print(f"  {'组合':<9}{'中位差':>8}{'p10':>8}{'p90':>8}{'最差一期':>10}{'最好一期':>10}"
          f"{'打分最差':>10}{'排除法最差':>12}")
    for g in grid:
        if not np.isfinite(g.get("diff_p50", float("nan"))):
            continue
        print(f"  {str(g['topk']) + '只/' + str(g['horizon']) + '日':<9}"
              f"{g['diff_p50'] * 100:>7.2f}%{g['diff_p10'] * 100:>7.2f}%{g['diff_p90'] * 100:>7.2f}%"
              f"{g['diff_worst'] * 100:>9.2f}%{g['diff_best'] * 100:>9.2f}%"
              f"{(g['base_worst'] or 0) * 100:>9.2f}%{(g['elim_worst'] or 0) * 100:>11.2f}%")
    print("  「最差一期」两列若接近，说明它没能躲开暴跌 —— 这是比平均收益更硬的检验。")

    # ---------------------------------------------------------------- Q2
    print("\n" + BANNER)
    print("Q2 误杀检查：被划掉的票，后面真的更差吗？")
    print(BANNER)
    h = 5
    buckets: dict[str, list[float]] = {}   # key = 检查项 key（afford/liquid/...）
    all_ret, surv_ret = [], []
    bank_surv, bank_kill = [], []
    for c in cache:
        row = fwd[h].loc[pd.Timestamp(c["asof"])] if pd.Timestamp(c["asof"]) in fwd[h].index else None
        if row is None:
            continue
        for s, meta in c["by_sym"].items():
            if s not in row.index or pd.isna(row[s]):
                continue
            v = float(row[s])
            (surv_ret if meta["hard_pass"] else all_ret).append(v)
            is_bank = "银行" in (meta.get("name") or "")
            if meta["hard_pass"]:
                if is_bank:
                    bank_surv.append(v)
            else:
                if is_bank:
                    bank_kill.append(v)
                # 归因：多条件同时不过时，逐条都记一笔（不互斥）
                for k in (meta.get("killed_by") or ["other"]):
                    buckets.setdefault(k, []).append(v)
    sv, kv = desc(surv_ret), desc(all_ret)
    print(f"{'':<26}{'样本':>8}{'5日平均':>10}{'胜率':>9}{'中位':>9}")
    print(f"{'幸存者（可买）':<24}{sv['n']:>8}{sv['mean'] * 100:>9.2f}%{sv['win'] * 100:>8.1f}%{sv['median'] * 100:>8.2f}%")
    print(f"{'被划掉（全部）':<23}{kv['n']:>8}{kv['mean'] * 100:>9.2f}%{kv['win'] * 100:>8.1f}%{kv['median'] * 100:>8.2f}%")
    print(f"  差 {((sv['mean'] - kv['mean']) * 100):+.2f}pp —— 正数说明筛掉的确实更差，负数说明在误杀。")

    print("\n  按判死原因拆开看（一只票可能同时踩多条，故合计大于被划掉总数）：")
    order = sorted(buckets.items(), key=lambda kv_: -len(kv_[1]))
    print(f"  {'检查项':<14}{'样本':>7}{'5日平均':>10}{'胜率':>8}{'判定':>8}")
    for k, v in order:
        dd = desc(v)
        if dd["n"] < 30:
            continue
        # 「重复下注」的设计目标是降波动不是提收益，用收益判它属于误读
        if k == "distinct":
            flag = "  降波动用，不看收益"
        elif dd["mean"] > sv["mean"]:
            flag = "  ← 误杀（筛掉的更好）"
        else:
            flag = "  有效（筛掉的更差）"
        print(f"  {LABEL.get(k, k):<14}{dd['n']:>7}{dd['mean'] * 100:>9.2f}%{dd['win'] * 100:>7.1f}%{flag}")

    bs, bk = desc(bank_surv), desc(bank_kill)
    if bs["n"] and bk["n"]:
        print(f"\n  银行股的处境：幸存者 {bs['n']} 条 {bs['mean'] * 100:+.2f}% ｜ "
              f"被划掉 {bk['n']} 条 {bk['mean'] * 100:+.2f}%")
        print("  这条最有解释力：跌市里银行同涨同跌＝抱团抗跌，把同质的剔掉等于放弃防御。")

    # ---------------------------------------------------------------- Q3
    print("\n" + BANNER)
    print("Q3 换手：排除法让选股信号更持久吗？（信号每天翻新＝每天都要卖一次买一次）")
    print(BANNER)
    print(f"{'组合':<8}{'相邻日完全换新':>16}{'平均保留比例':>16}{'信号存续天数':>16}")
    turnover = {}
    for topk in (1, 2, 3):
        b_new, e_new, b_keep, e_keep = [], [], [], []
        for x, y in zip(cache, cache[1:]):
            bb, be = set(x["ranked"][:topk]), set(y["ranked"][:topk])
            eb, ee = set(x["surv"][:topk]), set(y["surv"][:topk])
            if len(bb) < topk or len(eb) < topk:
                continue
            b_new.append(len(bb & be) == 0)
            e_new.append(len(eb & ee) == 0)
            b_keep.append(len(bb & be) / topk)
            e_keep.append(len(eb & ee) / topk)
        if not b_new:
            continue
        bn, en = float(np.mean(b_new)) * 100, float(np.mean(e_new)) * 100
        kp_b, kp_e = float(np.mean(b_keep)) * 100, float(np.mean(e_keep)) * 100
        # 日度替换比例 d = 1 - 保留比例；信号平均存续 ≈ 1/d 个交易日
        bd = max(1e-6, 1 - kp_b / 100)
        ed = max(1e-6, 1 - kp_e / 100)
        turnover[topk] = {"base_new": bn, "elim_new": en, "base_keep": kp_b, "elim_keep": kp_e,
                          "base_life": 1 / bd, "elim_life": 1 / ed}
        print(f"{topk}只{'':<5}{bn:>9.1f}% → {en:>5.1f}%{kp_b:>11.1f}% → {kp_e:>5.1f}%"
              f"{1 / bd:>10.1f} → {1 / ed:>3.1f} 日")
    print("  「保留比例」越高＝昨天的票今天还在＝不用卖也不用买＝少付一次往返成本（约 1%）。")
    print("  「存续天数」是同一个意思的另一种读法：信号越持久，越接近策略设计的 20 天持有期。")

    # ---------------------------------------------------------------- 结论数值
    g2 = next((g for g in grid if g["topk"] == 2 and g["horizon"] == 5), None)
    g1 = next((g for g in grid if g["topk"] == 1 and g["horizon"] == 5), None)
    last = cache[-1]
    out = {
        "window": {"start": str(probe[0])[:10], "end": str(probe[-1])[:10], "n": len(cache)},
        "params": {"per_budget": per_budget, "total_cash": total_cash,
                   "max_price": (cfg.get("universe") or {}).get("max_price"),
                   "eliminate": cfg.get("eliminate") or {}},
        "grid": grid,
        "miskill": {"survivor": sv, "killed": kv,
                    "bank_survivor": bs, "bank_killed": bk,
                    "by_reason": {k: desc(v) for k, v in buckets.items() if len(v) >= 30}},
        "turnover": turnover,
        "segments": segs,
        "pool": {"avg_total": float(np.mean([c["n_pool"] for c in cache])),
                 "avg_surv": float(np.mean([c["n_surv"] for c in cache])),
                 "last_kill_reasons": last["kill_reasons"]},
    }
    os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(f"\n明细已写入 {args.json}")

    # ---------------------------------------------------------------- 一句话
    print("\n" + BANNER)
    print("结论")
    print(BANNER)
    if g2:
        sig = "显著" if (g2["diff_lo"] is not None and g2["diff_lo"] > 0) else "不显著"
        print(f"· 买 2 只持 5 日：{g2['base']['mean'] * 100:+.2f}% → {g2['elim']['mean'] * 100:+.2f}%，"
              f"差 {g2['diff_mean'] * 100:+.2f}pp（{sig}）")
        print(f"· 组合内相关：{g2['base_corr']:.2f} → {g2['elim_corr']:.2f}，"
              f"这是它真正在改善的东西")
    if g1:
        print(f"· 只买 1 只：差 {g1['diff_mean'] * 100:+.2f}pp、"
              f"同选率 {g1['same_pct'] * 100:.0f}% —— 你现在的处境就落在这个格子里")
    print(f"· 平均池子 {out['pool']['avg_total']:.0f} 只 → 幸存 {out['pool']['avg_surv']:.0f} 只")
    return 0


if __name__ == "__main__":
    sys.exit(main())
