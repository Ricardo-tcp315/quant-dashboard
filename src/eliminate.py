"""排除法选股：把「今天能买谁」变成一张 MECE 检查表。

思想来源：逻辑推理里那张「6 个嫌疑人 × 6 种身份」的表格 ——
每一格只能是 √ 或 ×，不允许「比较像」。先穷举事实，再用否定性证据
逐格划掉，剩下来的就是结论；如果剩下多解，就并列，不硬凑一个第一。

量化里常见的做法是先打分再加权、取 top_k，分数低的也可能被买进，
本质是「谁更像好人」。这里反过来：

    硬约束（逻辑上不可能）先划掉 → 剩下的才进入排序（优中选优）

两类检查必须分开，这是这套方法最容易被抄错的地方：

- hard：**逻辑上的不可能**。买不起一手就是买不到；数据停在三天前就是不可信；
  名称带 ST 就是交易规则上受限。这类不是「概率低」，是「不成立」。
- soft：**概率上的不利**。趋势破了、位置偏高、波动太大，仍然可能涨，
  只是赔率不好。这类只记录、不否决，用来在幸存者之间排序和提示。

把 soft 当 hard 用，会把整个池子砍光；把 hard 当 soft 用，就等于没筛。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# 硬约束：不满足 = 逻辑上不可能成交
HARD = [
    ("afford", "买得起一手"),
    ("liquid", "卖得掉"),
    ("fresh", "数据不陈旧"),
    ("not_st", "非风险警示"),
    ("distinct", "不是已有仓位的复制品"),
]

# 软约束：不满足 = 概率上不利，只记账不否决
SOFT = [
    ("trend", "趋势未破"),
    ("not_chase", "不在阶段顶部"),
    ("vol_ok", "波动可承受"),
]

DEFAULTS = {
    "min_amount_ma20": 2.0e7,   # 20 日均成交额下限（元）。1 万资金进出无压力，2 千万足够
    "max_stale_days": 5,        # 行情停更超过 5 天视为不可信
    "max_mom20": 0.35,          # 20 日涨幅超 35% 不追
    "max_drawdown60": -0.45,    # 距 60 日高点跌超 45%，趋势已坏
    "max_vol20": 0.80,          # 年化波动 80%
    "max_corr": 0.70,           # 与已有持仓/已入选标的的 60 日收益相关上限，超过视为同一敞口
}


def corr_matrix(hist: dict, asof, codes: list[str], window: int = 60) -> pd.DataFrame:
    """算候选之间的 60 日收益相关系数。

    低价池里 11 只银行同涨同跌，从"能不能买"的角度看它们不是 11 个标的，
    是 1 个标的的 11 个报价。相关系数就是识别这件事的工具 ——
    不需要行业分类字段，也不需要人工维护板块表。
    """
    px = {}
    ts = pd.Timestamp(asof) if asof is not None else None
    for s in codes:
        d = hist.get(s)
        if d is None or len(d) < window + 2:
            continue
        x = d[d["date"] <= ts] if ts is not None else d
        x = x.tail(window + 1)
        if len(x) < window:
            continue
        px[s] = x.set_index("date")["close"].pct_change()
    if len(px) < 2:
        return pd.DataFrame()
    return pd.DataFrame(px).corr()


def _f(x, default=float("nan")):
    try:
        v = float(x)
        return v if not (math.isnan(v) or math.isinf(v)) else default
    except (TypeError, ValueError):
        return default


def screen(rows: pd.DataFrame, per_budget: float | None, cfg: dict,
           names: dict | None = None, corr: pd.DataFrame | None = None,
           anchors: list[str] | None = None) -> dict:
    """对当日候选做逐格体检。

    rows       : snapshot() 产出的 rows（index=symbol，含 price/score/mom20/...）
    per_budget : 单只可用预算（元）。None 表示不做「买得起」判断
    cfg        : 全量配置，读 cfg["eliminate"] 覆盖阈值
    names      : {symbol: 名称}，用于 ST 判断；缺省用 rows 里的 name 列
    corr       : 相关系数矩阵（corr_matrix 产出），用于识别重复下注
    anchors    : 已有持仓的 symbol 列表；候选与其中任一个相关过高即排除

    返回 dict：items 每只票的逐项结论 + survivors（硬约束全过）+ killed（被划掉及原因）
    """
    p = dict(DEFAULTS)
    p.update((cfg.get("eliminate") or {}))
    out_items = []
    anchors = anchors or []

    for s, r in rows.iterrows():
        code = s[2:] if isinstance(s, str) and len(s) > 2 else str(s)
        nm = (names or {}).get(s) or str(r.get("name") or "")
        price = _f(r.get("price"))

        cells: dict[str, bool] = {}
        notes: list[str] = []       # 全部结论，按格子顺序
        hard_notes: list[str] = []  # 只收「判死」的理由，供界面直接展示

        # ---- hard ----
        if per_budget and per_budget > 0 and not math.isnan(price):
            cells["afford"] = price * 100 <= per_budget
            if not cells["afford"]:
                notes.append(f"一手 {price * 100:,.0f} 元 > 预算 {per_budget:,.0f} 元")
                hard_notes.append("买不起一手")
        else:
            cells["afford"] = True

        amt = _f(r.get("amount_ma20"))
        cells["liquid"] = (not math.isnan(amt)) and amt >= float(p["min_amount_ma20"])
        if not cells["liquid"]:
            notes.append(f"20日均成交额 {amt / 1e4:,.0f} 万，低于 {float(p['min_amount_ma20']) / 1e4:,.0f} 万")
            hard_notes.append("成交太清淡")

        stale = _f(r.get("stale_days"), 0.0)
        cells["fresh"] = stale <= float(p["max_stale_days"])
        if not cells["fresh"]:
            notes.append(f"行情停在 {int(stale)} 天前")
            hard_notes.append(f"行情停在 {int(stale)} 天前")

        cells["not_st"] = not any(k in nm.upper() for k in ("ST", "退"))
        if not cells["not_st"]:
            notes.append(f"名称含风险标识：{nm}")
            hard_notes.append("风险警示股")

        # 「是不是重复下注」要等全体候选都算完才能判（需要按分数排序后逐个定簇），
        # 这里先置 True，循环结束后统一处理
        cells["distinct"] = True

        # ---- soft ----
        close, ma20 = _f(r.get("close")), _f(r.get("ma20"))
        cells["trend"] = (not math.isnan(close)) and (not math.isnan(ma20)) and close > ma20
        if not cells["trend"]:
            notes.append("收盘价在 20 日线下方")

        mom = _f(r.get("mom20"), 0.0)
        dd = _f(r.get("dd60"), 0.0)
        cells["not_chase"] = (mom <= float(p["max_mom20"])) and (dd >= float(p["max_drawdown60"]))
        if not cells["not_chase"]:
            notes.append(f"20日 {mom * 100:+.0f}%、距高点 {dd * 100:.0f}%，位置偏高或趋势已坏")

        vol = _f(r.get("vol20"), 0.0)
        cells["vol_ok"] = vol <= float(p["max_vol20"])
        if not cells["vol_ok"]:
            notes.append(f"年化波动 {vol * 100:.0f}%")

        hard_pass = all(cells[k] for k, _ in HARD)
        soft_issues = [k for k, _ in SOFT if not cells[k]]

        out_items.append({
            "symbol": s, "code": code, "name": nm,
            "price": None if math.isnan(price) else round(price, 3),
            "score": round(_f(r.get("score"), 0.0), 4),
            "cells": cells,
            "hard_pass": hard_pass,
            "soft_issues": soft_issues,
            "notes": notes,
            "hard_notes": hard_notes,
            "hard_reason": "；".join(hard_notes),
            "verdict": "可买" if hard_pass else "排除",
        })

    # ---- 去重：同涨同跌的，只留分数最高的那只 ----
    # 这是全篇最像书本案例的一步：不是「浙商银行不好」，而是「它和北京银行
    # 是同一个赌注的另一个报价」。持仓先占住簇位，候选按分数依次入场，
    # 与已占位者过于同质就划掉 —— 剩下的每一只都带来独立信息。
    if corr is not None and not getattr(corr, "empty", True):
        reps = [a for a in anchors if a in corr.index]
        thr = float(p["max_corr"])
        for it in sorted(out_items, key=lambda x: -x["score"]):
            s = it["symbol"]
            if s in reps:
                continue          # 已持仓，本身就是簇代表
            best, best_c = -1.0, ""
            for a in reps:
                if a in corr.index and s in corr.index:
                    v = _f(corr.at[s, a], -1.0)
                    if v > best:
                        best, best_c = v, a
            if best >= thr:
                it["cells"]["distinct"] = False
                _nm = (names or {}).get(best_c) or best_c
                _r = f"与{_nm}同涨同跌（{best:.2f}），重复下注"
                it["notes"].append(_r)
                it["hard_notes"].append(_r)
                it["hard_pass"] = False
                it["verdict"] = "排除"
            else:
                reps.append(s)

    # hard_reason 是字符串，去重时往 hard_notes 里追加不会自动同步，统一重算一次
    for it in out_items:
        it["hard_reason"] = "；".join(it["hard_notes"])

    survivors = [it for it in out_items if it["hard_pass"]]
    killed = [it for it in out_items if not it["hard_pass"]]
    # 幸存者按分数排，但分数只决定顺序，不决定生死
    survivors.sort(key=lambda x: -x["score"])

    return {
        "params": p,
        "n_total": len(out_items),
        "n_survivor": len(survivors),
        "n_killed": len(killed),
        "items": out_items,
        "survivors": [it["code"] for it in survivors],
        "kill_reasons": _tally(killed),
    }


def _tally(killed: list[dict]) -> list[dict]:
    """统计被划掉的原因分布 —— 复盘时看「哪条约束在频繁杀人」。"""
    cnt: dict[str, int] = {}
    for it in killed:
        for k, _ in HARD:
            if not it["cells"][k]:
                cnt[k] = cnt.get(k, 0) + 1
    label = dict(HARD)
    return sorted(({"check": k, "label": label[k], "n": v} for k, v in cnt.items()),
                  key=lambda x: -x["n"])


def shadow_table(rows: pd.DataFrame, picks: list[str], per_budget: float, cfg: dict,
                 names: dict | None = None, corr: pd.DataFrame | None = None,
                 anchors: list[str] | None = None) -> dict:
    """影子模式：不改变下单，只回答「打分选出来的，排除法认不认」。

    对已有 picks 逐只判定，用于观察两套方法的差异。等差异稳定、且确认
    排除法没有误杀之后，再考虑把 screen 前置成真正的过滤器。
    """
    res = screen(rows, per_budget, cfg, names, corr=corr, anchors=anchors)
    by_code = {it["code"]: it for it in res["items"]}
    checked = []
    for c in picks:
        it = by_code.get(c)
        if it is None:
            continue
        checked.append({"code": c, "name": it["name"], "hard_pass": it["hard_pass"],
                        "soft_issues": it["soft_issues"], "notes": it["notes"],
                        "hard_reason": it["hard_reason"], "cells": it["cells"]})
    agree = sum(1 for x in checked if x["hard_pass"])
    return {
        "n_picks": len(checked),
        "n_agree": agree,
        "n_reject": len(checked) - agree,
        "picks_checked": checked,
        "pool": {"total": res["n_total"], "survivor": res["n_survivor"],
                 "killed": res["n_killed"], "kill_reasons": res["kill_reasons"]},
        "survivors": res["survivors"][:20],
        "items": res["items"],
    }
