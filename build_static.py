"""把控制台渲染成一份**自包含的静态 HTML**，供 GitHub Pages 托管。

为什么需要它：GitHub Pages 只能放静态文件，跑不了 FastAPI。但界面是同一份
（web/index.html），所以这里把「数据」内联成 window.__QUANT__ 塞进页面头部，
前端检测到它就不再发请求 —— 一个界面，两种数据来源，不维护两份前端。

用法：
    python build_static.py            # 生成 site/index.html
    python build_static.py --out dir  # 自定义输出目录

注意：本脚本只读账本、只写 site/，不修改 data/paper 下任何记录。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import app as A  # noqa: E402


def _fingerprint(cfg: dict) -> str:
    """把「会影响回放结果」的配置压成一个短指纹。

    只比日期是不够的：换了股票池（沪深300→中证800）、改了权重、改了 top_k，
    净值日仍然是同一天，账本会被判定为"最新"而跳过重算 —— 页面于是拿旧池的结果
    冒充新池的结论。这类静默沿用比报错危险得多，所以必须一起比对。
    """
    import hashlib
    st = cfg.get("strategy") or {}
    keys = {
        "universe": cfg.get("universe"),
        "strategy": {k: st.get(k) for k in ("top_k", "diversify", "diversify_max_corr", "weights")},
        "account": (cfg.get("account") or {}).get("total_cash"),
        "plan": cfg.get("plan"),
        "data_index": (cfg.get("data") or {}).get("index"),
    }
    blob = json.dumps(keys, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def _inline_json(obj) -> str:
    """序列化并转义 </，否则字符串里出现 </script> 会把页面截断。"""
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s.replace("</", "<\\/")


def _disclosure() -> dict:
    """把「已知偏差」写进页面，而不是只写在文档里。

    数据来自 output/lookahead.json（audit_lookahead.py 生成），缺失时只留一句提示。
    """
    path = os.path.join(ROOT, "output", "lookahead.json")
    d = {"universe": "沪深300 现成分股，含幸存者偏差：历史上被剔除的（通常跌得多）不在池内，"
                     "所以绝对收益偏乐观，别拿去和指数 ETF 比"}
    if not os.path.exists(path):
        return d
    try:
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        u = j.get("universe") or {}
        if u.get("eq_weight_return") is not None:
            d["benchmark"] = (f"2022-07 至今：同池等权买入持有 {u['eq_weight_return']:+.1f}%，"
                              f"同期真实沪深300 {u.get('index_return', 0):+.1f}%；"
                              f"差额主要是选池偏差，不是策略能力")
        if u.get("n"):
            d["pool"] = f"{u['n']} 只 · 其中 {u.get('listed_after_window_start', 0)} 只上市晚于窗口起点"
    except Exception:
        pass
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site", help="输出目录")
    ap.add_argument("--no-replay", action="store_true",
                    help="沿用已有账本，不重算（默认会重算到最新数据日）")
    args = ap.parse_args()

    print("[1/3] 加载行情与财报 ...", flush=True)
    A.ensure_loaded()
    if A.S.get("error"):
        print(f"[错误] 数据加载失败：{A.S['error']}", flush=True)
        return 2

    print(f"      数据日 {A.S['snap']['asof']}", flush=True)

    # 账本必须和最新数据日一致。以前是「有账本就只读」，结果页面会永远停在
    # 第一次生成那天，看起来像系统坏了；而且 paper.py 的增量账本与回放账本
    # 是两套格式（state.json vs ledger.json），交叉写入会直接 KeyError。
    # 现在统一成：每次按历史重算到最新交易日，单一数据源，可复现。
    asof = str(A.S["snap"]["asof"])[:10]
    st = A.paper_state()
    last = None
    nav_csv = os.path.join(ROOT, "data", "paper", "nav.csv")
    if st and os.path.exists(nav_csv):
        try:
            import pandas as _pd
            _n = _pd.read_csv(nav_csv, usecols=["date"])
            last = str(_n["date"].iloc[-1])[:10] if len(_n) else None
        except Exception:
            last = None

    fp_path = os.path.join(ROOT, "data", "paper", "fingerprint.txt")
    fp_now = _fingerprint(A.S["cfg"])
    fp_old = open(fp_path, encoding="utf-8").read().strip() if os.path.exists(fp_path) else ""
    param_changed = bool(st) and fp_old != fp_now

    if args.no_replay and st:
        print(f"[2/3] 沿用已有账本（最后净值日 {last}，数据日 {asof}）", flush=True)
        if param_changed:
            print(f"      ⚠️ 配置已变（指纹 {fp_old or '无'} → {fp_now}），账本仍是旧参数跑的", flush=True)
    elif last == asof and not param_changed:
        print(f"[2/3] 账本已是最新（{last}），跳过重算", flush=True)
    else:
        why = "配置变了，必须重算" if param_changed else f"数据 {last or '空'} → {asof}"
        print(f"[2/3] 重算：{why} ...", flush=True)
        A.run_replay()
        with open(fp_path, "w", encoding="utf-8") as f:
            f.write(fp_now)

    print("      渲染两个视角 ...", flush=True)
    views = {}
    for mode in ("paper", "empty"):
        views[mode] = A._clean(A.build_view(mode))

    audit = {}
    audit_path = os.path.join(ROOT, "data", "paper", "audit_sim.json")
    if os.path.exists(audit_path):
        with open(audit_path, encoding="utf-8") as f:
            audit = json.load(f)
    # 多检查日审计优先：单点通过可能只是"那天恰好没问题"
    multi_path = os.path.join(ROOT, "data", "paper", "audit_multi.json")
    if os.path.exists(multi_path):
        with open(multi_path, encoding="utf-8") as f:
            multi = json.load(f)
        audit = {"passed": multi.get("passed"),
                 "cutoffs": len(multi.get("cutoffs") or []),
                 "method": multi.get("method"),
                 "detail": [{"cutoff": r["cutoff"], "trades": r["trades"],
                             "ok": r["trades_identical"] and r["signal_identical"]}
                            for r in (multi.get("cutoffs") or [])]}

    payload = {
        "built_at": views["paper"].get("loaded_at") or views["paper"].get("asof"),
        "asof": views["paper"].get("asof"),
        "config": A._clean(A.load_cfg()),
        "audit": A._clean(audit),
        "views": views,
        "disclosure": _disclosure(),
        "elimination": views["paper"].get("elimination"),
    }

    tpl_path = os.path.join(ROOT, "web", "index.html")
    with open(tpl_path, encoding="utf-8") as f:
        html = f.read()

    inject = ('<script>window.__QUANT__=' + _inline_json(payload) + ';</script>\n</head>')
    if "</head>" not in html:
        print("[错误] web/index.html 缺少 </head>，无法注入", flush=True)
        return 3
    html = html.replace("</head>", inject, 1)

    out_dir = os.path.join(ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    # 微信推送用的快照。notify.py 是独立进程，让它直接读这份，别重抓一遍行情。
    _v = views["paper"]
    snap_path = os.path.join(ROOT, "output", "notify.json")
    os.makedirs(os.path.dirname(snap_path), exist_ok=True)
    with open(snap_path, "w", encoding="utf-8") as f:
        json.dump({"asof": _v.get("asof"), "regime": _v.get("regime"),
                   "account": _v.get("account"), "positions": _v.get("paper_positions"),
                   "sells": _v.get("sells"), "buys": _v.get("buys"),
                   "watch": _v.get("watch"), "target_n": _v.get("target_n"),
                   "universe": _v.get("universe"), "max_price": _v.get("max_price"),
                   # 银行占比：推送里一句话说清"池子不是只剩银行"，省得再问一次
                   "pool_banks": _v.get("pool_banks"), "watch_banks": _v.get("watch_banks"),
                   "stats": _v.get("stats"), "built_at": payload["built_at"],
                   # 排除法体检结果：推送里要用，也留档供事后复盘
                   "elimination": _v.get("elimination"),
                   "per_budget": _v.get("per_budget"),
                   # 日期口径：data_date=决策基准日，quote_date=盘口日，lag=落后几个交易日
                   "data_date": _v.get("data_date"), "quote_date": _v.get("quote_date"),
                   "quote_time": _v.get("quote_time"),
                   "data_lag_days": _v.get("data_lag_days"),
                   "dropped_stale": _v.get("dropped_stale"),
                   "diversify_skipped": _v.get("diversify_skipped"),
                   "index_name": _v.get("index_name")},
                  f, ensure_ascii=False, default=str)

    size_kb = os.path.getsize(out_path) / 1024
    print(f"[3/3] 已生成 {os.path.relpath(out_path, ROOT)}  {size_kb:.0f} KB", flush=True)
    print(f"      数据日 {payload['asof']} · 候选 {len(views['paper']['picks'])} 只 · "
          f"持仓 {len(views['paper']['paper_positions'])} 只", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
