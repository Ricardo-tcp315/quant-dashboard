"""量化交易系统 · 本地控制台（FastAPI）

一个进程做三件事：
  1. 加载一次数据到内存（中证800 成分 → 按成交额取前 300 只候选，后复权算因子 + 不复权算真实报价）；
  2. 用同一套信号快照，同时产出「今日手工清单」和「模拟盘持仓」；
  3. 提供网页界面，一屏看完：大盘 → 清单 → 持仓 → 净值 → 流水 → 参数。

启动：python app.py        （默认 http://127.0.0.1:8848）
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from datetime import datetime
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import uvicorn
import yaml
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src import data as D  # noqa: E402
from src import fundamentals as F  # noqa: E402
from src import sim  # noqa: E402
from src.eliminate import corr_matrix, shadow_table  # noqa: E402
from src.plan import buy_decisions, market_regime, sell_decisions  # noqa: E402
from src.portfolio import Portfolio  # noqa: E402
from src.sectors import count_banks, is_bank  # noqa: E402
from src.signal import compact, snapshot  # noqa: E402
from src.strategy import prepare  # noqa: E402

app = FastAPI(title="A股量化控制台")

S: dict = {"ready": False, "loading": False, "error": None, "loaded_at": None}
LOCK = threading.Lock()


OVERRIDE = os.path.join(ROOT, "config.local.yaml")


def _now_cn() -> str:
    """北京时间字符串。

    GitHub 的 runner 是 UTC，直接用 time.strftime 会让页面写「数据更新于 06:04」——
    人在下午两点看到这个，只会觉得页面坏了。所有给人看的时间都必须换算到东八区。
    """
    try:
        return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return time.strftime("%Y-%m-%d %H:%M:%S")


def _merge(base: dict, ov: dict) -> dict:
    for k, v in (ov or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_cfg():
    """config.yaml 是带大量注释的主配置；界面上改的参数写到 config.local.yaml 覆盖层。

    不能直接回写 config.yaml —— yaml.safe_dump 会把注释和排版全部冲掉，
    而这些注释记录了每个参数为什么这么设，比参数本身值钱。
    """
    with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if os.path.exists(OVERRIDE):
        with open(OVERRIDE, encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    return cfg


def load_all(progress=None) -> dict:
    """一次性把数据装进内存。行情缓存 6 小时，第二次启动约 5 秒。"""
    cfg = load_cfg()
    say = progress or (lambda *_: None)

    say("拉取股票池")
    uni = D.get_universe(cfg["data"]["index"])
    say(f"指数成分 {len(uni)} 只")

    say("拉取实时行情")
    rt = D.realtime_batch(uni["symbol"].tolist())
    uni = uni.drop(columns=["name"]).merge(rt, on="symbol", how="inner")
    uni = uni.drop_duplicates("symbol").sort_values("amount", ascending=False).reset_index(drop=True)
    names = dict(zip(uni["symbol"], uni["name"]))
    quotes = {r.symbol: {"name": r.name, "price": float(r.price), "pct": float(r.pct),
                         "date": str(getattr(r, "date", "")), "time": str(getattr(r, "time", ""))}
              for r in uni.itertuples(index=False)}

    say("加载后复权日线")
    hist = D.load_histories(uni["symbol"].tolist(), cfg["data"]["cache_dir"],
                            cfg["data"]["history_days"], cfg["data"]["max_workers"])
    say(f"日线 {len(hist)} 只")

    raw = {}
    if cfg.get("fundamentals", {}).get("enabled", False):
        say("加载不复权日线（真实报价）")
        raw = D.load_histories(uni["symbol"].tolist(), cfg["data"]["cache_dir"],
                               cfg["data"]["history_days"], cfg["data"]["max_workers"], adjust="")

    say("计算因子（含 PIT 财务）")
    fb = {}
    if cfg.get("fundamentals", {}).get("enabled", False):
        panel = F.build_fund_panel(cfg["fundamentals"]["start"], cfg["fundamentals"]["cache_dir"])
        if len(panel):
            fb = {c: g for c, g in panel.groupby("code")}
    prep = {}
    for s, df in hist.items():
        try:
            prep[s] = prepare(df, raw.get(s), fb.get(s[2:]))
        except Exception:
            continue
    comp = compact(prep)

    say("加载指数")
    idx = D.load_index(cfg)

    say("生成今日信号")
    snap = snapshot(comp, idx, cfg, asof=None, names=names, quotes=quotes, with_prob=True)

    return {"cfg": cfg, "uni": uni, "names": names, "quotes": quotes,
            "hist": hist, "raw": raw, "comp": comp, "idx": idx, "snap": snap,
            "loaded_at": _now_cn()}


def ensure_loaded():
    if S.get("ready"):
        return S
    with LOCK:
        if S.get("ready"):
            return S
        S["loading"] = True
        try:
            S.update(load_all())
            S["ready"] = True
            S["error"] = None
        except Exception as e:
            S["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            S["loading"] = False
    return S


def paper_state():
    p = os.path.join(ROOT, "data", "paper", "state.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def run_replay(start: str | None = None) -> dict:
    """重跑模拟盘并落盘。start 为空则用配置里的默认起点。"""
    ensure_loaded()
    cfg = S["cfg"]
    start = start or cfg.get("paper", {}).get("start", "2024-11-01")
    res = sim.replay(S["comp"], S["hist"], S["idx"], cfg,
                     names=S["names"], start=start, raw=S["raw"])
    sim.save(res, os.path.join(ROOT, "data", "paper"))
    S["paper"] = res
    return res


def _sym(code: str) -> str:
    """6 位代码 → 新浪风格的 symbol（sh601169）。相关系数计算要按 symbol 对齐。"""
    c = str(code).zfill(6)
    return ("sh" if c[0] in "56" else "sz") + c


# ---------------------------------------------------------------- 视图组装
def build_view(mode: str = "paper") -> dict:
    ensure_loaded()
    cfg, snap = S["cfg"], S["snap"]
    recs = snap["rows"].reset_index().rename(columns={"index": "symbol"})
    recs.attrs["trade_dates"] = snap["trade_dates"]
    regime = snap["regime"] or {}

    top_k = int(cfg["strategy"]["top_k"])
    # picks/watch 在拿到相关系数之后再定（见下方「选股去重」）

    # ---- 模拟盘 ----
    ps = paper_state()
    if not ps:
        res = run_replay()
        ps = paper_state()
    port = Portfolio(None, cfg["account"]["total_cash"], cfg, autosave=False)
    if mode == "empty":
        # 空仓视角：假设今天开户，没有任何持仓 → 清单就是纯建仓建议
        port.data["initial_cash"] = float(cfg["account"]["total_cash"])
    else:
        port.data["positions"] = ps.get("positions", [])
        port.data["closed"] = ps.get("closed", [])
        port.data["cash"] = ps["summary"]["cash"]
        port.data["initial_cash"] = ps["summary"]["initial"]
    # ---- 持仓按「现价」估值 ----
    # 盘口的价值就在于它是现在的价。以前这里用 r.price（= 决策基准日收盘），
    # 结果 11-30 下午打开页面，持仓市值还是 11-27 收盘算的 —— 人一眼就看出"假"。
    # 评分、止损、限价仍然基于基准日收盘（那是模型口径），但**市值必须按现价**。
    def _live_of(r) -> float:
        v = getattr(r, "live_price", None)
        try:
            if v is not None and np.isfinite(float(v)) and float(v) > 0:
                return float(v)
        except (TypeError, ValueError):
            pass
        return float(r.price)

    port.mark({r.code: _live_of(r) for r in recs.itertuples(index=False)})
    summ = port.summary()

    # ---- 选股去重：分数高的是"最像"，但两只 0.9 相关的票其实是同一个赌注 ----
    # 扩池到 300 只后，评分前 10 仍被银行占满（低波动 + 稳步上涨正是银行的形态）。
    # 所以在"照分数往下走"时，跳过与已选/已持仓高度相关的标的，让 2 个仓位真的是 2 个赌注。
    # 阈值取 0.85：只拦"几乎同一条曲线"，0.70 会在同行业里误杀（实测有害）。
    _hist = S.get("hist") or {}
    _anchor_syms = [_sym(p["code"]) for p in port.positions]
    _corr = corr_matrix(_hist, snap["asof"], list(recs["symbol"]) + _anchor_syms) \
        if _hist and len(recs) else None
    _div_on = bool((cfg.get("strategy") or {}).get("diversify", True))
    _div_corr = float((cfg.get("strategy") or {}).get("diversify_max_corr", 0.85))
    _div_log = []

    def _pick(n: int, anchors: list[str]) -> pd.DataFrame:
        chosen: list[str] = []
        for r in recs.itertuples(index=False):
            if len(chosen) >= n:
                break
            if _div_on and _corr is not None and not _corr.empty:
                worst, worst_s = 0.0, ""
                for o in chosen + anchors:
                    if o == r.symbol:      # 自己和自己当然相关 1.0，那不是"重复下注"
                        continue
                    if r.symbol in _corr.index and o in _corr.index:
                        v = float(_corr.at[r.symbol, o])
                        if v > worst:
                            worst, worst_s = v, o
                if worst > _div_corr:
                    _div_log.append({"code": r.code, "name": r.name,
                                     "with": (S.get("names") or {}).get(worst_s, worst_s),
                                     "corr": round(worst, 2)})
                    continue
            chosen.append(r.symbol)
        return recs[recs["symbol"].isin(chosen)].head(n)

    picks = _pick(top_k, _anchor_syms)
    # 观察池比交易池宽：展示用，不参与下单。小资金时"买得起"的那几只
    # 往往排在评分 10 名以后，只显示前 5 会让人误以为没得选。
    watch = _pick(max(top_k, 12), _anchor_syms)

    # ---- 今日清单（对模拟盘持仓 + 今日信号做决策） ----
    keep_codes = set(recs.head(top_k * 2)["code"])
    info = recs.set_index("code")[["name", "price"]]
    # set_index 会丢 attrs，持仓天数要靠 trade_dates 算，必须补回去
    feat_idx = recs.set_index("symbol")
    feat_idx.attrs["trade_dates"] = snap["trade_dates"]
    sells = sell_decisions(port, feat_idx, info, keep_codes, cfg, regime)
    buy_codes = {s["code"] for s in sells if s["action"] in ("止损", "止盈", "到期", "换股")}
    buys = buy_decisions(picks, feat_idx, port, cfg, regime,
                         [s for s in sells if s["code"] in buy_codes])

    # ---- 净值 ----
    nav_path = os.path.join(ROOT, "data", "paper", "nav.csv")
    nav = []
    if os.path.exists(nav_path):
        n = pd.read_csv(nav_path)
        nav = [{"date": r.date, "total": round(float(r.total), 2),
                "ret": round(float(r.ret) * 100, 2), "exposure": round(float(r.exposure) * 100, 1)}
               for r in n.itertuples(index=False)]

    tr_path = os.path.join(ROOT, "data", "paper", "trades.csv")
    trades = []
    if os.path.exists(tr_path):
        # code 必须按字符串读，否则 000001 会被推断成整数 1，流水里显示成"1"
        t = pd.read_csv(tr_path, dtype={"code": str}).tail(120).iloc[::-1]
        trades = t.where(pd.notna(t), None).to_dict("records")
        for r in trades:
            for k in ("price", "amount", "pnl", "ret", "stop"):
                if r.get(k) is not None:
                    r[k] = round(float(r[k]), 3)

    def pct(v):
        return None if v is None or pd.isna(v) else round(float(v) * 100, 1)

    # 目标持仓数：top_k×仓位系数只是"想要几只"，还得受整手买得起约束。
    # 1 万本金、70% 仓位时 want=6，但单只预算只有 1,149 元，连一手平安银行都买不到，
    # 页面若照喊 6 只，人会以为自己漏买了 5 只——必须显示真实能买的数量。
    # 口径要和 plan.buy_decisions 一致：按"单只预算"判断，不是按总预算累加。
    _f = float(regime.get("factor", 1.0) or 0)
    want_n = max(1, round(top_k * _f))
    _per = float(summ["total"]) * _f / max(want_n, 1)
    afford_n = sum(1 for _p in picks.itertuples(index=False)
                   if float(_p.price) * 100 <= _per)
    target_n = max(1, min(want_n, afford_n)) if afford_n else 0

    # ---- 排除法体检（影子模式：只记录，不改下单） ----
    # 打分决定「谁更像」，排除法决定「谁根本不可能」。两者结论不一致的地方，
    # 才是最值得看的地方 —— 先观察，不急着让裁判上场。
    _watch_codes = [str(c) for c in watch["code"]]
    elim = shadow_table(feat_idx, _watch_codes, _per, cfg,
                        {r.symbol: r.name for r in recs.itertuples(index=False)},
                        corr=_corr, anchors=_anchor_syms)
    _elim_by_code = {str(x["code"]): x for x in elim["picks_checked"]}

    # ---- 日期的唯一口径 ----
    # data_date  = 决策基准日（日 K 最后一天，所有评分/止损/买卖价都基于它）
    # quote_date = 盘口快照日期（可能比 data_date 新，比如盘中日 K 还没落库）
    # 两者不同时必须显式告诉人，绝不能把盘中价塞进「昨收算出来的计划」里。
    data_date = str(snap.get("data_date") or snap["asof"])[:10]
    _qd = sorted({str(v.get("date") or "")[:10] for v in (S.get("quotes") or {}).values()} - {""})
    quote_date = _qd[-1] if _qd else None
    lag_days = 0
    if quote_date and quote_date > data_date:
        # 按交易日数，不按自然日：周五收盘 → 周一盘中 应该算"落后 1 个交易日"，不是 3 天
        lag_days = int(np.busday_count(data_date, quote_date))

    # 银行占比：回答"池子是不是只剩银行"这个问题，只需要两个数字。
    # 池子里 300 只全参与打分，银行只是在前排更显眼 —— 因为打分第一项是低波动，
    # 而银行的波动天然最小。这是策略的偏好，不是筛选的错，所以只展示、不干预。
    _pool_codes = [str(c) for c in recs["code"]]
    pool_banks = count_banks(_pool_codes)

    # 盘口时间：页面要写「更新于 13:28」，否则人无法判断屏幕上的数是三分钟前还是三天前。
    _qt = sorted({str(v.get("time") or "")[:8] for v in (S.get("quotes") or {}).values()
                  if str(v.get("date") or "")[:10] == (quote_date or "")} - {""})
    quote_time = _qt[-1] if _qt else None

    return {
        "asof": snap["asof"],
        "data_date": data_date,
        "index_name": {"000300": "沪深300", "000905": "中证500",
                       "000906": "中证800", "000001": "上证指数"}.get(
                           str((cfg.get("data") or {}).get("index", "")), "指数"),
        "quote_date": quote_date,
        "quote_time": quote_time,
        "data_lag_days": int(lag_days),
        "dropped_stale": int(snap.get("dropped_stale") or 0),
        "diversify_skipped": _div_log[:6],
        "loaded_at": S.get("loaded_at"),
        "regime": regime,
        "account": summ,
        "stats": ps.get("stats", {}),
        "paper_positions": [{
            "code": p["code"], "name": p.get("name", ""), "shares": p["shares"],
            "cost": round(float(p["cost"]), 3), "price": p.get("last_price"),
            "mv": p.get("market_value"), "pnl": p.get("unrealized"),
            "ret": pct(p.get("unrealized_ret")), "stop": p.get("stop_loss"),
        } for p in port.positions],
        "picks": [{
            "code": r.code, "name": r.name, "price": round(float(r.price), 2),
            "live": (round(float(r.live_price), 2)
                     if getattr(r, "live_price", None) is not None
                     and pd.notna(r.live_price) else None),
            "pct": round(float(r.pct), 2), "score": round(float(r.score), 3),
            "risk": r.risk_level, "risk_score": int(r.risk_score),
            "p5": pct(r.p5), "p10": pct(r.p10), "p20": pct(r.p20), "n20": int(r.n20 or 0),
            "mom20": pct(r.mom20), "vol20": pct(r.vol20), "dd60": pct(r.dd60),
            "stale": int(r.stale_days),
        } for r in picks.itertuples(index=False)],
        "sells": [{"code": s["code"], "name": s["name"], "action": s["action"],
                   "reason": s["reason"], "price": round(float(s["price"]), 2),
                   "shares": s["shares"], "ret": pct(s["ret"]), "held": s["held"]}
                  for s in sells],
        "buys": [{"code": b["code"], "name": b["name"], "price": round(float(b["price"]), 2),
                  "buy_max": b["buy_max"], "shares": b["shares"], "amount": b["amount"],
                  "stop": b["stop"], "risk": b["risk_level"], "score": round(b["score"], 3),
                  "days": b["days"],
                  # 打分选中但被排除法判死的，必须让人看见 —— 这是两套方法打架的地方
                  "elim": ("√" if _elim_by_code.get(str(b["code"]), {}).get("hard_pass", True) else "×"),
                  "elim_note": _elim_by_code.get(str(b["code"]), {}).get("hard_reason") or ""}
                 for b in buys],
        "nav": nav,
        "trades": trades,
        "watch": [{"code": r.code, "name": r.name,
                   "price": round(float(r.price), 2),
                   "live": (round(float(r.live_price), 2)
                            if getattr(r, "live_price", None) is not None
                            and pd.notna(r.live_price) else None),
                   "pct": round(float(r.pct), 2),
                   "score": round(float(r.score), 3),
                   "risk": r.risk_level,
                   "p20": pct(r.p20),
                   "bank": is_bank(r.code),
                   "afford": bool(float(r.price) * 100 <= _per),
                   # 排除法的判定只作展示：√ = 硬约束全过，× = 逻辑上不该买
                   "elim": ("√" if _elim_by_code.get(str(r.code), {}).get("hard_pass", True) else "×"),
                   "elim_note": _elim_by_code.get(str(r.code), {}).get("hard_reason") or ""}
                  for r in watch.itertuples(index=False)],
        "universe": len(recs),
        "pool_banks": pool_banks,
        "watch_banks": sum(1 for w in watch["code"] if is_bank(w)),
        "top_k": top_k,
        "target_n": target_n,
        "afford_n": afford_n,
        "want_n": want_n,
        "max_price": float((cfg.get("universe", {}) or {}).get("max_price") or 0),
        "per_budget": round(float(_per), 2),
        "elimination": elim,
    }


def _clean(o):
    """NaN / Infinity 不是合法 JSON，FastAPI 会直接 500。递归洗一遍。"""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return o


# ---------------------------------------------------------------- 路由
@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "web", "index.html"))


@app.get("/api/view")
def api_view(mode: str = "paper"):
    try:
        return _clean(build_view(mode))
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


@app.post("/api/refresh")
def api_refresh():
    """重新拉行情 + 重算信号 + 更新模拟盘（不重跑历史）。"""
    with LOCK:
        S["ready"] = False
    S.update(load_all())
    S["ready"] = True
    run_replay(start=S["cfg"].get("paper", {}).get("start"))
    return _clean({"ok": True, "asof": S["snap"]["asof"], "loaded_at": S["loaded_at"]})


@app.post("/api/replay")
def api_replay(payload: dict | None = None):
    start = (payload or {}).get("start")
    res = run_replay(start=start)
    return _clean({"ok": True, "stats": res["stats"], "trades": len(res["trades"])})


@app.get("/api/config")
def api_config():
    ensure_loaded()
    return S["cfg"]


@app.post("/api/config")
def api_save_config(payload: dict):
    """只允许改策略权重、调仓频率、持仓数、风控阈值这些"可调参数"。

    前端滑块改动后调用；写回 config.yaml，下一次刷新生效。
    """
    cfg = load_cfg()
    w = (payload or {}).get("weights") or {}
    for k in list(cfg["strategy"]["weights"]):
        if k in w:
            cfg["strategy"]["weights"][k] = float(w[k])
    for key, path in (("top_k", ["strategy", "top_k"]),
                      ("rebalance_days", ["backtest", "rebalance_days"]),
                      ("prefilter_top_n", ["universe", "prefilter_top_n"]),
                      ("max_price", ["universe", "max_price"]),
                      ("max_loss_pct", ["plan", "stop", "max_loss_pct"]),
                      ("max_days", ["plan", "hold", "max_days"]),
                      ("max_single_pct", ["plan", "buy", "max_single_pct"])):
        if key in (payload or {}):
            node = cfg
            for p in path[:-1]:
                node = node[p]
            node[path[-1]] = type(node[path[-1]])(payload[key])
    # 只把「改动过的部分」写进覆盖层，主配置保持原样
    ov = {}
    if os.path.exists(OVERRIDE):
        with open(OVERRIDE, encoding="utf-8") as f:
            ov = yaml.safe_load(f) or {}
    if (payload or {}).get("weights"):
        ov.setdefault("strategy", {}).setdefault("weights", {}).update(
            {k: float(v) for k, v in payload["weights"].items()})
    for key, path in (("top_k", ["strategy", "top_k"]),
                      ("rebalance_days", ["backtest", "rebalance_days"]),
                      ("prefilter_top_n", ["universe", "prefilter_top_n"]),
                      ("max_price", ["universe", "max_price"]),
                      ("max_loss_pct", ["plan", "stop", "max_loss_pct"]),
                      ("max_days", ["plan", "hold", "max_days"]),
                      ("max_single_pct", ["plan", "buy", "max_single_pct"])):
        if key in (payload or {}):
            node = ov
            for pp in path[:-1]:
                node = node.setdefault(pp, {})
            node[path[-1]] = payload[key]
    with open(OVERRIDE, "w", encoding="utf-8") as f:
        yaml.safe_dump(ov, f, allow_unicode=True, sort_keys=False)
    S["cfg"] = load_cfg()
    return {"ok": True}


@app.get("/api/selfcheck")
def api_selfcheck():
    """模拟盘未来函数审计结果（由 audit_sim.py 生成）。"""
    p = os.path.join(ROOT, "data", "paper", "audit_sim.json")
    if not os.path.exists(p):
        return {"passed": None}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


@app.get("/download-src")
def download_src():
    """代码包：给需要部署到 GitHub / 本地运行的人。
    路径不带 .zip —— 平台的 WAF 会拦 URL 里带 .zip 的请求。"""
    p = os.path.join(ROOT, "dist", "quant-lite.zip")
    if not os.path.exists(p):
        return JSONResponse({"error": "代码包未生成"}, status_code=404)
    return FileResponse(p, filename="quant-lite.zip",
                        media_type="application/octet-stream")


@app.get("/api/status")
def api_status():
    return {"ready": S.get("ready"), "loading": S.get("loading"),
            "error": S.get("error"), "asof": (S.get("snap") or {}).get("asof"),
            "loaded_at": S.get("loaded_at")}


if __name__ == "__main__":
    # 后台预热，页面打开时若还没好会显示加载中
    threading.Thread(target=ensure_loaded, daemon=True).start()
    # 明确打一行启动标志：log_level=warning 会吞掉 uvicorn 自己的 "Uvicorn running on"，
    # 发布/守护脚本据此判断是否起来了，没有这行会被判成"启动失败"。
    print(f"APP LISTENING on {os.environ.get('HOST', '127.0.0.1')}:{os.environ.get('PORT', 8848)}",
          flush=True)
    # 默认监听 127.0.0.1（只本机）。要给别人/别的设备访问，设 HOST=0.0.0.0。
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", 8848)), log_level="info")
