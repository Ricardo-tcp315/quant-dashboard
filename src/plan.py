"""每日操盘清单：把选股结果翻译成"今天买什么/卖什么/拿着什么"。

设计要点（针对手工操盘）：
- 输出是**动作清单**，不是研究数据。每条都能直接执行。
- 卖出优先级高于买入：先处理风险，再谈机会。
- 大盘决定总仓位（趋势跟踪），市场弱就自动降仓，避免逆势满仓。
- 每个买入建议都带：买入价上限、股数、金额、止损价、计划持有天数。
"""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd

ACTION_COLOR = {
    "止损": "#dc2626",
    "止盈": "#ea580c",
    "到期": "#6b7280",
    "走弱": "#dc2626",
    "换股": "#6b7280",
    "减仓": "#ea580c",
}


# ---------------------------------------------------------------- 大盘环境
def market_regime(index_df: pd.DataFrame, cfg: dict) -> dict:
    """沪深300 趋势判断 → 目标仓位系数。"""
    c = index_df["close"]
    ma_fast = int(cfg["plan"]["market"]["ma_fast"])
    ma_slow = int(cfg["plan"]["market"]["ma_slow"])
    ma20 = c.rolling(ma_fast).mean().iloc[-1]
    ma60 = c.rolling(ma_slow).mean().iloc[-1]
    px = float(c.iloc[-1])
    pct5 = float(px / c.iloc[-6] - 1) if len(c) > 6 else 0.0
    pct20 = float(px / c.iloc[-21] - 1) if len(c) > 21 else 0.0

    above_fast = px > ma20
    fast_above_slow = ma20 > ma60
    if above_fast and fast_above_slow:
        key, factor = "强势", 1.0
    elif above_fast and not fast_above_slow:
        key, factor = "修复", 0.7
    elif (not above_fast) and fast_above_slow:
        key, factor = "调整", 0.5
    else:
        key, factor = "弱势", 0.3

    cfgmap = cfg["plan"]["market"]["exposure"]
    factor = float(cfgmap.get(key, factor))
    return {
        "regime": key,
        "factor": factor,
        "close": px,
        "ma_fast": round(float(ma20), 2),
        "ma_slow": round(float(ma60), 2),
        "pct5": pct5,
        "pct20": pct20,
        "date": str(index_df["date"].iloc[-1])[:10],
    }


# ---------------------------------------------------------------- 止损价
def calc_stop(price: float, atr_amount: float, cfg: dict) -> float:
    """止损价 = max(最大亏损线, ATR 波动线)。低波动股按 ATR 收紧，高波动股被最大亏损兜住。"""
    p = cfg["plan"]["stop"]
    pct_stop = price * (1 - float(p["max_loss_pct"]))
    atr_stop = price - float(p["atr_mult"]) * atr_amount if atr_amount > 0 else pct_stop
    return round(max(pct_stop, atr_stop), 2)


# ---------------------------------------------------------------- 卖出决策
def sell_decisions(port, feat: pd.DataFrame, info: pd.DataFrame, top_codes: set, cfg, regime) -> list:
    """对每只持仓判断是否该卖。返回动作列表（按紧急度排序）。"""
    out = []
    hold_cfg = cfg["plan"]["hold"]
    max_days = int(hold_cfg["max_days"])
    tp = hold_cfg.get("take_profit_pct")
    trade_dates = feat.attrs.get("trade_dates", [])

    for p in port.positions:
        code = p["code"]
        px = p.get("last_price")
        if not px:
            continue
        cost = float(p["cost"])
        ret = px / cost - 1
        stop = p.get("stop_loss")
        # 持有交易日数
        held = 0
        if p.get("buy_date") and trade_dates:
            held = sum(1 for d in trade_dates if str(d)[:10] >= str(p["buy_date"])[:10])
        p["held_days"] = held

        action, reason, urgency = None, "", 0

        if stop and px <= float(stop):
            action, reason, urgency = "止损", f"跌破止损价 {stop}", 100
        elif tp and ret >= float(tp):
            action, reason, urgency = "止盈", f"浮盈 {ret*100:.1f}% 达目标", 90
        elif held >= max_days:
            action, reason, urgency = "到期", f"已持有 {held} 个交易日（计划 {max_days}）", 70
        elif code not in top_codes:
            action, reason, urgency = "换股", "已掉出推荐名单，趋势转弱", 60
        elif regime["regime"] == "弱势" and ret < 0:
            action, reason, urgency = "减仓", "大盘弱势且个股浮亏", 55

        if action:
            out.append(
                {
                    "code": code, "name": p.get("name", ""), "action": action,
                    "reason": reason, "urgency": urgency, "price": px, "cost": cost,
                    "ret": ret, "shares": p["shares"], "stop": stop, "held": held,
                }
            )
    out.sort(key=lambda x: -x["urgency"])
    return out


# ---------------------------------------------------------------- 买入决策
def buy_decisions(recs: pd.DataFrame, feat: pd.DataFrame, port, cfg, regime, sell_list) -> list:
    """从推荐名单里挑出可买的，算好股数、金额、止损价。"""
    plan_cfg = cfg["plan"]
    target_n = int(cfg["strategy"]["top_k"])
    summary = port.summary()

    # 卖出后可回收的资金
    sell_back = sum(
        s["price"] * s["shares"] for s in sell_list if s["action"] in ("止损", "止盈", "到期", "换股")
    )
    cash_now = port.cash + sell_back

    # 目标持仓数按大盘系数压缩（弱市少买）
    target_n = max(1, int(round(target_n * regime["factor"])))
    held = len(port.positions) - len([s for s in sell_list if s["action"] in ("止损", "止盈", "到期", "换股")])
    need = target_n - held
    if need <= 0:
        return []

    total_assets = summary["total"] + sell_back
    # 单只预算：总资产 * 目标仓位 / 目标只数，且不超过可用现金
    budget_per = total_assets * regime["factor"] / max(target_n, 1)
    cap_pct = float(plan_cfg["buy"]["max_single_pct"])
    budget_per = min(budget_per, total_assets * cap_pct)
    budget_per = min(budget_per, cash_now / need)

    held_codes = port.codes() - {s["code"] for s in sell_list if s["action"] in ("止损", "止盈", "到期", "换股")}
    cand = recs[~recs["code"].isin(held_codes)].head(need * 2)

    out, spent = [], 0.0
    chase = float(plan_cfg["buy"]["chase_limit"])
    for r in cand.itertuples(index=False):
        if len(out) >= need:
            break
        # 执行价用**现价**：限价单挂在哪、买几股，取决于此刻的价格，
        # 不是昨天收盘。基准日收盘只决定"买谁"和"止损设多深"。
        _lv = getattr(r, "live_price", None)
        px = float(_lv) if _lv is not None and pd.notna(_lv) and float(_lv) > 0 else float(r.price)
        if px <= 0:
            continue
        budget = min(budget_per, cash_now - spent)
        if budget < px * 100:
            continue
        shares = int(budget / px // 100 * 100)
        if shares < 100:
            continue
        amount = shares * px
        atr = float(feat.loc[r.symbol, "atr_pct"]) * px if r.symbol in feat.index else 0.0
        stop = calc_stop(px, atr, cfg)
        out.append(
            {
                "code": r.code, "name": r.name, "price": px,
                "buy_max": round(px * (1 + chase), 2),
                "shares": shares, "amount": round(amount, 0),
                "stop": stop, "risk_pct": round(stop / px - 1, 4),
                "score": float(r.score), "risk_level": r.risk_level,
                "p5": r.p5, "p10": r.p10, "p20": r.p20,
                "days": int(plan_cfg["hold"]["max_days"]),
            }
        )
        spent += amount
    return out


# ---------------------------------------------------------------- 渲染
def _money(v):
    return f"{v:,.0f}"


def _pct(v, digits=1):
    if v is None or pd.isna(v):
        return "<span class='mut'>—</span>"
    cls = "up" if v > 0 else ("down" if v < 0 else "mut")
    return f"<span class='{cls}'>{'+' if v > 0 else ''}{v*100:.{digits}f}%</span>"


def build_plan(path, cfg, regime, buys, sells, holds, summary, data_date, meta):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    title = cfg["plan"]["title"]

    # ---- 今日待办摘要 ----
    todos = []
    for s in sells:
        todos.append((f"卖出 {s['code']} {s['name']}", f"{s['action']}：{s['reason']}", ACTION_COLOR.get(s["action"], "#6b7280")))
    for b in buys:
        todos.append(
            (f"买入 {b['code']} {b['name']}",
             f"{b['shares']} 股，限价 ≤ {b['buy_max']:.2f}，止损 {b['stop']:.2f}",
             "#2563eb")
        )
    if not todos:
        todos.append(("今日无需操作", "继续持有，或空仓等待更好机会", "#6b7280"))

    todo_html = "".join(
        f"<div class='todo'><span class='todo-bar' style='background:{c}'></span>"
        f"<div><div class='todo-t'>{t}</div><div class='todo-s'>{s}</div></div></div>"
        for t, s, c in todos
    )

    # ---- 卖出表 ----
    if sells:
        srow = "".join(
            f"<tr><td class='mono'>{s['code']}</td><td class='nm'>{s['name']}</td>"
            f"<td><span class='tag' style='background:{ACTION_COLOR.get(s['action'],'#6b7280')}'>{s['action']}</span></td>"
            f"<td class='r'>{s['shares']:,}</td><td class='r'>{s['price']:.2f}</td>"
            f"<td class='r'>{s['cost']:.2f}</td><td class='r'>{_pct(s['ret'])}</td>"
            f"<td class='hint'>{s['reason']}</td></tr>"
            for s in sells
        )
        sell_html = f"""<table><thead><tr><th>代码</th><th>名称</th><th>动作</th><th class='r'>股数</th>
        <th class='r'>现价</th><th class='r'>成本</th><th class='r'>浮动</th><th>触发原因</th></tr></thead>
        <tbody>{srow}</tbody></table>"""
    else:
        sell_html = "<div class='empty'>无卖出信号 —— 现有持仓全部可继续持有</div>"

    # ---- 买入表 ----
    if buys:
        brow = "".join(
            f"<tr><td class='mono'>{b['code']}</td><td class='nm'>{b['name']}</td>"
            f"<td class='r'>≤{b['buy_max']:.2f}</td><td class='r'><b>{b['shares']:,}</b></td>"
            f"<td class='r'>{_money(b['amount'])}</td>"
            f"<td class='r down'>{b['stop']:.2f}<span class='tiny'>({b['risk_pct']*100:.1f}%)</span></td>"
            f"<td class='r'>{b['days']}日</td>"
            f"<td class='r'>{b['score']:+.2f}</td>"
            f"<td class='r'>{b['p10']*100:.0f}%</td></tr>"
            for b in buys
        )
        buy_html = f"""<table><thead><tr><th>代码</th><th>名称</th><th class='r'>买入限价</th><th class='r'>股数</th>
        <th class='r'>金额</th><th class='r'>止损价</th><th class='r'>计划持有</th><th class='r'>评分</th>
        <th class='r'>10日上涨概率</th></tr></thead><tbody>{brow}</tbody></table>"""
    else:
        buy_html = f"<div class='empty'>今日不建仓 —— 当前目标仓位 {regime['factor']*100:.0f}%，已达标或现金不足</div>"

    # ---- 持有表 ----
    if holds:
        hrow = "".join(
            f"<tr><td class='mono'>{h['code']}</td><td class='nm'>{h['name']}</td>"
            f"<td class='r'>{h['shares']:,}</td><td class='r'>{h['cost']:.2f}</td>"
            f"<td class='r'>{h['last_price']:.2f}</td><td class='r'>{_pct(h['unrealized_ret'])}</td>"
            f"<td class='r'>{_money(h['unrealized'])}</td>"
            f"<td class='r'>{h['stop_loss']:.2f}</td>"
            f"<td class='r'>{h.get('held_days','—')}/{cfg['plan']['hold']['max_days']}</td></tr>"
            for h in holds
        )
        hold_html = f"""<table><thead><tr><th>代码</th><th>名称</th><th class='r'>股数</th><th class='r'>成本</th>
        <th class='r'>现价</th><th class='r'>浮动</th><th class='r'>浮盈额</th><th class='r'>止损价</th>
        <th class='r'>已持有</th></tr></thead><tbody>{hrow}</tbody></table>"""
    else:
        hold_html = "<div class='empty'>当前空仓</div>"

    reg_color = {"强势": "#dc2626", "修复": "#ea580c", "调整": "#f59e0b", "弱势": "#0f9d58"}[regime["regime"]]
    tp_txt = f"{cfg['plan']['hold']['take_profit_pct']*100:.0f}%" if cfg["plan"]["hold"].get("take_profit_pct") else "不设"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root{{--bg:#f4f5f7;--card:#fff;--line:#e6e8eb;--txt:#15171a;--sub:#6b7280;--accent:#1d4ed8}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--txt);line-height:1.55;
font-family:-apple-system,"PingFang SC","Microsoft YaHei",Inter,system-ui,sans-serif}}
.wrap{{max-width:1100px;margin:0 auto;padding:16px 14px 44px}}
header{{background:linear-gradient(125deg,#0b1220,#12306b);color:#fff;border-radius:14px;padding:18px 20px;margin-bottom:14px}}
header h1{{margin:0 0 4px;font-size:19px;font-weight:700;letter-spacing:-.2px}}
header .meta{{font-size:12px;color:#a8b8e8}}
.regime{{margin-top:10px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}}
.rtag{{background:{reg_color};color:#fff;border-radius:6px;padding:3px 10px;font-size:13px;font-weight:700}}
.rdesc{{font-size:12.5px;color:#dbe4ff}}
.sec{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:14px}}
.sec h2{{font-size:14.5px;margin:0 0 10px;display:flex;align-items:center;gap:7px}}
.sec h2 i{{width:4px;height:14px;background:var(--accent);border-radius:2px;display:inline-block;font-style:normal}}
.sec h2 .cnt{{font-size:12px;color:var(--sub);font-weight:400;margin-left:auto}}
.todo{{display:flex;gap:10px;padding:9px 0;border-bottom:1px dashed #eef0f3}}
.todo:last-child{{border-bottom:none}}
.todo-bar{{width:3px;border-radius:2px;flex:0 0 3px}}
.todo-t{{font-weight:650;font-size:14px}}
.todo-s{{font-size:12.5px;color:var(--sub);margin-top:1px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{padding:8px 5px;border-bottom:1px solid #f1f2f4;text-align:left;white-space:nowrap}}
th{{color:var(--sub);font-weight:600;font-size:11px;letter-spacing:.3px;text-transform:uppercase}}
tbody tr:hover{{background:#fafbff}}
.r{{text-align:right;font-variant-numeric:tabular-nums}}
.mono{{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--sub)}}
.nm{{font-weight:600}}
.up{{color:#dc2626;font-weight:650}}
.down{{color:#0f9d58;font-weight:650}}
.mut{{color:var(--sub)}}
.tiny{{font-size:10px;color:var(--sub)}}
.tag{{color:#fff;border-radius:5px;padding:2px 7px;font-size:11.5px;font-weight:650}}
.hint{{font-size:12px;color:#4b5563;white-space:normal;line-height:1.4}}
.empty{{color:var(--sub);font-size:13px;padding:8px 2px}}
.kpis{{display:grid;grid-template-columns:repeat(5,1fr);gap:9px;margin-bottom:14px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 8px;text-align:center}}
.kv{{font-size:17px;font-weight:700;letter-spacing:-.3px}}
.kl{{font-size:11px;color:var(--sub);margin-top:2px}}
.rules{{font-size:12.5px;color:#374151;margin:0;padding-left:18px}}
.rules li{{margin:4px 0}}
.warn{{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:11px 14px;font-size:12.5px;color:#92400e}}
footer{{font-size:11.5px;color:var(--sub);text-align:center;margin-top:16px;line-height:1.8}}
@media(max-width:780px){{.kpis{{grid-template-columns:repeat(2,1fr)}}table{{font-size:12px}}
th,td{{padding:7px 4px}}.hint{{display:none}}}}
</style></head><body><div class="wrap">

<header>
  <h1>{title}</h1>
  <div class="meta">行情日期 <b>{data_date}</b> · 生成 {now} · 账户总资产 ¥{summary['total']:,.0f}</div>
  <div class="regime">
    <span class="rtag">大盘{regime['regime']}</span>
    <span class="rdesc">沪深300 {regime['close']:.0f}（MA{cfg['plan']['market']['ma_fast']} {regime['ma_fast']:.0f} / MA{cfg['plan']['market']['ma_slow']} {regime['ma_slow']:.0f}）
    · 5日 {regime['pct5']*100:+.1f}% · 建议仓位 {regime['factor']*100:.0f}%</span>
  </div>
</header>

<div class="kpis">
  <div class="kpi"><div class="kv">¥{summary['total']:,.0f}</div><div class="kl">总资产</div></div>
  <div class="kpi"><div class="kv">{_pct(summary['total_ret'])}</div><div class="kl">累计收益</div></div>
  <div class="kpi"><div class="kv">{summary['position_n']} 只</div><div class="kl">持仓数</div></div>
  <div class="kpi"><div class="kv">{summary['exposure']*100:.0f}%</div><div class="kl">当前仓位</div></div>
  <div class="kpi"><div class="kv">¥{summary['cash']:,.0f}</div><div class="kl">可用现金</div></div>
</div>

<div class="sec">
  <h2><i></i>今日待办（{len([t for t in todos if '无需' not in t[0]])} 项）</h2>
  {todo_html}
</div>

<div class="sec">
  <h2><i></i>卖出（先处理风险）<span class="cnt">{len(sells)} 只</span></h2>
  {sell_html}
</div>

<div class="sec">
  <h2><i></i>买入（按评分优先）<span class="cnt">{len(buys)} 只</span></h2>
  {buy_html}
</div>

<div class="sec">
  <h2><i></i>继续持有<span class="cnt">{len(holds)} 只</span></h2>
  {hold_html}
</div>

<div class="sec">
  <h2><i></i>今日使用的规则</h2>
  <ul class="rules">
    <li><b>止损</b>：买入时按 ATR 与最大亏损 {cfg['plan']['stop']['max_loss_pct']*100:.0f}% 双重约束设定，触及即卖，不商量。</li>
    <li><b>止盈</b>：浮盈达 {tp_txt} 提示卖出。</li>
    <li><b>到期</b>：持有满 {cfg['plan']['hold']['max_days']} 个交易日强制评估，不留无限期套牢。</li>
    <li><b>换股</b>：跌出推荐名单前 {cfg['strategy']['top_k'] * 2} 名即卖出（留 {cfg['strategy']['top_k']}→{cfg['strategy']['top_k'] * 2} 名缓冲区，避免噪声换手）。</li>
    <li><b>买入限价</b>：不超过现价 {cfg['plan']['buy']['chase_limit']*100:.0f}%，开盘跳空过高就当日放弃，不追高。</li>
    <li><b>仓位</b>：由沪深300 趋势决定（当前 {regime['regime']} → {regime['factor']*100:.0f}%），弱市自动降仓。</li>
  </ul>
</div>

<div class="warn">
  <b>必读：</b>这是<b>基于历史统计的执行清单，不是投资建议</b>。信号来自动量/趋势因子，在震荡市与风格切换时会连续失效。
  请务必先纸面跟踪 1 个月再投入真金白银；单只仓位不要超过 {cfg['plan']['buy']['max_single_pct']*100:.0f}%，总仓位不要超过建议值。
</div>

<footer>
  数据：新浪财经真实行情（后复权）· 股票池 {meta['universe']} · 每次运行会读取 portfolio.json 真实持仓<br>
  记录成交：<code>python trade.py buy 600887 28.50 600</code> · <code>python trade.py sell 600887 30.10</code>
</footer>
</div></body></html>"""

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
