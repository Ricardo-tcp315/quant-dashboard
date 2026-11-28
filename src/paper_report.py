"""纸面账户页面：净值曲线、绩效指标、持仓、明日信号、历史成交。

该页面同时作为 GitHub Pages 的首页（index.html），可直接在平板浏览器打开。
"""
from __future__ import annotations

import base64
import io
import os
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams["axes.unicode_minus"] = False


def _chart(nav: pd.DataFrame) -> str | None:
    if nav is None or len(nav) < 2:
        return None
    d = nav.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")
    eq = d["equity"].astype(float)
    norm = eq / eq.iloc[0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(d["date"], eq.values, color="#dc2626", lw=1.9)
    ax1.set_title("Paper Account Equity (CNY)", fontsize=10)
    ax1.grid(alpha=0.25)
    dd = (eq / eq.cummax() - 1) * 100
    ax2.fill_between(d["date"], dd.values, 0, color="#0f9d58", alpha=0.28)
    ax2.set_title("Drawdown (%)", fontsize=9)
    ax2.grid(alpha=0.25)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=8)
    fig.autofmt_xdate()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _perf(nav: pd.DataFrame) -> dict:
    if nav is None or len(nav) < 2:
        return {}
    d = nav.copy()
    d["date"] = pd.to_datetime(d["date"])
    eq = d.sort_values("date")["equity"].astype(float)
    ret = eq.pct_change().dropna()
    n = len(eq)
    total = float(eq.iloc[-1] / eq.iloc[0] - 1)
    ann = float((1 + total) ** (252 / max(n, 1)) - 1)
    mdd = float((eq / eq.cummax() - 1).min())
    sharpe = float(ret.mean() / (ret.std() + 1e-12) * (252 ** 0.5)) if len(ret) > 2 else 0.0
    win = float((ret > 0).mean()) if len(ret) else 0.0
    return dict(total=total, ann=ann, mdd=mdd, sharpe=sharpe, win=win, days=n)


def _pct(v, d=2):
    if v is None or pd.isna(v):
        return "<span class='mut'>—</span>"
    cls = "up" if v > 0 else ("down" if v < 0 else "mut")
    return f"<span class='{cls}'>{'+' if v > 0 else ''}{v*100:.{d}f}%</span>"


def build_paper_page(cfg, ledger, ps, regime, today, buys, sells, holds, signals,
                     out_path: str | None = None) -> str:
    out_path = out_path or cfg.get("paper", {}).get("output", "output/index.html")
    nav = pd.read_csv(ps["nav"]) if os.path.exists(ps["nav"]) else None
    trades = pd.read_csv(ps["trades"]) if os.path.exists(ps["trades"]) else None
    s = ledger.summary()
    perf = _perf(nav)
    chart = _chart(nav)

    # ---- 持仓 ----
    if ledger.positions:
        prow = "".join(
            f"<tr><td class='mono'>{p['code']}</td><td class='nm'>{p['name']}</td>"
            f"<td class='r'>{p['shares']:,}</td><td class='r'>{p['cost']:.2f}</td>"
            f"<td class='r'>{p.get('last_price', 0):.2f}</td>"
            f"<td class='r'>{_pct(p.get('unrealized_ret'))}</td>"
            f"<td class='r'>{p.get('unrealized', 0):+,.0f}</td>"
            f"<td class='r'>{(p.get('stop_loss') or 0):.2f}</td>"
            f"<td class='r'>{p.get('held_days', '—')}</td></tr>"
            for p in ledger.positions
        )
        pos_html = f"""<table><thead><tr><th>代码</th><th>名称</th><th class='r'>股数</th><th class='r'>成本</th>
        <th class='r'>现价</th><th class='r'>浮动</th><th class='r'>浮盈额</th><th class='r'>止损</th>
        <th class='r'>已持有</th></tr></thead><tbody>{prow}</tbody></table>"""
    else:
        pos_html = "<div class='empty'>空仓</div>"

    # ---- 明日信号 ----
    if signals:
        sig_row = "".join(
            f"<tr><td><span class='tag' style='background:{'#dc2626' if g['action']=='BUY' else '#0f9d58'}'>"
            f"{'买入' if g['action']=='BUY' else '卖出'}</span></td>"
            f"<td class='mono'>{g['code']}</td><td class='nm'>{g['name']}</td>"
            f"<td class='r'>{g.get('shares', '—') if g['action']=='BUY' else '全部'}</td>"
            f"<td class='r'>{('≤%.2f' % g['limit']) if g['action']=='BUY' else '开盘价'}</td>"
            f"<td class='r'>{('%.2f' % g['stop']) if g.get('stop') else '—'}</td>"
            f"<td class='hint'>{g.get('reason', '按规则建仓')}</td></tr>"
            for g in signals
        )
        sig_html = f"""<table><thead><tr><th>方向</th><th>代码</th><th>名称</th><th class='r'>股数</th>
        <th class='r'>限价</th><th class='r'>止损</th><th>说明</th></tr></thead><tbody>{sig_row}</tbody></table>"""
    else:
        sig_html = "<div class='empty'>明日无操作信号</div>"

    # ---- 历史成交 ----
    if trades is not None and len(trades):
        t = trades.tail(25).iloc[::-1]
        trow = "".join(
            f"<tr><td class='mono'>{r.date}</td><td class='mono'>{r.code}</td><td class='nm'>{r.name}</td>"
            f"<td><span class='{'up' if r.action=='BUY' else 'down'}'>{r.action}</span></td>"
            f"<td class='r'>{int(r.shares):,}</td><td class='r'>{r.price:.2f}</td>"
            f"<td class='r'>{r.amount:,.0f}</td><td class='hint'>{r.reason}</td></tr>"
            for r in t.itertuples(index=False)
        )
        trade_html = f"""<table><thead><tr><th>日期</th><th>代码</th><th>名称</th><th>方向</th>
        <th class='r'>股数</th><th class='r'>成交价</th><th class='r'>金额</th><th>原因</th></tr></thead>
        <tbody>{trow}</tbody></table>"""
        trade_n = len(trades)
    else:
        trade_html = "<div class='empty'>暂无成交（跑满一个交易日后开始记录）</div>"
        trade_n = 0

    reg_color = {"强势": "#dc2626", "修复": "#ea580c", "调整": "#f59e0b", "弱势": "#0f9d58"}[regime["regime"]]
    kpi = [
        ("总资产", f"¥{s['total']:,.0f}", "#111827"),
        ("累计收益", _pct(perf.get("total", s["total_ret"])), None),
        ("年化", _pct(perf.get("ann")), None),
        ("最大回撤", f"{perf.get('mdd',0)*100:.1f}%" if perf else "—", "#0f9d58"),
        ("夏普", f"{perf.get('sharpe',0):.2f}" if perf else "—", "#2563eb"),
        ("已平仓/胜率",
         f"{s['closed_n']} 笔" + (f" · {s['win_rate']*100:.0f}%" if s["win_rate"] is not None else ""),
         "#6b7280"),
    ]
    parts = []
    for n, v, c in kpi:
        vv = v if c is None else '<span style="color:' + str(c) + '">' + str(v) + "</span>"
        parts.append("<div class='kpi'><div class='kv'>" + vv + "</div><div class='kl'>" + n + "</div></div>")
    kpi_html = "".join(parts)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>纸面账户 · 量化选股</title>
<style>
:root{{--bg:#f4f5f7;--card:#fff;--line:#e6e8eb;--txt:#15171a;--sub:#6b7280;--accent:#1d4ed8}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--txt);line-height:1.55;
font-family:-apple-system,"PingFang SC","Microsoft YaHei",Inter,system-ui,sans-serif}}
.wrap{{max-width:1080px;margin:0 auto;padding:16px 14px 44px}}
header{{background:linear-gradient(125deg,#0b1220,#12306b);color:#fff;border-radius:14px;padding:18px 20px;margin-bottom:14px}}
header h1{{margin:0 0 4px;font-size:19px;font-weight:700}}
header .meta{{font-size:12px;color:#a8b8e8}}
.badge{{display:inline-block;background:{reg_color};border-radius:6px;padding:2px 9px;font-size:12.5px;font-weight:700;margin-top:8px}}
.kpis{{display:grid;grid-template-columns:repeat(6,1fr);gap:9px;margin-bottom:14px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:11px 8px;text-align:center}}
.kv{{font-size:16px;font-weight:700;letter-spacing:-.3px}}
.kl{{font-size:11px;color:var(--sub);margin-top:2px}}
.sec{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:14px}}
.sec h2{{font-size:14.5px;margin:0 0 10px;display:flex;align-items:center;gap:7px}}
.sec h2 i{{width:4px;height:14px;background:var(--accent);border-radius:2px;display:inline-block;font-style:normal}}
.sec h2 .cnt{{font-size:12px;color:var(--sub);font-weight:400;margin-left:auto}}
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
.tag{{color:#fff;border-radius:5px;padding:2px 7px;font-size:11.5px;font-weight:650}}
.hint{{font-size:12px;color:#4b5563;white-space:normal}}
.empty{{color:var(--sub);font-size:13px;padding:8px 2px}}
img{{width:100%;border-radius:10px}}
.warn{{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:11px 14px;font-size:12.5px;color:#92400e}}
footer{{font-size:11.5px;color:var(--sub);text-align:center;margin-top:16px;line-height:1.85}}
@media(max-width:780px){{.kpis{{grid-template-columns:repeat(3,1fr)}}table{{font-size:12px}}th,td{{padding:7px 4px}}.hint{{display:none}}}}
</style></head><body><div class="wrap">

<header>
  <h1>纸面账户 · 每日自动记录</h1>
  <div class="meta">行情日期 <b>{today}</b> · 更新 {datetime.now().strftime('%Y-%m-%d %H:%M')} · 初始资金 ¥{s['initial']:,.0f}</div>
  <div class="badge">大盘 {regime['regime']} · 目标仓位 {regime['factor']*100:.0f}%</div>
</header>

<div class="kpis">{kpi_html}</div>

<div class="sec">
  <h2><i></i>净值曲线<span class="cnt">{perf.get('days',0)} 个交易日 · 成交 {trade_n} 笔</span></h2>
  {f'<img src="data:image/png;base64,{chart}" alt="equity">' if chart else "<div class='empty'>积累 2 个交易日以上后显示曲线</div>"}
</div>

<div class="sec">
  <h2><i></i>明日待执行信号<span class="cnt">{len(signals)} 条</span></h2>
  <div class="empty" style="padding:0 0 8px;font-size:12px">T+1 规则：这些信号在下一交易日开盘撮合，买入需开盘价 ≤ 限价</div>
  {sig_html}
</div>

<div class="sec">
  <h2><i></i>当前持仓<span class="cnt">{s['position_n']} 只 · 仓位 {s['exposure']*100:.0f}%</span></h2>
  {pos_html}
</div>

<div class="sec">
  <h2><i></i>历史成交<span class="cnt">最近 25 笔</span></h2>
  {trade_html}
</div>

<div class="warn">
  <b>说明：</b>这是自动化纸面模拟账户，<b>不含任何真实资金</b>，用于在真实行情下检验策略是否站得住。
  成交严格按 T+1 开盘价、含佣金税费，不构成投资建议。若纸面账户持续跑输等权基准，说明策略本身没有超额能力。
</div>

<footer>
  数据：新浪财经真实行情 · 财务因子按公告日 point-in-time 对齐<br>
  由 GitHub Actions 每个交易日收盘后自动运行并提交
</footer>
</div></body></html>"""

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return os.path.abspath(out_path)
