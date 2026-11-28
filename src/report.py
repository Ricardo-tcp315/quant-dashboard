"""报告层：把结果渲染成一份自包含的 HTML（含净值图），可直接在平板浏览器打开。"""
from __future__ import annotations

import base64
import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RISK_COLOR = {"A": "#0f9d58", "B": "#3b82f6", "C": "#f59e0b", "D": "#f97316", "E": "#dc2626"}
RISK_TEXT = {"A": "低", "B": "较低", "C": "中", "D": "较高", "E": "高"}


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _chart(eq: pd.Series, bench: pd.Series) -> str:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 5.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(eq.index, eq.values, color="#2563eb", lw=1.8, label="Strategy")
    if bench is not None and len(bench):
        ax1.plot(bench.index, bench.values, color="#9ca3af", lw=1.2, ls="--", label="Equal-weight benchmark")
    ax1.set_title("Equity Curve (CNY)", fontsize=11)
    ax1.legend(loc="upper left", fontsize=8, frameon=False)
    ax1.grid(alpha=0.25)
    ax2.fill_between(eq.index, (eq / eq.cummax() - 1) * 100, 0, color="#dc2626", alpha=0.25)
    ax2.set_title("Drawdown (%)", fontsize=10)
    ax2.grid(alpha=0.25)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=8)
    fig.autofmt_xdate()
    return _fig_to_base64(fig)


def _fmt_pct(x, digits=1):
    return "—" if x is None or pd.isna(x) else f"{x * 100:.{digits}f}%"


def _pct_span(v):
    if v is None or pd.isna(v):
        return "<span class='muted'>—</span>"
    cls = "up" if v > 0 else ("down" if v < 0 else "flat")
    sign = "+" if v > 0 else ""
    return f"<span class='{cls}'>{sign}{v:.2f}%</span>"


def _prob_cell(p, n, enough):
    if p is None or pd.isna(p):
        return "<span class='muted'>—</span>"
    color = "#dc2626" if p >= 0.5 else "#0f9d58"
    note = "" if enough else "<span class='tiny muted'>样本不足</span>"
    return (
        f"<div class='prob'><b style='color:{color}'>{p*100:.0f}%</b>"
        f"<span class='tiny muted'>n={n}</span></div>{note}"
    )


def build_report(path, title, data_date, meta, recs, holdings, eq, bench, metrics, cfg):
    chart64 = _chart(eq, bench)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    kpi = [
        ("回测总收益", f"{metrics['total_return']*100:+.1f}%", "#dc2626" if metrics["total_return"] >= 0 else "#0f9d58"),
        ("年化收益", f"{metrics['annual_return']*100:+.1f}%", "#dc2626" if metrics["annual_return"] >= 0 else "#0f9d58"),
        ("最大回撤", f"{metrics['max_drawdown']*100:.1f}%", "#0f9d58"),
        ("夏普比率", f"{metrics['sharpe']:.2f}", "#2563eb"),
        ("年化波动", f"{metrics['annual_vol']*100:.1f}%", "#6b7280"),
        ("超额收益(对等权)", f"{metrics['excess']*100:+.1f}%", "#dc2626" if metrics["excess"] >= 0 else "#0f9d58"),
    ]
    kpi_html = "".join(
        f"<div class='kpi'><div class='kpi-v' style='color:{c}'>{v}</div><div class='kpi-l'>{n}</div></div>"
        for n, v, c in kpi
    )

    rows = []
    for i, r in enumerate(recs.itertuples(index=False), 1):
        lvl = r.risk_level
        rows.append(
            f"""<tr>
<td class='rank'>{i}</td>
<td class='code'>{r.code}</td>
<td class='name'>{r.name}</td>
<td class='num'>{r.price:.2f}</td>
<td class='num'>{_pct_span(r.pct)}</td>
<td class='num'><b>{r.score:+.2f}</b></td>
<td><span class='badge' style='background:{RISK_COLOR.get(lvl,'#6b7280')}'>{lvl}·{RISK_TEXT.get(lvl,'')}</span></td>
<td>{_prob_cell(r.p5, r.n5, r.e5)}</td>
<td>{_prob_cell(r.p10, r.n10, r.e10)}</td>
<td>{_prob_cell(r.p20, r.n20, r.e20)}</td>
</tr>"""
        )
    rec_html = "\n".join(rows) if rows else "<tr><td colspan='10' class='muted'>无数据</td></tr>"

    hold_rows = []
    for h in holdings.itertuples(index=False):
        hold_rows.append(
            f"<tr><td class='code'>{h.code}</td><td class='name'>{h.name}</td>"
            f"<td class='num'>{h.shares:,}</td><td class='num'>{h.price:.2f}</td>"
            f"<td class='num'>{h.value:,.0f}</td><td class='num'>{h.weight*100:.1f}%</td></tr>"
        )
    hold_html = "\n".join(hold_rows) if hold_rows else "<tr><td colspan='6' class='muted'>空仓</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root{{--bg:#f5f6f8;--card:#fff;--line:#e5e7eb;--txt:#111827;--sub:#6b7280;--accent:#2563eb}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--txt);
font-family:-apple-system,"PingFang SC","Microsoft YaHei",Inter,system-ui,sans-serif;line-height:1.55}}
.wrap{{max-width:1180px;margin:0 auto;padding:20px 16px 48px}}
header{{background:linear-gradient(120deg,#0f172a,#1e3a8a);color:#fff;border-radius:16px;padding:22px 24px;margin-bottom:18px}}
header h1{{margin:0 0 6px;font-size:20px;font-weight:700}}
header .meta{{font-size:12.5px;color:#c7d2fe}}
.chips{{margin-top:10px;display:flex;gap:8px;flex-wrap:wrap}}
.chip{{background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.22);border-radius:999px;padding:3px 10px;font-size:12px}}
.kpis{{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:18px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 10px;text-align:center}}
.kpi-v{{font-size:19px;font-weight:700;letter-spacing:-.3px}}
.kpi-l{{font-size:11.5px;color:var(--sub);margin-top:3px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin-bottom:18px}}
.card h2{{font-size:15px;margin:0 0 12px;display:flex;align-items:center;gap:8px}}
.card h2::before{{content:"";width:4px;height:15px;background:var(--accent);border-radius:2px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{padding:8px 6px;border-bottom:1px solid #f0f1f3;text-align:left;white-space:nowrap}}
th{{color:var(--sub);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.3px}}
tbody tr:hover{{background:#fafbff}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}
.rank{{color:var(--sub);width:34px}}
.code{{color:var(--sub);font-family:ui-monospace,Menlo,monospace;font-size:12px}}
.name{{font-weight:600}}
.up{{color:#dc2626;font-weight:600}}
.down{{color:#0f9d58;font-weight:600}}
.flat{{color:var(--sub)}}
.badge{{display:inline-block;color:#fff;border-radius:6px;padding:2px 8px;font-size:11.5px;font-weight:600}}
.prob{{display:inline-flex;align-items:baseline;gap:5px}}
.tiny{{font-size:10.5px}}
.muted{{color:var(--sub)}}
img{{width:100%;border-radius:10px}}
.note{{font-size:12.5px;color:#374151}}
.note li{{margin:5px 0}}
.warn{{background:#fff7ed;border:1px solid #fed7aa;border-radius:10px;padding:12px 14px;font-size:12.5px;color:#9a3412}}
footer{{font-size:11.5px;color:var(--sub);text-align:center;margin-top:22px;line-height:1.8}}
@media(max-width:760px){{.kpis{{grid-template-columns:repeat(3,1fr)}}table{{font-size:12px}}}}
</style></head><body><div class="wrap">
<header>
  <h1>{title}</h1>
  <div class="meta">行情日期 <b>{data_date}</b> · 生成时间 {now} · 数据源：新浪财经（真实行情，后复权）</div>
  <div class="chips">
    <span class="chip">股票池：{meta['universe']}（{meta['pool_n']} 只）</span>
    <span class="chip">候选：{meta['cand_n']} 只</span>
    <span class="chip">调仓周期：{cfg['backtest']['rebalance_days']} 日</span>
    <span class="chip">持仓：{cfg['strategy']['top_k']} 只等权</span>
  </div>
</header>

<div class="kpis">{kpi_html}</div>

<div class="card">
  <h2>策略净值与回撤（近 {metrics['days']} 个交易日，模拟撮合）</h2>
  <img src="data:image/png;base64,{chart64}" alt="equity curve">
  <div class="note" style="margin-top:8px">
    回测区间 {metrics['start']} ~ {metrics['end']}，起始资金 ¥{cfg['backtest']['start_cash']:,}，
    期末 ¥{metrics['final_equity']:,.0f}；基准为同一股票池等权买入持有（{metrics['bench_return']*100:+.1f}%）。
  </div>
</div>

<div class="card">
  <h2>今日推荐清单（评分排序）</h2>
  <table>
    <thead><tr><th>#</th><th>代码</th><th>名称</th><th class="num">现价</th><th class="num">涨跌幅</th>
    <th class="num">评分</th><th>风险</th><th>5日上涨概率</th><th>10日</th><th>20日</th></tr></thead>
    <tbody>{rec_html}</tbody>
  </table>
  <div class="note muted" style="margin-top:8px">概率为"当前趋势状态下、历史上未来 N 日上涨的频率"，括号内 n 为样本量，非预测、非保证。</div>
</div>

<div class="card">
  <h2>模拟盘建议持仓（等权）</h2>
  <table>
    <thead><tr><th>代码</th><th>名称</th><th class="num">股数</th><th class="num">参考价</th><th class="num">市值</th><th class="num">权重</th></tr></thead>
    <tbody>{hold_html}</tbody>
  </table>
</div>

<div class="card">
  <h2>本系统如何防止"未来函数"</h2>
  <ul class="note">
    <li><b>统一后复权</b>：不使用前复权价（前复权会用未来的除权信息改动历史价格）。</li>
    <li><b>信号与成交分离</b>：T 日收盘后计算信号，T+1 日开盘价成交，不在同一根 K 线内又算又买。</li>
    <li><b>状态与结果不重叠</b>：概率估计用 t 时刻可得的状态，对应 t 之后 h 日的结果。</li>
    <li><b>可成交性</b>：涨停不买入、跌停不卖出、停牌跳过，并计入佣金/印花税/滑点。</li>
    <li><b>样本外验证</b>：回测区间与参数分离，避免"调参调到好看"。</li>
  </ul>
</div>

<div class="warn">
  <b>风险与合规提醒：</b>本报告由自动化脚本生成，<b>仅供个人研究，不构成任何投资建议</b>；
  概率为历史条件频率，样本有限且市场风格会变化，<b>不代表未来表现</b>。
  回测存在样本内选择偏差（股票池按当前流动性筛选），结果偏乐观。请勿据此实盘操作，更不要对外提供荐股服务。
</div>

<footer>
  由本地量化原型自动生成 · 策略与执行解耦，执行层可切换 SimBroker / ThsBroker / QmtBroker<br>
  数据仅用于研究，投资有风险，入市需谨慎
</footer>
</div></body></html>"""

    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
