"""把「今天照着做」推送到微信。

为什么单独一个脚本：GitHub Actions 跑完 build_static 就没人看了，页面沉在
Pages 里要靠自己想起来点开。微信是每天必看的，推送才算真正闭环。

通道（配了哪个走哪个，可以同时配多个，按下面的优先级全部发一遍）：
  PUSHPLUS_TOKEN        https://www.pushplus.plus   微信扫码 30 秒拿 token，免费 200 条/天  ← 推荐
  SERVERCHAN_SENDKEY    https://sct.ftqq.com        微信服务号，免费 5 条/天
  WECOM_WEBHOOK         企业微信群机器人 webhook
  WECOM_CORP_ID + WECOM_AGENT_ID + WECOM_SECRET   企业微信应用消息（可推到个人微信）
  MAIL_SMTP_HOST + MAIL_SMTP_PORT + MAIL_USER + MAIL_PASS + MAIL_TO
                        SMTP 邮件。QQ 邮箱 host=smtp.qq.com port=465，PASS 填「授权码」不是登录密码；
                        MAIL_TO 支持多个收件人，英文逗号分隔

用法：
  python notify.py --dry            # 只打印将要发送的内容，不联网
  python notify.py                  # 按环境变量选通道发送
  python notify.py --channel pushplus

设计原则：
- 推送失败绝不阻断主流程（workflow 里 continue-on-error），页面该发布还发布。
- 正文只放能直接执行的东西：卖什么、买什么、拿着什么、止损多少。
- 价格一律用不复权真实价，和券商 App 显示的一致。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

SITE = "https://ricardo-tcp315.github.io/quant-dashboard/"
TIMEOUT = 12


# ---------------------------------------------------------------- 取数
def load_view() -> dict:
    """优先读 build_static 落盘的 notify.json。

    notify.py 在 CI 里是独立进程，直接调 app.build_view 会重新抓一遍行情
    （1 分钟起，还可能被接口限流）。build_static 刚算完，落一份快照最省事。
    """
    path = os.path.join(ROOT, "output", "notify.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    # 本地手工跑时没有快照，回退到实时计算
    import app as A
    A.ensure_loaded()
    if A.S.get("error"):
        raise RuntimeError(f"数据加载失败：{A.S['error']}")
    return _from_view(A._clean(A.build_view("paper")))


def _from_view(v: dict) -> dict:
    return {
        "asof": v.get("asof"),
        "data_date": v.get("data_date") or v.get("asof"),
        "quote_date": v.get("quote_date"),
        "data_lag_days": v.get("data_lag_days") or 0,
        "quote_time": v.get("quote_time"),
        "dropped_stale": v.get("dropped_stale") or 0,
        "diversify_skipped": v.get("diversify_skipped") or [],
        "index_name": v.get("index_name") or "指数",
        "regime": v.get("regime") or {},
        "account": v.get("account") or {},
        "positions": v.get("paper_positions") or [],
        "sells": v.get("sells") or [],
        "buys": v.get("buys") or [],
        "watch": v.get("watch") or [],
        "target_n": v.get("target_n"),
        "universe": v.get("universe"),
        "max_price": v.get("max_price"),
        "pool_banks": v.get("pool_banks"),
        "watch_banks": v.get("watch_banks"),
        "stats": v.get("stats") or {},
        "built_at": v.get("loaded_at"),
    }


# ---------------------------------------------------------------- 排版
def _num(x, nd=2, dash="—"):
    if x is None or x == "":
        return dash
    try:
        return f"{float(x):,.{nd}f}"
    except (TypeError, ValueError):
        return dash


def _pct(x, nd=1):
    if x is None:
        return "—"
    try:
        return f"{float(x):+.{nd}f}%"
    except (TypeError, ValueError):
        return "—"


def compose(v: dict, preopen: bool = False) -> tuple[str, str]:
    """返回 (标题, markdown 正文)。标题要短，微信通知栏才不被截断。

    每天固定两次推送，内容刻意不同：
      15:35 收盘版 —— 复盘（今天赚亏多少、成交了什么）+ 明日计划，信息全。
      08:55 开盘版 —— 只留「今天 9:30 要做什么」，一条一条照着点，不铺陈。
    两次都用同一份 output/notify.json，所以不需要开盘前再抓一次数据。
    """
    if preopen:
        return compose_preopen(v)
    asof = str(v.get("asof") or "")[:10]
    data_date = str(v.get("data_date") or asof)[:10]
    lag = int(v.get("data_lag_days") or 0)
    regime = v.get("regime") or {}
    acc = v.get("account") or {}
    pos = v.get("positions") or []
    sells = [s for s in (v.get("sells") or []) if s.get("action") not in (None, "", "持有")]
    buys = v.get("buys") or []

    total = acc.get("total")
    # summary() 的 total_ret 是小数（-0.0206），这里统一换成百分数再格式化
    ret = acc.get("total_ret")
    try:
        ret = float(ret) * 100 if ret is not None else None
    except (TypeError, ValueError):
        ret = None
    if ret is None and acc.get("initial"):
        try:
            ret = (float(total) / float(acc["initial"]) - 1) * 100
        except (TypeError, ValueError, ZeroDivisionError):
            ret = None

    # 标题：日期 + 动作数，一眼知道今天要不要点开
    if sells or buys:
        tail = f"{len(sells)} 卖 {len(buys)} 买"
    else:
        tail = "不用动"
    # 数据日 ≠ 今天时必须点明是"哪天的数据"，否则标题写今天、内容是上周五的价
    title = f"{data_date[5:]} 数据 · {tail}" if lag > 0 else f"{asof[5:]} {tail}"
    if preopen:
        title = "开盘前 · " + title

    L: list[str] = []
    if preopen and (sells or buys):
        L.append("**今天 9:30 开盘照这条做**，别等午后")
        L.append("")
    rg = regime.get("regime") or "—"
    L.append(f"**{data_date} 收盘** · {v.get('index_name') or '指数'} **{rg}** · "
             f"目标仓位 {int(round(float(regime.get('factor') or 0) * 100))}%")
    L.append("")
    # 日期必须说清楚：日K停在哪天，盘口走到哪天。两个日期混着看，人会把旧价当新价。
    if lag > 0:
        _when = "今天开盘执行" if preopen else "下一交易日开盘执行"
        _qt = v.get("quote_time")
        L.append(f"> ⚠️ 日K只到 **{data_date}**，现价已更新到 {v.get('quote_date')}"
                 + (f" {str(_qt)[:5]}" if _qt else "") + "。"
                 f"账户市值与「现价」按盘口算；选股、止损仍按 {data_date} 收盘算。"
                 f"这条指令{_when}。")
        L.append("")
    L.append(f"账户 **¥{_num(total)}**（{_pct(ret)}）｜持仓 {len(pos)} 只"
             + (f"｜现金 ¥{_num(acc.get('cash'))}" if acc.get("cash") is not None else ""))
    L.append("")

    if not sells and not buys:
        L.append("### 今天不用动")
        L.append("没有触发止损/到期/换股，也没有新的建仓名额。看一眼止损价，别手痒。")
    else:
        L.append("### 卖出（先做，再谈买）")
        if not sells:
            L.append("无")
        for s in sells:
            L.append(f"- **{s.get('name','')} {s.get('code','')}** {s.get('action','')} "
                     f"{s.get('shares','')} 股 ≈ ¥{_num(s.get('price'))}｜{s.get('reason','')}"
                     + (f"｜盈亏 {_pct(s.get('ret'))}" if s.get("ret") is not None else ""))
        L.append("")
        L.append("### 买入（开盘 15 分钟内，别追高）")
        if not buys:
            L.append("无")
        for b in buys:
            flag = "　⚠ 未过排除法：" + (b.get("elim_note") or "") if b.get("elim") == "×" else ""
            L.append(f"- **{b.get('name','')} {b.get('code','')}** {b.get('shares','')} 股 "
                     f"≤ ¥{_num(b.get('buy_max') or b.get('price'))}"
                     f"（约 ¥{_num(b.get('amount'), 0)}）"
                     f"｜止损 {_num(b.get('stop'))}"
                     f"｜计划持 {b.get('days','—')} 天{flag}")

    if pos:
        L.append("")
        L.append("### 拿着")
        sell_codes = {s.get("code") for s in sells}
        held = [p for p in pos if p.get("code") not in sell_codes]
        if not held:
            L.append("（其余持仓今天全部卖出，见上）")
        for p in held:
            L.append(f"- **{p.get('name','')} {p.get('code','')}** {p.get('shares','')} 股 "
                     f"成本 {_num(p.get('cost'), 3)} 现价 {_num(p.get('price'), 3)} "
                     f"{_pct(p.get('ret'))}｜止损 {_num(p.get('stop'))}")

    watch = v.get("watch") or []
    if watch:
        seen = {p.get("code") for p in pos} | {b.get("code") for b in buys}
        # 排除法判死的直接不展示 —— 观察池的意义是「备选」，不是「落选名单」。
        # 但要把死了几只、为什么，写一行，否则人不知道自己被拿掉了什么。
        alive = [w for w in watch if w.get("code") not in seen and w.get("elim") != "×"]
        dead = [w for w in watch if w.get("code") not in seen and w.get("elim") == "×"]
        L.append("")
        L.append("### 观察池（排除法筛过）")
        if not alive:
            L.append("无 —— 顺位的都已被排除")
        for w in alive[:4]:
            # 现价优先：观察池是最需要"现在多少钱"的地方，拿昨收报价没法下单
            _wp = w.get("live") if w.get("live") is not None else w.get("price")
            L.append(f"- {w.get('name','')} {w.get('code','')} ¥{_num(_wp)}"
                     f"｜20日涨概率 {w.get('p20') if w.get('p20') is not None else '—'}%")
        if dead:
            reasons = "；".join(f"{d.get('name','')}（{(d.get('elim_note') or '不合条件')[:24]}）"
                               for d in dead[:3])
            L.append(f"- 另有 {len(dead)} 只被判死：{reasons}")
        # 池子到底是不是只剩银行 —— 这个疑问出现过一次，就别让人再问第二次
        _pb, _ub, _wb = v.get("pool_banks"), v.get("universe"), v.get("watch_banks")
        if _pb is not None and _ub:
            L.append(f"- 全池 {_ub} 只 · 银行 {_pb} 只（{_pb / _ub * 100:.0f}%）"
                     f"；前 {len(watch)} 名里银行 {_wb if _wb is not None else '—'} 只。"
                     "银行排前面是打分偏爱低波动，不是筛得只剩银行"
                     "（限制银行回测无改善，见页面说明）")
        if alive or dead:
            L.append("- 注：排除法 120 日回放未见收益优势，仅作提示，不必照此操作")

    tn = v.get("target_n")
    if tn is not None:
        L.append("")
        L.append(f"目标持仓 {tn} 只（本金 ¥{_num(acc.get('initial'), 0)}，单只上限 35%）")

    L.append("")
    L.append(f"[完整页面]({SITE})")
    L.append("")
    L.append("*价格为上一交易日收盘价，非实时；1 万本金单笔手续费占比高，别频繁换股。"
             "个人研究记录，不构成投资建议。*")

    return title, "\n".join(L)


def compose_preopen(v: dict) -> tuple[str, str]:
    """开盘前执行单。只回答一个问题：今天 9:30 我要点什么。

    刻意不复制收盘版：收盘那条已经推过一次完整复盘，早上再推一遍同样的长文，
    人会直接划走。这里砍到只剩动作和止损位，扫一眼就能下单。
    """
    asof = str(v.get("asof") or "")[:10]
    data_date = str(v.get("data_date") or asof)[:10]
    lag = int(v.get("data_lag_days") or 0)
    acc = v.get("account") or {}
    pos = v.get("positions") or []
    sells = [s for s in (v.get("sells") or []) if s.get("action") not in (None, "", "持有")]
    buys = v.get("buys") or []

    if sells or buys:
        tail = f"{len(sells)} 卖 {len(buys)} 买"
    else:
        tail = "不用动"
    title = f"今日执行 · {data_date[5:]} · {tail}"

    L: list[str] = []
    if sells or buys:
        L.append("**9:30 开盘照这条做**，别等午后。")
    else:
        L.append("**今天没有要动的地方**，看一眼止损位就行。")
    L.append(f"决策基准 **{data_date} 收盘**"
             + (f"｜日K比今天晚 {lag} 个交易日" if lag > 0 else ""))
    L.append("")

    if sells:
        L.append("### 卖（先做，再谈买）")
        for s in sells:
            L.append(f"- **{s.get('name','')} {s.get('code','')}** {s.get('shares','')} 股 "
                     f"≈ ¥{_num(s.get('price'))}｜{s.get('reason','')}"
                     + (f"｜盈亏 {_pct(s.get('ret'))}" if s.get("ret") is not None else ""))
        L.append("")

    if buys:
        L.append("### 买（开盘 15 分钟内，别追高）")
        for b in buys:
            flag = "　⚠ 未过排除法" if b.get("elim") == "×" else ""
            L.append(f"- **{b.get('name','')} {b.get('code','')}** {b.get('shares','')} 股 "
                     f"≤ ¥{_num(b.get('buy_max') or b.get('price'))}"
                     f"｜止损 {_num(b.get('stop'))}"
                     f"｜计划持 {b.get('days','—')} 天{flag}")
        L.append("")

    sell_codes = {s.get("code") for s in sells}
    held = [p for p in pos if p.get("code") not in sell_codes]
    if held:
        L.append("### 止损位（不破不动）")
        for p in held:
            L.append(f"- {p.get('name','')} {p.get('code','')} "
                     f"止损 **{_num(p.get('stop'))}**"
                     f"（现价 {_num(p.get('price'), 3)}，止损 {_pct(p.get('ret'))}）")
        L.append("")

    L.append(f"账户 ¥{_num(acc.get('total'))}｜持仓 {len(pos)} 只"
             + (f"｜现金 ¥{_num(acc.get('cash'))}" if acc.get("cash") is not None else ""))
    L.append("")
    L.append(f"[完整页面]({SITE})")
    L.append("")
    L.append("*个人研究记录，不构成投资建议。*")
    return title, "\n".join(L)


# ---------------------------------------------------------------- 通道
def send_pushplus(token: str, title: str, body: str) -> str:
    r = requests.post("https://www.pushplus.plus/send",
                      json={"token": token, "title": title, "content": body, "template": "markdown"},
                      timeout=TIMEOUT)
    j = r.json()
    if j.get("code") != 200:
        c = j.get("code")
        # 这几个码是 pushplus 最常见的坑，直接把「怎么修」写进日志，省得去翻文档
        extra = {905: "账户未实名认证 → 去 https://verify.pushplus.plus 实名",
                 903: "token 无效或已过期 → 重新复制",
                 900: "token 为空"}.get(c, "")
        raise RuntimeError(f"pushplus {c}: {j.get('msg')}" + (f"｜{extra}" if extra else ""))
    return f"pushplus ok ({j.get('data')})"


def send_serverchan(key: str, title: str, body: str) -> str:
    key = key.strip()
    if key.startswith("sctp"):
        # Server酱³ 的 key 形如 sctp<UID>t<KEY>，推送域名必须带上中间那段 UID，
        # 用 sctapi 的老地址会直接 404
        uid = key[4:].split("t")[0]
        url = f"https://{uid}.push.ft07.com/send/{key}.send"
    else:
        url = f"https://sctapi.ftqq.com/{key}.send"
    # title 上限 32 字，超了接口直接拒
    r = requests.post(url, data={"title": title[:32], "desp": body}, timeout=TIMEOUT)
    j = r.json()
    if j.get("code") not in (0, 200):
        raise RuntimeError(f"serverchan: {j.get('code')} {j.get('message') or j.get('msg')}")
    return "serverchan ok"


def send_wecom_bot(hook: str, title: str, body: str) -> str:
    # 企业微信 markdown 单条上限 4096 字节，超了直接 400，先截断并提示
    text = f"**{title}**\n{body}"
    if len(text.encode()) > 4000:
        text = text.encode()[:3900].decode(errors="ignore") + "\n…（超长已截断，看网页版）"
    r = requests.post(hook, json={"msgtype": "markdown", "markdown": {"content": text}},
                      timeout=TIMEOUT)
    j = r.json()
    if j.get("errcode") != 0:
        raise RuntimeError(f"wecom bot: {j.get('errcode')} {j.get('errmsg')}")
    return "wecom bot ok"


def send_wecom_app(corp: str, agent: str, secret: str, title: str, body: str) -> str:
    tok = requests.get("https://qyapi.weixin.qq.com/cgi-bin/gettoken",
                       params={"corpid": corp, "corpsecret": secret},
                       timeout=TIMEOUT).json()
    if tok.get("errcode") != 0:
        raise RuntimeError(f"wecom token: {tok}")
    r = requests.post("https://qyapi.weixin.qq.com/cgi-bin/message/send",
                      params={"access_token": tok["access_token"]},
                      json={"touser": "@all", "msgtype": "markdown", "agentid": int(agent),
                            "markdown": {"content": f"**{title}**\n{body}"}},
                      timeout=TIMEOUT).json()
    if r.get("errcode") != 0:
        raise RuntimeError(f"wecom app: {r}")
    return "wecom app ok"


def _mail_text(body: str) -> str:
    """把 markdown 正文转成纯文本，免得邮件里出现一堆 [文字](链接) 原始语法。"""
    import re
    body = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1：\2", body)
    body = body.replace("**", "").replace("*", "")   # 去掉加粗/斜体标记（URL 里基本不出现 *）
    return body


def send_email(host: str, port: str, user: str, pwd: str, to: str,
               title: str, body: str) -> str:
    """SMTP 发邮件。默认 465 走 SSL（QQ/163/腾讯企业邮都支持），其他端口走 STARTTLS。"""
    import smtplib
    from email.header import Header
    from email.mime.text import MIMEText
    from email.utils import formataddr

    to_list = [x.strip() for x in str(to).replace(";", ",").split(",") if x.strip()]
    if not to_list:
        raise RuntimeError("email: MAIL_TO 为空")
    msg = MIMEText(_mail_text(body), "plain", "utf-8")
    msg["Subject"] = Header(title, "utf-8")
    msg["From"] = formataddr(("量化日报", user))
    msg["To"] = ", ".join(to_list)

    p = int(port or 465)
    if p == 465:
        srv = smtplib.SMTP_SSL(host, p, timeout=25)
    else:
        srv = smtplib.SMTP(host, p, timeout=25)
        srv.starttls()
    try:
        srv.login(user, pwd)
        srv.sendmail(user, to_list, msg.as_string())
    finally:
        try:
            srv.quit()
        except Exception:  # noqa: BLE001
            pass
    return f"email ok ({len(to_list)} 人)"


def dispatch(title: str, body: str, only: str | None = None) -> list[str]:
    """按环境变量挑通道逐个发。某个通道挂了不影响别的，也不影响 workflow。"""
    env = os.getenv
    jobs = [
        ("pushplus", send_pushplus, (env("PUSHPLUS_TOKEN"),)),
        ("serverchan", send_serverchan, (env("SERVERCHAN_SENDKEY"),)),
        ("wecom_bot", send_wecom_bot, (env("WECOM_WEBHOOK"),)),
        ("wecom_app", send_wecom_app,
         (env("WECOM_CORP_ID"), env("WECOM_AGENT_ID"), env("WECOM_SECRET"))),
        ("email", send_email,
         (env("MAIL_SMTP_HOST"), env("MAIL_SMTP_PORT") or "465",
          env("MAIL_USER"), env("MAIL_PASS"), env("MAIL_TO"))),
    ]
    if only:
        jobs = [j for j in jobs if j[0] == only]
    jobs = [j for j in jobs if all(j[2])]

    if not jobs:
        hint = (f"通道 {only} 缺少环境变量" if only
                else "未配置任何推送通道（缺 PUSHPLUS_TOKEN / SERVERCHAN_SENDKEY / "
                     "WECOM_WEBHOOK / MAIL_USER 等），跳过")
        return [hint]

    out = []
    for name, fn, argv in jobs:
        # 微信侧偶发 500 / 连接重置，重试 3 次基本能过；仍失败才算真失败。
        last = None
        for attempt in range(3):
            try:
                out.append(f"{name}: {fn(*argv, title, body)}")
                last = None
                break
            except Exception as e:  # noqa: BLE001
                last = e
                if attempt < 2:
                    time.sleep(3 * (attempt + 1))
        if last is not None:
            out.append(f"{name}: 失败 {type(last).__name__}: {last}")
    return out


# 推送时段窗口（北京时间，分钟数）。超窗一律不推。
# 为什么需要：GitHub 自带的 cron 会延迟投递 —— 今天实测把 08:55 那条「开盘前执行单」
# 在 17:08 才补发。这时候推「今天 9:30 怎么做」是纯废消息，还会让人以为系统坏了。
# 页面照常更新，只是不往手机上塞过期的操作指令。
SLOT_WINDOWS = {
    "preopen": (7 * 60 + 30, 9 * 60 + 30),
    "intraday": (9 * 60 + 30, 15 * 60 + 5),
    # 跨夜窗口：15:05 收盘后一直放到次日 09:30 开盘。
    # 为什么改成跨夜：GitHub 自带 cron 实测会迟到 8~17 小时，原来卡到 23:30，
    # 把「凌晨 3~9 点补发」全判成过期丢掉 —— 可那正是盘前，推「今天怎么开盘」完全有效，
    # 甚至比下午 3 点推更及时。真正该拦的是「数据陈旧」，不是「钟点晚」，见下面的新鲜度校验。
    "close": (15 * 60 + 5, 9 * 60 + 30),
}


def slot_ok(slot: str) -> tuple[bool, str]:
    """现在是不是这个时段的合理时间。支持跨夜窗口（lo > hi 表示跨过 24:00）。"""
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
    except Exception:
        return True, ""            # 拿不到时区就别拦，宁可多推一条也不要静默不推
    lo, hi = SLOT_WINDOWS.get(slot, (0, 24 * 60))
    m = now.hour * 60 + now.minute
    ok = (lo <= m <= hi) if lo <= hi else (m >= lo or m <= hi)
    if ok:
        return True, ""
    if lo <= hi:
        span = f"{lo // 60:02d}:{lo % 60:02d}–{hi // 60:02d}:{hi % 60:02d}"
    else:
        span = f"{lo // 60:02d}:{lo % 60:02d}–次日 {hi // 60:02d}:{hi % 60:02d}"
    return False, f"现在 {now:%H:%M}，不在「{slot}」窗口 {span}，跳过"


# 去重状态：记录「哪个数据日在哪个时段已经推过」。
# 存成文件而不是内存 —— 云端每次都是全新 checkout，内存留不住。
STATE_PATH = os.path.join(ROOT, "output", "notify_state.json")


def _load_state() -> dict:
    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _save_state(st: dict) -> None:
    try:
        os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False, indent=2)
    except Exception as e:  # noqa: BLE001
        print(f"[警告] 记录推送状态失败（不影响本次推送）：{e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="只打印，不发送")
    ap.add_argument("--channel", default=None,
                    help="pushplus / serverchan / wecom_bot / wecom_app，默认全部已配置的通道")
    ap.add_argument("--if-action", action="store_true",
                    help="只在当天有买卖动作时才推（盘前提醒用，避免天天骚扰）")
    ap.add_argument("--preopen", action="store_true", help="开盘前提醒版（标题和首行不同）")
    ap.add_argument("--slot", default=None, choices=["preopen", "intraday", "close"],
                    help="本次属于哪个时段，用于拦截延迟投递（超窗不推）")
    ap.add_argument("--force", action="store_true",
                    help="忽略时间窗与去重，强制推一次（人工补发用）")
    args = ap.parse_args()

    try:
        v = load_view()
    except Exception as e:  # noqa: BLE001
        # 取数失败不该让 workflow 变红，页面那边已经会报错；这里只留一行日志
        print(f"[跳过] 取数失败：{type(e).__name__}: {e}")
        return 0

    sells = [s for s in (v.get("sells") or []) if s.get("action") not in (None, "", "持有")]
    buys = v.get("buys") or []
    _slot = args.slot or ("preopen" if args.preopen else None)
    data_key = str(v.get("asof") or "")[:10]

    if _slot and not args.force:
        ok, why = slot_ok(_slot)
        if not ok:
            print(f"[跳过] {why}")
            return 0

    # 数据新鲜度：比「几点钟」更本质。迟到的 cron 只要数据还是最新收盘日就值得推；
    # 数据烂在几天前，哪怕卡在窗口正中也不推。
    if _slot and data_key and not args.force:
        try:
            from datetime import date, datetime
            gap = (date.today() - datetime.fromisoformat(data_key).date()).days
            if gap > 8:
                print(f"[跳过] 数据日 {data_key} 距今 {gap} 天，数据没更新，不推")
                return 0
        except (TypeError, ValueError):
            pass

    # 幂等：同一 data_date 同一时段只推一次。cron 重复触发、人工补跑都不会重复打扰。
    if _slot and not args.force:
        if _load_state().get(_slot) == data_key:
            print(f"[跳过] {_slot} 已经推过 {data_key}，不重复发")
            return 0

    if args.if_action:
        # 盘前那次没有重算，读的是昨天收盘落的快照。若上个交易日一直没跑成功，
        # 快照会烂在几天前，这时候推出去就是误导 —— 宁可不推。
        try:
            from datetime import date, datetime
            d = datetime.fromisoformat(str(v.get("asof"))[:10]).date()
            gap = (date.today() - d).days
            if gap > 6:
                print(f"[跳过] 快照停在 {d}（{gap} 天前），数据没更新，不推")
                return 0
        except (TypeError, ValueError):
            pass
        if not sells and not buys:
            print(f"[跳过] 数据日 {v.get('asof')} 无买卖动作，不打扰")
            return 0

    title, body = compose(v, preopen=args.preopen)

    if args.dry:
        print(f"标题：{title}\n{'-' * 60}")
        print(body)
        print("-" * 60)
        print(f"正文 {len(body)} 字符 / {len(body.encode())} 字节")
        return 0

    lines = dispatch(title, body, args.channel)
    for line in lines:
        print(line, flush=True)
    # 只要有一个通道真发成功，就记下「这个数据日这个时段已推」，避免重复。
    if _slot and any(" ok" in x for x in lines):
        st = _load_state()
        st[_slot] = data_key
        _save_state(st)
    return 0


if __name__ == "__main__":
    sys.exit(main())
