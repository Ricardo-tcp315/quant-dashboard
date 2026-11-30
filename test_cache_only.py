"""只读缓存模式（盘中）回归测试。

盘中那两次要能在几分钟内跑完，靠的就是「日 K 只读缓存、只抓盘口」。
这套逻辑有三个容易写错的地方，逐个钉死：

  1. 只读模式不能看缓存"新不新" —— 盘中缓存必然已经"过期"（收盘那次的 mtime 是昨天），
     如果还按 TTL 判断，等于没改，照样全量抓。
  2. 只读模式不能写回缓存 —— 写一次就刷新 mtime，而收盘那次靠 mtime 判断
     "这份缓存是否已含今天收盘"，被盘中刷新后会误判成已含 → 当天 K 线永远抓不到。
  3. 缓存缺失时必须还能跑 —— 缺失率低就补抓那几只，缺失率高就整批退回全量，
     绝不能出现"以为很快、其实更慢"或者"少了一半股票还算出结论"。

全程不联网：_fetch_daily / _fetch_text 都被替换成计数器。

跑法：python3 test_cache_only.py
"""
import os
import sys
import tempfile
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import src.data as D  # noqa: E402

CALLS = {"daily": 0, "quote": 0}
FAIL_DAILY: set = set()
FAIL_QUOTE: set = set()


def _make_df(n: int = 260) -> pd.DataFrame:
    end = pd.Timestamp("2026-11-27")
    days = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "close": [10.0] * n})


def fake_fetch_daily(symbol, adjust):
    CALLS["daily"] += 1
    if symbol in FAIL_DAILY:
        return None
    return _make_df()


def fake_fetch_text(chunk, retries=3):
    CALLS["quote"] += 1
    if chunk and all(s in FAIL_QUOTE for s in chunk):
        return ""
    out = []
    for s in chunk:
        if s in FAIL_QUOTE:
            continue
        f = ["0"] * 33
        f[0], f[1], f[2], f[3] = "测试股", "10", "9.9", "10.1"
        f[4], f[5], f[8], f[9] = "10.2", "9.8", "1000", "10000"
        f[30], f[31] = "2026-11-30", "14:30:00"
        out.append(f'var hq_str_{s}="{",".join(f)}";')
    return ";".join(out)


D._fetch_daily = fake_fetch_daily
D._fetch_text = fake_fetch_text

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'✓' if cond else '✗'} {name}" + (f"　{detail}" if detail else ""))


def reset():
    CALLS["daily"] = CALLS["quote"] = 0
    FAIL_DAILY.clear()
    FAIL_QUOTE.clear()
    with D._STATS_LOCK:
        for k in D._STATS:
            D._STATS[k] = 0


def age_file(path, days):
    t = time.time() - days * 86400
    os.utime(path, (t, t))


def main():
    tmp = tempfile.mkdtemp(prefix="cacheonly-")

    # ---------------------------------------------------------- 环境变量解析
    print("\n[0] 开关解析")
    for val, want in (("1", True), ("true", True), ("YES", True), ("on", True),
                      ("0", False), ("", False), ("off", False)):
        os.environ[D._CACHE_ONLY_ENV] = val
        check(f'QUANT_CACHE_ONLY="{val}" → {want}', D.cache_only_mode() is want)
    os.environ.pop(D._CACHE_ONLY_ENV, None)

    # ------------------------------------------------- 1. 正常模式：新缓存不联网
    print("\n[1] 正常模式 · 缓存新鲜 → 不联网")
    reset()
    d = os.path.join(tmp, "n1")
    os.makedirs(d)
    _make_df().to_csv(os.path.join(d, "sh600000_hfq.csv"), index=False)
    r = D.load_histories(["sh600000"], d, 250, 2)
    check("命中缓存且不联网", CALLS["daily"] == 0 and len(r) == 1, f"联网 {CALLS['daily']} 次")
    check("统计记为 cache", D._STATS["cache"] == 1 and D._STATS["fetch"] == 0)

    # ------------------------------------------- 2. 正常模式：旧缓存必须重抓
    print("\n[2] 正常模式 · 缓存早于最近收盘 → 重抓")
    reset()
    d = os.path.join(tmp, "n2")
    os.makedirs(d)
    p = os.path.join(d, "sh600000_hfq.csv")
    _make_df().to_csv(p, index=False)
    age_file(p, 3)
    r = D.load_histories(["sh600000"], d, 250, 2)
    check("旧缓存触发重抓", CALLS["daily"] == 1, f"联网 {CALLS['daily']} 次")
    check("统计记为 fetch", D._STATS["fetch"] == 1)

    # --------------------------------- 3. 只读模式：旧缓存照用（关键，防"改了没效")
    print("\n[3] 只读模式 · 缓存过期也照用（盘中正解）")
    reset()
    os.environ[D._CACHE_ONLY_ENV] = "1"
    d = os.path.join(tmp, "n3")
    os.makedirs(d)
    p = os.path.join(d, "sh600000_hfq.csv")
    _make_df().to_csv(p, index=False)
    age_file(p, 5)
    r = D.load_histories(["sh600000"], d, 250, 2)
    check("过期缓存不触发联网", CALLS["daily"] == 0, f"联网 {CALLS['daily']} 次")
    check("仍然返回数据", len(r) == 1 and len(r["sh600000"]) == 250)

    # ------------------------------------------- 4. 只读模式：绝不回写（刷新 mtime）
    print("\n[4] 只读模式 · 不写回缓存（否则收盘那次会误判已含今日 K）")
    mt_before = os.path.getmtime(p)
    reset()
    D.load_histories(["sh600000"], d, 250, 2)
    mt_after = os.path.getmtime(p)
    check("缓存 mtime 未被刷新", abs(mt_after - mt_before) < 1e-6,
          f"{mt_before:.1f} → {mt_after:.1f}")
    check("不写回也不联网", CALLS["daily"] == 0)

    # ------------------------------------ 5. 只读模式：个别缺失 → 只补那几只
    print("\n[5] 只读模式 · 个别无缓存 → 只补这几只")
    reset()
    d = os.path.join(tmp, "n5")
    os.makedirs(d)
    syms = [f"sh60000{i}" for i in range(10)]
    for s in syms[:8]:                       # 8/10 有缓存，缺失 20% < 30%
        _make_df().to_csv(os.path.join(d, f"{s}_hfq.csv"), index=False)
    r = D.load_histories(syms, d, 250, 4)
    check("只联网 2 只（缺的那两只）", CALLS["daily"] == 2, f"联网 {CALLS['daily']} 次")
    check("10 只全部返回", len(r) == 10, f"返回 {len(r)} 只")

    # ------------------------- 6. 只读模式：缺失过多 → 整批退回全量（安全阀）
    # 关键：把有缓存的那几只也做旧。只读模式不看新鲜度 → 若没退出，它们仍会命中；
    # 退出后按正常规则判断 → 全部过期 → 10 只全抓。这样才能证明"真的退出了"。
    print("\n[6] 只读模式 · 缺失 50% > 30% → 放弃只读、退回全量")
    reset()
    d = os.path.join(tmp, "n6")
    os.makedirs(d)
    syms = [f"sh60000{i}" for i in range(10)]
    for s in syms[:5]:                       # 只一半有缓存，且都做旧
        p = os.path.join(d, f"{s}_hfq.csv")
        _make_df().to_csv(p, index=False)
        age_file(p, 3)
    r = D.load_histories(syms, d, 250, 4)
    check("整批联网 10 只（证明已退出只读）", CALLS["daily"] == 10, f"联网 {CALLS['daily']} 次")
    check("10 只全部返回", len(r) == 10, f"返回 {len(r)} 只")

    # ---------------------------------- 7. 只读模式：补抓失败也不崩（返回已有的）
    print("\n[7] 只读模式 · 补抓失败 → 不崩溃，已缓存的照常返回")
    reset()
    d = os.path.join(tmp, "n7")
    os.makedirs(d)
    syms = [f"sh60000{i}" for i in range(10)]
    for s in syms[:9]:
        _make_df().to_csv(os.path.join(d, f"{s}_hfq.csv"), index=False)
    FAIL_DAILY.add(syms[9])                  # 唯一缺失的那只抓不到
    r = D.load_histories(syms, d, 250, 4)
    check("返回 9 只而非 0 只", len(r) == 9, f"返回 {len(r)} 只")
    check("有失败统计", CALLS["daily"] == 1)

    # ------------------------------------------- 8. 盘口：全池失败要快速报错
    print("\n[8] 盘口 · 全池失败 → 立刻报错，不进入逐只慢重试")
    reset()
    syms = [f"sh60000{i}" for i in range(100)]
    FAIL_QUOTE.update(syms)
    raised, msg = False, ""
    t0 = time.time()
    try:
        D.realtime_batch(syms)
    except RuntimeError as e:
        raised, msg = True, str(e)
    cost = time.time() - t0
    check("抛出 RuntimeError", raised, msg[:46])
    check("请求次数极少（未逐只补抓）", CALLS["quote"] <= 4, f"{CALLS['quote']} 次")
    check("耗时 < 2 秒", cost < 2, f"{cost:.2f}s")

    # --------------------------------------- 9. 盘口：少量缺失 → 补抓能补上
    print("\n[9] 盘口 · 少数缺失 → 补抓补齐")
    reset()
    syms = [f"sh60000{i}" for i in range(90)]
    FAIL_QUOTE.update(syms[:5])              # 首批里 5 只失败，占比 5.6%
    df = D.realtime_batch(syms)
    check("85 只拿到", len(df) == 85, f"拿到 {len(df)} 只")
    check("发生了补抓", CALLS["quote"] > 90 // 40)

    # -------------------------------------------- 10. 指数：只读模式优先用缓存
    print("\n[10] 指数 · 只读模式读缓存，不联网")
    reset()
    d = os.path.join(tmp, "n10")
    os.makedirs(d)
    idx = _make_df(400).rename(columns={"close": "close"})
    idx.to_csv(os.path.join(d, "idx_sh000300.csv"), index=False)
    cfg = {"data": {"cache_dir": d, "index": "000300", "history_days": 250}}
    r = D.load_index(cfg, days=250)
    check("从缓存返回 250 行", len(r) == 250, f"{len(r)} 行")

    # ------------------------------------- 11. 收盘用的 TTL=0 必须真能强制重抓
    # 这条在 CI 里是 workflow 的 env（QUANT_CACHE_TTL_HOURS=0）。容易踩的坑：
    # DEFAULT_TTL_HOURS 是「导入时读环境变量」的模块常量，运行时改 os.environ 没用。
    # 所以必须用子进程验证，否则测出来的结论和线上行为不是一回事。
    print("\n[11] 收盘 · TTL=0 强制重抓（子进程，模拟 CI 的 env）")
    import subprocess
    code = (
        "import os,sys,tempfile,time\n"
        "sys.path.insert(0, %r)\n"
        "import pandas as pd, src.data as D\n"
        "print('TTL', D.DEFAULT_TTL_HOURS)\n"
        "p = os.path.join(tempfile.mkdtemp(), 'x.csv')\n"
        "pd.DataFrame({'date':['2026-11-27'],'close':[1.0]}).to_csv(p, index=False)\n"
        "print('fresh', D._cache_fresh(p, D.DEFAULT_TTL_HOURS))\n"
    ) % os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, QUANT_CACHE_TTL_HOURS="0")
    env.pop(D._CACHE_ONLY_ENV, None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    out = r.stdout
    check("TTL 读成 0", "TTL 0.0" in out, out.strip().replace("\n", " / "))
    check("刚写的缓存也判为不新鲜", "fresh False" in out)

    os.environ.pop(D._CACHE_ONLY_ENV, None)

    print("\n" + "=" * 58)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    if FAIL:
        for f in FAIL:
            print("  ✗", f)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
