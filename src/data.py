"""数据层：沪深300成分、批量实时行情、后复权历史日线（带缓存）。

数据源：新浪财经（真实数据）。
回测统一使用后复权(hfq)，避免"前复权引入未来除权信息"这一典型未来函数。
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import akshare as ak
import pandas as pd
import requests

SINA_HQ = "https://hq.sinajs.cn/list={}"
HEADERS = {
    "Referer": "https://finance.sina.com.cn",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
}


def to_sina_symbol(code: str) -> str:
    code = str(code).zfill(6)
    if code.startswith(("6", "9")):
        return "sh" + code
    if code.startswith(("0", "3")):
        return "sz" + code
    if code.startswith(("4", "8")):
        return "bj" + code
    return "sh" + code


def get_universe(index_symbol: str = "000300") -> pd.DataFrame:
    """返回沪深300成分：code, name, symbol"""
    df = ak.index_stock_cons(symbol=index_symbol)
    df = df.rename(columns={"品种代码": "code", "品种名称": "name"})
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["symbol"] = df["code"].map(to_sina_symbol)
    return df[["code", "name", "symbol"]].reset_index(drop=True)


def _fetch_text(chunk, retries: int = 4) -> str:
    url = SINA_HQ.format(",".join(chunk))
    for k in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=8)
            r.encoding = "gbk"
            if "hq_str_" in r.text:
                return r.text
        except Exception:
            pass
        time.sleep(0.3 * (k + 1))
    return ""


def _parse(text: str, got: dict):
    for line in text.split(";"):
        line = line.strip()
        if not line or "=" not in line:
            continue
        head, val = line.split("=", 1)
        sym = head.split("_")[-1].strip()
        val = val.strip().strip('"')
        if not val:
            continue
        f = val.split(",")
        if len(f) < 32:
            continue
        try:
            price = float(f[3])
            prev = float(f[2])
        except Exception:
            continue
        if price <= 0:
            continue
        got[sym] = {
            "symbol": sym,
            "name": f[0],
            "open": float(f[1] or 0),
            "prev_close": prev,
            "price": price,
            "high": float(f[4] or 0),
            "low": float(f[5] or 0),
            "volume": float(f[8] or 0),
            "amount": float(f[9] or 0),
            "date": f[30],
            "time": f[31],
            "pct": (price / prev - 1) * 100 if prev > 0 else 0.0,
        }


def realtime_batch(symbols, batch: int = 40) -> pd.DataFrame:
    """批量拉取实时快照，带重试与缺失补抓。"""
    symbols = list(symbols)
    got = {}
    for i in range(0, len(symbols), batch):
        _parse(_fetch_text(symbols[i : i + batch]), got)
        time.sleep(0.1)
    # 补抓缺失（小批量）
    missing = [s for s in symbols if s not in got]
    for i in range(0, len(missing), 8):
        chunk = missing[i : i + 8]
        _parse(_fetch_text(chunk, retries=5), got)
        time.sleep(0.15)
    return pd.DataFrame(list(got.values()))


# 缓存有效期（小时）。默认 6 小时：跨交易日必须重抓，否则因子会算在过期数据上。
# 但首次安装时用户手上是随包带来的缓存，若强制重抓，开局就要等十几分钟。
# 所以启动脚本会设 QUANT_CACHE_TTL_HOURS=720（30天）先把界面点亮，
# 之后点界面上的「刷新行情」再走正常抓取 —— 数据是否新鲜由用户主动决定。
DEFAULT_TTL_HOURS = float(os.environ.get("QUANT_CACHE_TTL_HOURS", "6"))


def _last_close_ts() -> float:
    """最近一次「收盘后数据应该已经落库」的时刻（工作日 15:10，北京时间）。

    为什么需要它：一天要抓三次盘口（10:20 / 11:40 / 15:35），缓存于是会在盘中
    被写成"刚刚"。到了 15:35 那次，按 6 小时 TTL 算它才放了 4 小时，会被判成
    "还很新"，于是**当天那根日 K 永远抓不到**，页面数据日原地不动。
    所以加一条硬规则：缓存文件的 mtime 只要早于最近一次收盘时刻，里面必然
    不含今天收盘，一律重抓。
    """
    try:
        from datetime import datetime, time as dtime, timedelta
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
    except Exception:
        return 0.0
    close = now.replace(hour=15, minute=10, second=0, microsecond=0)
    while close.weekday() >= 5 or close > now:
        close -= timedelta(days=1)
        close = close.replace(hour=15, minute=10, second=0, microsecond=0)
    return close.timestamp()


LAST_CLOSE = _last_close_ts()


def _cache_fresh(path: str, max_age_hours: float = DEFAULT_TTL_HOURS) -> bool:
    """缓存是否足够新。跨交易日必须重抓，否则因子会算在过期数据上。"""
    if not os.path.exists(path):
        return False
    mt = os.path.getmtime(path)
    if (time.time() - mt) >= max_age_hours * 3600:
        return False
    # 早于最近一次收盘 → 不可能包含最新那根日 K（见 _last_close_ts）
    return mt >= LAST_CLOSE


def _load_one(symbol: str, cache_dir: str, days: int, adjust: str = "hfq",
              max_age_hours: float = DEFAULT_TTL_HOURS):
    """加载单只日线。adjust: hfq=后复权（算因子/回测），''=不复权（算PB/PE）。

    缓存策略：6 小时内复用，超时重抓；重抓失败则回退旧缓存（宁可数据旧，不要数据空）。
    """
    suffix = "" if adjust == "" else f"_{adjust}"
    path = os.path.join(cache_dir, f"{symbol}{suffix}.csv")
    old = None
    if os.path.exists(path):
        try:
            old = pd.read_csv(path)
        except Exception:
            old = None
        if _cache_fresh(path, max_age_hours) and old is not None and len(old):
            df = old
        else:
            # ⚠️ 不能用 `_fetch_daily(...) or old`：DataFrame 的布尔求值会抛
            #    "truth value of a DataFrame is ambiguous"，被上层 except 吞掉后
            #    整只股票被丢弃（曾导致不复权行情只加载到 2 只，PB/EP 全空）。
            fresh = _fetch_daily(symbol, adjust)
            df = fresh if (fresh is not None and len(fresh) > 0) else old
            if df is not None and len(df):
                df.to_csv(path, index=False)
    else:
        df = _fetch_daily(symbol, adjust)
        if df is None or len(df) == 0:
            return None
        df.to_csv(path, index=False)

    if df is None or len(df) == 0:
        return None
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df.tail(days).reset_index(drop=True)


IDX_MAP = {"000300": "sh000300", "000905": "sh000905", "000016": "sh000016",
           "000001": "sh000001", "399006": "sz399006"}


def load_index(cfg: dict | None = None, days: int | None = None,
               symbol: str | None = None) -> pd.DataFrame:
    """沪深300（或配置的）指数日线，用于判断大盘趋势与仓位。

    ⚠️ 默认天数 = history_days + 120，而不是写死 300/600。
    原因：regime 用 MA60 计算，若指数起点晚于回测起点，前期 regime 会缺失 →
    run_backtest 里 `.get(d, 1.0)` 静默返回满仓，等于悄悄关掉择时。
    拉长回测周期时必须同步拉长指数，否则结论会被这一段"假满仓"污染。
    """
    cfg = cfg or {}
    d = cfg.get("data", {})
    if days is None:
        days = int(d.get("history_days", 500)) + 120
    sym = symbol or IDX_MAP.get(str(d.get("index", "000300")), "sh000300")
    try:
        df = None
        # 1.20.44 起 stock_zh_index_daily 改名为 index_zh_daily_sina，参数不变。
        # 两个名字都试，避免上游改名直接把择时模块打死。
        for fn_name in ("stock_zh_index_daily", "index_zh_daily_sina"):
            fn = getattr(ak, fn_name, None)
            if fn is None:
                continue
            try:
                df = fn(symbol=sym)
                if df is not None and len(df):
                    break
            except Exception:
                df = None
        if df is None or len(df) == 0:
            raise RuntimeError(f"指数 {sym} 无数据（akshare 接口名可能又变了）")
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date").drop_duplicates("date").reset_index(drop=True).tail(days)
    except Exception:
        cache = os.path.join(d.get("cache_dir", "cache"), f"idx_{sym}.csv")
        if os.path.exists(cache):
            df = pd.read_csv(cache)
            df["date"] = pd.to_datetime(df["date"])
            return df.sort_values("date").reset_index(drop=True).tail(days)
        raise


def coverage(histories: dict, need_days: int = 1000) -> dict:
    """数据覆盖体检：实际起止日期、以及历史不足 need_days 的股票数。

    次新股 / 重组股历史短，会稀释"48 个月"这个口径。必须显式披露，不能默认全池同样长。
    """
    if not histories:
        return {}
    starts, lens = [], []
    for df in histories.values():
        starts.append(df["date"].iloc[0])
        lens.append(len(df))
    s = pd.Series(lens)
    all_dates = sorted({d for df in histories.values() for d in df["date"]})
    return {
        "stocks": len(histories),
        "date_from": str(pd.Timestamp(all_dates[0]).date()),
        "date_to": str(pd.Timestamp(all_dates[-1]).date()),
        "trading_days": len(all_dates),
        "median_bars": int(s.median()),
        "short_of_need": int((s < need_days).sum()),
        "need_days": need_days,
    }


def _fetch_daily(symbol: str, adjust: str):
    """抓取原始日线，失败返回 None（不抛异常，交由上层回退缓存）。

    注意：adjust 必须原样传给 akshare。传 None 会被当成默认的 qfq（前复权），
    那样 PB 会算错，而且前复权本身就是未来函数。
    """
    try:
        # 1.20.46 起 stock_zh_a_daily 改名为 stock_zh_a_daily_sina（参数不变）；
        # 1.20.64 又改成 stock_zh_a_hist_sina（参数不同，暂不兼容）。
        df = None
        for fn_name in ("stock_zh_a_daily", "stock_zh_a_daily_sina"):
            fn = getattr(ak, fn_name, None)
            if fn is None:
                continue
            try:
                df = fn(symbol=symbol, adjust=adjust)
                break
            except Exception:
                df = None
        if df is None or len(df) == 0:
            return None
        return df
    except Exception:
        return None


def load_histories(symbols, cache_dir: str, days: int = 500, max_workers: int = 6,
                   adjust: str = "hfq"):
    """并发加载日线，返回 {symbol: DataFrame}

    失败的股票会统计后一次性打印——静默丢弃会让上层在"缺了 96% 数据"的情况下继续算，
    这比直接报错危险得多。
    """
    os.makedirs(cache_dir, exist_ok=True)
    out, fails = {}, {}

    def work(s):
        try:
            return s, _load_one(s, cache_dir, days, adjust), None
        except Exception as e:
            return s, None, f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(work, s) for s in symbols]
        for f in as_completed(futs):
            s, df, err = f.result()
            if df is not None and len(df) >= 120:
                out[s] = df
            else:
                fails[s] = err or "数据不足120天"
    if fails:
        kinds = {}
        for e in fails.values():
            kinds[e.split(":")[0]] = kinds.get(e.split(":")[0], 0) + 1
        print(f"    ⚠️ {len(fails)}/{len(symbols)} 只未加载（adjust={adjust or 'none'}）：{kinds}")
        top = list(fails.items())[:3]
        for s, e in top:
            print(f"       {s} {e}")
    return out
