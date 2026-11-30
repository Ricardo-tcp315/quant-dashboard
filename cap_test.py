"""银行上限实验：同一份数据、同一套规则，只改「同时最多几只银行」。

背景：池子扩到 300 只后，评分前 12 名里仍有 8 只是银行。看着像池子坏了，
其实是打分第一项看低波动，而银行波动天生最小。要不要限流，不能凭直觉，
拿账本对比：

    python cap_test.py            # 跑 0/1/2/3 四档
    python cap_test.py 0 2        # 只跑两档

结论只看三件事：收益、最大回撤、夏普。差得不显著就别动 —— 排除法那次
"120 日显著为正、700 日归零"的教训就在这。
"""
from __future__ import annotations

import copy
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import app as A  # noqa: E402
from src import sim  # noqa: E402
from src.sectors import is_bank  # noqa: E402


def main() -> int:
    caps = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3]
    print("加载数据 ...", flush=True)
    A.ensure_loaded()
    if A.S.get("error"):
        print("加载失败：", A.S["error"])
        return 2
    S = A.S
    start = (S["cfg"].get("paper") or {}).get("start", "2024-11-01")
    print(f"数据日 {S['snap']['asof']} · 起点 {start}", flush=True)

    out = []
    for cap in caps:
        cfg = copy.deepcopy(S["cfg"])
        cfg.setdefault("strategy", {})["bank_cap"] = cap
        print(f"\n=== bank_cap={cap} 回放中 ...", flush=True)
        res = sim.replay(S["comp"], S["hist"], S["idx"], cfg,
                         names=S["names"], start=start, raw=S["raw"])
        st = res["stats"]
        tr = pd.DataFrame(res["trades"])
        n_bank_buy = 0
        if len(tr) and "code" in tr.columns:
            b = tr[tr.get("side").astype(str).str.upper().eq("BUY")] if "side" in tr else tr
            n_bank_buy = int(sum(is_bank(c) for c in b["code"]))
        row = {"cap": cap, **{k: st.get(k) for k in
                              ("ret", "mdd", "sharpe", "win_rate", "days", "final")},
               "trades": int(len(tr)), "bank_buys": n_bank_buy}
        out.append(row)
        print(f"    收益 {row['ret']*100:+.2f}% · 回撤 {row['mdd']*100:+.2f}%"
              f" · 夏普 {row['sharpe']:+.2f} · 胜率 {(row['win_rate'] or 0)*100:.0f}%"
              f" · 交易 {row['trades']} 笔（买银行 {n_bank_buy} 次）", flush=True)

    base = next((r for r in out if r["cap"] == 0), None)
    print("\n=== 对比（相对 cap=0）")
    for r in out:
        if base and r["cap"] != 0:
            print(f"  cap={r['cap']}: 收益 {(r['ret']-base['ret'])*100:+.2f}pp"
                  f" · 回撤 {(r['mdd']-base['mdd'])*100:+.2f}pp"
                  f" · 夏普 {r['sharpe']-base['sharpe']:+.2f}")

    os.makedirs("output", exist_ok=True)
    with open("output/cap_test.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print("\n已写 output/cap_test.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
