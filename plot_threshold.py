"""阈值灵敏度：相关性阈值放得越松（剔得越少），收益差越接近 0。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def ensure_cjk() -> str:
    cache = "/tmp/qcjk"
    os.makedirs(cache, exist_ok=True)
    got = []
    for src, tag in (("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "Regular"),
                     ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "Bold")):
        dst = os.path.join(cache, f"NotoSansCJKsc-{tag}.otf")
        if not os.path.exists(dst) and os.path.exists(src):
            try:
                from fontTools.ttLib import TTCollection
                for fc in TTCollection(src).fonts:
                    if (fc["name"].getDebugName(4) or "").endswith("CJK SC"):
                        fc.save(dst)
                        break
            except Exception:  # noqa: BLE001
                pass
        if os.path.exists(dst):
            got.append(dst)
    for g in got:
        font_manager.fontManager.addfont(g)
    return "Noto Sans CJK SC" if got else "sans-serif"


plt.rcParams["font.family"] = ensure_cjk()
plt.rcParams["axes.unicode_minus"] = False

INK, MUTE, LINE = "#1f2937", "#6b7280", "#e5e7eb"
SERIES = [  # (topk, horizon, 颜色, 线型)
    (2, 5,  "#2f6f9f", "-"),
    (2, 20, "#7aa8c9", "-"),
    (3, 5,  "#c2410c", "-"),
    (3, 20, "#e8a087", "-"),
]
THRS = ["0.70", "0.80", "0.85", "0.90"]

data = {}
for t in THRS:
    p = f"/tmp/ve_{t}.json"
    if not os.path.exists(p):
        raise SystemExit(f"缺 {p}")
    data[t] = json.load(open(p, encoding="utf-8"))

fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=170)
fig.subplots_adjust(left=0.105, right=0.972, top=0.785, bottom=0.235)

xs = list(range(len(THRS)))
for topk, h, c, ls in SERIES:
    ys = []
    for t in THRS:
        g = next(x for x in data[t]["grid"] if x["topk"] == topk and x["horizon"] == h)
        ys.append(g["diff_mean"] * 100)
    ax.plot(xs, ys, marker="o", ms=5.5, lw=2.1, color=c, ls=ls,
            mfc="white" if ls == "--" else c, mew=1.6, zorder=3,
            label=f"{topk} 只 · 持 {h} 日")
    ax.annotate(f"{ys[0]:+.2f}", (xs[0], ys[0]), textcoords="offset points",
                xytext=(0, -15), ha="center", fontsize=8.5, color=c, fontweight="bold")
    if (topk, h) in ((2, 5), (3, 20)):
        ax.annotate(f"{ys[-2]:+.2f}", (xs[-2], ys[-2]), textcoords="offset points",
                    xytext=(9, 8 if topk == 2 else -12), fontsize=8.2, color=c)

# 0.90 之后约束完全不触发
ax.axvspan(2.62, 3.38, color="#f3f4f6", zorder=0)
ax.text(3.0, 0.30, "≥0.90：这条约束\n根本不触发\n（池内相关最高 0.89）",
        ha="center", va="bottom", fontsize=8.6, color=MUTE, linespacing=1.5)
ax.axvline(0, color="#c2410c", lw=1.3, ls=(0, (2, 3)), alpha=0.5, zorder=1)
ax.text(0.06, 0.575, "原配置 0.70", fontsize=8.4, color="#c2410c", va="top")

ax.axhline(0, color=INK, lw=1.1, alpha=0.6, zorder=2)
ax.set_xticks(xs)
ax.set_xticklabels(["0.70", "0.80", "0.85", "0.90"], fontsize=9.5, color=INK)
ax.set_xlim(-0.28, 3.38)
ax.set_ylim(-0.80, 0.62)
ax.set_xlabel("相关性阈值 max_corr　← 越低＝剔掉越多　｜　越高＝越接近不筛选 →",
              fontsize=9, color=MUTE, labelpad=9)
ax.set_ylabel("组合收益差（pp）", fontsize=9.5, color=MUTE, labelpad=8)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.1f}")
ax.tick_params(labelsize=8.8, colors=MUTE)
ax.grid(axis="y", color=LINE, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(LINE)
ax.legend(fontsize=9, frameon=False, loc="lower right", ncol=2, handlelength=1.8)

fig.text(0.105, 0.938, "剔得越狠，亏得越多", fontsize=15.5, color=INK, fontweight="bold")
fig.text(0.105, 0.890,
         "同一批 120 个交易日、同一候选池，只改「相关系数超过多少就判为重复」这一个参数",
         fontsize=9, color=MUTE)
fig.text(0.105, 0.850,
         "阈值 0.70～0.90 之间呈单调下降关系；这不是噪声，是机制 —— 被剔掉的正是跌市里抱团抗跌的银行。",
         fontsize=9, color=MUTE)
fig.text(0.105, 0.075,
         "注：0.80 处「2 只/5 日」曾出现 +0.26pp 的显著值。30 次检验里挑出 1 个好看的格子属于多重比较，\n且它与左右两侧的单调趋势矛盾，因此不作为结论。",
         fontsize=7.9, color="#9ca3af", linespacing=1.6)

out = "/workspace/quant/output/validate_threshold.png"
fig.savefig(out, facecolor="white")
print("saved", out, os.path.getsize(out) // 1024, "KB")
