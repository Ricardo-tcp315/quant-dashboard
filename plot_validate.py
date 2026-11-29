"""把 validate_elim.py 的结果画成一张对照图。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def ensure_cjk() -> str:
    """matplotlib 不认 .ttc 里的第二个 face，把简体那一个抽成 otf 再用。"""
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
                    nm = fc["name"].getDebugName(4) or ""
                    if nm.endswith("CJK SC"):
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

D = json.load(open("/workspace/quant/output/validate_elim.json", encoding="utf-8"))
grid = D["grid"]
LBL = {1: "1只", 2: "2只", 3: "3只"}

INK = "#1f2937"
MUTE = "#6b7280"
LINE = "#e5e7eb"
BLUE = "#2f6f9f"
ORANGE = "#c2410c"
GREY = "#9ca3af"

fig = plt.figure(figsize=(11.6, 5.1), dpi=170)
gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.30,
                      left=0.085, right=0.975, top=0.745, bottom=0.155)

# ---------------------------------------------------------------- 左：差值 + CI
ax = fig.add_subplot(gs[0, 0])
rows = [g for g in grid]
ys = list(range(len(rows)))[::-1]

for y, g in zip(ys, rows):
    lo, hi = g["diff_lo"], g["diff_hi"]
    m = g["diff_mean"]
    sig_neg = hi is not None and hi < 0
    c = ORANGE if sig_neg else BLUE
    if abs(m) < 1e-9:
        # 两套方法完全一致：画一个空心点，避免误读成「优势为 0 但显著」
        ax.plot([0], [y], "o", ms=5, mfc="white", mec=GREY, mew=1.4, zorder=3)
        ax.text(0.0009, y, "必然一致（第一名永远通过）" if g["horizon"] == 5 else "",
                va="center", fontsize=8.2, color=GREY)
        continue
    ax.plot([lo, hi], [y, y], "-", lw=2.4, color=c, alpha=0.55, solid_capstyle="round", zorder=2)
    ax.plot([m], [y], "o", ms=6.5, color=c, zorder=4)
    ax.text(hi + 0.0007, y, f"{m * 100:+.2f}pp", va="center", fontsize=8.5,
            color=c, fontweight="bold" if sig_neg else "normal")

ax.axvline(0, color=INK, lw=1.0, ls=(0, (4, 3)), alpha=0.65, zorder=1)
ax.set_yticks(ys)
ax.set_yticklabels([f"{LBL[g['topk']]} · 持 {g['horizon']} 日" for g in rows], fontsize=9.5, color=INK)
ax.set_xlim(-0.0165, 0.0125)
ax.set_xticks([-0.015, -0.010, -0.005, 0, 0.005, 0.010])
ax.set_xlabel("组合收益差（排除法 − 纯打分，百分点）", fontsize=9.5, color=MUTE, labelpad=7)
ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:+.1f}pp")
ax.tick_params(axis="x", labelsize=8.5, colors=MUTE)
ax.grid(axis="x", color=LINE, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(LINE)

ax.set_title("① 收益：9 组里 8 组贴着 0 线", fontsize=11, color=INK,
             fontweight="bold", loc="left", pad=10)

# ---------------------------------------------------------------- 右：误杀
ax2 = fig.add_subplot(gs[0, 1])
mk = D["miskill"]
sv, kv = mk["survivor"], mk["killed"]
bks, bkk = mk.get("bank_survivor") or {}, mk.get("bank_killed") or {}
bars = [
    ("幸存者\n（可买）", sv["mean"] * 100, sv["n"], BLUE),
    ("被划掉\n（全部）", kv["mean"] * 100, kv["n"], GREY),
    ("被划掉的银行", bkk["mean"] * 100, bkk["n"], ORANGE),
]
xs = range(len(bars))
vals = [b[1] for b in bars]
cols = [b[3] for b in bars]
ax2.bar(xs, vals, width=0.52, color=cols, alpha=0.85, zorder=3)
for x, (nm, v, n, c) in zip(xs, bars):
    off = 0.045 if v >= 0 else -0.045
    ax2.text(x, v + off, f"{v:+.2f}%", ha="center",
             va="bottom" if v >= 0 else "top", fontsize=9.5, color=c, fontweight="bold")
    ax2.text(x, -0.475, f"n={n:,}", ha="center", va="top", fontsize=8, color=MUTE)

ax2.axhline(0, color=INK, lw=1.0, alpha=0.6, zorder=2)
ax2.set_xticks(list(xs))
ax2.set_xticklabels([b[0] for b in bars], fontsize=9, color=INK)
ax2.set_ylim(-0.50, 0.56)
ax2.set_ylabel("后续 5 日平均收益", fontsize=9.5, color=MUTE, labelpad=6)
ax2.yaxis.set_major_formatter(lambda v, _: f"{v:+.1f}%")
ax2.tick_params(axis="y", labelsize=8.5, colors=MUTE)
ax2.grid(axis="y", color=LINE, lw=0.8)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax2.spines[s].set_color(LINE)

ax2.set_title("② 误杀：筛掉的反而更好", fontsize=11, color=INK, fontweight="bold",
              loc="left", pad=10)

fig.text(0.085, 0.945, "排除法到底有没有用 · 120 个交易日配对检验", fontsize=15.5,
         color=INK, fontweight="bold")
fig.text(0.085, 0.900,
         "2026-05-06 → 2026-10-29 ｜ 低价池（≤¥10）｜ 同一交易日、同一候选池，只换排序规则 ｜ 未扣成本",
         fontsize=8.8, color=MUTE)
fig.text(0.085, 0.858,
         "线段＝差值的 95% 置信区间（bootstrap 1 万次重采样）。穿过 0 线＝这点差距分不清是本事还是运气。",
         fontsize=8.8, color=MUTE)

out = "/workspace/quant/output/validate_elim.png"
fig.savefig(out, facecolor="white")
print("saved", out, os.path.getsize(out) // 1024, "KB")
