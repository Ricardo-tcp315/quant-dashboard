"""最终结论图：分段稳定性 + 银行/非银的四格拆解。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
DARK, LIGHT = "#2f6f9f", "#8fb8d4"
ORANGE, GREY = "#c2410c", "#b9bec7"

D = json.load(open("/workspace/quant/output/validate_elim_700.json", encoding="utf-8"))
segs = D["segments"]
mk = D["miskill"]
sv, kv = mk["survivor"], mk["bank_survivor"]
bv = (-0.13, 0.19)  # 银行/非银 的「划掉 − 幸存」差值

fig = plt.figure(figsize=(12.0, 5.3), dpi=170)
gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.27,
                      left=0.065, right=0.978, top=0.735, bottom=0.165)

# ------------------------------------------------------------------ 左：分段
ax = fig.add_subplot(gs[0, 0])
lbl = [f"{s['from'][2:4]}/{s['from'][5:7]}" for s in segs]
x = np.arange(len(segs))
v5 = [s["values"].get("2/5", 0) for s in segs]
v20 = [s["values"].get("2/20", 0) for s in segs]
w = 0.36
ax.bar(x - w / 2, v5, w, color=LIGHT, label="2 只 · 持 5 日", zorder=3)
ax.bar(x + w / 2, v20, w, color=DARK, label="2 只 · 持 20 日", zorder=3)

for xi, v in zip(x + w / 2, v20):
    if abs(v) > 0.001:
        ax.text(xi, v + (0.03 if v > 0 else -0.03), f"{v:+.2f}", ha="center",
                va="bottom" if v > 0 else "top", fontsize=8, color=DARK)

ax.annotate("全部正收益几乎都来自这一段",
            xy=(2 + w / 2, 0.80), xytext=(3.55, 0.90),
            fontsize=9, color=ORANGE, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.3,
                            connectionstyle="arc3,rad=-0.25"))
ax.axhline(0, color=INK, lw=1.1, alpha=0.6, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels(lbl, fontsize=9, color=INK)
ax.set_ylim(-0.42, 1.02)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.1f}")
ax.set_ylabel("收益差（pp）", fontsize=9.5, color=MUTE, labelpad=7)
ax.set_xlabel("把 700 个交易日切成 7 段（标注为每段起始月）", fontsize=9, color=MUTE, labelpad=9)
ax.tick_params(labelsize=8.8, colors=MUTE)
ax.grid(axis="y", color=LINE, lw=0.8)
ax.set_axisbelow(True)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
for s_ in ("left", "bottom"):
    ax.spines[s_].set_color(LINE)
ax.legend(fontsize=9, frameon=False, ncol=2, loc="lower right", handlelength=1.6)

ax.set_title("① 换一段时间，结论就翻转", fontsize=11.5, color=INK,
             fontweight="bold", loc="left", pad=10)

# ------------------------------------------------------------------ 右：四格
ax2 = fig.add_subplot(gs[0, 1])
groups = [("银行", 0.320, 0.446, "剔错了\n−0.13pp", ORANGE),
          ("非银行", 0.225, 0.034, "剔对了\n+0.19pp", "#2f7d52")]
xb = np.arange(len(groups))
for i, (nm, keep, kill, tag, c) in enumerate(groups):
    ax2.bar(i - 0.19, keep, 0.36, color=DARK, zorder=3)
    ax2.bar(i + 0.19, kill, 0.36, color=GREY, zorder=3)
    ax2.text(i - 0.19, keep + 0.012, f"{keep:.2f}", ha="center", va="bottom",
             fontsize=8.6, color=DARK)
    ax2.text(i + 0.19, kill + 0.012, f"{kill:.2f}", ha="center", va="bottom",
             fontsize=8.6, color="#7b8189")
    ax2.text(i, max(keep, kill) + 0.105, tag, ha="center", va="bottom",
             fontsize=9, color=c, fontweight="bold", linespacing=1.4)

ax2.axhline(0, color=INK, lw=1.0, alpha=0.6, zorder=2)
ax2.set_xticks(xb)
ax2.set_xticklabels([g[0] for g in groups], fontsize=10, color=INK)
ax2.set_ylim(0, 0.64)
ax2.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
ax2.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}%")
ax2.set_ylabel("后续 5 日平均收益", fontsize=9.5, color=MUTE, labelpad=7)
ax2.tick_params(labelsize=8.8, colors=MUTE)
ax2.grid(axis="y", color=LINE, lw=0.8)
ax2.set_axisbelow(True)
for s_ in ("top", "right"):
    ax2.spines[s_].set_visible(False)
for s_ in ("left", "bottom"):
    ax2.spines[s_].set_color(LINE)
ax2.legend([plt.Rectangle((0, 0), 1, 1, color=DARK),
            plt.Rectangle((0, 0), 1, 1, color=GREY)],
           ["留下来的", "被划掉的"], fontsize=8.6, frameon=False, ncol=2,
           loc="upper right", handlelength=1.4)

ax2.set_title("② 它专挑银行剔，而银行上恰好剔反了", fontsize=11.5, color=INK,
              fontweight="bold", loc="left", pad=10)

fig.text(0.065, 0.935, "排除法验证结论：不是一个稳定的规律，是一个隐含的风格赌注", fontsize=15,
         color=INK, fontweight="bold")
fig.text(0.065, 0.888,
         "700 个交易日（2023-12 → 2026-10）｜低价池 ≤¥10｜同一交易日、同一候选池，只换排序规则",
         fontsize=9, color=MUTE)
fig.text(0.065, 0.848,
         "整段平均 +0.18pp 的「统计显著」，去掉第 3 段后只剩 +0.07pp —— 显著性来自一段行情，不是来自规则。",
         fontsize=9, color=MUTE)
fig.text(0.065, 0.030,
         "银行占池子 17.9%，却占被划掉总数的 25.4%。剔除同质＝把仓位从银行挪到非银，"
         "银行强它输、非银强它赢，长期期望为零。",
         fontsize=8.4, color="#6b7280")

out = "/workspace/quant/output/validate_conclusion.png"
fig.savefig(out, facecolor="white")
print("saved", out, os.path.getsize(out) // 1024, "KB")
