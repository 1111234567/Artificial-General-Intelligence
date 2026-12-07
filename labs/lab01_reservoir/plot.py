"""把 results.json 画成学习曲线图：python plot.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Heiti SC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

here = Path(__file__).parent
res = json.loads((here / "results.json").read_text())
era_len = res["era_len"]
worlds = list(res["worlds"].keys())
titles = {
    "easy": "easy：信号端口固定（随机池塘就够用？）",
    "medium": "medium：8 个活端口里 3 个是信号、每个时代换位置",
    "hard": "hard：16 个端口里 3 个是信号、13 个是噪声",
}
colors = {
    "无池塘(眼睛直连按钮)": "#999999",
    "随机池塘64(冻住)": "#1f77b4",
    "池塘64+NP学习": "#d62728",
    "池塘64+Hebb学习": "#ff7f0e",
    "大随机池塘512(冻住)": "#2ca02c",
}

fig, axes = plt.subplots(len(worlds), 1, figsize=(11, 3.6 * len(worlds)), sharex=True)
for ax, w in zip(axes, worlds):
    for name, curve in res["worlds"][w]["curves"].items():
        xs = [100 + 10 * i for i in range(len(curve))]  # 200 题滑窗中心，每 10 题取一个点
        lw = 2.4 if name in ("随机池塘64(冻住)", "池塘64+NP学习") else 1.4
        ax.plot(xs, [c * 100 for c in curve], label=name, color=colors.get(name), lw=lw)
    for k in (1, 2):
        ax.axvline(k * era_len, color="k", ls="--", lw=1)
    ax.axhline(50, color="gray", ls=":", lw=1)
    ax.text(era_len * 0.5, 101, "时代 1：规则 A", ha="center", fontsize=9)
    ax.text(era_len * 1.5, 101, "时代 2：按钮对调（规则 B）", ha="center", fontsize=9)
    ax.text(era_len * 2.5, 101, "时代 3：突袭回访规则 A", ha="center", fontsize=9)
    ax.set_ylim(20, 106)
    ax.set_ylabel("答对率 %（200 题滑窗）")
    ax.set_title(titles.get(w, w), loc="left", fontsize=11)
    ax.grid(alpha=0.25)
axes[0].legend(loc="lower right", fontsize=9, ncol=2)
axes[-1].set_xlabel("第几题（一辈子共 3 个时代）")
fig.suptitle("Lab 01 · 水库问题：池塘自己学习 vs 冻住的随机池塘（20 个盲测种子平均，瞎蒙 = 50%）", fontsize=12)
fig.tight_layout()
out = here / "curves.png"
fig.savefig(out, dpi=130)
print("saved", out)
