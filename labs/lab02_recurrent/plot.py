"""把 results.json 画成图：python plot.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Heiti SC", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

here = Path(__file__).parent
res = json.loads((here / "results.json").read_text())

fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])

# ---- 上排：记忆曲线
mc = res["memory_curve"]
cmap = plt.get_cmap("viridis")
names = {"copy": "任务 copy：记住 d 步之前看到的 1 个 bit", "delayed_xor": "任务 delayed_xor：记住 bit1，d 步后和 bit2 做 XOR"}
for col, task in enumerate(["copy", "delayed_xor"]):
    ax = fig.add_subplot(gs[0, col])
    for i, rho in enumerate(mc["rhos"]):
        acc = [a * 100 for a in mc["acc"][task][str(rho)]]
        label = f"回声强度 rho={rho}" + ("（无循环）" if rho == 0 else "（混沌边缘以上）" if rho > 1.2 else "")
        ax.plot(mc["delays"], acc, "o-", color=cmap(i / (len(mc["rhos"]) - 1)), lw=2, label=label)
    ax.axhline(50, color="gray", ls=":", lw=1)
    ax.set_xlabel("等待步数 d（提示之后过了几步才作答）")
    ax.set_ylabel("答对率 %（池塘冻住，最后 1000 题）")
    ax.set_title(names[task], loc="left", fontsize=11)
    ax.set_ylim(45, 102)
    ax.grid(alpha=0.25)
    if col == 0:
        ax.legend(fontsize=9)

# ---- 下排：抖动 vs 学习 对照
nc = res["noise_control"]
ax = fig.add_subplot(gs[1, :])
arm_names = [k for k in nc[0].keys() if k not in ("task", "delay")]
colors = ["#1f77b4", "#bbbbbb", "#d62728", "#888888", "#ff9896"]
x = np.arange(len(nc))
w = 0.16
for j, name in enumerate(arm_names):
    vals = [row[name] * 100 for row in nc]
    bars = ax.bar(x + (j - 2) * w, vals, w, label=name, color=colors[j])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}", ha="center", fontsize=8)
ax.set_xticks(x, [f"{r['task']}  d={r['delay']}" for r in nc])
ax.axhline(50, color="gray", ls=":", lw=1)
ax.set_ylim(40, 100)
ax.set_ylabel("答对率 %（最后 1000 题）")
ax.set_title("池塘自己学（NP + 资格迹）vs 冻住：是“抖动”害的，还是“学习”害的？（rho=0.9，20 个盲测种子）", loc="left", fontsize=11)
ax.legend(fontsize=9, ncol=5, loc="upper right")
ax.grid(alpha=0.25, axis="y")

fig.suptitle("Lab 02 · 给池塘加上循环：波纹能记多久？池塘自己学能不能记得更久？（瞎蒙 = 50%）", fontsize=13)
fig.tight_layout()
out = here / "curves.png"
fig.savefig(out, dpi=130)
print("saved", out)
