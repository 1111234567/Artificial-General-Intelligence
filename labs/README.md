# labs · 入门小实验（纯 numpy，CPU 几分钟跑完）
用来亲手理解主线里的核心概念，不属于正式证据。

| 实验 | 内容 | 结论一句话 |
|---|---|---|
| [lab01_reservoir](lab01_reservoir/README.md) | 随机池塘 vs 池塘自己学习（freeze_middle） | 简单题随机池塘就够；随机特征不够或规则切换时，池塘学习才有用；回访全员遗忘 |
| [lab02_recurrent](lab02_recurrent/README.md) | 加循环：回声强度与记忆长度；NP+资格迹能否延长记忆 | 记忆长度由回声强度决定；只靠奖惩的局部学习反而搅乱记忆 |

运行：`pip install numpy matplotlib`，然后进入对应目录依次运行 `python *_lab.py` 与 `python plot.py`。
