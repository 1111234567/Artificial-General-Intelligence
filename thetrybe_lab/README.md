# `T1`（thetrybe 版 1）：快神经 + 慢回流封闭盒流体

> 独立实验目录（零入侵主仓 `Artificial-General-Intelegence`），纯 PyTorch 实现、约 560 行全透明源码，支持 Mac 秒级调试与 Colab 免费 T4 几分钟试错。

---

## 一、设计取舍：保留什么、砍掉什么、核心创新在哪

- **保留（前序版本实证精华）**：
  1. V0 慢滑动均值 `h_bar` 去直流（救活深层激活）；
  2. 三因子资格迹可塑性 + `h_target` 稳态阈值 `θ`（无需反向传播）；
  3. 水流方向注意力路由 `exp(c_alpha * (v_hat · u_ij))`；
  4. V4 六壁 `[0, 1]^3` 刚性封闭盒不可压频谱流体（保留真 3D 涡旋回流）；
  5. 直接复用主线公平考题：`mirror_s_long`（`world.py`）和 `mirror_a` 时序异或（`litmus_worlds.py`）。
- **砍掉（减少复杂度与作弊旁路）**：
  - 砍掉 4,000 行手写 CUDA 字符串、V3 周期假环风、V2 开环泵/染料，以及 V6 无约束虚空水龙头。
- **T1 核心创新（时间尺度解耦）**：
  - **快神经**：每道题内神经元快跑 `D ∈ [2, 16]` 拍完成当拍计算与体力积分（流场在此期间准稳态，彻底消除微步抖动与速度瓶颈）；
  - **慢回流流体**：每道题结束由流体按平均神经体力推进 **`1` 步慢宏步**（低耗散 `nu`），把 `[0, 1]^3` 封闭盒变成跨试次 3D 涡旋记忆缸。
- **内置一键因果体检**：每次 `--mode fast / train / eval` 结束后自动对比 `frozen_fluid`、`zero_force`、`no_plasticity`、`shuffled_reward` 以及 `omit_cue1`（`mirror_a`）。

---

## 二、18D 可解释基因速查（[t1_slow_vortex.py](t1_slow_vortex.py)）

| 索引 | 基因名 | 物理含义 | 所属模块 |
|---:|---|---|---|
| `0` | `d_ticks` | 每试次快神经微步数 `[2, max_d]`（防 `D=1` 退化） | 快神经 |
| `1` | `lam_u` | 膜电位漏电积分率 `(0, 1)` | 快神经 |
| `2` | `h_target` | 神经元稳态目标激活 `(0.01, 0.40)` | 快神经 |
| `3` | `eta_th` | 稳态阈值调节步长 | 快神经 |
| `4` | `lam_hbar` | 慢均值 `h_bar` 追踪速度 | 快神经 |
| `5` | `l_syn` | 突触高斯空间尺度（可用 `--max-lsyn` 强制锁短） | 快神经 |
| `6..10` | `sigma_w0, headroom, eta_w, lam_e, lam_r` | 初始权、饱和上界、学习率、资格迹/奖赏基线衰减 | 三因子塑性 |
| `11` | `nu` | 试次级流体慢衰减（越小则 3D 涡旋记忆越持久） | 慢回流流体 |
| `12..13` | `mu_visc, mu_adv` | 流体粘滞扩散与平流输运强度 | 慢回流流体 |
| `14..15` | `c_f_pos, c_f_neg` | 正激活 / 抑激活神经体力符号与强度 | 闭环推力 |
| `16` | `c_alpha` | 顺/逆水流方向路由锐度 | 流场路由 |
| `17` | `beta_flow_pl` | 流速门控可塑性权重 | 塑性门控 |

---

## 三、常用运行命令

### 1. Mac 本地冒烟与单元测试（秒级）
```bash
# 运行 5 项离线单测
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B -m pytest -p no:cacheprovider -v /Users/thetrybe/Desktop/agi/thetrybe_lab/tests/test_t1.py

# 物理与等价性冒烟 + 速度摸底
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B /Users/thetrybe/Desktop/agi/thetrybe_lab/t1_slow_vortex.py --mode smoke --world mirror_s_long
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B /Users/thetrybe/Desktop/agi/thetrybe_lab/t1_slow_vortex.py --mode smoke --world mirror_a
```

### 2. Colab T4 快速试错 & 正式评测（参考 [t1_colab_t4.ipynb](t1_colab_t4.ipynb)）
```bash
# 2~4 分钟快速验证想法（30 代 × 24 种群）
python3 -B t1_slow_vortex.py --mode fast --world mirror_s_long
python3 -B t1_slow_vortex.py --mode fast --world mirror_a

# 12~25 分钟同口径正式盲测 + 全套因果消融（60 代 × 48 种群 × 20 盲测世界）
python3 -B t1_slow_vortex.py --mode train --world mirror_a --seed 0 --out-dir /content/drive/MyDrive/thetrybe_t1_runs
```

---

## 四、后续 `T1.1 / T2` 你可以直接改的 3 个创意实验

1. **锁短突触逼深层路由**：直接加 `--max-lsyn 0.22`，断掉长边捷径，观察 `curl_rms` 与 `frozen_fluid` 跌幅；
2. **用局部涡量（而不只速度大小）门控学习率**：在 `g_flow` 里引入局部旋度 $|\nabla\times\vec{v}|$，只在“打旋的记忆区域”解锁重塑；
3. **快慢神经元分组**：让一半中层神经元紧盯当拍 `CUE2`（大 `lam_u`），另一半绑定慢流体（小 `lam_u`）专职记 `CUE1`，直接冲击 `Mirror A` > 50%！
