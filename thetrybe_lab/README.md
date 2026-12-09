# `thetrybe` 独立实验舱：`T1` 与 `T2`（快神经 + 慢回流封闭盒流体）

> 独立实验目录（零入侵主仓 `Artificial-General-Intelegence`），纯 PyTorch 实现、无 4,000 行 NVRTC CUDA 字符串，支持 Mac 秒级单测与 Google Colab 免费 T4 一键运行。

- **Colab T4 一键打开 `T2`（推荐）**：https://colab.research.google.com/github/1111234567/Artificial-General-Intelligence/blob/thetrybe-t1/thetrybe_lab/t2_colab_t4.ipynb
- **Colab T4 一键打开 `T1`**：https://colab.research.google.com/github/1111234567/Artificial-General-Intelligence/blob/thetrybe-t1/thetrybe_lab/t1_colab_t4.ipynb

---

## 一、`T1` vs `T2` 核心演进路线

### `T1`（[t1_slow_vortex.py](t1_slow_vortex.py) · 18D）
- **保留前序精华**：V0 慢均值 `h_bar` 去直流、三因子可塑性 + `h_target` 稳态阈值、水流方向注意力路由 `c_alpha`、V4 `[0, 1]^3` 六壁刚性封闭盒频谱 Navier-Stokes 流体，以及 `mirror_s_long` / `mirror_a` 公平考题。
- **砍掉**：NVRTC 字符串、V3 周期假环风、V2 开环泵/染料、V6 虚空排水漏斗。
- **时间尺度解耦**：每道题内神经元快跑 `D ∈ [2, 16]` 拍（流场准稳态），题末流体推进 `1` 步慢宏步。
- **T4 实测暴露的两个瓶颈**：
  1. `mirror_a` 主动进化到 `D=15, curl=18.8`，验证分冲到 `0.5140`，但微步资格迹 `e_mat` 仍被 `D` 次快步冲刷；
  2. `mirror_s_long` 因为缺少探索噪声卡在 `0.2825`；且旧版 `shuffled_reward` 在 GPU 上有设备不一致报错。

### `T2`（[t2_slow_vortex.py](t2_slow_vortex.py) · 22D 正交试次级基因组）
1. **修复工程隐患**：修复 `shuffled_reward` CUDA/CPU 设备不一致 bug，并改为**先保存训练检查点再跑盲测消融**，`Run all` 也不会误跑第 5 格长实验。
2. **试次级探索噪声（Node Perturbation）**：补回相干试次噪声与节点扰动信用分配（`sig_eps`、`np_mix`）、抑激活负向资格迹（`beta_neg`）、奖赏基线保护下界（`r_floor`）和正交试次尺度参数（`sigma_w0`、`lr_abs`、`eta_th_trial`），专治 `mirror_s_long` 学习死锁。
3. **跨试次慢资格迹 `e_mat`**：快循环只累积试次平均相关性 `c_acc`，`e_mat` 只在**每道题结束按 `lam_e_trial` 更新一次**，不再被 `D` 步快收敛洗掉，直接桥接 `mirror_a` 的 `CUE1 -> DIST -> READY`。
4. **纯 PyTorch 内循环提速**：外提试次常量 `ka_w = (k_syn_hat * alpha_t) * W`，用 `torch.gather` 取代 3D 高级索引、`torch.matmul` 计算 `j_vec`、预分配 `src` 与累加缓冲区，并在 SHADE 父子同批评估中对齐探索噪声的成对共随机数（Paired CRN）。

---

## 二、`T2` 22D 可解释基因速查（[t2_slow_vortex.py](t2_slow_vortex.py)）

| 索引 | 基因名 | 物理含义 | 所属模块 |
|---:|---|---|---|
| `0` | `d_ticks` | 每试次快神经微步数 `[2, max_d]` | 快神经 |
| `1` | `sigma_w0` | 初始突触权重幅值（经 `k_syn_hat` L2 归一化扇入） | 快神经 |
| `2` | `lam_u` | 膜电位漏电积分率 `(0, 1)` | 快神经 |
| `3` | `h_target` | 神经元稳态目标激活 `(0.01, 0.40)` | 快神经 |
| `4` | `eta_th_trial` | 试次级稳态阈值步长（微步自动除以 `D`） | 快神经 |
| `5` | `lam_hbar_trial` | 试次级 `h_bar` 追踪速度（微步自动除以 `D`） | 快神经 |
| `6` | `l_syn` | 突触高斯空间尺度（可用 `--max-lsyn` 强制锁短） | 快神经 |
| `7` | `sig_eps` | 试次级相干体细胞探索噪声标准差 | 探索噪声 |
| `8` | `headroom` | 权重饱和裕度 `w_scale = sigma_w0 * (1 + headroom)` | 三因子塑性 |
| `9` | `lr_abs` | 绝对学习步长 `eta_w = lr_abs / w_scale` | 三因子塑性 |
| `10` | `lam_e_trial` | **试次级慢资格迹更新率** `(0.05, 0.99)`（跨试次记忆核心） | 慢资格迹 |
| `11` | `beta_neg` | 抑激活（负逻辑）资格迹权重 | 三因子塑性 |
| `12` | `np_mix` | 节点扰动 `eps * deriv` 与协方差 `h_cov` 混合比 | 探索塑性 |
| `13` | `lam_r` | 平均奖赏基线 `r_bar` 更新率 | 三因子塑性 |
| `14` | `r_floor` | 奖赏基线保护下界 `max(r_floor, r_bar)` | 三因子塑性 |
| `15` | `nu` | 试次级流体慢衰减（越小则 3D 涡旋记忆越持久） | 慢回流流体 |
| `16..17` | `mu_visc, mu_adv` | 流体粘滞扩散与平流输运强度 | 慢回流流体 |
| `18..19` | `c_f_pos_ss, c_f_neg_ss` | 稳态流速归一化体力增益（内部乘 `nu` 与衰减解耦） | 闭环推力 |
| `20` | `c_alpha` | 顺/逆水流方向路由锐度 | 流场路由 |
| `21` | `beta_flow_pl` | 流速门控可塑性权重 | 塑性门控 |

---

## 三、常用运行命令

### 1. Mac 本地单测与双版本冒烟（秒级）
```bash
# 运行全部离线单测（T1 + T2）
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B -m pytest -p no:cacheprovider -v /Users/thetrybe/Desktop/agi/thetrybe_lab/tests/

# T2 物理与等价性冒烟 + 速度摸底
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B /Users/thetrybe/Desktop/agi/thetrybe_lab/t2_slow_vortex.py --mode smoke --world mirror_a
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B /Users/thetrybe/Desktop/agi/thetrybe_lab/t2_slow_vortex.py --mode smoke --world mirror_s_long
```

### 2. Colab T4 快速试错 & 正式评测（参考 [t2_colab_t4.ipynb](t2_colab_t4.ipynb)）
```bash
# 30 代快速验证（含 full / frozen_fluid / zero_force / no_noise / omit_cue1 全套盲测）
python3 -B thetrybe_lab/t2_slow_vortex.py --mode fast --world mirror_a --seed 0 --out-dir /content/t2_runs
python3 -B thetrybe_lab/t2_slow_vortex.py --mode fast --world mirror_s_long --seed 0 --out-dir /content/t2_runs

# 正式 60 代 × 20 盲测世界
python3 -B thetrybe_lab/t2_slow_vortex.py --mode train --world mirror_a --seed 0 --out-dir /content/t2_runs
```
