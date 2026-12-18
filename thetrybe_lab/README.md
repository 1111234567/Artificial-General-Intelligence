# `thetrybe` 独立实验舱：`T1` → `T2` → `T3` → `T4`（血管-路由双相流体）

> 独立实验目录（零入侵主仓 `Artificial-General-Intelegence`），纯 PyTorch 实现、无手写 NVRTC CUDA 字符串，支持 Mac 秒级单测与 Google Colab GPU（T4 / L4 / A100 / RTX PRO 6000）一键运行。

- **Colab GPU 一键打开 `T3`（最新路线 1A，推荐）**：https://colab.research.google.com/github/1111234567/Artificial-General-Intelligence/blob/thetrybe-t1/thetrybe_lab/t3_colab_gpu.ipynb
- **Colab T4 一键打开 `T2`**：https://colab.research.google.com/github/1111234567/Artificial-General-Intelligence/blob/thetrybe-t1/thetrybe_lab/t2_colab_t4.ipynb
- **Colab T4 一键打开 `T1`**：https://colab.research.google.com/github/1111234567/Artificial-General-Intelligence/blob/thetrybe-t1/thetrybe_lab/t1_colab_t4.ipynb

---

## 一、演进脉络与实证复盘：`T1` → `T2`（6 种子）→ `T3`

### 1. `T1`（[t1_slow_vortex.py](t1_slow_vortex.py) · 18D）
- **保留**：V0 慢均值 `h_bar`、三因子可塑性 + 稳态阈值、水流方向路由、V4 `[0, 1]^3` 六壁刚性封闭盒频谱 Navier-Stokes 流体。
- **核心设计**：每试次神经元快跑 `D ∈ [2, 16]` 拍（流场准稳态），题末流体推进 `1` 步慢宏步。
- **T4 实测**：`mirror_a` 主动拉到 `D=16, nu=0.010, curl=37.4`，验证分升至 `0.5206`；但 `mirror_s_long` 卡在 `0.2825`。

### 2. `T2`（[t2_slow_vortex.py](t2_slow_vortex.py) · 22D）与 RTX 4060 Ti 6 种子正式结果（[runs/README.md](runs/README.md)）
- 6 种子正式评测（`60` 代 × `20` 盲测世界）诊断出两个根因：
  1. **`W` 双重 `inv_z` 缩水 5.6 倍 + `c_f * nu` 衰减**：推力过弱使流场几乎静止（5/6 种子 `curl_rms <= 0.008`，唯独 `mirror_s_long s2` 出现 `curl=0.3845` 与显著因果 `frozen_fluid = -0.0176, p=0.00099`）；
  2. **缺乏零和动作对比与逐节点归一化**：`mirror_a` 靠探索噪声学到 `0.450–0.466` 二选一偏置（`omit_cue1 ≈ 0`），`mirror_s_long` 卡在 `0.250–0.277`（`dead_motor` 高达 `36.5%`）。

### 3. **`T3`（[t3_slow_vortex.py](t3_slow_vortex.py) · 18D · 路线 1A）**
结合 `T2` 6 种子与主仓 `V8 Arm B/C` 经验，重塑为**双角色极简封闭盒**：
1. **底层彻底解死锁**：修复 `W = sigma_w0 * zw`（仅 `k_syn_hat` 做一次 L2 归一化），采用零偏置双极 `tanh` + 温度 Softmax/Gumbel 零和动作对比 `d_m = I(m==a*) - pi_m` + 试次解耦 EH 迹 + 逐节点 RMS 自校准 + Oja 更新。
2. **角色 A（慢回流涡旋记忆缸）**：神经体力持续维持 `8×8×8` 封闭盒慢涡旋；神经元经学到的 3D 树突向量温和**加性读出** `u_flow = c_v2u * (v_hat · m_hat)`（不乘断前向脉冲）。
3. **角色 B（背景涡旋平流推动的体积奖励回波）**：克服 `V8 Arm B`“右墙 1 拍静泊松迅速衰减”的问题——`READY` 拍由 4 个运动端口注入 `c_fb * delta * d_m * dir_m_hat` 体积力，**沿着当前慢记忆涡旋 `(grid_vx, grid_vy, grid_vz)`** 推进 `K_echo = 2` 步封闭盒 NS 回流，且**中层默认不给全局 `delta`**（纯靠回波方向拿信用！）。
4. **内置 7 臂因果消融**：自动独立检验 `frozen_fluid`（总关水）、`no_fwd_flow`（仅关前向记忆读出）、`no_echo`（仅关奖励回波）、`zero_force`（不产生前向慢涡旋）、`no_plasticity`、`shuffled_reward` 与 `omit_cue1`。

---

## 二、`T3` 18D 基因速查（[t3_slow_vortex.py](t3_slow_vortex.py)）

| 索引 | 基因名 | 物理含义 | 所属模块 |
|---:|---|---|---|
| `0` | `d_ticks` | 每试次快神经微步数 `[2, max_d]`（默认 `max_d=24`） | 快双极神经 |
| `1..2` | `sigma_w0, a_act` | 初始权重幅值（已修复双重缩水）与双极 `tanh` 增益 | 快双极神经 |
| `3..4` | `lam_u, l_syn` | 膜电位泄漏率 `(0.005, 0.99)` 与局部突触空间尺度 | 快双极神经 |
| `5` | `temp_act` | Softmax / Gumbel 策略采样温度 | 零和动作采样 |
| `6..7` | `eta_w, lam_w` | Oja 学习步长与活动依赖衰减率 | 试次可塑性 |
| `8..10` | `lam_e_trial, lam_ubar, lam_r` | 试次级慢资格迹、`u_bar` 高通基准、奖赏/RMS 跟踪率 | 试次可塑性 |
| `11..13` | `nu, mu_visc, mu_adv` | 慢回流衰减、粘滞扩散、半拉格朗日平流步长 | 双角色封闭盒 |
| `14` | `c_f` | 神经元驱动前向慢记忆涡旋体力（不再乘 `nu`） | 角色 A：慢记忆 |
| `15` | `c_v2u` | 慢涡旋流速向神经元膜电位 `u` 加性读出增益 | 角色 A：慢记忆 |
| `16..17` | `c_fb, beta_echo` | 运动口体积奖励回波发射强度与中层回波塑性增益 | 角色 B：顺流回波 |

---

## 三、常用运行命令

### 1. Mac 本地全套单测与冒烟（秒级）
```bash
# 运行全部离线单测（T1 + T2 + T3）
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B -m pytest -p no:cacheprovider -v /Users/thetrybe/Desktop/agi/thetrybe_lab/tests/

# T3 零暗自激 / 双角色回波 / 等变性冒烟
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B /Users/thetrybe/Desktop/agi/thetrybe_lab/t3_slow_vortex.py --mode smoke --world mirror_a
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B /Users/thetrybe/Desktop/agi/thetrybe_lab/t3_slow_vortex.py --mode smoke --world mirror_s_long
```

### 2. 纯 FP32 NVRTC CUDA 内核与 Colab G4 (RTX PRO 6000) 并发调度
- [t3_nvrtc_kernel.py](t3_nvrtc_kernel.py)：`T3` 等价纯 IEEE-754 FP32 NVRTC CUDA 内核（`allow_tf32=False`、`--fmad=false`、无 `--use_fast_math`），自动探测 `sm120`（RTX PRO 6000 `188 SM`）/ `a100` / `l4` / `4060ti` / `t4`，Linux/Colab 单次全视界启动，Windows WDDM 自适应分块，并强制 `local_spill_bytes == 0` 零溢出守卫。
- [run_t3_suite.py](run_t3_suite.py)：多 GPU 架构并发种子调度器（`188 SM` PRO 6000 自动 `3` 并发、A100/L4 自动 `2` 并发、4060 Ti/T4 自动 `1` 并发），开跑前自动运行 `--mode parity` 并预热共享 `.cubin` 缓存。

```bash
# 1) 15+ 变体纯 FP32 NVRTC CUDA 等价性核验 + 1-gen 吞吐基准（需 CUDA GPU）
python3 -B thetrybe_lab/t3_slow_vortex.py --mode parity

# 2) 快速验证（30 代 × 8 盲测世界 + 7 臂因果消融）
python3 -B thetrybe_lab/t3_slow_vortex.py --mode fast --world mirror_a --seed 0 --backend auto --out-dir /content/t3_runs
python3 -B thetrybe_lab/t3_slow_vortex.py --mode fast --world mirror_s_long --seed 0 --backend auto --out-dir /content/t3_runs

# 3) 正式 6 种子并发评测（60 代 × 20 盲测世界 × 两世界各 3 种子）
python3 -B thetrybe_lab/run_t3_suite.py --mode train --jobs auto --out-dir /content/t3_runs

# 4) 方向 1 · T3-Local 禁捷径强流体 6 种子评测（k_syn=8, max_lsyn=0.15, echo_steps=3, raw_bound=5.0, val_n=16）
python3 -B thetrybe_lab/run_t3_suite.py --preset local --mode train --worlds mirror_a,mirror_s_long --seeds 0,1,2 --out-dir runs_local
```

### 3. `T3` 离线 3D 流场与 17 种子体检工作台
- [t3_visualizer.html](t3_visualizer.html)：100% 离线自包含（零外部 CDN），支持 `Mirror A s0/s2/s1` 与 `Mirror S-Long s2` 真实盲测回放的 60fps 连续 3D 慢涡旋粒子 + 顺流奖励回波切换、全 17 种子 4 级成功率漏斗、因果消融对比图与 18D 基因撞墙 X 光透视。
- 重建可视化页面（读取本地 `runs/` 与 `runs_ep3_ga/`）：
```bash
/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence/.venv/bin/python -B /Users/thetrybe/Desktop/agi/thetrybe_lab/build_t3_viz.py
```

### 4. 为什么需要方向 1 `T3-Local`（`--preset local`）？
- 标准 `T3` 6 种子 + `ep3_a4` 5 种子中，训活成功率已达 **100%（11/11）**，但有 **5/6 标准 `T3` 种子把 `l_syn` 顶满 `2.68`（全盒长边直连捷径）**，导致“真必走流体”的成功率仅 **18%（2/11）**；
- `--preset local` 通过 `k_syn=8`（把输入→输出最小跳数从 3 跳拉深至 5–7 跳，且实测 20 种子 0 个不可达动作口）、`max_lsyn=0.15`（物理掐死长边捷径）、`echo_steps=3`、`raw_bound=5.0`（防撞死 `±12` 护栏）和 `val_n=16`（缩小验证集过拟合落差），并与 `0B`-spill `t3_nvrtc_kernel.py` 原生兼容。

---

## 四、`T4`（[t4_vascular_router.py](t4_vascular_router.py) · 22D · 血管-路由双相流体，主攻 `ep3_a4`）

结合 `T3-Local`（`runs_local` / `runs_local_v3`）与主仓 `V8–V10A` 经验，重做物理机制以解决“流体被右墙衰减 + 无法真正战胜纯突触”的问题：
1. **Role A（3D 慢涡旋语境路由器：读 + 写双向门控）**：计算节点流体方向与入边矢量对齐度 $s_{ik} = \hat{\mathbf{v}}_i \cdot \mathbf{u}_{ji}$，同时驱动前向路由门控 $g_{\text{read}} = 1 + \alpha_{\text{read}}\tanh(\beta_{\text{read}} s_{ik})$（按涡旋方向切换活体子网络）与可塑性写锁 $g_{\text{write}} = 2\sigma(\beta_{\text{write}} s_{ik})$（仅更新顺流子簇突触，锁仓隔离多情景防遗忘）。
2. **Role B（Neumann 零损耗血管化学调质场）**：取消会撞死在 `x=1` 硬壁的瞬时速度回波，改由运动口 `M` 释放带符号化学调质浓度 `c`，经 Role A 背景慢涡旋平流送入盒芯并做严格稳定（$\mu_{\text{diff,c}} < 1/6$）的 Neumann 反射扩散与逐节点 RMS 自校准 `c_hat`，让 Role A 血管与 Role B 信使形成物理闭环。
3. **默认方案 2 拓扑与 `meta4i_v3` GA**：`k_syn=16, max_lsyn=0.25, mod_steps=3, raw_bound=5.0, val_n=16`，配 [t4_nvrtc_kernel.py](t4_nvrtc_kernel.py)（纯 FP32, `k_syn=16` 优先 `2 blocks/SM`）与 [run_t4_suite.py](run_t4_suite.py)，内置 `frozen_fluid / no_read_gate / no_write_gate / no_fwd_flow / no_modulator / no_advect_c / zero_force / omit_ctx / omit_cue1 / omit_sensory` 全套外科手术消融。

```bash
# 1) 纯 FP32 CUDA 等价预检 + 1-gen 吞吐基准（需 GPU）
python3 -B thetrybe_lab/t4_vascular_router.py --mode parity --world ep3_a4

# 2) 一键正式并发运行 T4 × ep3_a4 3 种子（360 代 × 7,200 拍，自动断点续跑与 20 盲测全消融）
python3 -B thetrybe_lab/run_t4_suite.py --mode train --worlds ep3_a4 --seeds 0,1,2 --jobs auto --resume --out-dir thetrybe_lab/runs_t4
```

---

## 五、`T5`（[t5_chemfield_brain.py](t5_chemfield_brain.py) · 227D · 3D 双通道反应-扩散化学波 × 连续具身游鱼）

吸取 `T4` 在 `ep3_a4`（离散试次微拍）与主仓 `V5.2`（`412D` 冻结脑 × `pond_satiety` × `ga_spatial`）的双向经验，推出真正大版本跃迁 **`T5`（方案 A）**：
1. **舞台升级至无外部奖赏 `pond_satiety` 连续游鱼闭环（$D_b \equiv 1$、`T=7,200`、与 V5.2 同台正面对决）**：彻底砍掉微拍 $D_b$ 与特权 `argmax` 马达，右壁 4 颗普通神经元直接驱动 `[前, 后, 左, 右]` 推力与转向，环境不再算好净奖赏 `r_env` 硬灌大脑。
2. **独创“3D 双通道反应-扩散体液波场”（替代笨重 NS 流体与会塌缩的 4 高斯核团）**：`8×8×8` Neumann 反射盒内双通道化学浓度场 `C_0, C_1` 各自演化独立衰减率 $\gamma_k \in (0.50, 0.995)$ 与稳定扩散率 $D_k \in (0, 0.16) < 1/6$，辅以逐神经元 RMS 自校准 `c_rms -> tanh(c / sqrt(c_rms + 1e-6))`，既形成物理连续旁分泌局部波与全局体液慢波，又从数学上封死 T4 中流速被拧零的退化路径。
3. **紧凑 `227D` 共享基底 `4-GLU` 解耦 `(f, i)` 门控**：有界突触状态 $(e \in [-1, 1], w \in [0, 1])$ 永不权爆，`s_W` 限幅 $[0.15, 6.05]$ 防止抑制型被关成零增益开关。
4. **纯 FP32 NVRTC CUDA 核 + 双屏离线试验台**：[t5_nvrtc_kernel.py](t5_nvrtc_kernel.py) 单 Block 融合 1 神经元/线程 + 512 体素扩散 + 物理 Warp，强制 `0B spill`；[build_t5_workbench.py](build_t5_workbench.py) 生成左屏 2D 池塘 + 右屏 3D 鱼脑化学波实时联动看板 [workbench/t5_workbench.html](workbench/t5_workbench.html)。

```bash
# 1) 纯 FP32 CUDA 核 16 项等价预检 + 1-gen 测速（需 GPU）
python3 -B thetrybe_lab/t5_chemfield_brain.py --mode parity

# 2) 一键运行 T5 (LIF + PosTanh 双臂 × 5,120 代 × pond_satiety × 15 项消融 + 扩脑/延寿/损伤加试)
python3 -B thetrybe_lab/run_t5_suite.py --mode train --arms lif,postanh --seeds 0 --gens 5120 --resume --out-dir thetrybe_lab/runs_t5

# 3) 重建 T5 双屏离线可视化试验台（读取 runs_t5/）
python3 -B thetrybe_lab/build_t5_workbench.py --runs-dir thetrybe_lab/runs_t5
```
