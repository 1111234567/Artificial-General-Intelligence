# $16^3$ 高分辨率谱投影与 V6 `mirror_a` 暗自激漏洞审计（V6 `grid16-audit` / 2026-12）

## 1. 实验定位、研究问题与源码/证据映射

本阶段工程与审计数记录（代号 `mac_v6_ioflow_g16`）由两部分构成：
1. **第一部分（$16^3$ 高精度闭合流场扩展）**：承接 `box192_k32`（参见 [mac-ns-v6-ioflow-192.md](mac-ns-v6-ioflow-192.md)）发现的“3.62 跳空间捷径与 $8^3$ 网格分辨率过粗”问题，在保留 V6 全部 **29 维基因体系** 的前提下，将 MAC 交错网格提升至 $16 \times 16 \times 16$（`MAC_CELLS = 4096`，单块动态共享内存 $\sim 82\text{ KB}$ 零溢出），并对纯局部图引入“无 S $\to$ M 直连、最小出度 $\ge 1$、全局 0 不可达”的 64 次重采样拓扑门禁，测试 `768/K=8/16^3` 与 `768/K=32/16^3` 在时序异或干扰世界 `mirror_a` 上的长程跨网能力。
2. **第二部分（`D=1` 暗自激与 `mirror_a` 漏洞审计数实录）**：实跑与深层反演揭示 V6 在 `mirror_a` 上出现严重 **“$D=1$ 退化 + 忽视 `CUE1` + 黑暗自激盲猜白嫖”**（在彻底切断所有感官输入 `omit_sensory=True` 时 `192_s1` 仍得 **`0.5250`**、`768_s0` 仍得 **`0.4646`**）。审计彻底盘点了 V6 源码中相对于“纯四/五机制”私加/残留的全部稳态、饱和与尺度补丁，锁定 IEEE-754 FP32 非正规数（`theta = 2.939e-41`）5 拍雪崩引燃机制与 `mirror_a` 2/4 动作漏洞，**据此正式停跑未完成（第 95 代中止）的旧 V6 `768/K=8/16^3 mirror_a` 训练并直接催生 V7 Pure-NS**。

**源码与证据精确映射**：
- 核心实现源码：
  - [mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py)（3,607 行；$16^3$ 奇偶分离正交谱投影、动态 SMEM 内核、64 次可达重采样与训练评估管线）
  - [mac_ns_v6_ioflow.py](../../../experiments/genomic_agent/mac_ns_v6_ioflow.py)（4,056 行；29D 解码、`mirror_a` 流构建与 `8^3` 版本）
  - [litmus_worlds.py](../../../experiments/genomic_agent/litmus_worlds.py)（774 行；`TemporalXORDistractorWorld`即 `mirror_a` 任务世界实现）
  - [test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py)（含 `mirror_a` 流生成与 `g16` 局部图重采样 CPU 单元测试）
- 设计总览与统一 3D 可视化：[docs/design.md](../../design.md)、[docs/graph-parameter-terms.md](../../graph-parameter-terms.md)、[统一 23 模型 3D 流场看板 `flow_3d_unified.html`](../../evidence/mac-ns-fluid-v1/flow_3d_unified.html)（含 `V6A_0..2` 与 `V6G16_0` 的 Mirror A 诊断 3D 流场快照）
- 本地原始运行产物与审计证据（未纳入冻结证据包）：
  - `data/mac-ns-fluid/ioflow_v6_runs/ns_mac_v6_box192_k32_mirror_a_results.json`（`192/K=32/8^3` 3 种子完整 `mirror_a` 评估与消融）
  - `data/mac-ns-fluid/ioflow_v6_runs/ns_mac_v6_box768_k32_local_g16_mirror_a_results.json`（`768/K=32/16^3` 种子 0 完整评估与消融）
  - `data/mac-ns-fluid/ioflow_v6_runs/overnight_mirror_a.log`、`train_box768_k8_local_g16_mirror_a.log`
  - `data/mac-ns-fluid/ioflow_v6_runs/ioflow_box192_k32_mirror_a_s{0,1,2}.pt`、`ioflow_box768_k32_local_g16_mirror_a_s0.pt`、`ioflow_box768_k8_local_g16_mirror_a_s0_gen160_state.pt`（中止于 `last_gen = 95`）

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `mirror_a`（`TemporalXORDistractorWorld`）定义与 2/4 动作结构特征

`mirror_a` 定义于 [litmus_worlds.py](../../../experiments/genomic_agent/litmus_worlds.py)（第 1–300 行），是专为检验跨试次工作记忆与抗等能量干扰（equal-norm distractor）而设计的连续三纪元时间异或任务：
- **端口与试次时序结构**：$P = 12$ 端口，$A = 4$ 动作，噪声 $\sigma_{\text{noise}} = 0.02$（含独立每种子置换 $\pi_P \in S_{12},\, \pi_A \in S_4$）。单个试次跨越可变长阶段：
  1. `PHASE_CUE1`（1 步）：端口 $(0, 1)$ 呈正反极性 $(\pm c_1, \mp c_1)$，$c_1 \in \{-1, +1\}$；
  2. `PHASE_DIST`（$d \in \{1, 2\}$ 步等随机抽样）：端口 $(2, 3)$ 注入同能量随机干扰信号 $(\pm b_{\text{dist}}, \mp b_{\text{dist}})$，此时端口 $(0,1)$ 归零；
  3. `PHASE_CUE2`（1 步）：端口 $(0, 1)$ 呈 $(c_2, -c_2)$，$c_2 \in \{-1, +1\}$；
  4. `PHASE_READY`（1 步）：端口 $(4, 5)$ 呈现 $(+1, -1)$ 就绪提示，仅在此拍计算决策奖赏（$r_{\text{hit}} = +1.0, r_{\text{miss}} = -1.0$），其余相位固定 `r_off = 0.0` 且不做适应度惩罚。
- **规则空间与固有 `2/4` 动作不平衡漏洞**：每纪元需根据时序异或结果 $\text{xor}_t = \mathbb{I}(c_{1,t} c_{2,t} > 0) \in \{0, 1\}$ 选出唯一正确动作。规则空间从 12 个有序动作对 $(a_{+}, a_{-}) \in \{(i,j) : i \neq j \in \{0,1,2,3\}\}$ 按奇偶性严格 6/6 对分给 `DEV_XOR_PAIRS` 与 `EVAL_XOR_PAIRS`：
  - **关键结构漏洞**：在任何一个具体纪元内，**只有 2 个动作信道（$a_+, a_-$）作为合法目标被使用，其余 2 个电机信道全程从不对应任何正确标签**；且 $\text{xor}_t$ 为二元等概率标签——只要智能体忽视 `CUE1` 并在 $a_+, a_-$ 中二选一瞎猜（甚至在 `CUE2` / 随机偏置后半波固定偏袒 0 号电机与另一通道），在单纪元二分类上的期望准确率恰好达到 **$50.0\%$**（远高于 $4$ 动作直觉上的 $25\%$）。

### 2.2 $16^3$ 拓扑重采样与训练评测设置

- **纯局部图可达性重采样**：对 `box768_k8_local_g16` 与 `box768_k32_local_g16`，[mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py)（第 375–407 行）对每个 `birth_seed` 进行至多 64 次递推重采样（`eff_seed = sk + attempt * 1_000_003`），严格要求同时满足：
  $$
  \text{sc\_1} = 0 \;\text{（零 S}\to\text{M 直连）}, \qquad s_{\text{out\_min}} \ge 1 \;\text{（每感知端口至少有 1 条出边）}, \qquad \text{unreachable\_pairs} = 0
  $$
- **评测基准**：沿用 `evo_gens = 160, n_pop = 96, n_dev = 4, era_len = 1200`（总 `total_ticks` 随各试次 `delay_choices=(1,2)` 变动，取 3600 有效流步，`late_frac=0.25`），`eval_reps = 4` 与 `EVAL_WORLD_SEEDS = 5201..5220`，并新增 `omit_cue1_1200`（抹零 `CUE1` 阶段感官信号）与外部独立审计 `omit_sensory=True`（全黑屏蔽所有感官端口）。

---

## 3. 完整数学公式体系（严格对照源码核验）

### 3.1 第一部分：$16^3$ MAC 网格谱变换与奇偶分离加速（`Split-Symmetry 16-pt DCT-II / DST-I`）

网格尺度 $N=16$（$N_{\text{cell}} = 4096$），逆步长平方 $h^{-2} = N^2 = 256$。离散 Neumann（压力 $p$）与 Dirichlet（法向零壁面速度 $v_\alpha$）谱表（`_build_spectral_tables_16_np`，第 109–148 行）精确定义为：

$$
Q^{\text{DCT2}}_{m,i} = s_m \cos\!\left(\frac{\pi m (i + \tfrac{1}{2})}{16}\right), \quad s_m = \begin{cases}\frac{1}{4}, & m=0 \\ \frac{\sqrt{2}}{4}, & 1 \le m \le 15\end{cases}, \qquad Q^{\text{DST1}}_{m,k} = \frac{\sqrt{2}}{4}\sin\!\left(\frac{\pi m k}{16}\right) \quad (m,k \in \{1..15\})
$$

$$
\lambda_N(m) = 1024 \sin^2\!\left(\frac{\pi m}{32}\right), \qquad \lambda_D(m) = 1024 \sin^2\!\left(\frac{\pi m}{32}\right), \qquad \kappa_m = 32 \sin\!\left(\frac{\pi m}{32}\right)
$$

为在有限寄存器内高吞吐运行 16 点一维正反变换，`dct2_fwd16 / dct2_inv16` 与 `dst1_sym16` 将 16 点寄存器数组 `r[0..15]` 精确拆分为 8 点对称蝴蝶与 $8 \times 8$ 常量矩阵乘：
- **16 点 DCT-II 奇偶分解**（令 $ev_i = r_i + r_{15-i},\, df_i = r_i - r_{15-i},\, i \in \{0..7\}$）：

$$
Y_{2p} = \frac{1}{\sqrt{2}}\,\left[\operatorname{DCT2}_8(ev)\right]_p, \qquad Y_{2p+1} = \sum_{j=0}^{7} C^{\text{odd,DCT2}}_{p,j}\, df_j, \qquad C^{\text{odd,DCT2}}_{p,j} = \frac{\sqrt{2}}{4}\cos\!\left(\frac{\pi (2p+1)(j+\tfrac{1}{2})}{16}\right)
$$

- **16 点自逆对称 DST-I 奇偶分解**（强制 $r_0 = 0$，令 $ev_k = r_k - r_{16-k},\, s_k = r_k + r_{16-k}\,(k=1..7),\, s_0 = r_8$）：

$$
Y_{2p} = \frac{1}{\sqrt{2}}\,\left[\operatorname{DST1}_8(ev)\right]_p \;\;(p=1..7,\; Y_0=0), \qquad Y_{2p+1} = \sum_{k=0}^{7} C^{\text{odd,DST1}}_{p,k}\, s_k, \qquad C^{\text{odd,DST1}}_{p,k} = \frac{\sqrt{2}}{4}\sin\!\left(\frac{\pi (2p+1)\tilde{k}_k}{16}\right)
$$

其中索引向量 $\tilde{\mathbf{k}} = (8, 1, 2, 3, 4, 5, 6, 7)$。

### 3.2 第一部分：NVRTC 动态共享内存布局与 Warp-Shuffle 融合投影

在 `mac_v6_768_g16_chunk` 核中，4 个 4096 单元流体场与 1 个双缓冲 P2G 临时池全部置于动态共享内存 `extern __shared__ float sh_dyn[]`（非冻结臂 `5 * 4096 * 4 = 81,920 B`，冻结流体臂省去 `sh_tmp` 为 `65,536 B`），配合 $\sim 4\text{ KB}$ 静态 `__shared__` 变量通过 `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` 申请扩展共享内存，**512 线程/块（16 warps）单 SM 常驻 1 块且全编译变体 `local_spill_bytes == 0`**。在第 4 步 `x_fwd` 中，4 条相邻线程（`lane4_base = tid & 28` 分别处理同一 $(k_y, k_z)$ 线的 `f = 0,1,2,3` 即 $v_x, v_y, v_z, p$）直接通过 4-lane `__shfl_sync` 在寄存器中联立求解 Helmholtz-散度修正，无需重新写回共享内存即接续完成 `x_inv`。

### 3.3 第一部分：29D 神经-流体动力学（同 V6 主方程 + 16³ S/M 注入）

除网格常数由 $8 \to 16$（P2G 寻址右移掩码 `<< 8 | << 4`、`g2p_f4_u` 三线性偏移 `sx = clip(16x - 0.5, 0, 15)`）外，V6 G16 完全保留了 V6 的 S/M 虚空源汇 $q_{\text{io}}$ 压力注入、仅中层动量 P2G 体力、$L_2$ 归一化突触注意力、膜电位泄漏与自适应阈值 $\theta_i$、双阶资格迹 `(c, e)`、双曲吸引饱和权重演化以及确定性 `best_a = 0` 初值 `argmax` 读出。

### 3.4 第二部分：FP32 非正规数（Subnormal）`D=1` 暗自激雪崩方程（审计核验）

审计数实验（直接对照 `ioflow_box768_k32_local_g16_mirror_a_s0.pt` 解码参数并在 CPU 复现）表明：当全网感官被完全切断（`omit_sensory=True` 即 $x_t \equiv \mathbf{0}$）且初态归零（$u_i(0)=0, \theta_i(0)=0, h_i^+(0)=0$）时，V6 的阈值更新项与无权重尺度补偿的注意力归一化共同构成指数级正反馈：

$$
\theta_i^{(0\to 1)} = (1 - \lambda_\theta)\cdot 0 + \eta_\theta (h_{\text{target}} - 0) = \eta_\theta h_{\text{target}} = 1.8178 \times 10^{-13} \times 1.6167 \times 10^{-28} = 2.9388 \times 10^{-41} > 0
$$

该值虽远低于 FP32 最小正规数 $2^{-126} \approx 1.1755 \times 10^{-38}$，但在默认非 FTZ（Flush-to-Zero）的 IEEE-754 FP32 算术下作为**非正规数**严格大于 0 存活。由于下一拍中突触归一化分母 $A_i = \sqrt{\sum_r (\hat{k}_{ir} e^{\Delta s_{ir}})^2 + 10^{-12}}$ **只归一化边核 $\hat{k}_{ir}$ 而未除掉权重尺度 $w_{\text{scale}} = 9.8174 \times 10^{16}$**（出生权均方根 $W_{\text{rms}} \approx w_{\text{scale}} z_{\text{init\_std}} \approx 6.706 \times 10^{11}$），导致极微弱脉冲按约 $10^{11}\text{/拍}$ 雪崩放大：

$$
h_i^{(\tau+1)} \approx \tanh\!\left((1-\lambda_u) u_i^{(\tau)} + \lambda_u W_{\text{rms}} h^{(\tau)} + \theta_i^{(\tau)}\right), \qquad 2.939\times 10^{-41} \xrightarrow{\tau=1} 7.114\times 10^{-30} \xrightarrow{\tau=2} 1.722\times 10^{-18} \xrightarrow{\tau=3} 4.169\times 10^{-7} \xrightarrow{\tau=4} \mathbf{1.0000}
$$

仅 4–5 拍即可在绝对黑暗中将整网膜活动打满至 $h^+ = 1.000$，触发伪塑性记忆与偶合读出。

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 V6 G16 29D 基因编码表与不可遗传固定结构常数（含 V6 私加补丁审计清单）

V6 G16 完整复用 [mac-ns-v6-ioflow-192.md](mac-ns-v6-ioflow-192.md) 第 4.1 节的 **29 维无界基因（`0..28`）** 与精确解码函数 `v6.decode_v6_genome`（3 连锁块 `0:7`, `7:13`, `13:29`，出生噪声标准差 `0.45`），仅将初始 `(d0, ls0)` 中心映射到新拓扑规格：

| 拓扑标识符 | $N_{\text{mid}}$ | $K_{\text{syn}}$ | `d0` 初始中心 (`g[0]=ln d0`) | `ls0` 初始中心 (`g[6]=ln ls0`) | 连接生成与可达约束 |
|---|---:|---:|---:|---:|---|
| `box768_k8_sw_g16` | $768$ | $8$ | $24.0$ | $0.45$ | 6 近邻 + 2 随机长程（零 S $\to$ M 直连） |
| `box768_k8_local_g16` | $768$ | $8$ | $24.0$ | $0.18$ | 纯欧氏 8-NN + 64 次可达重采样 |
| `box768_k32_local_g16` | $768$ | $32$ | $24.0$ | $0.25$ | 纯欧氏 32-NN + 64 次可达重采样 |

不可遗传硬件与网格常数：`MAC_N = 16`、`MAC_CELLS = 4096`、`MAX_P = 16`、`MAX_A = 4`、`N_TIS = 772`、`N_SRC = 788`；块线程 `512`（16 warps，`sm_120`/`sm_89` 动态共享内存 `81,920 B` 或冻结态 `65,536 B` + 约 4 KB 静态共享内存）。

### 4.2 V6 vs “纯四机制（Pure-4）” 残留与私加稳态/尺度补丁全量审计表

对照用户期望的极简“纯四机制（流体-神经非对称核心）”，严格核查 [mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py) 与 [mac_ns_v6_ioflow.py](../../../experiments/genomic_agent/mac_ns_v6_ioflow.py) 源码，列出 V6 实际保留或私加的全部 **11 类稳态与尺度补丁**：

| 序号 | 源码标识符 / 补丁机制 | 涉及基因维度 | 源码位置 | 实际物理/算法副作用与退化现象 |
|---:|---|---|---|---|
| 1 | 自适应阈值 $\theta_i$ 与目标发放率 `(h_target, eta_th, lam_th)` | `g[3], g[4], g[5]` | `grid16.py:1395-1409` | 即使完全无输入（`x=0`）仍强制向 `h_target` 充能，造成 `theta=2.939e-41` 非正规数黑暗雪崩自激及 `theta_rms > 10^3` 漂移 |
| 2 | 滑动平均基线 $\bar{h}_i$ 减法（`s_trace = hp - h_bar`） | `g[11]` | `grid16.py:1409, 1428` | 在二阶迹中引入额外去均值稳态，掩盖纯正活动的零均值自然可塑性 |
| 3 | 膜电位泄漏积分 $\lambda_u$（保留上一拍膜电位 $u_i$） | `g[2]` | `grid16.py:1401, 1483` | 当 `lam_u -> 1e-6` 时使膜电位形成与流体完全脱节的自持滞留，甚至独立支撑 `frozen_fluid` 的无流体记忆 |
| 4 | 二阶资格迹缓冲 $c_{ir} \to e_{ir}$（非一阶单迹） | `g[9], g[10]` | `grid16.py:1438-1441` | 多出冗余一阶滤波及对应的试次级非线性对数解码映射 |
| 5 | `l_syn` 空间核高斯衰减 + $\hat{k}_{ir}$ $L_2$ 归一化 | `g[6]` | `grid16.py:478-481` | 在演化中普遍飙升至 $10^2\text{--}10^{31}$（彻底失效退化为均权）或坍缩为 $10^{-6}$；引入额外静权重缩放层 |
| 6 | `headroom` + `w_scale` 出生 $\tanh$ 压限与指数吸引饱和更新 | `g[1], g[7]` | `grid16.py:483-485, 1758` | 权值被钳位在 $\pm w_{\text{scale}}$（演化常飘到 $10^{16}\text{--}10^{30}$），与 `inv_anorm` 共同促成 $10^{11}$ 级每拍增益雪崩 |
| 7 | `c_alpha` + `v_sat` 注意力指数点积归一化 | `g[21], g[22]` | `grid16.py:1367-1379` | 使用 $\exp(c_\alpha \mathbf{v}\cdot\mathbf{u}/\sqrt{v^2+v_{\text{sat}}^2})$ 加权所有邻居（含反向速度边仍保留正权，仅衰减权重） |
| 8 | `j_sat` 体力分母饱和与双符号拖曳分支 | `g[18], g[19], g[20]` | `grid16.py:1412-1420` | 将净通量硬划分为推力与指数拖曳，与 `j_sat`（漂移至 $10^{17}$ 或 $0$）共同形成高冗余超参面 |
| 9 | `beta_flow_pl` + `v_sat_pl` 可塑性流速硬门控 | `g[23], g[24]` | `grid16.py:1753-1754` | 人为叠加的一层局部速度模长门控缩放，使在无流速时塑性被截断或诱导流速飘移 |
| 10 | `gamma_p`, `c_s`, `mu_adv` 人工可压缩投影与解耦平流步长 | `g[14], g[15], g[17]` | `grid16.py:2264-2285` | 用松弛压力与任意步长替代严格连续性约束 $\nabla\cdot\mathbf{v}=q-\bar{q}$ 下的单一物理时间步 `dt` |
| 11 | 运动读出 `best_a = 0` 平手/全零强行判胜漏洞 | 硬编码逻辑 | `grid16.py:1677-1684` | `best_a` 初值设为 `0`、仅检测 `val > best_v` 而**未检验 `best_v > 0` 与唯一胜出者**；导致全零/全负电位下永远稳定输出电机 0 |

---

## 5. 核心实测结果、消融控制与诚实边界

### 5.1 V6 `mirror_a` 实测汇总（`192/K=32` 与 `768/K=32/16^3` 全线坍缩至 `D=1` 瞎猜）与审计数结论

直接从 `ns_mac_v6_box192_k32_mirror_a_results.json`、`ns_mac_v6_box768_k32_local_g16_mirror_a_results.json` 及 `train_box768_k8_local_g16_mirror_a.log` 提取全部实测指标：

| 配置与种子 | 选定 $D$ | `val_dev` 分 | `EVAL 1200` `late3_300` / `commit` | `EVAL 2400` `late3_300` | `dead_motor` (1200) | `zero_io` / `zero_all` / `frozen_fluid` (`diff`) | `omit_cue1` (`diff`) | 解码异常特征（与流体实测） |
|---|---:|---:|---:|---:|---:|---|---|---|
| `192/K=32` s0 | **`1`** | `-0.01325` | `0.48113` / `0.43536` | `0.49265` | `0.49684` | `0.0` / `-0.0001` / `+0.00598` | **`+0.00774`** | `w_scale=5.46e7, l_syn=8626, c_s=1.58e25` |
| `192/K=32` s1 | **`1`** | `+0.01780` | `0.49389` / `0.45398` | `0.49972` | `0.00472` | `+0.00058` / `0.0` / `0.0` | **`+0.00107`** | `v_front/mid/mot=0.0`, $\eta_\theta h_{\text{target}}=2.70\times 10^{12}$ |
| `192/K=32` s2 | **`1`** | `+0.00436` | `0.49189` / `0.45509` | `0.49096` | `0.18201` | `0.0` / `0.0` / `0.0` | **`-0.00859`** | `v_front/mid/mot=0.0`, `w_scale=3.10e30` |
| `768/K=32/16^3` s0 | **`1`** | `-0.00513` | `0.48851` / `0.45867` | `0.49357` | `0.26366` | `0.0` / **`-0.25387`** / `-0.00049` | **`+0.00377`** | `v=0.0`, $\eta_\theta h_{\text{target}}=2.939\times 10^{-41}$ |
| `768/K=8/16^3` s0（中止于 gen 95） | **`1`** (`gen 85..95`) | — | 训练期 `gen 85..95`: `late_dyn = +0.088 .. +0.043` | — | — | 未评估（**已正式停跑**） | — | `gen 85`: `ls=5156.14`, `gen 80`: `ls=2.71e11`; 第 50..95 代反复滑向 `D=1` |

**注**：各已完成粒子仅 `no_plasticity` 与 `shuffled_reward` 会跌回 `0.22–0.28` 四分类均值，原因恰恰是在关闭在线可塑性或打乱奖赏后无法通过快速跟踪 **Era 内仅有的 2 个高概率输出动作**，因而从 $50\%$ 二选一盲猜跌回 $25\%$ 四选一盲猜！

### 5.2 `omit_sensory=True` 暗自激专项复盘（`192_s1 = 0.5250`, `768_s0 = 0.4646`）

项目审计组对上述 `192_s1` 与 `768_s0` 检查点追加完全屏蔽所有感官端口（`x_t === 0`，`omit_sensory=True`）后观测到惊人反常结果：**`192_s1` 仍取得 `0.5250` 准确率，`768_s0` 仍取得 `0.4646` 准确率**，完全不低于带真实输入的 `49%` 水平。其物理与算法闭合链条已彻底核清：
1. **无感官自燃（Dark Self-Ignition）**：即便 `768_s0` 的 `h_target = 1.617e-28`、`eta_th = 1.818e-13` 在表观浮点显示中被四舍五入为 `0.0`，两者相乘产生精确非正规数 $\theta = \mathbf{2.939 \times 10^{-41}}$；配合极低阈值门槛、未除权尺度的归一化 $A_i$ 与 $w_{\text{scale}} = 9.817 \times 10^{16}$ 经过第 3.4 节所示 5 拍雪崩将全网点亮至 $h^+ = 1.0$（在真实日志中 `drain_max_h = 1.0` 而宏观流速 `v_front = v_mid = v_mot = 0.0`）。在 `192_s1` 中则由 $\eta_\theta h_{\text{target}} = 2.703\times 10^{12}$ 与极小 $\lambda_u = 6.7\times 10^{-7}$ 直接在第 1 拍打满且极少产生死电机（`dead = 0.00472`）。
2. **`omit_cue1` 零衰退与 `D=1` 时序作弊**：全部 4 个已完成 V6 `mirror_a` 粒子**100% 坍缩为 `d_ticks = 1`**（根本无法在 1 个微步内跨越多跳存储并传播 `CUE1` 跨越 `d ∈ {1,2}` 干扰与 `CUE2` 形成时序异或），在移除 `CUE1` 后表现不但未下降反而微升（`+0.00774`, `+0.00107`, `+0.00377`）。
3. **死电机 `0` 与二选一赌博合力白嫖 50%**：凭借 `mirror_a` 每纪元 4 动作仅用 2 个的漏洞，以及全零/全负状态下 `best_a = 0` 默认获胜（或黑暗自燃点亮少数在线可塑权重跟踪到当前纪元被奖赏的那 2 个动作之一），智能体用纯粹 **无感觉、无流体、$D=1$ 的内部稳态自激二分类偏置** 即稳定白嫖到 `46%–52.5%` 准确率。

**停跑决定与转向**：本审计证实保留 V6 的 29D 复杂稳态/饱和补丁与 `mirror_a`（2/4 动作）无法筛选出真实的非线性多跳神经流体计算。因此研发组立即中止了未完的旧 V6 `768/K=8/16^3 mirror_a` 160 代长跑（停于 gen 95），将其列为**决定性负面审计里程碑**，并直接启动彻底净化版的 **V7 Pure-NS**（参见 [mac-ns-v7-pure-ns.md](mac-ns-v7-pure-ns.md)）。

---

## 6. 完整可复现命令与验证门禁

以下指令对应 [mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py) 与 [test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py)（工作目录 `f:\agi`）：

### 6.1 $16^3$ 内核预检、训练与评估命令（历史审计复现）
```powershell
# 1) 16^3 动态 SMEM 内核零溢出校验、PyTorch 对齐与 64 次可达重采样预检（CUDA GPU）
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_grid16.py --mode preflight --topo box768_k32_local_g16 --world mirror_a

# 2) 已冻结审计的 768/K=32/16^3 mirror_a 训练与评估（参考产物位于 data/mac-ns-fluid/ioflow_v6_runs/）
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_grid16.py --mode train --topo box768_k32_local_g16 --world mirror_a --train-seed 0 --evo-gens 160 --n-pop 96 --era-len 1200 --runs-dir data/mac-ns-fluid/ioflow_v6_runs
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_grid16.py --mode eval --topo box768_k32_local_g16 --world mirror_a --eval-reps 4 --runs-dir data/mac-ns-fluid/ioflow_v6_runs

# 3) 历史 8^3 192/K=32 mirror_a 对照审计
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_ioflow.py --mode eval --topo box192_k32 --world mirror_a --eval-reps 4 --runs-dir data/mac-ns-fluid/ioflow_v6_runs
```

### 6.2 CPU 单元测试与文档链接校验
```powershell
# 验证 mirror_a 世界流构建、双端置换不变量与局部 16^3 可达重采样逻辑（纯 CPU）
$env:CUDA_VISIBLE_DEVICES = ""; .\.venv\Scripts\pytest.exe experiments/genomic_agent/tests/test_mac_ns_fluid.py -k "mirror_a" -v
.\.venv\Scripts\python.exe -B scripts/check_docs.py
```
