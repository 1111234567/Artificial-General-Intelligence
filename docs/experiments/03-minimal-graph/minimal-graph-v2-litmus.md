# 照妖镜世界 A/B 与 5 步对称 Q-TD 底盘（minimal-graph-v2 / 2026-12-03）

## 1. 实验定位、研究问题与源码/证据映射

`minimal-graph-v2`（`2026-12-03`）是在 [minimal-graph-v1-subtraction.md](minimal-graph-v1-subtraction.md) 暴露出“旧基准过简 + 旧底盘三大结构硬伤”之后构建的机制升级与参考天际线实验。一方面，它专门设计了两套让无循环锁存器 `NoRec_8_diag` 和固定内部特征靶子 `ReadoutOnly_12` 从代数上直接失效的“照妖镜基准世界”（`mirror_a` 与 `mirror_b`）；另一方面，它针对性构建了保留 **1 跳对称读出转置回传 $W_{MI}^T$** 与 **0 新增参数前向解析灵敏度迹** 的 5 步 `Q-TD` 边局域自适应参考底盘 `V2_Full_18`，用于验证两个关键科学问题：

1. **真循环与时序信用传递验证（`mirror_a`）**：取消掐死内部循环的感官幅度门控 `alpha(|s_i|)` 与抹除跨试次上下文的慢高通 `h_ema` 后，加入显式偏置 `b`、上拍惊奇反馈 $w_\delta\tanh(\delta_{t-1})$ 与前向解析迹 $E_{uv}$，稀疏有向循环图能否在等幅时空异或分心任务上统计显著地超越 `NoRec_8_diag`、`ReadoutOnly_12`、`V2_ReadoutOnly_14` 及无迹消融 `V2_NoTrace_18`？
2. **高维噪海内部子空间去噪与边自适应自校准验证（`mirror_b`）**：在 `16` 个等幅输入中仅有 `2` 个未知活跃端口、且跨时代迁移的高维噪声海中，1 跳对称回传驱动的边局域 Adam 自适应规则（`M_tr`, `V_sq`）能否自发筛选并放大因果端口权重（使内部感官权重子空间信噪比 `SNR > 1.7×–2.9×`），并在去掉一阶动量（`V2_RMSOnly_17`）或自适应缩放（`V2_NoAdapt_16`）时呈现出清晰的因果分化？

> [!NOTE]
> **研究定位诚实边界**：`minimal-graph-v2` 明确定位为**保留对称权重转置回传 $W_{MI}^T$ 的机制天际线参照组**（参见 [design.md](../../design.md#目标假说与实现选择)）。本实验一方面首次量化证实了稀疏循环与内部自修改的必要性，另一方面也直接暴露出其对 $W_{MI}^T$ 对称回传和 `mirror_a/b` 非满秩 `2/4` 动作盲猜漏洞的依赖，为后续无权重转置、无特权读出的 [spatial-route-b-blueprint.md](spatial-route-b-blueprint.md) 与 [readout-free-tissue.md](readout-free-tissue.md) 奠定比对基准。

### 源码与冻结证据映射表

| 模块类别 | 仓库相对路径 | 核心职责与锁定的实证资产 |
|---|---|---|
| 照妖镜基准世界与 Oracle 标定 | [litmus_worlds.py](../../../experiments/genomic_agent/litmus_worlds.py) | `TemporalXORDistractorWorld`（`mirror_a`）、`SubspaceDriftWorld`（`mirror_b`）、12 对异或输出奇偶隔离池 `DEV_XOR_PAIRS / EVAL_XOR_PAIRS` 及 Ridge 线性/非线性天花板标定 `--calibrate-oracles` |
| V2 纯 FP32 NVRTC 步进核 | [minimal_v2_kernel.py](../../../experiments/genomic_agent/minimal_v2_kernel.py) | `MAX_P=64, MAX_N=128, MAX_A=8, ADAPT_EPS=1e-5`，支持内部自环、零偏置 `Q-TD`、1 跳对称 `W_d[M<-I]^T` 回传、边局域 Adam/RMS 与 0 参解析敏迹 |
| 7 臂对照基准主脚本 | [minimal_v2_benchmark.py](../../../experiments/genomic_agent/minimal_v2_benchmark.py) | `V2_Full_18`, `V2_RMSOnly_17`, `V2_NoAdapt_16`, `V2_NoTrace_18`, `V2_ReadoutOnly_14`, `ReadoutOnly_12`, `NoRec_8_diag` 共 7 臂同预算训练（`60` 代 × `3` 种子）、20 世界盲测、因果控制与 `N=32..128` 缩放 |
| 隔离与基础工具依赖 | [world.py](../../../experiments/genomic_agent/world.py)、[minimal_compact_study.py](../../../experiments/genomic_agent/minimal_compact_study.py)、[minimal_floor_study.py](../../../experiments/genomic_agent/minimal_floor_study.py) | `DEV_WORLD_SEEDS=(5101..5105)`、`EVAL_WORLD_SEEDS=(5201..5220)` 以及两个 v1 靶子基线初始化器 |
| 冻结证据与归档汇总 | [minimal-graph-v2/README.md](../../evidence/minimal-graph-v2/README.md)、[minimal_v2_benchmark_20seed.json](../../evidence/minimal-graph-v2/minimal_v2_benchmark_20seed.json) | 双世界 × 7 臂 × 3 种子完整盲测、配对置换统计、`baseline_diagnostics`、因果控制与缩放曲线（`629,096` 字节）；术语口径见 [graph-parameter-terms.md](../../graph-parameter-terms.md) |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `mirror_a`（`TemporalXORDistractorWorld`）：时序异或与等幅分心流

依据 [litmus_worlds.py](../../../experiments/genomic_agent/litmus_worlds.py)（L61–295）与基准配置 `make_litmus_world_config("mirror_a")`（[minimal_v2_benchmark.py](../../../experiments/genomic_agent/minimal_v2_benchmark.py) L153–160）：

- **时空尺度与连续流划分**：`port_dim = 12`，`action_dim = 4`，`era_lengths = (720, 720, 720)`，总寿命 `T = 2160` 拍，按 `(r0, r1, r0)` 切换 3 个隐式时代（无重置、无边界提示）。
- **规则空间与严格隔离**：从 4 个离散动作中枚举所有有序不同动作对 $(a^+, a^-)$ 共 $4 \times 3 = 12$ 项（`DEV_XOR_PAIRS` 取第 0 维奇偶为偶的 6 对，`EVAL_XOR_PAIRS` 取其余 6 对）。Era 0 与回访 Era 2 取 $r_0 \in \text{DEV\_XOR\_PAIRS}$，Era 1 取与之不同的 $r_1 \in \text{pool}_{\text{split}}$。
- **单试次 4 阶段状态机（`CUE1 -> DIST -> CUE2 -> READY`）**：
  1. `PHASE_CUE1`（1 拍）：在**共享端口对 `(0, 1)`** 上呈现首个比特 $c_1 \in \{-1, +1\}$ 及其反对称互补编码 $(c_1, -c_1)$；同时随机抽取该试次分心长度 $d \in \text{delay\_choices} = \{1, 2\}$。
  2. `PHASE_DIST`（$d$ 拍）：在干扰端口对 `(2, 3)` 连续呈现独立 Rademacher 分心脉冲 $(d_t, -d_t)$（与 `CUE1` 完全等幅、且**不覆盖 `(0, 1)`**；但在 `NoRec_8_diag` 的全连接投影下会猛烈冲击同一批隐藏节点触发感官门控 $|s_i|$ 覆写！）。
  3. `PHASE_CUE2`（1 拍）：重新复用**同一对端口 `(0, 1)`** 呈现第二个比特 $(c_2, -c_2)$（迫使系统将 $c_1$ 的历史效应保持到与 $c_2$ 交互，单靠覆写端口内存无法构造非线性双符号积 $c_1 c_2$）。
  4. `PHASE_READY`（1 拍）：在端口 `(4, 5)` 呈现提交信号 `(1.0, -1.0)`；每帧叠加 `noise_std = 0.02` 观测噪声并经世界私有 `port_perm` 重排。仅在 `PHASE_READY` 依据目标类别 `xor_cls = I[c1 * c2 > 0]` 判决奖赏：命中给 `hit_reward = +1.0`，错答给 `miss_penalty = -1.0`；非提交拍固定奖励 `reward_offset`（标准 `0.0`）。

### 2.2 `mirror_b`（`SubspaceDriftWorld`）：高维等幅噪海与因果子空间漂移

依据 [litmus_worlds.py](../../../experiments/genomic_agent/litmus_worlds.py)（L351–535）与 `make_litmus_world_config("mirror_b")`（`task_mode = "xor2_4act"`）：

- **时空尺度与连续流划分**：`port_dim = 16`，`action_dim = 4`，`era_lengths = (600, 600, 600)`，总寿命 `T = 1800` 拍，逐拍均为提交步（`is_commit ≡ True`），时代轨迹同样遵循 `(r0, r1, r0)` 并在世界内部隐式切换。
- **高噪子空间与物理漂移**：每个时代仅随机分配 `2` 个互不重叠的规范因果端口 $\mathcal{S}_e = \{p_{e,0}, p_{e,1}\}$ 分别注入信号 $c_a, c_b \in \{-1, +1\}$（Era 0 与 Era 2 共用 `pair0`，Era 1 跳变至完全不交的 `pair1`）；其余 `14/16` 个端口全部注入逐拍 i.i.d. 等幅 Rademacher 白噪 $\{-1, +1\}$，全向量叠加 `noise_std = 0.02` 高斯噪声再施加 `port_perm`。
- **奖励与 2/4 动作结构注意**：每拍基于 `cls_idx = 0 if c_a*c_b > 0 else 1` 映射至该时代的二维目标动作表 `(a_+, a_-)`；命中 `+1.0`，错答 `-1.0`。与 `mirror_a` 相同，尽管输出总维度 `A = 4`，但单一时代内部仅实际使用 `2` 个目标动作——这一非满秩特性构成了下文第 5 节详述的 `omit_sensory` 漏洞。

### 2.3 演化搜索、盲测与因果/诊断协议

- **演化预算**：`train_seeds = (0, 1, 2)`；单臂单世界运行 `init_pop = 128`（围绕 `make_arm_init_center` 加 $\sigma=0.90$ 高斯噪声）+ `evo_gens = 60` 代 CRN 对偶秩效用 Adam-SNES（`pop_pairs = 16`, `birth_reps = 2`, $B = 330$, $\sigma: 0.35 \to 0.04$, $\text{lr}: 0.14 \to 0.03$, 权重衰减 `1e-4 * center`），唯一适应度目标为 `DEV_WORLD_SEEDS=(5101..5105)` 平均 `overall_return`。演化后在 `DEV` 上以 4 出生重复选出 `("init_best", "evo_mid", "evo_best", "evo_center")` 冠军。
- **盲测与统计检验**：锁定冠军基因并在 `torch.no_grad()` 下在 `EVAL_WORLD_SEEDS = (5201..5220)` $\times 4$ `birth_reps` 上测试；对 `paired_contrasts` 采用 $2^{20}$ 精确配对符号置换检验，主指标 `overall_return` 做 Holm-Bonferroni 校正，次指标做 BH-FDR 校正。`baseline_diagnostics` 额外在 `mirror_b` 测量 **因果子空间权重信噪比 `subspace_snr`**：

  $$
  \text{SNR}_e = \frac{\sqrt{\frac{1}{2N}\sum_{i \in I}\sum_{p \in \mathcal{S}_e} W_{\text{eff}}[i, p]^2}}{\max\!\Big(10^{-8},\; \sqrt{\frac{1}{(P-2)N}\sum_{i \in I}\sum_{p \notin \mathcal{S}_e} W_{\text{eff}}[i, p]^2}\Big)}
  $$

---

## 3. 完整数学公式体系（严格对照源码核验）

全图仍采用统一顶点表排布 $V = P + N + A$（默认 $N=64$，编译上界 `MAX_P=64, MAX_N=128, MAX_A=8`），以下全套公式严格对照 [minimal_v2_kernel.py](../../../experiments/genomic_agent/minimal_v2_kernel.py) L39–416 与 CUDA 源码核验：

### 3.1 允许自环拓扑、显式 $\mu$P 宽度闭合与无偏置读出

在 `minimal-graph-v2` 中，内部循环 `I<-I` 显式允许自环（不乘 `1 - I` 单位阵掩码），且读出出生权重严格置零（$W_{\text{init}}[M \leftarrow I] \equiv 0$）；同时将静态出生骨架按 $1/\sqrt{d_{\text{exp}}}$ 缩尺，而将可塑增量 $W_d$ 在存储上保持 $O(1)$、在每次读取时显式乘以出生固化的 `inv_d = 1 / d_exp`：

$$
A^{\text{valid}}_{uv} = \begin{cases} 1, & (u,v) \in (I\times S) \cup (I\times M) \cup (M\times I) \\ \mathbb{I}[U_{uv} < p_{\text{conn}}], & u,v \in I \\ 0, & \text{否则} \end{cases}, \qquad d_{\text{exp}}[blk] = \begin{cases} P, & I \leftarrow S \\ \max(1,\; p_{\text{conn}}\, N), & I \leftarrow I \\ A, & I \leftarrow M \\ N, & M \leftarrow I \end{cases}
$$

$$
W_{\text{eff}, uv} = W_{\text{init}, uv} + W_{d, uv} \cdot \frac{A^{\text{valid}}_{uv}}{d_{\text{exp}, uv}}, \qquad W_{\text{init}, uv} = \begin{cases} \dfrac{g^W_{uv}\, A^{\text{valid}}_{uv}\, \sigma_{\text{init}, blk}}{\sqrt{d_{\text{exp}, uv}}}, & u \in I \\ 0, & u \in M \end{cases}
$$

出生固有偏置与奖赏惊奇前向向量分别为 $b_{\text{init}, i} = g^b_i \sigma_{\text{init}, b}$ 与 $w_{\delta, i} = g^\delta_i w_{\delta,\text{std}}$，均跨生命保持不变。

### 3.2 纯线性泄漏前向积分与惊奇前向注入

取消 `v1` 的 $|s_i|$ 感官门控和 `h_ema` 后，内部状态积分退化为带有可塑偏置 $b_{d,i}$ 与上一拍有界惊奇驱动的前向 RNN，在物理损毁掩码 `lm_i` 下保持单步活跃及其双曲正切导数 `dact_i`：

$$
u_{t,i} = \operatorname{sorted\_sum}_{p \in S}\!\big(W_{\text{eff}}[i, p]\, x_{t,p}\big) + \sum_{j \in I} W_{\text{eff}}[i, j]\, h_{t-1, j} + \operatorname{sorted\_sum}_{m \in M}\!\big(W_{\text{eff}}[i, m]\, a_{t-1, m}\big) + w_{\delta, i}\tanh(\delta_{t-1}) + \big(b_{\text{init}, i} + b_{d,i}\big)
$$

$$
\phi_{t,i} = \tanh(u_{t,i}), \qquad h_{t,i} = \big((1 - \alpha) h_{t-1,i} + \alpha\,\phi_{t,i}\big)\cdot \text{lm}_i, \qquad \text{dact}_{t,i} = (1 - \phi_{t,i}^2)\cdot \text{lm}_i
$$

（若 `use_delta_fb = False`，则取消 $w_{\delta,i}\tanh(\delta_{t-1})$ 项。）

### 3.3 零偏置动作价值 Q-TD 与 1 跳对称信用回传

当 $t > 0$ 且开启可塑性时（Step 2），先在更新前读取严格零偏置动作价值 $Q^{\text{cur}}_{t,m}$（直接对 $W_{\text{eff}}[M \leftarrow I]$ 求和，因其无偏置，常数奖励平移只会影响标量 $v_0$），计算动作期望价值 $V_t^{\text{cur}}$，并与上拍所选动作的事前预测总价值 $Q_{t-1, a_{t-1}} + v_0$ 对比构造因果 `Q-TD(0)` 误差 $\delta_t$：

$$
Q^{\text{cur}}_{t, m} = \sum_{i \in I} W_{\text{eff}}[m, i]\, h_{t,i}, \qquad \pi^{\text{cur}}_{t, m} = \frac{\exp(Q^{\text{cur}}_{t, m}/T)}{\operatorname{sorted\_sum}_k \exp(Q^{\text{cur}}_{t,k}/T)}, \qquad V^{\text{cur}}_t = \operatorname{sorted\_sum}_{m \in M}\!\big(\pi^{\text{cur}}_{t,m}\, Q^{\text{cur}}_{t,m}\big) + v_0
$$

$$
Q^{\text{pa}}_{t} = \operatorname{sorted\_sum}_{m \in M}\!\big(a_{t-1, m}\, Q^{\text{prev}}_{m}\big) + v_0, \qquad \delta_t = \operatorname{clip}\!\big(r_{t-1} + \gamma V^{\text{cur}}_t - Q^{\text{pa}}_t,\; -3,\; 3\big), \qquad v_0 \leftarrow \operatorname{clip}\!\big(v_0 + v_{\text{lr}} \delta_t,\; -3,\; 3\big)
$$

随后仅对刚执行过的动作生成误差向量 $e_m = \delta_t\, a_{t-1, m}$，并通过**读出矩阵转置 $W_d[M \leftarrow I]^T$**（注意这里使用未乘 $1/N$ 的 $W_d$ 原值！使跨 $N$ 缩放下回传信用信号幅值严格维持 $O(1)$）回传至各内部节点：

$$
e_m = \delta_t\, a_{t-1, m}, \qquad m_i = \operatorname{sorted\_sum}_{m \in M}\!\big(W_{d}[m, i]\, e_m\big)
$$

### 3.4 边局部惊奇门控 Adam / RMS 元可塑性更新

在 Step 3 中，先计算带防零保护（最小 $10^{-6}$）的 Adam 偏差修正系数，并构建边局部梯度驱动 $g_{uv} = \text{mod}_u \cdot \text{tr}^{\text{eff}}_{uv}$ 与偏置梯度 $g_{b,i} = m_i E_{b,i}$；其中读出端取 $\text{tr}^{\text{eff}}_{mi} = h_{t-1, i}$ 且 $\text{mod}_m = e_m$，内部端取 $\text{mod}_i = m_i$ 且 $\text{tr}^{\text{eff}}_{uv} = E_{uv}(t-1)$：

$$
\text{inv\_bc}_k(t) = \begin{cases} \dfrac{1}{\max(10^{-6},\; 1 - \beta_k^t)}, & \beta_k > 0 \\ 1, & \text{否则} \end{cases}, \qquad k_w = 1 - \min\!\big(0.99,\; \rho_0 |\tanh(\delta_t)|\big), \qquad s_g = \begin{cases} |\tanh(\delta_t)|, & \texttt{use\_dgate}=\text{True} \\ 1, & \text{否则} \end{cases}
$$

当 `use_adapt = True` 时，所有合法边 $W_d$（及节点偏置 $b_d$）独立维护一二阶动量状态 $(M, V)$ 并以固定常数 $\varepsilon_{\text{ad}} = \texttt{ADAPT\_EPS} = 10^{-5}$ 执行自标定就地更新（`V2_RMSOnly_17` 强制 $\beta_1 = 0$、`V2_NoAdapt_16` 强制 `step = g` 且 `s_g = 1`）：

$$
M_{uv} \leftarrow \begin{cases} \beta_1 M_{uv} + (1 - \beta_1) g_{uv}, & \beta_1 > 0 \\ g_{uv}, & \text{否则} \end{cases}, \qquad V_{uv} \leftarrow \beta_2 V_{uv} + (1 - \beta_2) g_{uv}^2
$$

$$
W_{d,uv} \leftarrow \operatorname{clip}\!\left(k_w W_{d,uv} + \eta_{uv} s_g\, \frac{M_{uv}\, \text{inv\_bc}_1(t)}{\sqrt{V_{uv}\, \text{inv\_bc}_2(t)} + 10^{-5}},\; -w_{\text{cap}},\; w_{\text{cap}}\right) \cdot A^{\text{valid}}_{uv} \quad (w_{\text{cap}} = 64.0)
$$

内部偏置增量同步按 $b_{d,i} \leftarrow \operatorname{clip}\!\big(k_w b_{d,i} + \eta_b s_g\, \text{step}_{b,i},\; -8,\; 8\big)\cdot \text{lm}_i$ 更新。

### 3.5 0 参数前向解析灵敏度迹与更新后采样

在 Step 4 重新计算更新后有效权重下的 $Q^{\text{after}}_{t,m}$、按排序 log-softmax + Gumbel-Max 选出 $a_t$ 并写入 $V^{\text{after}}_t$；随后在 Step 5 以零新增超参数（复用同一主漏率 $\alpha$；当 `use_trace=False` 时强制置零保持率 `keep_tr = 0` 使迹退化为瞬时当拍敏度）更新内部前向解析资格迹 $E_{uv}$ 与偏置敏迹 $E_{b,i}$：

$$
k_{\text{tr}} = \begin{cases} 1 - \alpha, & \texttt{use\_trace}=\text{True} \\ 0, & \texttt{use\_trace}=\text{False} \end{cases}, \qquad E_{b,i}(t) = \big(k_{\text{tr}}\, E_{b,i}(t-1) + \alpha\,\text{dact}_{t,i}\big)\cdot\text{lm}_i
$$

$$
E_{uv}(t) = \Big(k_{\text{tr}}\, E_{uv}(t-1) + \alpha\,\text{dact}_{t, u}\,\text{pre}_v(t)\Big)\cdot A^{\text{valid}}_{uv}, \qquad \text{pre}_v(t) = \begin{cases} x_{t, p}, & v=p\in S \\ h_{t-1, j}, & v=j\in I \\ a_{t-1, m}, & v=m\in M \end{cases}
$$

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 固定结构与优化超参数常数

| 常数名 | 取值 | 源码与功能定义 |
|---|---|---|
| `MAX_P`, `MAX_N`, `MAX_A`, `ADAPT_EPS` | `64`, `128`, `8`, `1e-5` | [minimal_v2_kernel.py](../../../experiments/genomic_agent/minimal_v2_kernel.py) 编译期上界与自适应分母稳健项 |
| `V2_W_CAP`, `b_d` cap, `delta` cap, `v_0` cap | `64.0`, `8.0`, `3.0`, `3.0` | `W_d` 硬裁剪壁 `64.0`（相对 `v1` 的 `3.0` 放大，因 `W_d` 存储未除以 `d_exp`）、偏置裁剪 `±8.0` |
| `DEFAULT_TRAIN_SEEDS`, `DEFAULT_NEURONS`, `SCALE_NEURONS` | `(0, 1, 2)`, `64`, `(32, 48, 64, 96, 128)` | 3 独立种群演化种子、默认中间节点数与零样本缩放档位 |
| `DEFAULT_INIT_POP`, `DEFAULT_EVO_GENS`, `DEFAULT_POP_PAIRS`, `DEFAULT_BIRTH_REPS`, `DEFAULT_EVAL_REPS` | `128`, `60`, `16`, `2`, `4` | 训练批 $B = (1 + 32) \times 2 \times 5 = 330$；演化调度 $\sigma: 0.35 \to 0.04$、$\text{lr}: 0.14 \to 0.03$、`weight_decay = 1e-4` |

### 4.2 `v2` 全臂基因编码解码表（`18D / 17D / 16D / 14D`）与 `v1` 对照靶子

依据 [minimal_v2_benchmark.py](../../../experiments/genomic_agent/minimal_v2_benchmark.py)（L138–301），5 组 `engine="v2"` 实验臂精确共享同一基因装配函数 `make_arm_init_center` / `decode_v2_genome`：

| 逻辑槽位 | `V2_Full_18` (`18D`) | `V2_NoTrace_18` (`18D`) | `V2_RMSOnly_17` (`17D`) | `V2_NoAdapt_16` (`16D`) | `V2_ReadoutOnly_14` (`14D`) | 初值中心 | 精确解码公式与有效域 |
|---|---|---|---|---|---|---|---|
| `p_conn` | `g[0]` | `g[0]` | `g[0]` | `g[0]` | `g[0]` | `0.0` | $0.05 + 0.90\,\sigma(g) \in (0.05, 0.95)$ |
| `is_IS` | `g[1]` | `g[1]` | `g[1]` | `g[1]` | `g[1]` | `-0.2` | $3.50\,\sigma(g) \in (0, 3.50)$ |
| `is_II` | `g[2]` | `g[2]` | `g[2]` | `g[2]` | `g[2]` | `-0.5` | $3.50\,\sigma(g) \in (0, 3.50)$ |
| `is_IM` | `g[3]` | `g[3]` | `g[3]` | `g[3]` | `g[3]` | `-1.5` | $2.50\,\sigma(g) \in (0, 2.50)$ |
| `init_std_b` | `g[4]` | `g[4]` | `g[4]` | `g[4]` | `g[4]` | `-1.5` | $2.50\,\sigma(g) \in (0, 2.50)$ |
| `w_delta_std` | `g[5]` | `g[5]` | `g[5]` | `g[5]` | `g[5]` | `-1.5` | $2.50\,\sigma(g) \in (0, 2.50)$ |
| `lr_IS` | `g[6]` | `g[6]` | `g[6]` | `g[6]` | 硬置 `0.0` | `0.0` | $4.0\,\tanh(0.30\,g) \in (-4.0, 4.0)$ |
| `lr_II` | `g[7]` | `g[7]` | `g[7]` | `g[7]` | 硬置 `0.0` | `0.0` | $4.0\,\tanh(0.30\,g) \in (-4.0, 4.0)$ |
| `lr_IM` | `g[8]` | `g[8]` | `g[8]` | `g[8]` | 硬置 `0.0` | `0.0` | $4.0\,\tanh(0.30\,g) \in (-4.0, 4.0)$ |
| `lr_MI` | `g[9]` | `g[9]` | `g[9]` | `g[9]` | `g[6]` | `0.0` | $4.0\,\tanh(0.30\,g) \in (-4.0, 4.0)$ |
| `lr_b` | `g[10]` | `g[10]` | `g[10]` | `g[10]` | 硬置 `0.0` | `0.0` | $1.0\,\tanh(0.30\,g) \in (-1.0, 1.0)$ |
| `alpha` | `g[11]` | `g[11]` | `g[11]` | `g[11]` | `g[7]` | `0.3` | $0.05 + 0.95\,\sigma(g) \in (0.05, 1.00)$ |
| `gamma` | `g[12]` | `g[12]` | `g[12]` | `g[12]` | `g[8]` | `-0.5` | $0.95\,\sigma(g) \in (0, 0.95)$ |
| `v_lr` | `g[13]` | `g[13]` | `g[13]` | `g[13]` | `g[9]` | `-1.5` | $0.30\,\sigma(g) \in (0, 0.30)$ |
| `rho_0` | `g[14]` | `g[14]` | `g[14]` | `g[14]` | `g[10]` | `-3.5` | $0.10\,\sigma(g) \in (0, 0.10)$ |
| `temp` | `g[15]` | `g[15]` | `g[15]` | `g[15]` | `g[11]` | `-1.0` | $0.04 + 0.36\,\sigma(g) \in (0.04, 0.40)$ |
| `beta_1` | `g[16]` | `g[16]` | 硬置 `0.0` | 硬置 `0.0` | `g[12]` | `1.0` | $0.95\,\sigma(g) \in (0, 0.95)$ |
| `beta_2` | `g[17]` | `g[17]` | `g[16]` | 固定 `0.98` | `g[13]` | `2.0` | $0.50 + 0.495\,\sigma(g) \in (0.50, 0.995)$ |
| **物理开关差异** | 全开启 | `use_trace=False` | `use_momentum=False` | `use_adapt=False, use_dgate=False` | `readout_only=True` | — | 所有内部 `W_init[M<-I] ≡ 0` |

两支 `engine="v1"` 对照靶子直接复用 [minimal-graph-v1-subtraction.md](minimal-graph-v1-subtraction.md) §4.3 定义的 `ReadoutOnly_12`（12 维，`W_init[IS,II,IM,MI]` 保留、仅 `lr_MI` 可塑、含 `w_a, w_c` 门控与 `ema`、`T=0.05`）与 `NoRec_8_diag`（8 维，无任何 `I<-I / I<-M` 与 `W_init[M<-I]`）。

---

## 5. 核心实测结果、消融控制与诚实边界

以下所有数据均直接取自并程序化核验自 [minimal_v2_benchmark_20seed.json](../../evidence/minimal-graph-v2/minimal_v2_benchmark_20seed.json)。

### 5.1 预检等价性与硬件门禁

- **环境流一致性（`stream_parity`）**：在 `mirror_a` 与 `mirror_b` 的 `dev/eval` 分集及 `+0.00 / -0.05` 偏移下，`obs_diff = 0.0`、`rew_diff = 0.0`、`commit_mismatches = 0`、`hit_mismatches = 0`。
- **双端排列精确等变（`arms_dual_perm` 与 `dual_perm_trained`）**：全 7 个实验臂在训练前预检以及训练收敛后的留出轨迹中均实现 **`max_diff == 0.0`**、**`act_mismatches == 0`**。
- **训练吞吐**：在 `B = 330` 并发下，`mirror_a (T=2160)` `2.0089 s/gen`（单世界总耗墙钟 `2217.61 s`），`mirror_b (T=1800)` `2.0438 s/gen`。

### 5.2 Mirror A（`TemporalXORDistractorWorld`, `T=2160`）实测全表

| 实验臂 (`dim`) | `overall_return` [95% Boot CI] ↑ | `commit_acc` [95% Boot CI] ↑ | `era0_late_acc` | `era1_late_acc` | `post_switch_acc` | `revisit_first4_acc` | 分种子 `commit_acc` (`s0, s1, s2`) | `N32 -> N128` (`commit_acc`) |
|---|---|---|---|---|---|---|---|---|
| `V2_NoAdapt_16` (`16`) | **`+0.0425 [+0.0369, +0.0480]`** | **`0.5957 [0.5832, 0.6081]`** | `0.6500` | `0.7075` | **`0.6293`** | `0.2375` | `0.4788, 0.6435, 0.6647` | `0.5495 -> 0.6211` |
| `V2_Full_18` (`18`) | `+0.0381 [+0.0326, +0.0437]` | `0.5858 [0.5735, 0.5985]` | **`0.6593`** | **`0.7201`** | `0.6124` | `0.2344` | `0.6331, 0.4601, 0.6643` | `0.5621 -> 0.6058` |
| `V2_NoTrace_18` (`18`) | `+0.0152 [+0.0110, +0.0197]` | `0.5342 [0.5248, 0.5444]` | `0.5919` | `0.6233` | `0.5421` | `0.2271` | `0.4731, 0.4675, 0.6621` | `0.5158 -> 0.5520` |
| `V2_ReadoutOnly_14` (`14`) | `+0.0029 [-0.0016, +0.0075]` | `0.5065 [0.4964, 0.5168]` | `0.5690` | `0.5491` | `0.5051` | `0.2552` | `0.5140, 0.5339, 0.4717` | `0.4993 -> 0.5163` |
| `ReadoutOnly_12` (`12`) | `-0.0056 [-0.0109, -0.0004]` | `0.4874 [0.4755, 0.4990]` | `0.5762` | `0.5313` | `0.4792` | **`0.2677`** | `0.4867, 0.5017, 0.4740` | `0.4783 -> 0.4916` |
| `NoRec_8_diag` (`8`) | `-0.0107 [-0.0141, -0.0067]` | `0.4759 [0.4682, 0.4848]` | `0.5236` | `0.5151` | `0.4708` | `0.2604` | `0.4773, 0.4769, 0.4736` | `0.4755 -> 0.4761` |
| `V2_RMSOnly_17` (`17`) | **`-0.0176 [-0.0228, -0.0123]`** | **`0.4604 [0.4487, 0.4722]`** | `0.4995` | `0.4953` | `0.4507` | `0.2177` | `0.4639, 0.4642, 0.4531` | `0.4572 -> 0.4573` |

- **配对统计检验（$2^{20}$ 置换 + Holm 校正）与核心发现**：
  - `V2_Full_18` 显著碾压三大固定内部基线：相对 `NoRec_8_diag`（`ov +0.04879`, `acc +0.10986`, $d_z=+3.42$, **`p_holm = 1.8e-5`**）、相对 `ReadoutOnly_12`（`ov +0.04368`, `acc +0.09836`, $d_z=+4.55$, **`p_holm = 1.8e-5`**）、相对 `V2_ReadoutOnly_14`（`ov +0.03521`, `acc +0.07930`, $d_z=+3.37$, **`p_holm = 1.8e-5`**）。
  - 证实前向解析迹 $E_{uv}$ 在跨等幅干扰时序分配上的关键价值：`V2_Full_18` 显著领先无迹组 `V2_NoTrace_18`（`ov +0.02290`, `acc +0.05157`, $d_z=+2.69$, **`p_holm = 1.8e-5`**；后者 `wd_is_rms = 4.54` 远低于 `V2_Full_18` 的 `23.87`）。
  - **负结果与反超项（必须正面报告）**：
    1. **双极分化与种子方差**：`V2_NoAdapt_16` 在均值上微幅领先 `V2_Full_18`（`0.5957 vs 0.5858`，差值 `-0.00439`, `p_holm = 0.1497` 统计打平），根本原因在于 `60` 代单中心对角 SNES 在高维时序谷底极易卡在局部停滞区——`V2_Full_18 seed=1` 停滞于 `0.4601`、`V2_NoAdapt_16 seed=0` 停于 `0.4788`、`V2_NoTrace_18` 更是仅 `1/3` 种子跃升（`0.6621` vs `0.4731, 0.4675`）；
    2. **`V2_RMSOnly_17` 彻底失利**：去掉一阶动量 `beta_1` 仅留二阶 `RMS` 后，全部 `3/3` 种子坍缩到 `0.4604`，显著劣于 `V2_ReadoutOnly_14`（`ov -0.02048`, $d_z=-1.38$, `p_holm = 0.00015`）乃至劣于 `NoRec_8_diag`（`ov -0.00690`, $d_z=-0.67$, `p_holm = 0.01529`）。

### 5.3 Mirror B（`SubspaceDriftWorld`, `T=1800`）实测全表

| 实验臂 (`dim`) | `overall_return` [95% Boot CI] ↑ | `commit_acc` [95% Boot CI] ↑ | `e0 / e1` | `post_switch_acc` | `rev4` | `SNR` (`era0` / `era1`) | `wd_is_rms` | `N32 -> N128` (`commit_acc`) |
|---|---|---|---|---|---|---|---|---|
| **`V2_Full_18`** (`18`) | **`+0.6335 [+0.6251, +0.6416]`** | **`0.8167 [0.8126, 0.8208]`** | `0.9884 / 0.9913` | **`0.8276`** | `0.2833` | `2.104× / 1.742×` | `13.115` | `0.8040 -> 0.8242` |
| `V2_NoTrace_18` (`18`) | `+0.6307 [+0.6223, +0.6388]` | `0.8154 [0.8112, 0.8194]` | **`0.9945 / 0.9939`** | `0.8250` | `0.2812` | `2.207× / 1.855×` | `12.699` | `0.7985 -> 0.8210` |
| `V2_RMSOnly_17` (`17`) | `+0.5453 [+0.5356, +0.5546]` | `0.7727 [0.7678, 0.7773]` | `0.9735 / 0.9676` | `0.7815` | **`0.2885`** | `2.264× / 1.836×` | **`14.200`** | `0.7454 -> 0.7866` |
| `V2_NoAdapt_16` (`16`) | `+0.5118 [+0.5023, +0.5210]` | `0.7559 [0.7512, 0.7605]` | `0.9062 / 0.9769` | `0.7965` | `0.2854` | **`2.925× / 1.872×`** | `11.106` | `0.7413 -> 0.7631` |
| `V2_ReadoutOnly_14` (`14`) | `+0.0083 [+0.0004, +0.0165]` | `0.5041 [0.5002, 0.5082]` | `0.5293 / 0.5274` | `0.5028` | `0.2687` | `1.002× / 0.997×` | `0.000` | `0.4949 -> 0.5064` |
| `ReadoutOnly_12` (`12`) | `-0.0415 [-0.0529, -0.0280]` | `0.4793 [0.4735, 0.4860]` | `0.4925 / 0.4978` | `0.4783` | `0.2365` | `0.996× / 0.994×` | `0.000` | `0.4789 -> 0.4800` |
| `NoRec_8_diag` (`8`) | `-0.1323 [-0.1393, -0.1254]` | `0.4338 [0.4303, 0.4373]` | `0.4949 / 0.4803` | `0.4311` | `0.2406` | `0.996× / 0.994×` | `0.000` | `0.4146 -> 0.4406` |

- **配对统计结论与内部结构涌现**：
  - `V2_Full_18` 压倒全部固定内部靶子：vs `NoRec_8_diag`（`ov +0.76581`, `acc +0.38291`, $d_z=+26.15$, `p_holm=1.8e-5`）、vs `ReadoutOnly_12`（`acc +0.33750`, $d_z=+21.14$, `p_holm=1.8e-5`）、vs `V2_ReadoutOnly_14`（`acc +0.31260`, $d_z=+22.52$, `p_holm=1.8e-5`）。
  - 自适应二阶矩在 `14/16` 白噪海下发挥决定性作用：`V2_Full_18` 显著优于无自适应 `V2_NoAdapt_16`（`acc +0.06084`, $d_z=+3.81$, **`p_holm = 1.8e-5`**）与 `V2_RMSOnly_17`（`acc +0.04408`, $d_z=+7.16$, **`p_holm = 1.8e-5`**，后者 `seed=1` 落到 `0.6924`）。由于 `mirror_b` 不需要跨拍延迟整合，`V2_NoTrace_18` 与 `V2_Full_18` 无差异（`ov +0.00274`, `p_holm=0.3891`）。
  - 全部 4 个内部可塑组 `wd_is_rms` 升至 `11.11–14.20`（权重饱和比例 `wd_sat_frac ≤ 0.0001`），且真实子空间信噪比从 `ReadoutOnly` 系列的 `0.996×–1.002×` 清晰跃升至 `1.74×–2.93×`。

### 5.4 因果控制全检与两大遗留拐杖/漏洞审计

| 因果干预对照组 | `mirror_a` (`V2_Full_18` vs 靶子 `commit_acc`) | `mirror_b` (`V2_Full_18` vs 靶子 `commit_acc`) | 机制审判定性 |
|---|---|---|---|
| `no_plasticity` | 全臂严格退化为 `0.2485–0.2495`（`Full_18` $\Delta_{\text{ret}}=+0.1494$, `p=2e-6`） | 全臂退化为 `0.2496–0.2533`（`Full_18` $\Delta_{\text{ret}}=+1.1343$, `p=2e-6`） | 通过：零出生规则记忆泄漏 |
| `shuffled_reward` | 全臂崩塌至 `0.2429–0.2566`（`Full_18` $\Delta_{\text{ret}}=+0.1499$, `p=2e-6`） | 全臂崩塌至 `0.2465–0.2568`（`Full_18` $\Delta_{\text{ret}}=+1.1342$, `p=2e-6`） | 通过：严格依赖因果奖惩 |
| `zero_h_wait`（仅 `mirror_a`） | `V2_Full_18` 跌至 `0.4389`（$\Delta=+0.0653$）；`NoRec_8_diag` 无跌 `0.4747`（`p=0.534`） | 未跑（`mirror_b` 无等待期） | 证实 `V2` 延迟期靠隐藏态跨分心保记忆 |
| `tax_neg005`（常量 `-0.05`） | `V2_Full_18 = 0.5877`（`ov -0.0111`, 税后差 `+0.0008, p=0.562`） | `V2_Full_18 = 0.8150`（`ov +0.5801`, 税后差 `-0.0034, p=0.300`） | 通过：`Q-TD` 对常量税偏移完全不变 |
| `lesion_25pct` | `V2_Full_18 = 0.5812`（`ov 0.0361`, $\Delta=-0.0020, p=0.194$） | `V2_Full_18 = 0.8091`（`ov 0.6181`, $\Delta=-0.0154, p=0.0017$） | 稳健：25% 细胞敲除未崩塌 |
| **`omit_sensory`（漏洞审计）** | **`V2_Full_18 = 0.4344`**、`RMSOnly = 0.4569`、`RO12 = 0.3074`、`NoRec8 = 0.2495` | **`V2_Full_18 = 0.4849`**、`RMSOnly = 0.4860`、`RO14 = 0.4884`、`NoRec8 = 0.2496` | **重大红旗：揭露 `2/4` 非满秩动作消除漏洞** |

结合实测数据，本轮诚实锁定**三处根本局限**，直接催生了下一轮无权重转置空间探测（[spatial-route-b-blueprint.md](spatial-route-b-blueprint.md)）与 4 动作严格平衡试金石（[readout-free-tissue.md](readout-free-tissue.md)）：
1. **`omit_sensory` 2/4 动作盲猜漏洞**：由于 `mirror_a` 与 `mirror_b` 在单个时代内仅使用 4 个可用动作中的 2 个，可塑读出层可在闭眼（`x_t ≡ 0`）情况下仅靠 `b_init / h` 非零稳态排除掉两个从未获正奖的动作，而在剩下 2 选 1 中稳定获得 `0.43–0.49` 虚高准确率（而无 `W_d` 基线的 `NoRec_8_diag` 严守 `0.2495`）；
2. **依赖 1 跳对称转置 $W_{MI}^T$**：内部信用 $m_i$ 显式使用了前向读出权重的准确转置 $W_d[M \leftarrow I]^T$，违背了“无权重转置、纯本地前向局部自修改”的终极约束；
3. **遗忘保护仍未打穿（`rev4 ~ 0.23–0.29`）**：全部 7 臂在回访老规则 `r0` 的前 4 次试次上仅徘徊随机线左右，说明极高的后期正确率（`e1 = 0.9913`）本质仍源于快速覆盖重写而非低遗忘记忆固化。

---

## 6. 完整可复现命令与验证门禁

1. **世界等价性与 Ridge Oracle 天花板标定**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.litmus_worlds --calibrate-oracles
   ```
2. **V2 纯 FP32 NVRTC 内核自检（含 $\mu$P 缩放与排列等变）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_kernel --verify --device cuda
   ```
3. **7 臂基准预检门禁（检查 `stream_parity`、`arms_dual_perm` 与 `B=330` 吞吐）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_benchmark --verify
   ```
4. **双世界 7 臂 × 3 种子 × 20 盲测完整复现（RTX 4060 Ti FP32，~`4601 s`）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_benchmark --world both --seeds 0,1,2 --gens 60 --init-pop 128 --pop-pairs 16 --birth-reps 2 --eval-reps 4 --neurons 64 --no-resume --out data/minimal-graph-v2/minimal_v2_benchmark_20seed.json --ckpt data/minimal-graph-v2/minimal_v2_benchmark_ckpt.pt
   ```
5. **文档相对路径与链接核验**：
   ```powershell
   .\.venv\Scripts\python.exe -B scripts/check_docs.py
   ```
