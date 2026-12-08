# 去生物化极简有向图消融、参数压缩与 NoRec_8_diag 底牌对照（minimal-graph-v1 / 2026-12-03）

## 1. 实验定位、研究问题与源码/证据映射

`minimal-graph-v1`（`2026-12-03`）是整个极简演化有向图主线的奠基性“去生物化减法与底线测谎”系列实验。在早期 [design.md](../../design.md) 记录的生物拟真 `v3` 四方程 RC 模型仍包含近 280 维生理拟合参数的背景下，本系列实验直接脱离生物拟真惯性，在纯 FP32（关闭 TF32）完全无反向传播、无回放、无任务边界提示的连续生命流中回答三个核心科学问题：

1. **机制承重墙剥离（Study 1，10 臂逐项减法消融）**：从保留最简生物无关机制的 21 维原型 `Full_21` 出发，每次只剔除单一机制（感官门控、资格迹矩阵 `E`、慢去直流 `h_ema`、可学温度 `T`、突触自价值 `V_t`、双层权重分离 `W_eff = W_init + W_d`、以及 1D 细胞异质坐标 `z_i`），哪些是维持在场学习的真正承重墙，哪些反而是拖慢收敛或损害成绩的负冗余？
2. **极简接口压缩与可塑性必要性检验（Study 2，6 臂 × 5 种子）**：移除 Study 1 证伪的冗余成分（`z_i` 与 `E`）后，直接采用 4 个显式有向投射区块（`I<-S`、`I<-I`、`I<-M`、`M<-I`）构建 `16` 维与 `15` 维压缩模型（`Compact_16` / `Compact_15_fixT`），还能否进一步压缩成全图共享一对 `(init_std, lr)` 的 `Ultra_9_shared`？更重要的是，如果把全部内部三块可塑性清零（`ReadoutOnly_12`），全图内部自修改是否真正发挥了不可替代的作用？
3. **无循环底牌对决与 OOD 三联边界测绘（Study 3，`NoRec_8_diag` vs `ReadoutOnly_12` vs `Compact_15_fixT`）**：物理切除所有 `I<-I` 内部循环与 `I<-M` 动作回馈且置零出生读出权 `W_init[M<-I] = 0`，将模型压缩为严格无循环的 `8` 参“感官投影 + 门控自保持锁存 + 线性 TD(0)”底牌 `NoRec_8_diag`，在主基准、OOD 跨尺度世界（`MultiScaleCausalWorld`）、$4\times$ 长寿命（$T=3060$）以及 `N=32..128` 零样本扩容上正面检验：现有极简底盘与旧基准是否真正用上了“稀疏有向循环图”与“内部突触可塑性”？

### 源码与冻结证据映射表

| 模块类别 | 仓库相对路径 | 核心职责与锁定的实证资产 |
|---|---|---|
| 纯 FP32 NVRTC 步进与世界核 | [minimal_cuda_kernel.py](../../../experiments/genomic_agent/minimal_cuda_kernel.py) | `MAX_P=32, MAX_N=128, MAX_A=16` 单拍全融合内核 `minimal_step_fused_kernel`（含双端排列等变 `sorted_sum`）与世界步进核 `mixed_revisit_world_step_kernel` |
| Study 1 主脚本 | [minimal_ablation_study.py](../../../experiments/genomic_agent/minimal_ablation_study.py) | 10 臂逐项减法消融（`Full_21` 至 `Ctrl_random`）、3 种子 × 140 代（注：代码 `DEFAULT_EVO_GENS=120`，实际证据运行传 `--evo-gens 140`）、20 世界盲测、6 项因果控制 |
| Study 2 主脚本 | [minimal_compact_study.py](../../../experiments/genomic_agent/minimal_compact_study.py) | 6 臂压缩研究（`Combo_homo_noE_20`, `Compact_16`, `Compact_15_fixT`, `Compact_14_noDec`, `ReadoutOnly_12`, `Ultra_9_shared`）、5 种子 × 140 代、9 项活体控制 |
| Study 3 主脚本 | [minimal_floor_study.py](../../../experiments/genomic_agent/minimal_floor_study.py) | `NoRec_8_diag`（8 参无循环）对决 `ReadoutOnly_12` 与 `Compact_15_fixT`，含 Exp 1 主基准 + OOD 三联（Exp 2 跨尺度、4× 长寿命 $T=3060$、$N=32..128$ 缩放）+ 9 项控制 |
| 任务世界与基础定义 | [world.py](../../../experiments/genomic_agent/world.py)、[v3_organism.py](../../../experiments/genomic_agent/v3_organism.py)、[multi_scale_world.py](../../../experiments/genomic_agent/multi_scale_world.py) | 32 条组合因果规则（16/16 奇偶切分）、`DEV_WORLD_SEEDS=(5101..5105)`、`EVAL_WORLD_SEEDS=(5201..5220)`、`MixedHorizonRevisitWorld`（$T=765$）、`MultiScaleCausalWorld`（$T=840$） |
| CPU/CUDA 单元测试 | [test_minimal_graph.py](../../../experiments/genomic_agent/tests/test_minimal_graph.py) | 5 项离线与等价性测试：结构零泄漏、双端排列 `0.0`、脑死亡/代谢税/25% 敲除不变量、NVRTC vs PyTorch 等价性、零禁用词与 JSON 有限性 |
| 冻结证据包与索引 | [minimal-graph-v1/README.md](../../evidence/minimal-graph-v1/README.md)、[minimal_subtraction_study_20seed.json](../../evidence/minimal-graph-v1/minimal_subtraction_study_20seed.json)、[minimal_compact_study_20seed.json](../../evidence/minimal-graph-v1/minimal_compact_study_20seed.json)、[minimal_floor_study_20seed.json](../../evidence/minimal-graph-v1/minimal_floor_study_20seed.json) | 3 份冻结实测 JSON（总计 30+30+5=65 次完整演化训练产物、每臂 `n=20 × 4=80` 成年生命周期盲测及全部统计检验）；设计背景与术语见 [design.md](../../design.md) 与 [graph-parameter-terms.md](../../graph-parameter-terms.md) |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 组合因果规则空间与严格训练/留出隔离

基于 [world.py](../../../experiments/genomic_agent/world.py)，连续流环境的规则由四元组 $r = (s_{\text{swap}}, p_{\text{swap}}, \text{rot}, \text{sgn}) \in \{0,1\} \times \{0,1\} \times \{0,1,2,3\} \times \{+1,-1\}$ 参数化，共 $2 \times 2 \times 4 \times 2 = 32$ 条独立因果规则。按奇偶校验和严格二分为互不相交的两半：

- **开发规则集 `DEV_NOVEL_RULES`（16 条）**：$(s_{\text{swap}} + p_{\text{swap}} + \text{rot} + \mathbb{I}[\text{sgn}=-1]) \equiv 0 \pmod 2$，仅允许在 `DEV_WORLD_SEEDS = (5101, 5102, 5103, 5104, 5105)` 上使用。
- **盲测未见规则集 `EVAL_UNSEEN_RULES`（16 条）**：校验和 $\equiv 1 \pmod 2$，专供 `EVAL_WORLD_SEEDS = (5201, ..., 5220)` 的留出评测（每个时代的真实规则均以世界种子独立生成，且为智能体赋予互不相同的出生端口置换 `port_perm` 与动作置换 `action_perm`，防止记忆物理端口下标）。

### 2.2 `MixedHorizonRevisitWorld` 连续无重置试次动力学

主实验（Study 1/2/3 的 Exp 1）运行于 [v3_organism.py](../../../experiments/genomic_agent/v3_organism.py) 定义的 6 时代连续生命流 `MixedHorizonRevisitWorld`（`PORT_DIM=12`, `ACTION_DIM=5`, `CANONICAL_PROBE_ACTION=4`）。单个成年生命周期共 $T = 765$ 拍，划分为 6 个隐式时代（无任何时代边界或重置信号暴露给智能体）：

- **时代序列与长度**：`era_lengths = (180, 150, 95, 150, 95, 95)`，规则序列由 `_sample_six_era_rules` 生成为 $(r_0, r_1, r_0, r_2, r_1, r_0)$——其中 $r_0$ 来自 `DEV_NOVEL_RULES`，$r_1$ 为新颖/未见规则，$r_2$ 为与 $r_1$ 极性相反（`r2[3] == -r1[3]`）的对抗规则，随后连续回访 $r_1$ 与 $r_0$ 检验旧技能保持。
- **试次阶段机与观察向量 $x_t \in \mathbb{R}^{12}$**：每个试次以概率 `ambiguous_prob = 0.45` 隐藏极性，并以均匀概率从 `delay_choices = (0, 1, 2, 4)` 抽取延迟等待拍数 $d$：
  1. `PHASE_CUE`：经典通道 `0:4` 呈现二值刺激向量（`s=0 -> [1,1,0,0]`，`s=1 -> [0,0,1,1]`）；若试次模糊且未探测，通道 `4:6` 置为模糊均态 `[0.5, 0.5]`，否则给出极性 one-hot；通道 `10` 给出 `1.0`，若 $d=0$ 则通道 `11` 同时置为 `1.0` 表示开放即时提交。若智能体选 `CANONICAL_PROBE_ACTION=4`，获得 `probe_reward = -0.045` 并物理跃迁至 `PHASE_ECHO`；若非零延迟且未探测，直接进入 `PHASE_WAIT`（倒计时 $d$ 拍）。
  2. `PHASE_ECHO`（探测回声）：通道 `0:4` 仍呈刺激，通道 `4:6` 揭示真实极性，通道 `6:10` 在位置 $\text{echo\_idx} = (2(s \oplus s_{\text{swap}}) + (p \oplus p_{\text{swap}}) + \text{rot}) \bmod 4$ 处输出物理符号 $\text{sgn} \in \{+1,-1\}$；通道 `(10, 11)` 取 `(0.7, 0.7)`（当 $d=0$ 时通道 `11` 仍为 `1.0`）。若 $d=0$ 直接在该拍提交结算，否则进入 `PHASE_WAIT`。
  3. `PHASE_WAIT`（黑窗干扰）：隐藏全部刺激、极性与回声，连续 $d$ 拍输出高斯白噪干扰 `distractor_std = 0.03`（仅通道 `10:12` 固定置零）；默认 `premature_wait_penalty = 0.0`。
  4. `PHASE_READY`（提交窗口）：黑窗结束后开放提交决策，目标合法动作 `target_commit = (echo_idx + (0 if sgn > 0 else 2)) % 4`；提交正确奖 `hit_reward = +1.0`，模糊未探测盲猜错扣 `blind_miss_penalty = -1.25`，清晰或已探测错答扣 `clear_miss_penalty = -0.80`，在 `READY` 仍拖延按 Probe 则重罚 `stall_ready_penalty = -1.45`。非等待态观察附加 `noise_std = 0.025` 高斯噪声，随后经世界私有 `port_perm` 重排输出。

### 2.3 OOD 扩展世界与演化/盲测隔离协议

- **OOD Exp 2（`MultiScaleCausalWorld`）**：见 [multi_scale_world.py](../../../experiments/genomic_agent/multi_scale_world.py)，5 时代 `(r0, r1, r2, r0, r1)`，长度 `(220, 190, 190, 120, 120)`（总长 $T=840$），`probe_reward = -0.04`，Study 3 专门以更长混合延迟配置 `delay_choices=(1, 2, 4)` 构造零样本迁移基准。
- **OOD 4× 长寿命（`T = 3060`）**：将 `MixedHorizonRevisitConfig` 时代长度整体放大 $4\times$ 为 `LONG4X_ERA_LENGTHS = (720, 600, 380, 600, 380, 380)`，后半程统计起点 `LONG4X_LATE_START = 1700`（恰好对应 Era 3..5 起始），权重截断饱和阈值定义为 `WD_SAT_THRESHOLD = 2.99`。
- **演化优化与盲测口径**：所有演化搜索仅暴露于 5 个 `DEV_WORLD_SEEDS`，采用单目标标量 `overall_return` 适应度：先对 `init_pop = 256` 随机候选（围绕中性初值中心加 $\sigma=0.90$ 高斯扰动）评估 `birth_reps = 2`，取最优者为初始中心；再运行 `evo_gens = 140` 代对偶秩效用 Adam-SNES（`pop_pairs = 16`，每代 33 个候选 $\times 2 \times 5 = B = 330$ 生命流，噪声尺度线性退火 $\sigma: 0.35 \to 0.04$，Adam 学习率线性退火 $\text{lr}: 0.14 \to 0.03$，含 `1e-4 * center` 权重衰退）；演化完毕仅在 `DEV` 上对 `("init_best", "evo_mid", "evo_best", "evo_center")` 选出 4 出生重复冠军；锁定基因组并在 `torch.no_grad()` 下在 `n = 20` 个 `EVAL_WORLD_SEEDS` $\times 4$ `birth_reps`（共 80 条独立生命流）完成盲测，采用 $2^{20}$ 精确配对置换检验、Holm-Bonferroni（主指标）及 BH-FDR（次指标）检验与 10,000 次自助 CI95。

---

## 3. 完整数学公式体系（严格对照源码核验）

全图将顶点数统一编排为 $V = P + N + A$（感官 $S=[0, P)$、内部 $I=[P, P+N)$、动作 $M=[P+N, P+N+A)$，本系列默认 $P=12, N=64, A=5, V=81$）。以下全部方程均严格逐行对照 [minimal_cuda_kernel.py](../../../experiments/genomic_agent/minimal_cuda_kernel.py)、[minimal_ablation_study.py](../../../experiments/genomic_agent/minimal_ablation_study.py) 与 [minimal_compact_study.py](../../../experiments/genomic_agent/minimal_compact_study.py) 源码核验，所有浮点归约对 $S$ 与 $M$ 均使用块内插入排序求和 $\operatorname{sorted\_sum}(\cdot)$ 以保证 FP32 精确排列等变。

### 3.1 拓扑掩码、双线性发育场与 $\mu$P 出生归一化

所有研究均维持 `I<-S`、`I<-M`、`M<-I` 满连（`NoRec_8_diag` 特例彻底置零 `I<-I`、`I<-M` 与 `W_init[M<-I]`），而去自环的内部循环 `I<-I` 按稀疏概率 $p_{\text{conn}} \in (0.05, 0.95)$ 伯努利采样：

$$
A^{\text{valid}}_{uv} = \begin{cases} 1, & (u,v)\in (I\times S)\cup(I\times M)\cup(M\times I) \text{（且不在 } \texttt{NoRec\_8\_diag}\text{ 切除域）} \\ \mathbb{I}[U_{uv} < 0.05 + 0.90\,\sigma(\text{raw\_p}_{uv})]\cdot (1 - \delta_{uv}), & u,v \in I \\ 0, & \text{否则} \end{cases}
$$

在 Study 1 中，连接概率、初值方差指数与学习率指数由 1D 细胞异质坐标 $z_u, z_v \in \mathbb{R}$（感官与动作端分别为 $z_S = 2\tanh(g_0), z_M = 2\tanh(g_1)$，内部节点 $z_i \sim \mathcal{N}(0, 1)$；`Sub_homo21` 将 $z_i$ 压平为全脑均值）通过四项双线性场生成；而在 Study 2 的 `block4` 模式中直接按 4 个功能块独立解码：

$$
\phi_{\text{bi}}(c; z_u, z_v) = c_0 + c_1 z_u + c_2 z_v + c_3 (z_u z_v), \qquad d_{\text{exp}}[blk] = \begin{cases} P, & blk = I \leftarrow S \\ \max\!\big(1, \sum_{j \in I} p_{\text{conn},ij}\big), & blk = I \leftarrow I \\ A, & blk = I \leftarrow M \\ N, & blk = M \leftarrow I \end{cases}
$$

$$
W_{\text{eff}, uv} = W_{\text{init}, uv} + W_{d, uv}, \qquad W_{\text{init}, uv} = \frac{g^W_{uv}\, A^{\text{valid}}_{uv} \cdot 2.80\,\sigma(\text{raw\_init}_{uv})}{\sqrt{d_{\text{exp}, uv}}}, \qquad \eta_{uv} = \frac{20.0\,\tanh(0.30\,\text{raw\_lr}_{uv})}{d_{\text{exp}, uv}}\, A^{\text{valid}}_{uv}
$$

其中 $g^W_{uv} \sim \mathcal{N}(0,1)$；`Sub_single_W21` 特例将 $W_{\text{init}}$ 置零并将初始值直接装入可塑权重 $W_d$（且硬限幅 $w_{\text{cap}}$ 由双层模式的 `3.0` 放宽至 `4.0`）。值得注意的是，期望扇入 $d_{\text{exp}}$ 在出生即被固化，25% 神经元敲除或跨体量缩放至 $N \in \{32,48,64,96,128\}$ 时不作自适应重算，以防止成年后参数漂移。

### 3.2 前向积分、感官幅度门控与慢去直流高通

在每个离散时间步 $t$ 开始时（Step 2），内核同步读入 $x_t$、上拍处理后的有效隐态 $\tilde{h}_{t-1}$ 与上拍离散行动 one-hot $a_{t-1}$，计算各内部节点 $i \in I$ 的感官驱动与总净膜电位：

$$
s_i = \operatorname{sorted\_sum}_{p \in S}\!\big(W_{\text{eff}}[i, p]\, x_{t, p}\big), \qquad u_i = s_i + \sum_{j \in I} W_{\text{eff}}[i, j]\, \tilde{h}_{t-1, j} + \operatorname{sorted\_sum}_{m \in M}\!\big(W_{\text{eff}}[i, m]\, a_{t-1, m}\big)
$$

随后由感官驱动幅值 $|s_i|$ 调制局部更新门控 $\alpha_i$ 并积分，在损伤掩码 $\text{lm}_i \in \{0, 1\}$ 约束下更新细胞状态 $h_{t,i}$，再通过 `ema` 慢滑动基线实施局部高通去直流：

$$
\alpha_i = \sigma\!\big((w_{a0} + w_{a1} z_i) + (w_{c0} + w_{c1} z_i)|s_i|\big), \qquad h_{t,i} = \big((1 - \alpha_i) h_{t-1,i} + \alpha_i \tanh(u_i)\big) \cdot \text{lm}_i
$$

$$
\bar{h}_{t,i} = (1 - \alpha_{\text{ema}}) \bar{h}_{t-1,i} + \alpha_{\text{ema}} h_{t,i}, \qquad \tilde{h}_{t,i} = \begin{cases} (h_{t,i} - \bar{h}_{t,i}) \cdot \text{lm}_i, & \texttt{use\_ema} = \text{True} \\ h_{t,i}, & \texttt{use\_ema} = \text{False} \end{cases}
$$

### 3.3 零参数纯突触自价值与在线 TD(0)

当 $t > 0$ 且可塑性开启时（Step 3），内核在更新权重**之前**读取当前刚更新的 $\tilde{h}_t$ 与当前旧权重计算纯突触自价值 $V_t^{\text{pre}}$（完全不外挂独立价值头参数；`Sub_v0_only21` 将 $V_{\text{rel}}^{\text{pre}}$ 强制置零），与上拍末缓存的 $V_{t-1}$ 构成严格因果 TD 误差 $\delta_t$ 并更新标量全局奖励均值基线 $v_0$：

$$
Q^{\text{pre}}_{t, m} = \sum_{i \in I} W_{\text{eff}}[m, i]\,\tilde{h}_{t,i}, \qquad \pi^{\text{pre}}_{t,m} = \frac{\exp(Q^{\text{pre}}_{t,m} / T)}{\operatorname{sorted\_sum}_{k \in M}\exp(Q^{\text{pre}}_{t,k} / T)}, \qquad V^{\text{pre}}_{\text{rel}, t} = \operatorname{sorted\_sum}_{m \in M}\!\Big(\pi^{\text{pre}}_{t,m} \cdot 2\tanh(0.5\, Q^{\text{pre}}_{t,m})\Big)
$$

$$
V^{\text{pre}}_t = V^{\text{pre}}_{\text{rel}, t} + v_0, \qquad \delta_t = \operatorname{clip}\!\big(r_{t-1} + \gamma V^{\text{pre}}_t - V_{t-1},\; -3,\; 3\big), \qquad v_0 \leftarrow \operatorname{clip}\!\big(v_0 + v_{\text{lr}} \delta_t,\; -3,\; 3\big)
$$

该构造在内核层面硬保证对恒定奖赏平移（如 `-0.05/tick` 代谢税）的动力学不变性：给定折扣因子 $\gamma$，当全脑失能（`lm_i ≡ 0`）或 $V_{\text{rel}} \equiv 0$ 时，固定点 $v_0^* = r_{\text{const}} / (1 - \gamma)$ 精确吸收常数奖赏偏移（例如 $r_{\text{const}} = -0.05, \gamma = 0.80 \implies v_0^* = -0.25$）。

### 3.4 严格因果 1 步迹 / 凸资格迹与就地重量刷新

在 Step 4 中，所有可塑增量边 $W_{d,uv}$ 按上拍末缓存的严格因果迹 $\text{tr}_{uv}(t-1)$ 执行惊奇调制更新并限幅到 $[-w_{\text{cap}}, w_{\text{cap}}]$（`single_w=False` 时 $w_{\text{cap}} = 3.0$，`True` 时为 $4.0$）：

$$
\text{tr}_{uv}(t-1) = \begin{cases} E_{uv}(t-1), & \texttt{use\_elig} = \text{True} \\ \text{post}_u(t-1)\,\text{pre}_v(t-1), & \texttt{use\_elig} = \text{False} \end{cases}
$$

其中无资格迹模式下的 1 步精确外积严格区分同拍与跨拍延迟：
- `I<-S`：$\tilde{h}_{t-1, i}\, x_{t-1, p}$；
- `I<-I`：$\tilde{h}_{t-1, i}\, \tilde{h}_{t-2, j}$；
- `I<-M`：$\tilde{h}_{t-1, i}\, a_{t-2, m}$；
- `M<-I`：$a_{t-1, m}\, \tilde{h}_{t-1, i}$。

突触原位更新律与拍末（Step 6）若开启 `use_elig` 时的凸资格迹累积方程为：

$$
W_{d, uv} \leftarrow \operatorname{clip}\!\Big(\big(1 - \min(0.99,\; \rho_0 |\tanh(\delta_t)|)\big) W_{d,uv} + \eta_{uv} \tanh(\delta_t)\,\text{tr}_{uv}(t-1),\; -w_{\text{cap}},\; w_{\text{cap}}\Big) \cdot A^{\text{valid}}_{uv}
$$

$$
E_{uv}(t) = \lambda\, E_{uv}(t-1) + (1 - \lambda)\,\big(\text{post}_u(t)\,\text{pre}_v(t)\big), \qquad \text{仅当 } t \text{ 结束、选出动作 } a_t \text{ 后执行}
$$

### 3.5 更新后动作读取与等变 Gumbel-Max 采样

在 Step 5 中，使用刚更新完毕的有效权重 $W^{\text{after}}_{\text{eff}}$ 重新读取动作逻辑并执行带排序求和对数配分的 Gumbel-Max 采样，随后重算更新后价值 $V_t^{\text{after}}$ 存入 $V_{t-1}$ 供下一拍使用：

$$
Q^{\text{after}}_{t, m} = \sum_{i \in I} W^{\text{after}}_{\text{eff}}[m, i]\,\tilde{h}_{t,i}, \qquad \log Z_t = \max_k \frac{Q^{\text{after}}_{t,k}}{T} + \log \operatorname{sorted\_sum}_{m \in M}\!\exp\!\left(\frac{Q^{\text{after}}_{t,m}}{T} - \max_k \frac{Q^{\text{after}}_{t,k}}{T}\right)
$$

$$
a_t = \operatorname{argmax}_{m \in M} \begin{cases} \dfrac{Q^{\text{after}}_{t,m}}{T}, & \text{deterministic} = \text{True} \\ \dfrac{Q^{\text{after}}_{t,m}}{T} - \log Z_t + G_{t, m}, & \text{deterministic} = \text{False} \end{cases}
$$

其中 $G_{t, m} \sim \text{Gumbel}(0, 1)$ 按世界+出生副本预先以 CRN 生成；当且仅当所有神经元失活或 $\tilde{h}_{t} \equiv 0$ 时，$Q^{\text{after}}_{t,m} \equiv 0$，保证零偏置脑死亡安全不变式 `max |logits| == 0.0`。

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 不可遗传固定结构与优化超参数常数

| 常数名 / 代码标识符 | 固定取值 | 来源源码与物理职责 |
|---|---|---|
| `PORT_DIM`, `ACTION_DIM`, `CANONICAL_PROBE_ACTION` | `12`, `5`, `4` | [world.py](../../../experiments/genomic_agent/world.py)：12 个感官端口、5 个动作通道（动作 `4` 为 Probe） |
| `MAX_P`, `MAX_N`, `MAX_A` | `32`, `128`, `16` | [minimal_cuda_kernel.py](../../../experiments/genomic_agent/minimal_cuda_kernel.py)：共享内存编译期上界（CUDA 线程块固定 `128` 线程/个体） |
| `DEFAULT_NEURONS`, `SCALE_NEURONS` | `64`, `(32, 48, 64, 96, 128)` | 训练期固定内部节点数 $N=64$，零样本缩放曲线测试 5 档体量 |
| `w_cap` | `3.0`（`single_w=True` 时 `4.0`） | [minimal_cuda_kernel.py](../../../experiments/genomic_agent/minimal_cuda_kernel.py)：塑料权重 `W_d` 硬截断壁；`WD_SAT_THRESHOLD = 2.99` |
| `NOREC8_FIXED_TEMP` / `Compact_15_fixT.fixed_temp` | `0.05` | 固定动作 softmax 温度 $T = 0.05$（Study 2/3 固定温度组） |
| `LONG4X_ERA_LENGTHS`, `LONG4X_LATE_START` | `(720, 600, 380, 600, 380, 380)`, `1700` | [minimal_floor_study.py](../../../experiments/genomic_agent/minimal_floor_study.py)：$4\times$ 长寿命配置（总长 $T=3060$） |
| `INIT_POP`, `POP_PAIRS`, `BIRTH_REPS`, `EVAL_REPS` | `256`, `16`, `2`, `4` | 训练批 `B = (1 + 2×16) × 2 × 5 = 330` 生命流；盲测 `20 × 4 = 80` 生命流 |
| Adam-SNES 演化调度 | `sigma: 0.90 (Init) -> 0.35..0.04`, `lr: 0.14..0.03` | 对偶秩效用 `ranks / (n_off - 1) - 0.5`，Adam ($\beta_1=0.9, \beta_2=0.999, \varepsilon=10^{-8}$)，`weight_decay = 1e-4 * center`；实际三轮冻结 JSON 均为 `140` 代 |

### 4.2 Study 1 基因编码解码表（`Full_21` 及其 9 项减法变体）

依据 `make_init_center` 与 `decode_genome`（[minimal_ablation_study.py](../../../experiments/genomic_agent/minimal_ablation_study.py) L130–225），`Full_21` 共 `21` 维连续基因；其余臂通过开关布尔量移除相应尾部基因或切换结构开关：

| 基因维 | 符号 | `make_init_center` 初值中心 | 精确解码公式与有效域 | 各消融臂归属 / 特例说明 |
|---|---|---|---|---|
| `0` | `z_S` | `0.0` | $2.0 \tanh(g_0) \in (-2, 2)$ | 感官区域异质性坐标 |
| `1` | `z_M` | `0.0` | $2.0 \tanh(g_1) \in (-2, 2)$ | 动作区域异质性坐标 |
| `2` | `w_a0` | `-1.0` | $g_2 \in \mathbb{R}$ | 门控基准截距（$\alpha_i$ 静态偏置） |
| `3` | `w_a1` | `0.0` | $g_3 \in \mathbb{R}$ | 门控 $z_i$ 异质斜率（`Sub_homo21` 时 $z_i$ 被压平） |
| `4` | `p_conn_0` | `-0.5` | $p_{II} = 0.05 + 0.90\,\sigma(g_4) \in (0.05, 0.95)$ | `I<-I` 内部循环连接概率 |
| `5..8` | `init_std_w[0..3]` | `[-1.0, 0.0, 0.0, 0.0]` | $\text{raw\_init} = \phi_{\text{bi}}(g_{5:9}; z_u, z_v)$，$\text{std} = 2.80\,\sigma(\text{raw\_init}) \in (0, 2.80)$ | 双线性初值方差场 4 系数 `(1, z_u, z_v, z_u z_v)` |
| `9..12` | `lr_w[0..3]` | `[0.0, 0.0, 0.0, 0.0]` | $\text{raw\_lr} = \phi_{\text{bi}}(g_{9:13}; z_u, z_v)$，$\eta_0 = 20.0\,\tanh(0.30\,\text{raw\_lr}) \in (-20, 20)$ | 双线性学习率场 4 系数（严格零中心初始化） |
| `13` | `gamma` | `0.8` | $0.96\,\sigma(g_{13}) \in (0, 0.96)$ | TD(0) 折扣因子 |
| `14` | `v_lr` | `-1.5` | $0.40\,\sigma(g_{14}) \in (0, 0.40)$ | 全局均值基线 `v_0` 学习率 |
| `15` | `rho_0` | `-2.0` | $0.25\,\sigma(g_{15}) \in (0, 0.25)$ | 惊奇依赖遗忘衰减尺度 |
| `16..17` | `w_c0, w_c1` | `[0.5, 0.0]` | $g_{16}, g_{17} \in \mathbb{R}$ | `use_gate=True` 时存在；感官幅值门控 $|s_i|$ 截距与 $z_i$ 斜率（`Sub_no_gate19` 与 `Bare_16` 移除，固定 `0`） |
| `18` | `lam` | `-0.5` | $0.92\,\sigma(g_{\text{idx}}) \in (0, 0.92)$ | `use_elig=True` 时存在；资格迹凸衰减率（`Sub_no_elig20` 与 `Bare_16` 移除，改用 1 步因果迹） |
| `19` | `ema_r` | `-1.5` | $\alpha_{\text{ema}} = 0.25\,\sigma(g_{\text{idx}}) \in (0, 0.25)$ | `use_ema=True` 时存在；慢去直流系数（`Sub_no_ema20` 与 `Bare_16` 移除） |
| `20` | `temp` | `-1.2` | $T = 0.04 + 0.46\,\sigma(g_{\text{idx}}) \in (0.04, 0.50)$ | `use_temp=True` 时存在；策略温度（`Sub_no_temp20` 与 `Bare_16` 移除，固定 `T=1.0`） |

Study 1 其余构造开关：
- `Sub_v0_only21` (`21D`)：保留全 21 维结构，但硬禁用突触自价值 `use_syn_v=False`（$V_t \equiv v_0$）；
- `Sub_single_W21` (`21D`)：保留全 21 维结构，设 `single_w=True`（取消 `W_init` 与 `W_d` 双层隔离，$W_{\text{init}} \equiv 0$ 且初始权重直接可塑衰变，限幅 `4.0`）；
- `Sub_homo21` (`21D`)：设 `collapse_homo=True`，将内部出生异质向量 $z_i$ 压平为其单次均值常数（仅消去细胞间差异）；
- `Bare_16` (`16D`)：同时关闭 `use_gate, use_elig, use_ema, use_temp`（仅留 `0..15` 维）；
- `Ctrl_random` (`16D`)：`trained=False, plastic=False`，直接在中性初始化中心冻结合格无塑性基线。

### 4.3 Study 2 与 Study 3 紧凑基因全表（`20D -> 16D -> 15D -> 14D -> 12D -> 9D -> 8D`）

Study 2 的桥接组 `Combo_homo_noE_20`（`20D`）沿用 Study 1 的 `Sub_no_elig20` + `collapse_homo=True`（除去原第 18 维 `lam`，共 `20` 维）。其余基于 [minimal_compact_study.py](../../../experiments/genomic_agent/minimal_compact_study.py) L123–247 与 [minimal_floor_study.py](../../../experiments/genomic_agent/minimal_floor_study.py) L95–164 的基因排列如下：

| 臂名 (`dim`) | 块参数化方式 | 精确基因下标映射 (`raw_g[0..dim-1]`) 与初值中心 | 与上级的唯一简化差异 / 结构限制 |
|---|---|---|---|
| `Compact_16` (`16D`) | `block4` | `0`: `w_a (-1.0)`；`1`: `w_c (0.5)`；`2`: `p_conn (-0.5)`；`3..6`: `init_std[IS, II, IM, MI]` `(-1,-1,-1,-1)`；`7..10`: `lr_raw[IS, II, IM, MI]` `(0,0,0,0)`；`11`: `gamma (0.8)`；`12`: `v_lr (-1.5)`；`13`: `rho_0 (-2.0)`；`14`: `ema (-1.5)`；`15`: `temp (-1.2)` | 彻底取消 `z_S, z_M, w_a1, w_c1` 与双线性场，直接给 4 区块赋初值尺度 $2.80\sigma(g)$ 与学率 $20\tanh(0.3g)/d_{\text{exp}}$ |
| `Compact_15_fixT` (`15D`) | `block4` | 同 `Compact_16` 的 `0..14` 维（无第 `15` 维 `temp`） | 固定策略温度 $T = 0.05$ |
| `Compact_14_noDec` (`14D`) | `block4` | `0..12` 同 `Compact_15_fixT`；跳过 `rho_0`；`13`: `ema (-1.5)` | 再移除 `rho_0`（强制 $\rho_0 \equiv 0.0$），固定 $T = 0.05$ |
| `ReadoutOnly_12` (`12D`) | `block4` | `0..6` 同 `Compact_15_fixT`（`w_a, w_c, p_conn, init_std[4]`）；`7`: `lr_MI (0.0)`；`8`: `gamma (0.8)`；`9`: `v_lr (-1.5)`；`10`: `rho_0 (-2.0)`；`11`: `ema (-1.5)` | `lr_IS = lr_II = lr_IM ≡ 0.0`（保留 `W_init[IS,II,IM,MI]` 与 `valid[I<-I/I<-M]`），仅允许读出块 `M<-I` 可塑；固定 $T = 0.05$ |
| `Ultra_9_shared` (`9D`) | `shared1` | `0`: `w_a (-1.0)`；`1`: `w_c (0.5)`；`2`: `p_conn (-0.5)`；`3`: `init_std_all (-1.0)`；`4`: `lr_all (0.0)`；`5`: `gamma (0.8)`；`6`: `v_lr (-1.5)`；`7`: `rho_0 (-2.0)`；`8`: `ema (-1.5)` | 强制 `IS/II/IM/MI` 四区块共享单一标量 `init_std_all` 与单一标量 `lr_all`（仍按各自 $d_{\text{exp}}$ 缩放）；固定 $T = 0.05$ |
| `NoRec_8_diag` (`8D`) | `norec8` | `0`: `w_a (-1.0)`；`1`: `w_c (0.5)`；`2`: `init_std_IS (-1.0)` $\to 2.80\sigma(g_2)$；`3`: `lr_raw_MI (0.0)` $\to 20\tanh(0.3g_3)/N$；`4`: `gamma (0.8)`；`5`: `v_lr (-1.5)`；`6`: `rho_0 (-2.0)`；`7`: `ema (-1.5)` | 物理切除全部 `I<-I`、`I<-M` 拓扑（`valid = 0`）且 `W_init[M<-I] ≡ 0`，无任何内部循环和内部可塑性，固定 $T = 0.05$ |

其中所有分支通用的标量解码律为：`gamma = 0.96 * sigmoid(...)`、`v_lr = 0.40 * sigmoid(...)`、`rho_0 = 0.25 * sigmoid(...)`、`ema_alpha = 0.25 * sigmoid(...)`、`p_conn = 0.05 + 0.90 * sigmoid(...)`。

---

## 5. 核心实测结果、消融控制与诚实边界

以下数值全部直接提取并程序化核验自冻结归档文件 [minimal_subtraction_study_20seed.json](../../evidence/minimal-graph-v1/minimal_subtraction_study_20seed.json)、[minimal_compact_study_20seed.json](../../evidence/minimal-graph-v1/minimal_compact_study_20seed.json) 与 [minimal_floor_study_20seed.json](../../evidence/minimal-graph-v1/minimal_floor_study_20seed.json)。

### 5.1 硬件/代数预检门禁（3 轮均 100% 通过）

- **纯 FP32（`allow_tf32=False`）NVRTC vs PyTorch 等价性**：Study 1 前 3 步最大差 `3.58e-7`，25 步最大 `logits = 1.07e-6`、`value = 7.15e-7`、`W_d = 6.91e-6`、`action_mismatches = 0`；Study 2 最大 `W_d` 差 `3.64e-6`；Study 3（含 25% 敲除与 `N=32..128`）前 3 步 `1.19e-7`、25 步 `logits / value <= 2.98e-7`、`W_d <= 4.47e-8`、`action_mismatches = 0`。世界内核 `minimal_nvrtc_world_step` 对参考 `MixedHorizonRevisitWorld` `max_abs_obs_diff = 0.0`、`max_abs_reward_diff = 0.0`、`state_mismatches = 0`。
- **双端感官+动作排列精确等变**：Study 1–3 所有测试臂 `dual_perm_max_diff == 0.0` 且动作不匹配均为 `0`。
- **零泄漏与不变量核验**：`NoRec_8_diag` 的 `valid/W_init/lr/25步W_d` 非活跃内部块严格 `0.0`（读出端 `max |W_d[M<-I]| = 0.307823`）；`ReadoutOnly_12` 内部 `lr_mat` 严格 `0.0`；全死神经元脑死亡对照全过程 `max |logits| = 0.0`；`-0.05/tick` 代谢税下 `v_0` 误差 `1.64e-7`；25% 细胞敲除对幸存突触学习率漂移 `0.0`；Study 3 重载 Study 2 `Compact_15_fixT` seed 0 完整复跑 20 世界差异仅 `4.62e-6`。

### 5.2 Study 1：10 臂逐项减法消融与负冗余反超（3 种子 × 140 代，`n=20 × 4`）

总演化与评测耗时 `1326.45` 秒。10 臂在留出测试集上的主次指标与相对 `Full_21` 的 $2^{20}$ 精确配对检验结果如下：

| 实验臂 (`dim`) | `overall_return` [95% Boot CI] ↑ | `era0_late_acc` | `delay_commit_acc` | `revisit_first4_acc` | `probe_efficiency` | `novel_steps` ↓ | vs `Full_21` $\Delta$ (`dz`, `p_holm`) |
|---|---|---|---|---|---|---|---|
| `Sub_homo21` (`21`) | **`-0.0658 [-0.0761, -0.0549]`** | **`0.4967`** | **`0.3792`** | `0.3056` | **`+0.1414`** | **`139.51`** | **`+0.03196`** (`+2.58`, `1.6e-5`) — **显著反超** |
| `Sub_no_elig20` (`20`) | **`-0.0768 [-0.0869, -0.0658]`** | `0.4818` | `0.3581` | `0.3465` | `+0.1242` | `143.35` | **`+0.02094`** (`+1.83`, `1.6e-5`) — **显著反超** |
| `Sub_v0_only21` (`21`) | `-0.0919 [-0.1035, -0.0794]` | `0.4657` | `0.3416` | **`0.3646`** | **`+0.0415`** | `143.68` | `+0.00590` (`+0.44`, `0.0552`) — **探测崩塌** |
| `Full_21` (`21`) | `-0.0978 [-0.1055, -0.0899]` | `0.3976` | `0.3246` | `0.2927` | `+0.0946` | `144.18` | 基准（受 `E` 与 `z_i` 拖慢收敛） |
| `Sub_single_W21` (`21`) | `-0.1087 [-0.1158, -0.1007]` | `0.3552` | `0.3031` | `0.3066` | `+0.1074` | `146.47` | **`-0.01090`** (`-1.34`, `4.6e-5`) — **承重墙** |
| `Sub_no_gate19` (`19`) | `-0.1348 [-0.1382, -0.1313]` | `0.2636` | `0.2497` | `0.2437` | `+0.0839` | `149.57` | **`-0.03697`** (`-2.67`, `1.6e-5`) — **0/3 塌缩** |
| `Sub_no_ema20` (`20`) | `-0.1519 [-0.1557, -0.1482]` | `0.2428` | `0.2411` | `0.2465` | `+0.0322` | `149.69` | **`-0.05411`** (`-3.80`, `1.6e-5`) — **0/3 塌缩** |
| `Sub_no_temp20` (`20`) | `-0.1530 [-0.1557, -0.1501]` | `0.2385` | `0.2323` | `0.2417` | `+0.0725` | `149.20` | **`-0.05517`** (`-3.14`, `1.6e-5`) — **0/3 塌缩** |
| `Bare_16` (`16`) | `-0.1526 [-0.1564, -0.1490]` | `0.2208` | `0.2357` | `0.2323` | `+0.0392` | `149.90` | **`-0.05485`** (`-3.21`, `1.6e-5`) |
| `Ctrl_random` (`16`) | `-0.1743 [-0.1772, -0.1714]` | `0.2159` | `0.2081` | `0.2153` | `+0.0545` | `149.85` | 相对 `Full_21` 差 `0.07655` (`p=2e-6`) |

- **负结果与反超项解构**：
  1. 去除细胞异质性 `z_i`（`Sub_homo21`）与去除 $O(V^2)$ 资格迹 `E`（`Sub_no_elig20`）反而**分别带来 `+0.03196` 与 `+0.02094` 的极显著性能反超**（`p_holm=1.6e-5`）。前者消除了随机节点位置乘积与感官特征间的虚假耦合噪声；后者在无局部梯度引导的全局标量调制中避免了跨多拍的模糊迹涂抹。
  2. 删去 `V_t` 纯突触自价值头（`Sub_v0_only21`）虽在 `rev4` 上略升至 `0.3646`、总回报打平（`p_holm=0.0552`），但主动探针效率 `probe_efficiency` **从 `0.0946` 腰斩至 `0.0415`**（`p_exact=2e-6`），证明 `V_t` 对 `PROBE -> ECHO` 信息搜集价值赋值至关重要。
  3. **真实承重墙与失败臂**：移除感官幅度门控（`Sub_no_gate19`）、慢去直流（`Sub_no_ema20`）与温度锐化（`Sub_no_temp20`）均引发 3 颗种子全军覆没；`Sub_single_W21` 在 `seed=2` 坠落至 `-0.1457`（`seed=0,1` 为 `-0.0937, -0.0866`），证实 `W_init + W_d` 出生骨架/成年增量隔离不可或缺。
  4. **Study 1 因果控制（`Full_21` vs 完整 `-0.09778`）**：`zero_plasticity` 跌至 `-0.17437`（`+0.07659, p=2e-6`）、`shuffle_reward` 跌至 `-0.17414`（`+0.07636, p=2e-6`）、`zero_sensory` 跌至 `-0.17365`（`+0.07588, p=2e-6`），彻底回落到 `Ctrl_random` 线；25% 细胞敲除仅微降 `-0.00266`（`-0.10044`, `p=0.169`）；零样本扩展至 $N=128$ 反升至 `-0.09229`（`+0.00549, p=0.019`）。

### 5.3 Study 2：6 臂参数压缩、两极撕裂与仅读出红旗警告（5 种子 × 140 代）

总壁钟耗时 `1518.47` 秒。所有 6 臂在 `n=5` 独立训练种子与 `n=20 × 4` 盲测世界的实测结果：

| 实验臂 (`dim`) | 收敛种子 | `overall_return` [95% CI] ↑ | 5 种子均值 $\pm$ SD | `era0_late_acc` | `delay_commit_acc` | `revisit_first4_acc` | `probe_efficiency` | vs `Compact_16` (`p_holm`) |
|---|---|---|---|---|---|---|---|---|
| `Compact_14_noDec` (`14`) | `5/5` | `-0.0571 [-0.0657, -0.0478]` | `-0.0571 ± 0.0042` | `0.4965` | `0.3941` | `0.3265` | **`+0.1792`** | `+0.00209` (`0.7832`) |
| **`ReadoutOnly_12` (`12`)** | **`5/5`** | **`-0.0582 [-0.0672, -0.0484]`** | `-0.0582 ± 0.0028` | `0.4759` | **`0.3954`** | **`0.3342`** | `+0.1668` | **`+0.00103`** (`0.8949`) — **与全图打平** |
| `Compact_16` (`16`) | `5/5` | `-0.0592 [-0.0682, -0.0501]` | `-0.0592 ± 0.0037` | `0.4809` | `0.3938` | `0.3217` | `+0.1659` | 基准（5 种子 $T \in [0.0500, 0.0834]$） |
| `Compact_15_fixT` (`15`) | `5/5` | `-0.0596 [-0.0691, -0.0497]` | `-0.0596 ± 0.0030` | **`0.5013`** | `0.3888` | `0.3267` | `+0.1675` | `-0.00037` (`0.8949`) |
| `Combo_homo_noE_20` (`20`) | `5/5` | `-0.0710 [-0.0811, -0.0604]` | `-0.0710 ± 0.0044` | `0.4807` | `0.3688` | `0.3337` | `+0.1428` | **`-0.01179`** (`0.00126`) |
| `Ultra_9_shared` (`9`) | **`0/5`** | **`-0.1382 [-0.1429, -0.1332]`** | `-0.1382 ± 0.0023` | `0.2836` | `0.2607` | `0.2704` | `+0.0654` | **`-0.07895`** (`1e-5`) — **全军塌缩** |

**两个关键科学发现与诚实说明**：
1. **`Ultra_9_shared` 失败机理（块间方差与学率分化不可抹平）**：解码其 5 颗种子发现，强迫共享导致 `init_std_all ∈ [1.4026, 1.7436]`（夹在 `Compact_15_fixT` 的 `is_IS ∈ [2.6440, 2.7457]` 与 `is_II/IM/MI ∈ [0.016, 0.517]` 正中间）、`lr_all ∈ [3.9929, 4.9870]`（夹在 `lr_MI ∈ [14.15, 16.05]` 与内部学率近零之间），同时摧毁了高增益随机感官展开与高速读出学习；
2. **`ReadoutOnly_12` 打平全图的红旗（且 `Compact_14_noDec` 边界附注）**：关掉全部 `I<-S / I<-I / I<-M` 内部学习率后，`ReadoutOnly_12` 在 5 种子盲测下与 `Compact_16` / `Compact_15_fixT` 无任何统计差异（`p_holm = 0.8949`）；`Compact_15_fixT` 解码出的 5 种子内部学率本身在正负间乱飘（`lr_IS ∈ [0.07, 0.47]`、`lr_II ∈ [-0.76, +2.54]`、`lr_IM ∈ [-0.78, +0.39]`），说明内部自修改完全未工作。另须诚实注明：[minimal-graph-v1/README.md](../../evidence/minimal-graph-v1/README.md) 曾标注 `Compact_14_noDec` 在 `T=3060` 触发 `4/5` 饱和，但在冻结的 Study 2 与 Study 3 产物 JSON 中，`Compact_14_noDec`（$\rho_0 \equiv 0.0$）仅实际评测于 `T=765` 的 Study 2（成绩略高至 `-0.0571`）；在 `T=3060` 实测饱和的是下文 Study 3 的三组。

### 5.4 Study 3：`NoRec_8_diag` 无循环底牌战与 OOD 三联边界（5 种子）

总壁钟耗时 `661.99` 秒（`NoRec_8_diag` 5 种子重训每颗约 `21.03..24.90s`，联合加载 Study 2 归档的 `ReadoutOnly_12` 与 `Compact_15_fixT`）。`NoRec_8_diag` 5 种子收敛参数高度聚集：`w_a0 ∈ [-5.9235, -4.9415]`（静默保持率 $1-\alpha_0 > 99.29\%$）、`w_c0 ∈ [3.4381, 5.2922]`（$|s|=2$ 时开闸至 $0.87..0.99$）、`init_std_IS ∈ [2.3846, 2.7496]`、`lr_MI ∈ [11.8232, 16.3323]`、`gamma ∈ [0.8425, 0.9369]`、`v_lr ∈ [0.0295, 0.1624]`、`rho_0 ∈ [0.00022, 0.00102]`、`ema_alpha ∈ [0.04644, 0.06677]`。

| 测试场景与指标 | `NoRec_8_diag` (`8p`, 无循环) | `ReadoutOnly_12` (`12p`, 仅读出塑形) | `Compact_15_fixT` (`15p`, 全图循环塑形) | 配对检验 `NoRec_8_diag` vs `Compact_15_fixT` |
|---|---|---|---|---|
| **Exp 1 (`T=765, N=64`) `overall_return`** ↑ | **`-0.0568 [-0.0657, -0.0470]`** (`5/5`) | `-0.0582 [-0.0672, -0.0484]` (`5/5`) | `-0.0596 [-0.0691, -0.0497]` (`5/5`) | $\Delta=+0.00287$ (`[-0.00048, +0.00601]`, `p_holm=0.2139`) |
| Exp 1 `era0` / `delay` / `long_delay` / `rev4` / `probe` | `0.5016 / 0.3960 / 0.4004 / 0.3206 / +0.1739` | `0.4759 / 0.3955 / 0.3980 / 0.3337 / +0.1668` | `0.5013 / 0.3888 / 0.3915 / 0.3258 / +0.1672` | `delay` $+0.00722$ (`p=0.0792`), `rev4` $-0.00521$ |
| **OOD Exp 2 (`MultiScale`, `T=840`) `overall_return`** | **`-0.0379 [-0.0447, -0.0312]`** | `-0.0387 [-0.0459, -0.0314]` | `-0.0379 [-0.0446, -0.0311]` | 零样本统计全平（`probe=0.1994 vs 0.1965`） |
| **OOD 4× 长寿命 (`T=3060`) `overall` / `late_half`** | **`+0.0277 [+0.0174, +0.0385]`** / **`+0.0269`** | `+0.0234 [+0.0129, +0.0343]` / `+0.0214` | `+0.0238 [+0.0154, +0.0327]` / `+0.0232` | **显著胜出**：$\Delta=+0.00395$ (`dz=+0.560`, **`p_holm=0.04549`**)；vs RO12 `+0.00426` (**`p_holm=0.00204`**) |
| 4× 长寿命权重饱和审计 (`sat_seeds`, `mi_rms`, `max`) | **`4/5` 饱和** (`0.3413`, `max=3.0000`, `int=0`) | `3/5` 饱和 (`0.3454`, `max=3.0000`, `int=0`) | **`0/5` 饱和** (`0.2291`, `max_mi=2.7570`, `int_rms=0.0547`) | 无循环因高读出增益与低 $\rho_0$ 在超长流先触 `3.0` 壁 |
| **零样本缩放 `N=32 -> 48 -> 64 -> 96 -> 128`** `ret` | `-0.0697 -> -0.0595 -> -0.0568 -> -0.0494 -> -0.0499` | `-0.0696 -> -0.0629 -> -0.0582 -> -0.0532 -> -0.0532` | `-0.0704 -> -0.0622 -> -0.0596 -> -0.0560 -> -0.0517` | $N=96$ 时领先 `+0.00664`；$N=128$ 领先 `+0.00184` |

**`NoRec_8_diag` 9 项因果与鲁棒性实测（对比完整基准 `-0.05677`）**：
- `zero_plasticity`：`-0.17226`（$\Delta_{\text{intact}-\text{ctrl}} = +0.11549$, `dz=+5.26`, `p=2e-6`），`era0=0.2150`；
- `shuffle_reward`：`-0.16395`（$\Delta = +0.10718$, `dz=+3.89`, `p=2e-6`），`era0=0.2051`；
- `zero_sensory`：`-0.17226`（$\Delta = +0.11549$, `dz=+5.26`, `p=2e-6`）；
- `zero_h_wait`：`-0.14266`（$\Delta = +0.08589$, `dz=+4.33`, `p=2e-6`），`era0=0.2553`，证明延迟等待信息完全依赖隐态 `h` 锁存；
- `tax_neg005`（加 `-0.05` 常量税并加回 `+0.05` 还原）：`-0.10680` -> 税后还原 `-0.05680`（$\Delta = -0.00003$, `p=0.9831`），零失真；
- `silent_omission_0`：`+0.09276`（`delay=0.3654`, `probe=0.1288`, `p=2e-6`）；
- `lesion_25pct`：`-0.06232`（`era0=0.5041`, `delay=0.3845`, $\Delta=-0.00555$, `p=0.0050`）；
- `zeroshot_scale_N128`：`-0.04986`（$\Delta=+0.00691$, `p=0.0149`）；`brain_dead_max_abs_logit = 0.0`。

### 5.5 诚实总结：底盘三大结构硬伤与旧世界三大简化漏洞

`NoRec_8_diag` 在去掉一切图内循环与内部可塑性后仍与 15 参全图在全部短程/跨尺度基准打平、甚至在 $4\times$ 长寿命显著反超，暴露了不可回避的科学真相（亦是转向 [minimal-graph-v2-litmus.md](minimal-graph-v2-litmus.md) 的直接分水岭）：
1. **模型三大结构硬伤**：(a) 单一感官幅度门控 $\alpha_i(|s_i|)$ 把静态锁定与内部时钟一起掐死——$w_{a0} < -4.6$ 使等待期间内部循环乘以小于 $0.01$ 的系数彻底停表，刺激到达又以大于 $0.82$ 系数瞬间覆写节点状态；(b) `hc = h - h_ema` 滑窗高通过滤抹除跨试次时代规则上下文，且 `h` 对上一拍惊奇完全失明；(c) 内部边 `I<-S/I/M` 仅接收无空间/动作归因方向的 1-bit 全局 $\tanh(\delta_t)$，导致高内部学率只能破坏表征；
2. **世界三大简化漏洞**：`MixedHorizonRevisitWorld` 单帧 `CUE` 经高增益投影进 64 维 `tanh` 后线性可分、等待期无等幅时间逻辑运算需求（单点锁存恰好最优）、以及时代转换几乎等于重排查表而非共性重用。

---

## 6. 完整可复现命令与验证门禁

1. **纯 FP32 离线与 NVRTC 单元测试（5 项）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_minimal_graph.py
   ```
2. **预检门禁校验（仅跑 `--verify`，不触发演化训练）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_ablation_study --verify --device cuda
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_compact_study --verify --device cuda
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_floor_study --verify --device cuda --compact-json docs/evidence/minimal-graph-v1/minimal_compact_study_20seed.json
   ```
3. **三轮研究端到端复现（严格对齐冻结 JSON 超参数，RTX 4060 Ti FP32）**：
   > 注：[minimal_ablation_study.py](../../../experiments/genomic_agent/minimal_ablation_study.py) 脚本内 `DEFAULT_EVO_GENS=120`，而冻结证据 [minimal_subtraction_study_20seed.json](../../evidence/minimal-graph-v1/minimal_subtraction_study_20seed.json) 实测运行为 `--evo-gens 140`，复现 Study 1 时须显式指定 `--evo-gens 140`。
   ```powershell
   # Study 1: 10 臂逐项减法消融 (3 seeds x 140 gens)
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_ablation_study --verify --run --device cuda --evo-gens 140 --no-resume --out data/genomic-agent-v3/minimal_subtraction_study_20seed.json --ckpt data/genomic-agent-v3/minimal_subtraction_ckpt.pt

   # Study 2: 6 臂压缩与 ReadoutOnly 对照 (5 seeds x 140 gens)
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_compact_study --verify --run --device cuda --no-resume --out data/genomic-agent-v3/minimal_compact_study_20seed.json --ckpt data/genomic-agent-v3/minimal_compact_ckpt.pt

   # Study 3: NoRec_8_diag 底牌战 + OOD 三联压力测试 (5 seeds x 140 gens)
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_floor_study --verify --run --device cuda --no-resume --compact-json docs/evidence/minimal-graph-v1/minimal_compact_study_20seed.json --out data/genomic-agent-v3/minimal_floor_study_20seed.json --ckpt data/genomic-agent-v3/minimal_floor_ckpt.pt
   ```
4. **文档路径与冻结产物校验**：
   ```powershell
   .\.venv\Scripts\python.exe -B scripts/check_docs.py
   ```
