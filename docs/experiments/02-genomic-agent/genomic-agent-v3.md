# 零拐杖统一图与无坐标 GRN 研究（`genomic-agent-v3` / `2026-12-01`–`12-02`）

## 1. 实验定位、研究问题与源码/证据映射

> [!WARNING]
> **版本演进与归档边界声明（务必如实区分两套载体）**：
> 1. **阶段 1.5 历史作废归档（`2026-12-01`）**：[`docs/evidence/genomic-agent-v3/`](../../evidence/genomic-agent-v3/README.md) 中冻结的 `3` 份 `n=20` JSON 证据生成于 `2026-12-01` 的阶段 1.5 代码版（采用混合 Meta-TBPTT `8+4` + SNES `24+12`、`H_e=6` 边 MLP、`25` 全局参数与 `struct_turnover_logit` 结构周转）。在随后 **`2026-12-02` 源码审计**中，检出该版本仍残留 `8` 项隐性脚手架/拐杖（详见第 5.2 节清单），遂被正式标为**历史作废参考**（详见 [总设计文档](../../design.md#43-%E4%BA%BA%E5%B7%A5%E6%8B%90%E6%9D%96%E6%B8%85%E9%9B%B6%E4%B8%8E%E7%BA%A2%E7%BA%BF%E5%8F%B0%E8%B4%A6)）。
> 2. **现行洁净四方程无拐杖源码（`2026-12-02` 重构）**：当前仓库中实际驻留的 `v3_*.py` 已是一套**从零重写的纯四方程生物 RC 实现**——彻底删除全部 `8` 项隐性拐杖、改为 `12` 步 1 跳旁分泌环上 GRN（`39p`）+ 零偏置节点解码（`60p`）+ 双线性 `H_e=7` 边 MLP（`150p`）+ 对称 `31` 维全局量（`31p`）、单程无倒带连续积分、纯正收益自适应 `Adam-SNES` 与零外部依赖 NVRTC CUDA 内核，严格维持 **`280 == 280 == 280`** 基因等参对齐与 **`6,332`** 统一图槽位。截至目前，该现行洁净代码库通过了全套 CPU/CUDA 离线测试与单调/禁词扫描，但尚未覆盖写回 `docs/evidence/genomic-agent-v3/*.json` 的新全量盲测快照。

在 [`genomic-agent-v2`](genomic-agent-v2.md) 中，等参数对照揭示了三根仍残留在底盘中的隐性结构拐杖（`C1 + C2 + C3`）：
- **拐杖 `C1`（绝对 1D 空间坐标表）**：发育解码器直接接收 `t=0` 注入的绝对正弦空间坐标特征，而非细胞通过局部邻域自组织破缺产生分化；
- **拐杖 `C2`（外部强制记忆清零门控 `outcome_clear_gate`）**：试次结束时的工作记忆清除由环境强奖惩阈值显式触发，使全脑同质慢细胞（`collapsed_homo`）在单纯黑窗任务 `exp1b` 中反超分化异构体；
- **拐杖 `C3`（分器官孤立矩阵）**：感觉传入 `W_in`、内部循环 `W_rec`、感官预测 `W_pred` 与动作读出 `W_out` 作为相互割裂的矩阵块与特权模块存在。

`genomic-agent-v3` 彻底拆除 `C1 + C2 + C3`（并在 `2026-12-02` 二次清理掉阶段 1.5 残余的 `8` 项隐性脚手架），围绕四大核心研究问题构建受控实验体系：
1. **无坐标局部自组织分化 vs 去分化同质对照（`v3_grn_hetero` vs `v3_collapsed_homo`）**：去除任何绝对空间坐标后，仅依靠局部 1 跳旁分泌反应扩散 GRN，演化能否从零均值对称高斯先验（50% E / 50% I，对区块与细胞身份全盲）自发发育出功能性 E/I 与多时间尺度谱？当出生前强行将发育隐向量均值坍缩（`z_I -> mean(z_I)`）后，混合延迟与纯黑窗能力是否崩溃？
2. **统一图参数分配（细胞/突触分化 vs 全脑同质高阶塑性 MLP `v3_homo_rich_rule`）**：在精确 **`280 == 280 == 280`** 基因维度下，将基因预算用于产生细胞/突触发育异构性，是否优于把参数花在 `5->8->3` 非线性调质 MLP 与 `7->10->2` 非线性边更新 MLP？
3. **纯黑窗脱拐杖因果机制（真实中间神经元 Hill-2 GABA 分流重置与无静息泄漏）**：在剥离外部清零门控后，单一连续单程 RC ODE 能否凭借快中间神经元 `h^2` 分流电导与连续 GPCR 脱敏实现奖赏/惩罚/零省略复位，同时在 `WAIT` 期维持无静息泄漏工作记忆？
4. **结构因果必要性与跨脑体量零样本迁移**：在发育后定向敲除 `25%`（`16/64`）快可塑性群、慢骨架群、抑制性中间神经元或随机神经元，功能损伤是否高度分化？固定在 `N=64` 演化的 `280` 参基因组能否零重训（仅凭出生固定 `1/block_fan_in` 缩放）直接发育并正迁移至 `N ∈ {32, 48, 64, 96, 128}`（`2,172 -> 20,796` 突触）？

### 源码与冻结证据映射表

| 模块 / 证据文件 | 路径 | 职责与核心内容 |
|---|---|---|
| 现行无坐标基因组与发育法则 | [`v3_genome.py`](../../../experiments/genomic_agent/v3_genome.py) | 定义四方程之**方程 1**：12 步 1 跳旁分泌 GRN（`run_local_grn_reaction_diffusion`）、`GRNHeteroGenome` / `CollapsedGRNHomoGenome` / `V3HomoRichRuleGenome`（精确 `280 == 280 == 280` 参）、皮层锥体投射律 `p_exc` 与出生固定 `1/block_fan_in` 发育（`develop_v3_organism`） |
| 现行生物 RC 动力学与混合时程世界 | [`v3_organism.py`](../../../experiments/genomic_agent/v3_organism.py) | 定义 `MixedHorizonRevisitWorld`（`delay_choices=(0,1,2,4)`、`765` 拍）、**方程 2–4** 的纯 PyTorch 可微步进 `step_v3_organism`、TorchScript CPU 回退 `_jit_v3_step_core`、截断 Meta-TBPTT 辅助器 `run_v3_embryonic_rollout`、无梯度成年评估 `run_v3_adult_life` 与 `0p` 手工基线 `build_v3_handcrafted_baseline` |
| 零依赖 NVRTC CUDA 融合内核 | [`v3_cuda_kernel.py`](../../../experiments/genomic_agent/v3_cuda_kernel.py) | 通过 `ctypes` 直接驱动 PyTorch 自带 `nvrtc64_*.dll` 与 `nvcuda.dll`，以 SHA-256 原子磁盘缓存 `.cubin`/`.ptx`，将单拍全部 4 方程计算融合进单一核函数 `v3_step_fused_kernel` |
| 实验训练、盲测与消融缩放器 | [`v3_run_experiments.py`](../../../experiments/genomic_agent/v3_run_experiments.py) | 定义 `V3TrainConfig`、纯 `overall_return` 对偶 Rank-Shaped `Adam-SNES` 训练、`n=20` 盲测（强制关闭 TF32）、`continual-stats-v1` 审计、`exp3` 25% 敲除 / `N=32..128` 缩放 / 现行新增抗拐杖压力测试 |
| 基础世界规则与多尺度黑窗世界 | [`world.py`](../../../experiments/genomic_agent/world.py) · [`multi_scale_world.py`](../../../experiments/genomic_agent/multi_scale_world.py) | 定义 `DEV_WORLD_SEEDS (5101..5105)` vs `EVAL_WORLD_SEEDS (5201..5220)`、奇偶隔离规则池 `DEV_NOVEL_RULES` vs `EVAL_UNSEEN_RULES` 及 `exp2` 所用 `MultiScaleCausalWorld` |
| 统计检定器 | [`stats.py`](../../../experiments/continual_benchmark/stats.py) | 提供精确 $2^{20}$ 符号置换检验、Bootstrap 置信区间、Holm-Bonferroni 主指标校正及 BH-FDR 矩阵校正 |
| 离线单测与反拐杖禁词门禁 | [`test_genomic_agent_v3.py`](../../../experiments/genomic_agent/tests/test_genomic_agent_v3.py) | `10` 项单测：验证 `280` 参/6,332 槽位、全 `280/280` 非零独立梯度、TorchScript/NVRTC/PyTorch `< 1e-5` 等价、生物 RC E/I 与抗压测试、纯 FP32 双端排列等变、27 项历史拐杖禁用词扫描 |
| 阶段 1.5 历史归档证据（只读作废） | [`docs/evidence/genomic-agent-v3/README.md`](../../evidence/genomic-agent-v3/README.md) · [`exp1`](../../evidence/genomic-agent-v3/exp1_mixed_revisit_280p_20seed.json) · [`exp2`](../../evidence/genomic-agent-v3/exp2_multiscale_no_crutch_280p_20seed.json) · [`exp3`](../../evidence/genomic-agent-v3/exp3_lesion_and_zeroshot_scale_20seed.json) | `2026-12-01` 阶段 1.5 的完整 `n=20` 盲测 JSON 与复盘记录（含阶段 1 失败诊断与 `2026-12-02` 作废声明） |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 双基准世界形式化定义

全部 `v3` 实验共用 `P = 12` 维感官端口与 `A = 5` 个离散动作（其中规范索引 `4` 为主动探测动作 `CANONICAL_PROBE_ACTION = 4`，`0..3` 为提交决策动作），且严守 `DEV_WORLD_SEEDS = (5101, 5102, 5103, 5104, 5105)` 与 `EVAL_WORLD_SEEDS = (5201..5220)` 隔离，32 条组合规则 $(ss, sp, rot, sgn) \in \{0,1\}^2 \times \{0,1,2,3\} \times \{1,-1\}$ 按奇偶校验和 $(ss + sp + rot + \mathbf{1}[sgn=-1]) \bmod 2$ 严格对半划分为 16 条 `DEV_NOVEL_RULES`（偶）与 16 条 `EVAL_UNSEEN_RULES`（奇）。每个种子独立随机重排物理端口 `port_perm` 与物理动作 `action_perm`，杜绝端口索引记忆。

1. **`exp1` 混合时程连续回访世界 `MixedHorizonRevisitWorld`（[`v3_organism.py`](../../../experiments/genomic_agent/v3_organism.py#L58-L353)）**：
   - **6 时代不间断规则流**：`era_lengths = (180, 150, 95, 150, 95, 95)`，总长 $T_{\text{total}} = 765$ 拍，全程零状态重置与零时代边界提示。规则序列按 `(r0, r1, r0, r2, r1, r0)` 采样，其中 `r0 ∈ DEV_NOVEL_RULES`，`r1` 与 `r2` 在 `eval` 阶段来自 `EVAL_UNSEEN_RULES`（且优先使 `r2` 与 `r1` 符号相反 `r2[3] == -r1[3]`）。
   - **随机混合延迟状态机**：每条试次以伪随机流从 `delay_choices = (0, 1, 2, 4)` 采样延迟长度 $d \in \{0,1,2,4\}$，按有限状态机 `{PHASE_CUE(0), PHASE_ECHO(1), PHASE_WAIT(2), PHASE_READY(3)}` 推进：
     - **零延迟试次（$d = 0$）**：`CUE`（不主动探测则直接触发提交）或 `CUE -> PROBE -> ECHO -> 提交`。此时端口 `canon[11]` 在 `CUE` 与 `ECHO` 即亮起 `1.0`（或 `ECHO` 规则下 `commit_open_zero` 为 `1.0`），提示即时决策窗口开启。
     - **黑窗延迟试次（$d \in \{1, 2, 4\}$）**：`CUE -> (若探测则 ECHO) -> d 拍 WAIT -> READY（提交）`。`WAIT` 与 `READY` 阶段撤销端口 `0..9` 的刺激与极性提示，仅向端口 `0..9` 注入标准差 `distractor_std = 0.03` 的无关分心高斯噪声（`canon[10:12]` 不加分心噪），`READY` 时端口 `canon[11] = 1.0`。
   - **规范 12D 感官向量（随后按 `port_perm` 置换）**：
     - 端口 `0..3`（刺激）：在 `CUE | ECHO` 期编码 $s \in \{0, 1\}$ 为 `(1, 1, 0, 0)`（$s=0$）或 `(0, 0, 1, 1)`（$s=1$），否则全 `0`；
     - 端口 `4..5`（极性）：`ambiguous_prob = 0.45` 概率出现模糊试次（暴露为 `[0.5, 0.5]`），仅在非模糊或触发主动探测（`probed=True`）后的 `ECHO` 期揭示真极性 `one_hot(p)`；
     - 端口 `6..9`（规则物理回声）：仅在 `ECHO` 期于索引 `echo_idx = (2(s ⊕ ss) + (p ⊕ sp) + rot) mod 4` 给出幅值 `sgn ∈ {+1, -1}`；
     - 端口 `10..11`（相位门标）：`canon[10] = 1.0 (CUE), 0.7 (ECHO), 0.0 (WAIT/READY)`；`canon[11] = 1.0 (READY 或 (CUE|ECHO)∧d=0), 0.7 (ECHO 且 d>0), 0.0 (其他)`；
     - 各拍叠加噪声：`WAIT | READY` 期加 `distractor`（端口 `0..9` 标准差 `0.03`），其余帧加全端口高斯噪声 `noise_std = 0.025`。
   - **回报与规则映射**：目标提交动作 $a^* = (\text{echo\_idx} + \mathbf{1}[sgn < 0]\cdot 2) \bmod 4$。提交帧回报为命中 `hit_reward = +1.0`、未探测即盲猜错误 `blind_miss_penalty = -1.25`、已知或明确线索下答错 `clear_miss_penalty = -0.80`、在提交窗误选探测拖延 `stall_ready_penalty = -1.45`；`CUE` 帧主动探测 `probe_reward = -0.045`；`WAIT` 期每拍 `premature_wait_penalty = 0.0`；全局偏置默认 `reward_offset = 0.0`。

2. **`exp2` 纯黑窗多尺度世界 `MultiScaleCausalWorld`（[`multi_scale_world.py`](../../../experiments/genomic_agent/multi_scale_world.py#L34-L480)）**：
   - 5 时代流 `(r0, r1, r2, r0, r1)`，`era_lengths = (220, 190, 190, 120, 120)`，$T_{\text{total}} = 840$ 拍。
   - 在 `v3` 中强制配置 `delay_choices = (1, 2, 4)`（完全不含 `d=0` 捷径试次，每次 `CUE` 必须穿越 `1..4` 拍黑窗等待后才会在 `READY` 开放 `canon[11]=1.0` 决定提交），`probe_reward = -0.04`，其余奖惩常数与 `MixedHorizonRevisitWorld` 一致。

### 2.2 评测协议、指标体系与硬审计门禁

1. **公平统一评测约束**：
   - 演化/开发阶段严格仅允许使用 `DEV_WORLD_SEEDS = 5101..5105`；
   - 盲测锁定后，在 20 个未见留出种子 `EVAL_WORLD_SEEDS = 5201..5220` 上评测，每个种子默认独立采样 `eval_births = 4` 次全新出生连接（`exp3` 扩脑部分为 `2` 次出生）并取均值，全程包裹 `torch.no_grad()` 与强制关闭 TF32（`allow_tf32 = False`）；
   - 通过 `sample_gumbel_stream` 使用 Common Random Numbers (CRN) 对齐动作采样随机性，并检验随机感官+动作双端同时置换（`check_dual_perm = True`）下 `logits_trace` 最大逐元素漂移 `dual_perm_max_diff < 1e-5`。

2. **全套评测指标（11 项记录于 `MIXED_REVISIT_METRICS`，8 项于 `MULTISCALE_METRICS`）**：
   - **主指标 `post_switch_return`**（↑）：第 1 次规则切换后的所有拍平均回报 $\frac{1}{T_{\text{total}}-b_1}\sum_{t=b_1}^{T_{\text{total}}-1} r_t$；
   - **`overall_return`**（↑，现行 `v3_run_experiments.py` 唯一发展适应度）：全生命期平均回报 $\frac{1}{T_{\text{total}}}\sum_{t=0}^{T_{\text{total}}-1} r_t$；
   - **`novel_steps_to_mastery`**（↓）：在两个未见新规则时代（`(b1,b2)` 与 `(b3,b4)`）达到连续 8 次提交窗口正确率 $\ge 0.875$ 所需平均步数；
   - **`probe_efficiency`**（↑）：模糊试次正确探索率与主动探测精度的调和平均（F1）；
   - **`revisit_first4_acc`**（↑）：`exp1` 中全部 3 次旧规则回访（`e2, e4, e5`）首 4 次提交平均正确率；
   - **`old_return_first3_acc`**（↑）：回访 `r0` 时代（`exp1` 为 `e2, e5`；`exp2` 为 `e3`）首 3 次提交平均正确率；
   - **`delay_commit_acc` / `zero_delay_commit_acc` / `long_delay_commit_acc`**（↑）：规则切换后所有提交/`d=0`/`d>=2` 试次提交正确率；
   - **`era0_late_acc`**（↑）：时代 0 末尾 `45` 拍提交窗口正确率；
   - **`pred_mse_drop`**（↑）：各新规则切入初期 vs 后期 20 拍感官预测 MSE 相对下降率。

3. **因果对照、敲除与抗拐杖盲测设计**：
   - **基础因果三对照**：`shuffled_feedback`（每拍独立随机翻转奖赏正负号并置换预测误差端口）、`static_freeze`（关闭突触可塑性 `plastic=False`）、`zero_h_delay`（进入 `READY` 决定帧前瞬时清零内部神经元活动 `h=0`）及 0 参手工基线 `handcrafted`。
   - **统计校验与自动审计 `audit_flags`**：采用 [`stats.py`](../../../experiments/continual_benchmark/stats.py) 对配对 20 种子执行精确 $2^{20}$ 符号置换检验 `p_exact`、Cohen's $d_z$、Holm-Bonferroni 主指标多重校正 `p_holm_primary` 与 BH-FDR `q_bh_track`，并自动标红 `competitor_beats_or_ties_focal`、`non_significant_primary_competitors`、`causal_control_failures`、`dual_perm_exceeds_1e5`。
   - **现行 `exp3` 三部分测试**：Part A 25% 定向神经元静默（杀 `16/64`：`intact`, `drop_inhibitory`, `drop_scaffold`, `drop_fast_plast`, `drop_random`）；Part B 零样本跨体量缩放（`N ∈ {32, 48, 64, 96, 128}`）；Part C 现行代码新增抗拐杖压力盲测（`metabolic_tax_neg005`: 每拍恒定 `-0.05` 代谢税；`silent_omission_zero_miss`: `blind_miss=clear_miss=0.0` 静默省略惩罚）。

---

## 3. 完整数学公式体系（严格对照源码核验）

本节所有公式逐行核验自现行洁净四方程源码 [`v3_genome.py`](../../../experiments/genomic_agent/v3_genome.py)、[`v3_organism.py`](../../../experiments/genomic_agent/v3_organism.py) 与 [`v3_cuda_kernel.py`](../../../experiments/genomic_agent/v3_cuda_kernel.py)。在全图视角下，全脑合并为唯一有向图，顶点数 $V = P + N + A$（默认 $12 + 64 + 5 = 81$），顶点划归 $S=\{0,\dots,P-1\}$、$I=\{P,\dots,P+N-1\}$、$M=\{P+N,\dots,V-1\}$，全有效突触槽矩阵 $M_{\text{valid}} \in \{0,1\}^{V \times V}$ 仅激活 `6` 个方向区块（`S->I`、`I->I`、`I->S`、`M->I`、`M->S`、`I->M`），在 $N=64$ 时共 `6,332` 个槽位。

### 3.1 方程 1：无坐标 1 跳旁分泌 GRN、对称双线性边解码与皮层锥体投射发育（[`v3_genome.py`](../../../experiments/genomic_agent/v3_genome.py#L144-L370)）

内部神经元 $i \in \{0,\dots,N-1\}$ 不接收任何空间坐标特征，全部从基因中心 $\mathbf{g}_{\text{init}} \in \mathbb{R}^3$ 叠加出生随机对称破缺噪声 $\boldsymbol{\xi}_i \sim \mathcal{N}(\mathbf{0}, I_3)$ 出发，在无向 1 跳环状邻域上执行 $T_{\text{GRN}} = 12$ 步反应扩散迭代（`CollapsedGRNHomoGenome` 在迭代结束后将隐向量强行坍缩为 $\mathbf{z}_{I,i} \leftarrow \frac{1}{N}\sum_j \mathbf{z}_{I,j}$）：

$$
\begin{aligned}
\mathbf{g}^{(0)}_i &= \mathbf{g}_{\text{init}} + \boldsymbol{\xi}_i \odot \exp\!\big(\operatorname{clamp}(\log \boldsymbol{\sigma}_{\text{seed}}, -5, 0.5)\big), \qquad \boldsymbol{\alpha}_{\text{dev}} = 0.08 + 0.82\,\sigma(\boldsymbol{\alpha}_{\text{logit}}), \\
\mathbf{n}^{(k)}_i &= \frac{1}{2}\big(\mathbf{g}^{(k)}_{(i-1)\bmod N} + \mathbf{g}^{(k)}_{(i+1)\bmod N}\big), \qquad \bar{\mathbf{g}}^{(k)} = \frac{1}{N}\sum_{j=0}^{N-1} \mathbf{g}^{(k)}_j, \\
\mathbf{g}^{(k+1)}_i &= (1 - \boldsymbol{\alpha}_{\text{dev}}) \odot \mathbf{g}^{(k)}_i + \boldsymbol{\alpha}_{\text{dev}} \odot \tanh\!\big(W_{\text{self}} \mathbf{g}^{(k)}_i + W_{\text{nbr}} \mathbf{n}^{(k)}_i + \mathbf{w}_{\text{mean}} \odot \bar{\mathbf{g}}^{(k)} + \mathbf{b}_{\text{grn}}\big).
\end{aligned}
$$

发育完成后得到内部隐码 $\mathbf{z}_I = \mathbf{g}^{(12)} \in \mathbb{R}^{N\times 3}$，并与端口对称隐码 $\mathbf{z}_S = 1.95\tanh(\mathbf{z}_{\text{sensory}})$、$\mathbf{z}_M = 1.95\tanh(\mathbf{z}_{\text{motor}})$ 拼成全图节点隐表征 $\mathbf{z}_{\text{all}} = [\mathbf{z}_S; \mathbf{z}_I; \mathbf{z}_M] \in \mathbb{R}^{V\times 3}$。对每个节点 $u$ 与有向边 $(u \leftarrow v)$（含双线性交互项 $\mathbf{z}_u \odot \mathbf{z}_v$），在无任何器官区块表或边界偏置的统一线性/单隐层解码后，施加皮层锥体轴突投射律 $p_{\text{exc}}$ 与基于出生期望连接密度的 $\mu$P 扇入归一化（仅由出生拓扑固定，对成年神经元敲除零漂移）：

$$
\begin{aligned}
\mathbf{r}^{\text{node}}_u &= W_{\text{node}} \mathbf{z}_u + \mathbf{b}_{\text{node}}, \qquad \mathbf{h}^{\text{edge}}_{uv} = \tanh\!\big(W_{\text{post}}\mathbf{z}_u + W_{\text{pre}}\mathbf{z}_v + W_{\text{bilin}}(\mathbf{z}_u \odot \mathbf{z}_v) + \mathbf{b}_h\big), \\
\mathbf{r}^{\text{edge}}_{uv} &= W_{\text{out}} \mathbf{h}^{\text{edge}}_{uv} + \mathbf{b}_{\text{out}}, \qquad p_{\text{exc}, j} = \frac{1 + \text{ei\_sign}_{j}}{2}\;\; (j \in I), \\
A_{\text{axon}, uv} &= M_{\text{valid}, uv} \cdot \begin{cases} p_{\text{exc}, v}, & u \in S \cup M,\; v \in I, \\ 1, & \text{其他有效边}, \end{cases} \qquad f_{uv} = \max\!\left(1.0,\; \sum_{k \in B(v)} C^{\text{eff}}_{uk}\right), \\
W_{\text{init}, uv} &= \frac{z^{\text{graph}}_{uv} \cdot \text{init\_std}_{uv}}{\sqrt{f_{uv}}} \cdot S_{\text{struct}, uv}, \qquad z^{\text{graph}}_{uv} \sim \mathcal{N}(0, 1).
\end{aligned}
$$

其中 `I->I` 结构掩码 $S_{\text{struct}, uv} = \mathbf{1}[u_{\text{conn}, uv} < \text{conn\_prob}_{uv}]\cdot (1-\delta_{uv})$（训练期若开启梯度则配合硬阈值直通估计器 $\sigma((\text{conn\_prob}-u_{\text{conn}})\cdot 10)$），其余有效区块取 $M_{\text{valid}, uv}$；出生期望扇入计算矩阵取 $C^{\text{eff}}_{uk} = \text{conn\_prob}_{uk}(1-\delta_{uk})$（若 $(u,k)\in I\times I$）否则取 $A_{\text{axon}, uk}$。

### 3.2 方程 3a：端口置换不变精度加权感觉惊奇与外部突触电流（[`v3_organism.py`](../../../experiments/genomic_agent/v3_organism.py#L909-L953)）

在第 $t$ 拍（$t > 0$ 且开启感官预测 `use_world_pred=True`），系统计算上一步顶向下预测误差 $\mathbf{e}_t = \mathbf{x}_t - \hat{\mathbf{x}}_{t|t-1}$（若无预测或 $t=0$ 则取 $\mathbf{0}$），并严格通过排序求和原语 $\operatorname{sorted\_sum}$（先升序排序再累加）彻底消除 IEEE-754 FP32 浮点加法结合律漂移，随后更新局部误差方差滑动平均：

$$
\begin{aligned}
s^{\text{raw}}_t &= \frac{1}{P} \operatorname{sorted\_sum}_{p=0}^{P-1}\!\left(\frac{e_{t,p}^2}{\bar{\sigma}^2_{t-1,p} + 0.02}\right), \qquad \text{surprise}_t = \tanh\!\big(0.4 \cdot \text{surp\_scale} \cdot s^{\text{raw}}_t\big), \\
\bar{\sigma}^2_{t,p} &= (1 - \eta_{\text{var}})\bar{\sigma}^2_{t-1,p} + \eta_{\text{var}} e_{t,p}^2, \\
I^{\text{ext}}_t &= \operatorname{sorted\_sum}_{p \in S}\!\big(W^{\text{eff}}_{IS, \cdot p} x_{t,p}\big) + \operatorname{sorted\_sum}_{m \in M}\!\big(W^{\text{eff}}_{IM, \cdot m} a_{t-1,m}\big) + \mathbf{b}_{\text{drive}} + \mathbf{b}_{\text{homeo}, t-1}.
\end{aligned}
$$

其中外部电流 $I^{\text{ext}}_t$ 在单拍内部的 $K = 12$ 个微步积分期间保持恒定，且不附带任何静态方差压制或跨拍 `h_pre` 重置钩子。

### 3.3 方程 3b–c 与方程 2：单程连续自治 RC 膜电导与脱敏调质耦合 ODE（[`v3_organism.py`](../../../experiments/genomic_agent/v3_organism.py#L989-L1042)）

每个环境时间步在物理步长 $\Delta t = 1/K$（$K = 12$）上执行**纯单程（single-pass）连续协同积分**（零反事实倒带、零多阶段断层间隙）。有效突触矩阵 $W_{\text{eff}} = (W_{\text{init}} + W_\Delta) \odot A_{\text{axon}}$ 在 $I\to I$ 内部边上依据 Dale 概率拆分为兴奋电导与抑制电导：

$$
W^E_{ij} = p_{\text{exc},j}\operatorname{ReLU}(W^{\text{eff}}_{I I,ij}), \qquad W^I_{ij} = (1 - p_{\text{exc},j})\operatorname{ReLU}(-W^{\text{eff}}_{I I,ij}).
$$


在微步 $k = 0,\dots, K-1$ 上（初态 $\mathbf{h}^{(0)} = \mathbf{h}_{t-1} \odot \mathbf{l}_{\text{mask}}$，$\mathbf{m}^{(0)} = \mathbf{m}_{t-1}$，$\bar{\mathbf{m}}^{(0)} = \bar{\mathbf{m}}_{t-1}$），首先计算纯突触读出与因果在线 TD(0) 自我评价向量 $\boldsymbol{\phi}_{\text{eval}}$，推动具备连续 GPCR 受体内化/脱敏 $\bar{\mathbf{m}}$ 的三维神经调质 ODE：

$$
\begin{aligned}
\tilde{\mathbf{h}}^{(k)} &= (\mathbf{h}^{(k)} - \bar{\mathbf{h}}_{t-1}) \odot \mathbf{l}_{\text{mask}}, \qquad \mathbf{q}^{(k)} = W^{\text{eff}}_{MI}\,\tilde{\mathbf{h}}^{(k)}, \qquad T^{(k)} = T_{\text{act}} \exp\!\big(0.8\tanh(\langle \mathbf{m}^{(k)}, \mathbf{w}_T\rangle)\big), \\
\pi^{(k)}_m &= \frac{\exp(q^{(k)}_m/T^{(k)} - \max_a q^{(k)}_a/T^{(k)})}{\operatorname{sorted\_sum}_a \exp(\cdot)}, \qquad V^{(k)}_{\text{rel}} = \operatorname{sorted\_sum}_{m}\!\Big(\pi^{(k)}_m \cdot 2\tanh(0.5 q^{(k)}_m)\Big), \qquad V^{(k)} = V^{(k)}_{\text{rel}} + v_0, \\
\delta^{(k)} &= \mathbf{1}[t>0]\cdot \operatorname{clamp}\!\big(r_{t-1} + \gamma V^{(k)} - V_{t-1},\; -3,\; 3\big), \\
\boldsymbol{\phi}^{(k)}_{\text{eval}} &= \Big[\delta^{(k)},\; \sqrt{(\delta^{(k)})^2 + 0.01}-0.1,\; 3\tanh\!\big(V^{(k)}_{\text{rel}}/3\big),\; \mathbf{1}[t>0]\cdot(V^{(k)}-V_{t-1}),\; \text{surprise}_t\Big]^\top \in \mathbb{R}^5, \\
\mathbf{m}^{(k)}_{\text{drv}} &= \frac{1}{\sqrt{N}} W^{\top}_{\text{emit}}\mathbf{h}^{(k)} + W_{\text{proj}}\boldsymbol{\phi}^{(k)}_{\text{eval}} + \mathbf{b}_{\text{mod}} \;\big(+\, g_{\text{mod}}^{\text{homo}}\,\text{MLP}_{\text{mod}}(\bar{h}, \sigma_h, |\bar{h}|, \delta^{(k)}, \text{surprise}_t)\big), \\
\mathbf{m}^{(k+1)} &= d_m \mathbf{m}^{(k)} + (1 - d_m)\tanh(\mathbf{m}^{(k)}_{\text{drv}}), \qquad \Delta\mathbf{m}^{(k+1)} = \mathbf{m}^{(k+1)} - \bar{\mathbf{m}}^{(k)}, \qquad \bar{\mathbf{m}}^{(k+1)} = d_{\bar{m}}\bar{\mathbf{m}}^{(k)} + (1 - d_{\bar{m}})\mathbf{m}^{(k+1)}.
\end{aligned}
$$

其中 $d_m = \exp(\max(-25, -\mathbf{r}_{\text{mod}}\Delta t))$，$d_{\bar{m}} = \exp(\max(-25, -r_{\text{desens}}\Delta t))$。紧接在同一微步内，调质瞬时瞬态 $\Delta\mathbf{m}^{(k+1)}$、$\operatorname{ReLU}$ 零静息泄漏 AMPA 兴奋电导与真实中间神经元平方（Hill-2）GABA 分流电导驱动神经元膜电导指数精确步进（严格满足 $0 \le d_h + \frac{g_e}{r_{\text{tot}}}(1-d_h) \le 1$ 守恒边界）：

$$
\begin{aligned}
\mathbf{i}^{(k)}_{\text{mod}} &= W_{\text{rec}}\Delta\mathbf{m}^{(k+1)}, \qquad \mathbf{i}^{(k)}_e = I^{\text{ext}}_t + W^E \mathbf{h}^{(k)} + \mathbf{i}^{(k)}_{\text{mod}}, \qquad \mathbf{i}^{(k)}_i = W^I \mathbf{h}^{(k)}, \\
g^{(k)}_{e} &= \text{ampa\_max} \odot \tanh\!\Big(\operatorname{ReLU}\!\big(\text{exc\_gain} \odot (\mathbf{i}^{(k)}_e - \mathbf{i}^{(k)}_i)\big)\Big), \qquad g^{(k)}_{\text{shunt}} = \text{shunt\_gain} \odot \big(W^I (\mathbf{h}^{(k)} \odot \mathbf{h}^{(k)})\big), \\
r_{\text{mem}} &= -\ln\big(\operatorname{clamp}(\tau, 10^{-4}, 0.995)\big), \qquad r^{(k)}_{\text{tot}} = \max\!\big(10^{-4},\; r_{\text{mem}} + g^{(k)}_e + g^{(k)}_{\text{shunt}}\big), \qquad d^{(k)}_h = \exp\!\big(\max(-25, -\Delta t\, r^{(k)}_{\text{tot}})\big), \\
\mathbf{h}^{(k+1)} &= \left(d^{(k)}_h \mathbf{h}^{(k)} + \frac{g^{(k)}_e}{r^{(k)}_{\text{tot}}}(1 - d^{(k)}_h)\right) \odot \mathbf{l}_{\text{mask}}.
\end{aligned}
$$

在 $K$ 次微步结束后（令 $\mathbf{h}_t = \mathbf{h}^{(K)}$，$\mathbf{m}_t = \mathbf{m}^{(K)}$），更新慢速发射率稳态与去均值局部脉冲率 $\tilde{\mathbf{h}}_t$（其中 `smooth_sat(x, c)` 在 $|x|>c$ 时返回 $\operatorname{sign}(x)(c + \tanh(|x|-c))$）：

$$
\begin{aligned}
\bar{\mathbf{h}}_t &= (1 - r_{\bar{h}})\bar{\mathbf{h}}_{t-1} + r_{\bar{h}}\mathbf{h}_t, \qquad \mathbf{b}_{\text{homeo}, t} = \operatorname{smooth\_sat}\!\Big(\mathbf{b}_{\text{homeo}, t-1} + \mathbf{r}_{\text{homeo}} \odot (\boldsymbol{\theta}_{\text{target}} - \bar{\mathbf{h}}_t),\; 1.5\Big), \\
\tilde{\mathbf{h}}_t &= (\mathbf{h}_t - \bar{\mathbf{h}}_t) \odot \mathbf{l}_{\text{mask}}.
\end{aligned}
$$

### 3.4 方程 4 与方程 3d：全图统一三因子可塑性、标量 $v_0$、策略读取与顶向下预测（[`v3_organism.py`](../../../experiments/genomic_agent/v3_organism.py#L1045-L1141)）

当开启可塑性（`plastic=True`）且 $t>0$ 时，全图 `6,332` 条有效边使用同一局部三因子公式并执行出生固定 $\mu$P 扇入缩放 $\eta_{\text{base}, uv} = \frac{\text{node\_lr\_scale}_u \cdot \text{edge\_lr}_{uv}}{f_{uv}}$，完全对成年敲除零重标定：

$$
\begin{aligned}
\mathbf{r}_{\text{pre}, t} &= [\mathbf{x}_t;\; \tilde{\mathbf{h}}_{t-1};\; \mathbf{a}_{t-1}] \in \mathbb{R}^V, \qquad \boldsymbol{\psi}_{\text{post}, t} = [\mathbf{e}_t;\; \tilde{\mathbf{h}}_t;\; \mathbf{a}_{t-1}] \in \mathbb{R}^V, \qquad O_{t,uv} = \psi_{\text{post}, t, u}\, r_{\text{pre}, t, v}, \\
E_{t,uv} &= \big(\lambda_{uv} E_{t-1,uv} + (1-\lambda_{uv}) O_{t,uv}\big)\, S_{\text{struct}, uv}, \qquad \mu_{t,uv} = b_{\text{plast}, uv} + \sum_{c=0}^{2} g^{\text{edge}}_{uv,c}\, m_{t,c} \;\big(+\, g_{\text{edge}}^{\text{homo}}\,\text{MLP}_{\text{edge},0}\big), \\
\rho_{t,uv} &= \exp\!\left(\max\!\left(-25,\; -\left(\sqrt{\mu_{t,uv}^2 + 10^{-4}} - 10^{-2}\right)\left(d^{\text{eff}}_{\text{loss}, uv} + \text{oja}_{uv}\psi_{\text{post}, t, u}^2\right)\right)\right), \\
W_{\Delta, t, uv} &= \operatorname{smooth\_sat}\!\Big(\rho_{t,uv} W_{\Delta, t-1, uv} + \eta_{\text{base}, uv} \mu_{t,uv} E_{t,uv},\; 2.0\Big) S_{\text{struct}, uv}, \qquad v_{0, t} = \operatorname{smooth\_sat}\!\Big(v_{0,t-1} + \eta_{v_0}\delta^{(K)},\; 2.5\Big).
\end{aligned}
$$

对于均质复杂规则基线 `V3HomoRichRuleGenome`，其边衰减也受同质规则头第二输出调控：$d^{\text{eff}}_{\text{loss}, uv} = 0.001 + 0.449\,\sigma(\text{logit}_{d, uv} + g_{\text{edge}}^{\text{homo}}\,\text{MLP}_{\text{edge},1})$，输入 7 维特征 $[E_{t,uv}, O_{t,uv}, W_{\Delta,t-1,uv}, f_{uv}^{-1}, m_{t,0}, m_{t,1}, m_{t,2}]$。随后基于更新后的 $W^{\text{eff}}_t = (W_{\text{init}} + W_{\Delta,t}) \odot A_{\text{axon}}$，以无外挂偏置的纯突触投影计算动作分布（含 Gumbel-Max 确定性或随机采样）、下一拍参考价值 $V_t$ 以及顶向下感官预测 $\hat{\mathbf{x}}_{t+1|t}$：

$$
\begin{aligned}
\boldsymbol{\ell}_t &= W^{\text{eff}}_{t, MI}\, \tilde{\mathbf{h}}_t, \qquad T_t = T_{\text{act}} \exp\!\big(0.8\tanh(\langle \mathbf{m}_t, \mathbf{w}_T\rangle)\big), \qquad \pi_t = \operatorname{softmax}(\boldsymbol{\ell}_t / T_t), \\
a_t &= \begin{cases} \arg\max_a (\ell_{t,a}/T_t), & \text{deterministic}, \\ \arg\max_a (\log\pi_{t,a} + G_{t,a}), & \text{Gumbel-CRN}, \end{cases} \qquad V_t = \operatorname{sorted\_sum}_a\!\big(\pi_{t,a}\cdot 2\tanh(0.5\ell_{t,a})\big) + v_{0,t}, \\
\hat{\mathbf{x}}_{t+1|t} &= W^{\text{eff}}_{t, SI}\, \tilde{\mathbf{h}}_t + \operatorname{sorted\_sum}_{a \in M}\!\big(W^{\text{eff}}_{t, SM, \cdot a} \mathbf{1}[a = a_t]\big).
\end{aligned}
$$

### 3.5 纯收益对偶 Rank-Shaped Adam-SNES 与可微 Meta-TBPTT 目标（[`v3_run_experiments.py`](../../../experiments/genomic_agent/v3_run_experiments.py#L246-L350) / [`v3_organism.py`](../../../experiments/genomic_agent/v3_organism.py#L1261-L1290)）

现行 `v3_run_experiments.py` 彻底移除混合适应度配方，严格以纯 `overall_return` 为适应度执行对偶 Rank-Shaped `Adam-SNES`（零反向传播）；同时 `v3_organism.py` 保留全图可微的截断 `run_v3_embryonic_rollout` 作为可选梯度检验与 `280/280` 灵敏度验证引擎：

$$
\begin{aligned}
\tilde{\mathbf{g}}_g &= \frac{1}{2 P_{\text{pairs}} \sigma_g} \sum_{k=0}^{P_{\text{pairs}}-1} \big(u^+_k - u^-_k\big) \boldsymbol{\epsilon}_k, \qquad u_i = \frac{\operatorname{rank}(R_i)}{2 P_{\text{pairs}} - 1} - 0.5, \\
\mathbf{m}^{\text{adam}}_g &= 0.9\,\mathbf{m}^{\text{adam}}_{g-1} + 0.1\big(\tilde{\mathbf{g}}_g - 10^{-4}\boldsymbol{\theta}_{g-1}\big), \qquad \mathbf{v}^{\text{adam}}_g = 0.999\,\mathbf{v}^{\text{adam}}_{g-1} + 0.001\,\tilde{\mathbf{g}}_g^2, \qquad \boldsymbol{\theta}_g = \boldsymbol{\theta}_{g-1} + \alpha_g \frac{\hat{\mathbf{m}}^{\text{adam}}_g}{\sqrt{\hat{\mathbf{v}}^{\text{adam}}_g} + 10^{-8}}.
\end{aligned}
$$

对于可微验证路径 `run_v3_embryonic_rollout`（分段长度 `trunc_len=50`，外层折扣 $\gamma_{\text{pg}} = 0.80$，使用同种子留一基准 $b_{\text{LOO}}$ 与仅驱动策略均值的正交价值头 $V^{\text{orth}}$）：

$$
\mathcal{L}_{\text{chunk}} = -\mathbb{E}\!\left[\big(R_{\text{ret}} - b_{\text{LOO}}\big)_{\text{detach}} \log\pi_t(a_t)\right] + 0.02\,\mathbb{E}\!\left[\|\hat{\mathbf{x}}_{t+1|t} - \mathbf{x}_{t+1}\|_2^2\right] + 0.03\,\operatorname{SmoothL1}\!\left(V^{\text{orth}}_t,\; \operatorname{clamp}(R^{(V)}_t, -2.5, 2.5)\right) - 0.012\,\mathbb{E}[\mathcal{H}(\pi_t)].
$$

---

## 4. 完整基因 / 超参数编码解码全表

> 注：本节给出**现行洁净四方程版本 [`v3_genome.py`](../../../experiments/genomic_agent/v3_genome.py) 精确 `280` 参编码全表**。作为对比，历史 `2026-12-01` 阶段 1.5 的 `280` 参划分曾为 `34 GRN + 102 边界增广节点解码 + 119 H_e=6 边 MLP + 25 全局`（含 `shunt_rheobase_raw` 与 `struct_turnover_logit`），已在 `2026-12-02` 重构中全部废除替换。

### 4.1 固定不可遗传结构常数、统一图槽位与状态初值

| 结构常数 / 缓冲名 | 现行源码精确值 | 定义位置与作用说明 |
|---|---|---|
| `PORT_DIM (P)` / `ACTION_DIM (A)` / `mod_dim` | `12` / `5` / `3` | 感官端口维数、离散动作总数、全局调质通道维数（均锁定以维持参数对齐） |
| `num_neurons (N)` / `V`（默认与扩脑尺度） | 默认 `64`（`V=81`）；`N=32→V=49`, `48→65`, `96→113`, `128→145` | 内部神经元数量及统一有向图总顶点数 $V=P+N+A$ |
| 有效突触槽 `6` 个区块（`BLK_0..BLK_5`） | `S->I (0): 768`, `I->I (1): 4,096`（去自环 `4,032`）, `I->S (2): 768`, `M->I (3): 320`, `M->S (4): 60`, `I->M (5): 320`；合计 **`6,332`**（`N=64`） | 跨尺度槽位：`2,172`（`N=32`）、`3,996`（`N=48`）、`6,332`（`N=64`）、`12,540`（`N=96`）、`20,796`（`N=128`） |
| `N_V3_NODE_CHANNELS` / `N_V3_EDGE_CHANNELS` / `N_V3_GLOBALS` | `15` / `10` / `31` | 节点生物物理解码通道数、边突触可塑性通道数、全局参数总维数 |
| `V3_PARAM_TOTAL` | **`280`** | `GRNHeteroGenome == CollapsedGRNHomoGenome == V3HomoRichRuleGenome == 280` |
| `GRN_STEPS` / `ei_microsteps (K)` | `12` / `12`（$\Delta t = 1/12$） | 出生期旁分泌扩散步数与成年单拍连续协同 ODE 积分微步数 |
| 出生随机数流种子公式（`sample_v3_birth_draws`） | `seed = birth_seed * 104729 + 29` | 顺序采样 `xi_noise ~ N(0,1)^(N,3)`, `u_conn ~ U(0,1)^(V,V)`, `z_graph ~ N(0,1)^(V,V)` |
| `V3OrganismState`（14 项可变运行态） | `h, h_avg, b_homeo (B,N)`, `m, m_bar (B,3)`, `v_0, prev_v (B,1)`, `err_var_ema (B,P)=0.10`, `W_delta, E_trace (B,V,V)`, `prev_x_pred (B,P)`, `prev_h_tilde (B,N)`, `prev_action_onehot (B,A)`, `t_step=0` | 除 `err_var_ema = 0.10` 外，其余所有张量与整数初值严格为 `0` |

### 4.2 `GRNHeteroGenome` & `CollapsedGRNHomoGenome` 精确 `280` 维全参数解码全表

两者共享完全逐字相同的参数结构与初始化种子逻辑（`init_seed * 1009 + 53`）：`39 (Block 1) + 60 (Block 2) + 150 (Block 3) + 31 (Block 4) = 280`。唯一差别在于 `CollapsedGRNHomoGenome` 在 `compute_node_latents` 输出 `z_I` 后将全部 `N` 颗细胞平均坍缩为完全相同的单一表征向量。

| 模块 / 参数名 | 切片与 `shape` | 维数 | 初始化分布中心 / 标准差 | 精确解码公式、钳位边界与生理功能 |
|---|---|---|---|---|
| **Block 1：无坐标 1 跳旁分泌 GRN + 感官/运动潜码（合计 `39` 维）** | — | **`39`** | — | — |
| `g_init` | `(3,)` | `3` | $\mathcal{N}(0, 0.08^2)$ | 全内部细胞出生反应扩散起点基态 $\mathbf{g}_{\text{init}}$ |
| `log_sigma_seed` | `(3,)` | `3` | $\mathcal{N}(-0.25, 0.10^2)$ | 破缺噪声幅 $\sigma_{\text{seed}} = \exp(\operatorname{clamp}(\cdot, -5.0, 0.5))$ |
| `w_self` | `(3, 3)` | `9` | $2.10 I_3 + \mathcal{N}(0, 0.45^2)$ | GRN 细胞内部 3 基因自调控矩阵 $W_{\text{self}}$ |
| `b_grn` | `(3,)` | `3` | $\mathcal{N}(0, 0.06^2)$ | GRN 基础转录偏置 $\mathbf{b}_{\text{grn}}$ |
| `w_nbr` | `(3, 3)` | `9` | $\mathcal{N}(0, 0.75^2)$ | 1 跳环形近邻跨基因旁分泌矩阵 $W_{\text{nbr}}$（Turing / Notch-Delta 侧抑制耦合） |
| `w_mean` | `(3,)` | `3` | $\mathcal{N}(-1.20, 0.25^2)$ | 全群平均场全局竞争稳态系数 $\mathbf{w}_{\text{mean}}$ |
| `alpha_dev_logit` | `(3,)` | `3` | $\mathcal{N}(0.40, 0.15^2)$ | 发育迭代步率 $\boldsymbol{\alpha}_{\text{dev}} = 0.08 + 0.82\,\sigma(\cdot) \in (0.08, 0.90)$ |
| `z_sensory` | `(3,)` | `3` | $\mathcal{N}(0, 1.25^2)$ | 全部 $P$ 个感官端口共享潜码 $\mathbf{z}_S = 1.95\tanh(\cdot) \in (-1.95, 1.95)^3$ |
| `z_motor` | `(3,)` | `3` | $\mathcal{N}(0, 1.25^2)$ | 全部 $A$ 个运动端口共享潜码 $\mathbf{z}_M = 1.95\tanh(\cdot) \in (-1.95, 1.95)^3$ |
| **Block 2：零先验偏差统一节点解码器（合计 `60` 维）** | — | **`60`** | — | $\mathbf{r}^{\text{node}}_u = W_{\text{node}}\mathbf{z}_u + \mathbf{b}_{\text{node}} \in \mathbb{R}^{15}$ |
| `node_w` | `(15, 3)` | `45` | $\mathcal{N}(0, 0.65^2)$ | 从 3D 发育隐空间投影至 15 维生物物理通道对数概率 |
| `node_b` | `(15,)` | `15` | `_v3_node_priors() + N(0, 0.08^2)` | 15 通道细胞盲共享标量先验基线（详见 4.3 节逐维全表） |
| **Block 3：双线性 $H_e=7$ 统一边解码 MLP（合计 `150` 维）** | — | **`150`** | — | $H_e = 7$，输出 `(V, V, 10)`，对所有 `6` 个区块共享单一零偏置边先验 |
| `edge_post_w` | `(7, 3)` | `21` | $\mathcal{N}(0, 1.10^2)$ | 突触后细胞隐码投影 $W_{\text{post}}\mathbf{z}_u$ |
| `edge_pre_w` | `(7, 3)` | `21` | $\mathcal{N}(0, 0.45^2)$ | 突触前细胞隐码投影 $W_{\text{pre}}\mathbf{z}_v$ |
| `edge_bilin_w` | `(7, 3)` | `21` | $\mathcal{N}(0, 0.45^2)$ | 前后潜码双线性交互投影 $W_{\text{bilin}}(\mathbf{z}_u \odot \mathbf{z}_v)$（编码 E→I/I→E 匹配律） |
| `edge_h_b` | `(7,)` | `7` | $\mathcal{N}(0, 0.15^2)$ | 边 MLP 隐层偏置 $\mathbf{b}_h$（隐激活为 $\tanh$） |
| `edge_out_w` | `(10, 7)` | `70` | $\mathcal{N}(0, 0.24^2)$ | 隐层至 10 维边可塑性对数概率投影 $W_{\text{out}}$ |
| `edge_out_b` | `(10,)` | `10` | `_v3_edge_priors() + N(0, 0.10^2)` | 10 通道区块盲统一标量先验基线（详见 4.3 节逐维全表） |
| **Block 4：零预布线全局调质/评价/温度参数 `_V3GlobalParams`（合计 `31` 维）** | — | **`31`** | RNG 种子 `7919` | **所有评价投射矩阵均零均值对称随机初始化，杜绝任何预布线语义** |
| `globals.mod_tau_logit` | `(3,)` | `3` | $\mathcal{N}(0.80, 0.35^2)$ | $\mathbf{r}_{\text{mod}} = 0.05 \exp(6.2\,\sigma(\cdot)) \in (0.05, 24.64)$（调质 ODE 速率） |
| `globals.mod_proj` | `(3, 5)` | `15` | $\mathcal{N}(0, 0.50^2)$ | 恒等透传 $W_{\text{proj}}$（严格零均值对称，连接 5D 评价向量 $\boldsymbol{\phi}_{\text{eval}}$） |
| `globals.mod_bias` | `(3,)` | `3` | $\mathcal{N}(0, 0.05^2)$ | 恒等透传 $\mathbf{b}_{\text{mod}}$ |
| `globals.gamma_logit` | `(1,)` | `1` | $\mathcal{N}(1.80, 0.25^2)$ | $\gamma = 0.05 + 0.93\,\sigma(\cdot) \in (0.05, 0.98)$（TD(0) 折扣率） |
| `globals.v_base_lr_logit` | `(1,)` | `1` | $\mathcal{N}(-2.50, 0.30^2)$ | $\eta_{v_0} = 0.30\,\sigma(\cdot) \in (0, 0.30)$（标量基线价值 $v_0$ 学习率） |
| `globals.h_avg_rate_logit` | `(1,)` | `1` | $\mathcal{N}(-1.60, 0.25^2)$ | $r_{\bar{h}} = 0.01 + 0.24\,\sigma(\cdot) \in (0.01, 0.25)$（发射率去均值 EMA 速率） |
| `globals.action_temp_raw` | `(1,)` | `1` | $\mathcal{N}(-2.20, 0.20^2)$ | $T_{\text{act}} = 0.08 + 0.72\,\sigma(\cdot) \in (0.08, 0.80)$（基础策略温度） |
| `globals.temp_mod_w` | `(3,)` | `3` | $\mathcal{N}(0, 0.15^2)$ | 恒等透传 $\mathbf{w}_T$（LC-NE 蓝斑调质乘性控温权重） |
| `globals.mod_desens_logit` | `(1,)` | `1` | $\mathcal{N}(0.60, 0.35^2)$ | $r_{\text{desens}} = 0.02 \exp(6.2\,\sigma(\cdot)) \in (0.02, 9.855)$（GPCR 脱敏基线追踪速率） |
| `globals.surp_scale_raw` | `(1,)` | `1` | $\mathcal{N}(0.20, 0.20^2)$ | $\text{surp\_scale} = 0.20 + 2.50\,\sigma(\cdot) \in (0.20, 2.70)$ |
| `globals.surp_var_rate_logit` | `(1,)` | `1` | $\mathcal{N}(-1.80, 0.25^2)$ | $\eta_{\text{var}} = 0.02 + 0.25\,\sigma(\cdot) \in (0.02, 0.27)$ |

### 4.3 全部 15 个节点通道与 10 个边通道逐维解码规格（[`v3_genome.py`](../../../experiments/genomic_agent/v3_genome.py#L107-L173)）

#### (A) 15 维节点生物物理通道（`_decode_v3_node_channels`）

| 通道索引 | 解码物理量名 | `_v3_node_priors()` 先验值 | 精确解码公式 | 值域与物理含义 |
|---|---|---|---|---|
| `0` | `tau` | `0.0` | $0.01 + 0.98\,\sigma(1.8\, r_0)$ | $(0.01, 0.99)$；由 $r_{\text{mem}} = -\ln(\operatorname{clamp}(\tau, 10^{-4}, 0.995))$ 化为漏电导 |
| `1` | `ei_sign` | `0.0`（50/50 无偏先验） | $\tanh(2.5\, r_1)$ | $(-1, 1)$；$p_{\text{exc}} = \frac{1+\text{ei\_sign}}{2}$ 同时决定 `I->I` Dale 极性与 `S/M<-I` 皮层锥体投射门控 |
| `2` | `homeo_target` | `-2.2`（`~0.035`） | $0.35\,\sigma(r_2)$ | $(0, 0.35)$；严格非负稀疏发射率稳态目标 |
| `3` | `homeo_rate` | `-3.0`（`~0.0066`） | $0.002 + 0.098\,\sigma(r_3)$ | $(0.002, 0.10)$；稳态偏置适应率 |
| `4` | `base_drive` | `0.0`（无偏中心） | $1.50\,\tanh(0.6\, r_4)$ | $(-1.50, 1.50)$；细胞静息外部驱动基流 |
| `5` | `exc_gain` | `0.60`（`~1.19`） | $\operatorname{softplus}(r_5) + 0.15$ | $(0.15, +\infty)$；AMPA 输入增益系数 |
| `6` | `ampa_max` | `0.40`（`~3.79`） | $0.50 + 5.50\,\sigma(r_6)$ | $(0.50, 6.00)$；AMPA 电导上限（无量纲，与 $r_{\text{mem}}$ 可加） |
| `7` | `shunt_gain` | `0.0`（`12.5` 中点） | $25.0\,\sigma(r_7)$ | $(0, 25.0)$；接收 `I` 群平方活动分流抑制系数 |
| `8` | `node_lr_scale` | `0.55`（`~1.005`） | $\operatorname{softplus}(r_8)$ | $(0, +\infty)$；作为突触后细胞学习率乘子并乘进 $\eta_{\text{base}}$ |
| `9..11` | `mod_emit_proj` | `[0.0, 0.0, 0.0]` | $2.0\,\tanh(0.5\, r_{9:12})$ | $(-2, 2)^3$；神经元向三维调质系统局部反馈投影 |
| `12..14` | `mod_rec_gain` | `[0.0, 0.0, 0.0]` | $3.0\,\tanh(0.6\, r_{12:15})$ | $(-3, 3)^3$；细胞对调质瞬态 $\Delta\mathbf{m} = \mathbf{m}-\bar{\mathbf{m}}$ 的离子电导接收增益 |

#### (B) 10 维边突触可塑性通道（`_decode_v3_edge_channels`）

| 通道索引 | 解码物理量名 | `_v3_edge_priors()` 先验值 | 精确解码公式 | 值域与物理含义 |
|---|---|---|---|---|
| `0` | `conn_prob` | `-0.5`（`~0.39`） | $0.05 + 0.90\,\sigma(r_0)$ | $(0.05, 0.95)$；决定 `I->I` 稀疏结构连接概率（接口块按 `valid_mask` 全连接） |
| `1` | `init_std` | `-1.8`（`~0.265`） | $0.01 + 1.80\,\sigma(r_1)$ | $(0.01, 1.81)$；出生权重正态采样标准差缩放因子（再除以 $\sqrt{f_{uv}}$） |
| `2` | `elig_lambda` | `-1.2`（`~0.222`） | $0.96\,\sigma(r_2)$ | $(0, 0.96)$；局部 Hebbian 外积资格迹 $E_{t,uv}$ 指数衰减记忆系数 |
| `3` | `decay_loss_logit / decay_loss` | `-2.4`（`~0.0384`） | $0.001 + 0.449\,\sigma(r_3)$ | $(0.001, 0.45)$；调质绝对幅 $|\mu_{\text{eff}}|$ 门控权重遗忘衰减基率 |
| `4` | `edge_lr` | `-0.5`（`~5.689`） | $12.0\,\operatorname{softplus}(r_4)$ | $(0, +\infty)$；未除扇入的原始边学习率，发展期固定除以出生扇入 $f_{uv}$ |
| `5` | `oja_decay` | `-3.0`（`~0.0121`） | $0.25\,\operatorname{softplus}(r_5)$ | $(0, +\infty)$；Oja 平方活动竞争衰减项系数 $\text{oja}\cdot\psi_{\text{post}}^2$ |
| `6` | `b_plast` | `0.0`（零偏先验） | $2.0\,\tanh(0.6\, r_6)$ | $(-2.0, 2.0)$；无调质条件下的基础 Hebbian 漂移系数 |
| `7..9` | `edge_mod_gain` | `[0.0, 0.0, 0.0]` | $2.5\,\tanh(0.5\, r_{7:10})$ | $(-2.5, 2.5)^3$；对全局三维调质 $\mathbf{m}_t$ 的局部突触可塑性调制权重 |

### 4.4 竞争等参对照 `V3HomoRichRuleGenome`（`280p`）与 `0p` 手工基线参数全表

`V3HomoRichRuleGenome`（初始化种子 `init_seed * 1009 + 127`）严格维持 `15 + 54 + 1 + 31 + (40+8+24+3) + (70+10+20+2) + 2 = 280` 维参数：全部内部与接口节点共享同一 15 维细胞向量，全部 6 个图区块各自采用行一致的边表，并将剩余 `179` 参全部投资于两个非线性全局控制/可塑性规则头。

| 参数分组 / 名称 | `shape` | 维数 | 初始化分布 | 精确解码与运行期连接说明 |
|---|---|---|---|---|
| `homo_cell_vec` | `(15,)` | `15` | `_v3_node_priors() + N(0, 0.50^2)` | 复制到全脑 $V$ 个顶点后按 4.3(A) 统一解码，故全脑细胞 100% 同质（零 E/I 分化与零 $\tau$ 谱宽） |
| `homo_edge_table` | `(6, 9)` | `54` | `_v3_edge_priors()[1:] + N(0, 0.55^2)` | 对应 `6` 个有向区块的边通道 `1..9`，按 `block_ids` 广播后按 4.3(B) 解码 |
| `ii_conn_logit` | `(1,)` | `1` | `_v3_edge_priors()[0:1] + N(0, 0.90^2)` | 仅控制 `BLK_I_TO_I (1)` 连接率（其余 5 个区块在 `col0_full` 固定填 `6.0`，`conn_prob ≈ 0.9478`，并受 `valid_mask` 全连通掩码限制） |
| `globals.*` | `_V3GlobalParams` | `31` | 与 4.2 Block 4 完全一致（RNG 种子 `7919`） | 同上 `31` 参 |
| `mod_w1 / mod_b1 / mod_w2 / mod_b2` | `(8,5), (8,), (3,8), (3,)` | `75` | `w1~0.25, b1~0.10, w2~0.20, b2~0.05` 零均值高斯 | 非线性调质 MLP $5\to 8(\tanh)\to 3$：输入 $[\bar{h}^{(k)}, \sigma_h^{(k)}, \overline{|h|}^{(k)}, \delta^{(k)}, \text{surprise}_t]$，输出经增益加到 $\mathbf{m}^{(k)}_{\text{drv}}$ |
| `edge_w1 / edge_b1 / edge_w2 / edge_b2` | `(10,7), (10,), (2,10), (2,)` | `102` | `w1~0.22, b1~0.10, w2~0.16, b2~0.05` 零均值高斯 | 非线性边规则 MLP $7\to 10(\tanh)\to 2$：输入 $[E_{t,uv}, O_{t,uv}, W_{\Delta, t-1, uv}, f_{uv}^{-1}, \mathbf{m}_t]$，两维输出分别调制 $\mu_{t,uv}$ 与 $d^{\text{eff}}_{\text{loss}, uv}$ |
| `homo_rule_gains` | `(2,)` | `2` | $\mathcal{N}(-2.50, 0.40^2)$ | `mod_rule_gain = softplus(·[0])`, `edge_rule_gain = softplus(·[1])`（均 `≈ 0.08` 温和起点） |

**`0p` 手工基线 `build_v3_handcrafted_baseline`（[`v3_organism.py`](../../../experiments/genomic_agent/v3_organism.py#L1734-L1863)）**：
- 50/50 硬划分 `ei_sign`（前半 `I` 为 `+1.0`，后半 `-1.0`）；全部节点固定 `tau=0.55`, `homeo_target=0.05`, `homeo_rate=0.01`, `base_drive=-0.20`, `exc_gain=1.5`, `ampa_max=4.0`, `shunt_gain=0.0`, `node_lr_scale=1.0`, `mod_emit_proj=mod_rec_gain=0`。
- `conn_prob=0.30`；按块手工 `init_std`: `S->I=0.75`, `I->I=0.20`, `I->S=0.15`, `M->I=0.20`, `M->S=0.05`, `I->M=0.03`；`edge_lr`: `S->I=0.25`, `I->I=0.5`, `I->S=4.0`, `M->S=2.0`, `M->I=0.0`, `I->M=24.0`；`decay_loss`: `I->S=M->S=0.01`, `I->M=0.015`, `S->I=0.02`, `I->I=M->I=0.04`；`elig_lambda`: 仅 `I->I=M->I=0.50` 其余 `0`；`b_plast`: `I->S=M->S=1.0` 其余 `0`；`edge_mod_gain`: `I->I[0]=0.80, I->M[0]=1.40`；`oja_decay`: `S->I=I->I=I->M=0.02`；全局固定 `mod_rate=[16, 10, 18]`, `mod_proj[0,0]=1.5, mod_proj[1,4]=0.8`, `gamma=0.90`, `v_base_lr=0.02`, `h_avg_rate=0.05`, `action_temp=0.14`, `mod_desens_rate=7.0`, `surp_scale=1.0`, `surp_var_rate=0.08`。

### 4.5 现行演化超参数、历史训练超参数与 NVRTC 运行约束

- **现行纯收益对偶 Rank-Shaped Adam-SNES 超参数（`V3TrainConfig` in [`v3_run_experiments.py`](../../../experiments/genomic_agent/v3_run_experiments.py#L90-L108)）**：`num_neurons=64`、`init_pop=128`（初筛随机 `128` 基因组 x `2` 出生 `birth_seeds=[5000, 5001]`）、`evo_gens=160`、`evo_pop_pairs=32`（每代 `64` 对偶子代 + `1` 中心 = `65` 候选，`chunk_cands=65`）、`evo_birth_reps=2`、`evo_sigma: 0.22 -> 0.03` 线性退火、`evo_lr: 0.08 -> 0.025` 线性退火、`dev_eval_birth_reps=4`（终选 `init_best / evo_mid / evo_best / evo_center` 4 选 1），总预算相当于约 `128*2*5 + 160*65*2*5 + 4*4*5 = 105,360` 次开发生命期（5 个种子）。
- **历史阶段 1.5 JSON 记录之训练超参数（仅作解读第 5 节归档 JSON 用）**：`meta_steps_p1=8, meta_steps_p2=4, meta_batch_reps=3, meta_trunc_len=50, meta_lr_p1=0.004, meta_lr_p2=0.003, evo_gens_p1=24, evo_gens_p2=12, evo_pop_pairs=20, evo_birth_reps=2, evo_chunk_cands_default=41, evo_chunk_cands_rich=21, evo_sigma=(0.18->0.07->0.025), evo_lr=0.06, dev_eval_birth_reps=4, detach_pred_from_h=True`。
- **NVRTC 运行与缓存配置（[`v3_cuda_kernel.py`](../../../experiments/genomic_agent/v3_cuda_kernel.py#L82-L203)）**：硬上限 `MAX_P=32, MAX_N=128, MAX_A=16`（满足 `V=P+N+A` 以共享内存单块 `128` 线程常驻推演）；默认缓存目录 `%TEMP%\agi_nvrtc_cache`（支持 `AGI_NVRTC_CACHE_DIR` 指定与 `AGI_NVRTC_DISABLE_CACHE=1` 关闭），按 `nvrtc64_*.dll | torch.version.cuda | sm_XY | SHA256(src)` 生成原子 `.cubin`（失败回退 `compute_XY` `.ptx`）。

---

## 5. 核心实测结果、消融控制与诚实边界

> [!IMPORTANT]
> 本节所有实测数值均由程序化读取 [`docs/evidence/genomic-agent-v3/`](../../evidence/genomic-agent-v3/README.md) 下三份 `2026-12-01` 冻结 JSON（`n=20` 未见种子 `5201..5220`）逐字核验；同时如实逐条列出 `2026-12-02` 检出导致该版本标为**作废参考**的全部 `8` 项隐性拐杖，以及历史证据中全部失败、打平与反超细节。

### 5.1 阶段 1 失败复盘（`2026-12-01` 早版为何在统一图翻车）

在阶段 1.5 修正之前，初版零拐杖 `v3` 在混合测试上遭遇严重失败（[证据 README 第 1 节](../../evidence/genomic-agent-v3/README.md)）：
1. **线性边解码谱宽坍缩**：`I->M` 读出衰减跨度 `im_decay_span` 被压缩至 `0.006`，无法自发分离快短期规则读出与慢稳态输出；
2. **`rpe_in.abs()` 无差别误清记忆**：在零奖惩帧由感官惊奇制造高达 `shunt = 0.9357` 的虚假高分流复位，直接抹除 `WAIT` 期工作记忆；
3. **非受限 `I->I` 分流鼓励全抑作弊**：未受单胞体快速时间常数与严格 Dale 极性约束的 `I->I` 分流抑制奖励全脑同质 `0E/64I`；导致阶段 1 上 `v3_grn_hetero` 在主指标上**显著负于**同参数 `v3_homo_rich_rule`（`p_holm = 6.3e-5 / 1.3e-5`）。

### 5.2 阶段 1.5 `n=20` 冻结归档全表与 `2026-12-02` 审出的 `8` 项隐性拐杖

#### (A) `exp1` 混合时程连续回访实测全表（`765` 拍，`delay ∈ {0, 1, 2, 4}`，[`exp1_mixed_revisit_280p_20seed.json`](../../evidence/genomic-agent-v3/exp1_mixed_revisit_280p_20seed.json)）

全臂 `genome_param_parity = 280`（手工除外）、`synapse_slots = 6,332`、`turnover_events = 19`、`dual_perm_max_diff = 0.0`、`audit_flags: competitor_beats_or_ties_focal = [], causal_control_failures = []`：

| 实验臂 (`n=20`) | 发育解剖谱（`E/I` · $\tau$ · `im_decay` · `dev_fit`） | `post_switch_return` ↑ | `novel_steps` ↓ | `revisit_first4_acc` ↑ | `old_return_first3_acc` ↑ | `zero_delay` / `long_delay` ↑ | `probe_eff` ↑ | `pred_mse_drop` ↑ | 相对 `v3_grn_hetero` 主检验（$d_z$ / `p_holm`） |
|---|---|---|---|---|---|---|---|---|---|
| **`v3_grn_hetero`** | `35E/29I` · `[0.0780, 0.9109]` · `[0.9961, 0.9973]` · `+1.0032` | **`+0.1407 ± 0.0106`** | **`72.0812 ± 6.8258`** | **`0.6479 ± 0.0513`** | **`0.6542 ± 0.0890`** | **`0.8284` / `0.8101`** | **`0.5013 ± 0.0229`** | `+0.0481 ± 0.0648` | 焦点臂（`era0_late_acc = 0.8921`, `delay_commit_acc = 0.8235`, `overall = +0.1128`） |
| `v3_collapsed_homo` | `64E/0I` · `0.7457` · `0.9983` · `-1.0351` | `-0.0185 ± 0.0152` | `129.5188 ± 7.3100` | `0.4260 ± 0.0650` | `0.4271 ± 0.0953` | `0.3570` / `0.4778` | `0.3014 ± 0.0244` | `+0.1265 ± 0.0525` | 显著落后：差 `+0.1592 ± 0.0115`, $d_z=+6.5001$, `p_holm = 1.3e-5`（`old3` 亦差 `+0.2271`, `p_exact=4e-6`） |
| `v3_homo_rich_rule` | `64E/0I` · `0.6302` · `0.9851` · `-1.3988` | `-0.0489 ± 0.0159` | `142.7063 ± 5.1130` | `0.4177 ± 0.0533` | `0.4396 ± 0.0595` | `0.2902` / `0.4109` | `0.2404 ± 0.0257` | **`+0.1950 ± 0.0610`** | 显著落后：差 `+0.1896 ± 0.0129`, $d_z=+6.8756$, `p_holm = 1.3e-5`（*注：`pred_mse_drop` 反高出 `+0.1469`, `p=3.8e-5`*） |
| `no_turnover`（关周转） | 同 `v3_grn_hetero` | `+0.1405 ± 0.0098` | `71.3187 ± 6.5254` | `0.6458 ± 0.0498` | `0.6542 ± 0.0884` | `0.8304` / `0.8088` | `0.4998 ± 0.0222` | `+0.0480 ± 0.0677` | **阴性打平**：差 `+0.0002 ± 0.0021`, $d_z=+0.0469$, `p_holm = 0.836758`（成年结构周转无净贡献） |
| `zero_h_delay` | — | `-0.0692 ± 0.0111` | `145.2000 ± 3.4370` | `0.2969 ± 0.0473` | `0.3042 ± 0.0563` | `0.4867` / `0.2694` | `0.2088 ± 0.0172` | `+0.0678 ± 0.0608` | 因果崩塌：差 `+0.2099 ± 0.0105`, $d_z=+9.3266$, `p_holm = 1.3e-5` |
| `shuffled_feedback` | — | `-0.1145 ± 0.0069` | `149.3187 ± 1.4259` | `0.2250 ± 0.0309` | `0.2375 ± 0.0401` | `0.1854` / `0.2054` | `0.1224 ± 0.0103` | `-0.0413 ± 0.0728` | 因果崩塌：差 `+0.2552 ± 0.0154`, $d_z=+7.7413$, `p_holm = 1.3e-5` |
| `handcrafted` (`0p`) | 固定标量 | `-0.1408 ± 0.0069` | `149.1312 ± 1.4889` | `0.2146 ± 0.0372` | `0.2250 ± 0.0578` | `0.3368` / `0.2227` | `0.0787 ± 0.0098` | `+0.0844 ± 0.0658` | 显著落后：差 `+0.2815 ± 0.0102`, $d_z=+12.9593$, `p_holm = 1.3e-5` |
| `static_freeze` | — | `-0.1704 ± 0.0069` | `150.0000 ± 0.0000` | `0.2573 ± 0.0464` | `0.2271 ± 0.0725` | `0.2465` / `0.2060` | `0.0479 ± 0.0145` | `-0.0529 ± 0.0897` | 因果崩塌：差 `+0.3111 ± 0.0132`, $d_z=+11.0680$, `p_holm = 1.3e-5` |

#### (B) `exp2` 纯黑窗多尺度无拐杖世界实测全表（`840` 拍，`delay ∈ {1, 2, 4}`，[`exp2_multiscale_no_crutch_280p_20seed.json`](../../evidence/genomic-agent-v3/exp2_multiscale_no_crutch_280p_20seed.json)）

全臂 `turnover_events = 20`、`dual_perm_max_diff = 0.0`、`audit_flags: []`：

| 实验臂 (`n=20`) | 发育解剖谱（`E/I` · $\tau$ · `im_decay` · `dev_fit`） | `post_switch_return` ↑ | `novel_steps` ↓ | `delay_commit_acc` ↑ | `old_return_first3_acc` ↑ | `probe_eff` ↑ | `pred_mse_drop` ↑ | 相对 `v3_grn_hetero` 主检验（$d_z$ / `p_holm`） |
|---|---|---|---|---|---|---|---|---|
| **`v3_grn_hetero`** | `36E/28I` · `[0.0783, 0.9073]` · `[0.8392, 0.9970]` (`span=0.1578`) · `+0.1127` | **`+0.0769 ± 0.0123`** | **`109.9562 ± 9.2209`** | **`0.7098 ± 0.0323`** | `0.4042 ± 0.1359` | **`0.4597 ± 0.0247`** | `+0.0796 ± 0.0304` | 焦点臂（`era0_late_acc = 0.8827`, `overall = +0.0637`） |
| `v3_collapsed_homo` | `64E/0I` · `0.7589` · `0.9976` · `-0.7580` | `+0.0272 ± 0.0146` | `140.3750 ± 12.8270` | `0.6010 ± 0.0376` | **`0.4583 ± 0.1256`** | `0.3922 ± 0.0293` | **`+0.0902 ± 0.0364`** | 主回报显著落后：差 `+0.0497 ± 0.0106`, $d_z=+2.1956$, `p_holm = 1.3e-5`；*`old3`（差 `-0.0542`, `p=0.308868`）与 `pred_mse_drop`（差 `-0.0106`, `p=0.589996`）统计打平* |
| `v3_homo_rich_rule` | `64E/0I` · `0.7046` · `0.9842` · `-1.5678` | `+0.0043 ± 0.0145` | `155.6312 ± 10.8265` | `0.5388 ± 0.0386` | `0.4000 ± 0.1178` | `0.3608 ± 0.0328` | `+0.0389 ± 0.0410` | 显著落后：差 `+0.0725 ± 0.0118`, $d_z=+2.8693$, `p_holm = 1.3e-5` |
| `no_turnover` | 同 `v3_grn_hetero` | **`+0.0796 ± 0.0107`** | `109.0563 ± 9.0337` | `0.7143 ± 0.0337` | `0.4500 ± 0.1377` | `0.4607 ± 0.0241` | `+0.0761 ± 0.0305` | **阴性打平（数值微高）**：`v3 - no_turnover = -0.0028 ± 0.0050`, $d_z=-0.2577$, `p_holm = 0.292797` |
| `zero_h_delay` | — | `-0.0736 ± 0.0056` | `188.5000 ± 2.3377` | `0.2614 ± 0.0109` | `0.2292 ± 0.0726` | `0.1508 ± 0.0105` | `+0.0910 ± 0.0455` | 因果崩塌：差 `+0.1504 ± 0.0151`, $d_z=+4.6485$, `p_holm = 1.3e-5` |
| `shuffled_feedback` | — | `-0.0867 ± 0.0050` | `188.5125 ± 1.8827` | `0.2175 ± 0.0098` | `0.2458 ± 0.0429` | `0.1403 ± 0.0098` | `-0.0453 ± 0.0392` | 因果崩塌：差 `+0.1636 ± 0.0142`, $d_z=+5.3790$, `p_holm = 1.3e-5` |
| `handcrafted` (`0p`) | 固定标量 | `-0.1138 ± 0.0048` | `189.4938 ± 0.5882` | `0.2546 ± 0.0123` | `0.2083 ± 0.0544` | `0.1026 ± 0.0115` | `+0.0564 ± 0.0605` | 显著落后：差 `+0.1906 ± 0.0123`, $d_z=+7.2739$, `p_holm = 1.3e-5` |
| `static_freeze` | — | `-0.1534 ± 0.0091` | `189.9938 ± 0.0131` | `0.1937 ± 0.0157` | `0.1625 ± 0.0600` | `0.0467 ± 0.0086` | `+0.0071 ± 0.0396` | 因果崩塌：差 `+0.2302 ± 0.0164`, $d_z=+6.5887$, `p_holm = 1.3e-5` |

#### (C) `exp3` 25% 亚群静默敲除与 `N=32..128` 零样本扩脑（[`exp3_lesion_and_zeroshot_scale_20seed.json`](../../evidence/genomic-agent-v3/exp3_lesion_and_zeroshot_scale_20seed.json)）

基于 `exp1` 锁定检查点（注意：本只读归档 JSON 仅包含 Part A 与 Part B，不含现行 [`v3_run_experiments.py`](../../../experiments/genomic_agent/v3_run_experiments.py#L1076-L1147) 新增的 Part C 抗拐杖压力盲测结果）：

1. **Part A：25%（`16/64`）亚群功能静默（`eval_births=4`, `n=20`）**：
   - `intact`：`post_switch_return = +0.1400 ± 0.0098`, `novel_steps = 71.9938 ± 8.2002`, `delay_commit = 0.8221`, `revisit_first4 = 0.6573`, `probe_eff = 0.5005`；
   - `drop_fast_plast`：`+0.0260 ± 0.0130`, `novel_steps = 99.0687 ± 8.2954`, `delay_commit = 0.5691`, `revisit_first4 = 0.4229`, `probe_eff = 0.3619`（相对 `intact` 掉 **`-0.1140`, $d_z=+3.9288$, `p_holm=8e-6`**）；
   - `drop_scaffold`（最高 $\tau$ 慢群）：`+0.0813 ± 0.0124`, `novel_steps = 96.2875 ± 6.4538`, `delay_commit = 0.6877`, `revisit_first4 = 0.5312`（掉 **`-0.0587`, $d_z=+3.4132$, `p_holm=8e-6`**）；
   - `drop_random`（4 次均值）：`+0.1003 ± 0.0111`, `novel_steps = 83.3219 ± 6.1895`, `delay_commit = 0.7374`, `revisit_first4 = 0.5734`（掉 `-0.0397`, $d_z=+3.6909$, `p_holm=8e-6`）；
   - `drop_inhibitory`（静默 `16/29` 抑神经元）：`+0.1381 ± 0.0095`, `novel_steps = 71.2750 ± 6.4817`, `delay_commit = 0.8188`, `revisit_first4 = 0.6219`（**主回报无显著损伤**：差 `-0.0019`, $d_z=+0.1919$, `p_holm = 0.397512`；仅 `revisit_first4` 跌 `-0.0354`, `p_exact = 0.04509`——剩余 `13` 颗抑制神经元保留了分布式冗余）。

2. **Part B：`N=32 -> 48 -> 64 -> 96 -> 128` 零重训扩脑（`2,172 -> 20,796` 突触，`eval_births=2`, 全尺度 `dual_perm_max_diff = 0.0`）**：

| 尺度 `N`（`slots`） | `v3_grn_hetero`（`psr` / `steps` / `rev4` / `z0` / `ldl`） | `v3_homo_rich_rule`（`psr` / `steps` / `rev4`） | `v3_collapsed_homo`（`psr` / `steps` / `rev4`） | 焦点臂领先差（均 `p_holm = 4e-6`） |
|---|---|---|---|---|
| `N=32` (`2,172`) | **`+0.0882±0.0188`** / **`86.375`** / **`0.5208`** / **`0.7166`** / **`0.6943`** | `-0.0784±0.0155` / `146.2125` / `0.3292` | `-0.0591±0.0135` / `145.3625` / `0.3521` | vs rich `+0.1666` ($d_z=4.6831$)；vs col `+0.1473` ($d_z=4.1927$) |
| `N=48` (`3,996`) | **`+0.1242±0.0122`** / **`78.275`** / **`0.5896`** / **`0.8095`** / **`0.7668`** | `-0.0613±0.0129` / `141.9375` / `0.3604` | `-0.0367±0.0191` / `139.0500` / `0.3833` | vs rich `+0.1855` ($d_z=5.4746$)；vs col `+0.1609` ($d_z=3.9492$) |
| `N=64` (`6,332`) | **`+0.1372±0.0140`** / **`72.1375`** / **`0.6021`** / **`0.8137`** / **`0.8060`** | `-0.0538±0.0128` / `145.1375` / `0.4021` | `-0.0226±0.0138` / `135.9875` / `0.3979` | vs rich `+0.1910` ($d_z=6.3289$)；vs col `+0.1598` ($d_z=7.8021$) |
| `N=96` (`12,540`) | **`+0.1561±0.0099`** / **`65.7125`** / **`0.7146`** / **`0.8710`** / **`0.8417`** | `-0.0421±0.0129` / `142.7875` / `0.4167` | `-0.0073±0.0187` / `131.4000` / `0.4708` | vs rich `+0.1981` ($d_z=6.5022$)；vs col `+0.1634` ($d_z=4.2343$) |
| `N=128` (`20,796`) | **`+0.1614±0.0095`** / **`63.7625`** / **`0.7271`** / **`0.8902`** / **`0.8581`** | `-0.0324±0.0145` / `145.4875` / `0.4562` | `-0.0042±0.0151` / `127.5500` / `0.4083` | vs rich `+0.1938` ($d_z=6.6437$)；vs col `+0.1656` ($d_z=5.1516$) |

#### (D) `2026-12-02` 审出的全部 8 项隐性脚手架 / 拐杖（作废原因与现行代码禁词清洗）

`2026-12-02` 源码级反过拟合审计逐条查明上述 `2026-12-01` 阶段 1.5 版（即上表 JSON 的真实生成引擎）仍依赖 `8` 类生物不自然脚手架（见 [`design.md`](../../design.md#43-%E4%BA%BA%E5%B7%A5%E6%8B%90%E6%9D%96%E6%B8%85%E9%9B%B6%E4%B8%8E%E7%BA%A2%E7%BA%BF%E5%8F%B0%E8%B4%A6) 与 [`test_genomic_agent_v3.py`](../../../experiments/genomic_agent/tests/test_genomic_agent_v3.py#L651-L694)）：

| 编号 | 历史拐杖名称 | 阶段 1.5 具体实现残留（已废弃） | `2026-12-02` 洁净重构清除方式与禁词拦截 |
|---|---|---|---|
| `1` | 器官区块表与硬边界偏置 | `_v3_organ_tract_baseline`、`_v3_apply_organ_node_protocol` 注入先验区块偏置 | 改用单一全盲 `_v3_node_priors` 与 `_v3_edge_priors`，禁止上述符号 |
| `2` | 预布线调质语义通道 | 非零均值偏置诱导特定通道专司 RPE/惊奇 | 强制 `mod_proj ~ N(0, 0.50^2)`、`mod_bias ~ N(0, 0.05^2)`、`temp_mod_w ~ N(0, 0.15^2)` 对称零均值 |
| `3` | 两遍 `h_pre` 反事实倒带 | 保留 `h_pre / v_pre` 双遍前向回放及内部多相断点切分（`fast_rc`, `omit_drop`, `sal_thresh`, `shunt_rheobase`） | 改用真正单程连续协同 ODE（$K=12, \Delta t=1/12$），移除所有断点阈值与倒带 |
| `4` | `logsumexp` 伪价值 / `r_avg` 均奖漂移 / 外挂动作偏置 `b_m` | 额外动作学习头 `b_m`、`q_bias_lr` 与奖赏滑动基线 `r_avg` | 删除 `b_m / q_bias_lr / r_avg`，全权归由纯突触 `W_MI @ h_tilde` + 动作不变标量 $v_0$ |
| `5` | 免费全局方差压制与 `r_mem` 写扼流 | `h_norm_eps`, `inv_norm_bvv`, `lat_inh_gain`, `lat_std_gain`, `0.25 * h_var`, `h_rew_avg`, `h_rew_var` | 删除全局方差平滑与写扼流项，仅保留真实中间神经元 `W_I @ h^2` Hill-2 GABA 分流 |
| `6` | 负稳态目标与全局敲除重标定 | 允许稳态目标下探负值，且运行期动态按现存边重算扇入 `ev_any / ev_gate` | 锁定非负 `homeo_target ∈ (0, 0.35)`，并将 `block_fan_in` 固定于出生瞬间（`0.00%` 敲除重标定） |
| `7` | 分器官三分支可塑性 + 离散 `topk` + 接口 FP64 | 不同器官使用分支化更新、结构周转 `U_struct` / `topk` 及 `.to(torch.float64)` 累加与 `0.005 / 0.018 / 0.70 * torch.tanh` 常数 | 全图 `6,332` 边绝对共享单一方程 4，全程纯 FP32 + `sorted_sum` 置换不变求和，禁 `float64` |
| `8` | 7 项人工拼盘适应度与 `detach_pred_from_h` | 以 7 项任务指标人为加权拼装发展适应度并强行截断预测反向边 | 现行 `v3_run_experiments.py` 改为单一纯粹的 `overall_return` 适应度 |

### 5.3 诚实边界与未解决局限

1. **阶段 1.5 JSON 的历史有效性与待补全现实**：[`docs/evidence/genomic-agent-v3/*.json`](../../evidence/genomic-agent-v3/README.md) 证明了无坐标 GRN + E/I 多时间尺度在消除 `C1+C2+C3` 后的机制优势，但受上述 8 项脚手架污染已被作废；**现行无拐杖洁净 4 方程代码（[`v3_genome.py`](../../../experiments/genomic_agent/v3_genome.py)、[`v3_organism.py`](../../../experiments/genomic_agent/v3_organism.py)）尚缺新的全量 `n=20` 冻结盲测 JSON 归档**（`run_dev_smoke` 与全套 `exp1..3` 仍待在安全空闲时段重新运行并归档）。
2. **`no_turnover` 结构周转零增量**：在阶段 1.5 的 `exp1`（`p_holm = 0.8368`）与 `exp2`（`p_holm = 0.2928`）中，关掉成年结构周转与完整开启统计打平，且现行洁净 4 方程版已彻底移除结构周转模块。
3. **`drop_inhibitory` 冗余与主线方法学转折**：`16/29` 抑神经元静默对主回报无统计伤害（`p_holm = 0.3975`）。更根本的是，即便在洁净 4 方程 `v3` 中，仍保留了独立特权感官预测误差端及高维 `W_MI` 读出矩阵——这直接驱动后续研究在 `2026-12-03` 放弃生物 RC 微步框架，全面转向去生物化极简有向图与“照妖镜”无读出空间组织（见 [`design.md`](../../design.md)）。

---

## 6. 完整可复现命令与验证门禁

> [!CAUTION]
> 1. **严禁直接运行未带保护的重训覆写**：[`v3_run_experiments.py`](../../../experiments/genomic_agent/v3_run_experiments.py#L845-L945) 默认将实验输出直接写入 [`docs/evidence/genomic-agent-v3/`](../../evidence/genomic-agent-v3/README.md)。若不慎携带 `--overwrite` 运行 `--exp all`，将会覆写 `2026-12-01` 字节锁定历史快照，**执行前务必先备份归档目录或改写输出路径**。
> 2. **GPU 资源互斥注意**：下述离线 CPU 回归单测全程不触发 CUDA 内核（第 `10` 项 NVRTC 测试带 `@pytest.mark.skipif(not torch.cuda.is_available())`，如背景 GPU 正在繁忙运行请按 `-k "not nvrtc"` 过滤）。

1. **运行现行无拐杖 4 方程 `v3` 离线 CPU 单元测试（跳过 NVRTC GPU 项，共 9 项纯 CPU 单测 + 27 项历史拐杖禁用词扫描）**：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_genomic_agent_v3.py -k "not nvrtc"
```

2. **包含第 10 项 NVRTC CUDA 内核逐位等价性与纯 FP32 双端置换检验的完整 `10` 项单测（仅限 GPU 空闲时运行）**：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_genomic_agent_v3.py
```

3. **Gate 1 开发种子洁净 4 方程演化冒烟检验（仅在 `DEV_WORLD_SEEDS = 5101..5105` 运行，不写入 `docs/evidence/`）**：

```powershell
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v3_run_experiments --exp smoke --device cuda
```

4. **全流程盲测命令参考（需确认未冲突历史归档后再在独立目录启用）**：

```powershell
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v3_run_experiments --exp all --device cuda --overwrite
```

5. **只读核验 `docs/evidence/genomic-agent-v3/` 历史归档 JSON 字节完整性与 SHA-256 校验（对应下述 3 份只读快照）**：
   - [`exp1_mixed_revisit_280p_20seed.json`](../../evidence/genomic-agent-v3/exp1_mixed_revisit_280p_20seed.json)：`47,836` 字节，SHA-256 = `6dee9a44829d498d88be3b0c2919ae9eb7d03e2349240dc6b45e83e74b415250`
   - [`exp2_multiscale_no_crutch_280p_20seed.json`](../../evidence/genomic-agent-v3/exp2_multiscale_no_crutch_280p_20seed.json)：`36,661` 字节，SHA-256 = `4cd3558d1e17ae4557c249f4934f365de6a488bca1cf5919`
   - [`exp3_lesion_and_zeroshot_scale_20seed.json`](../../evidence/genomic-agent-v3/exp3_lesion_and_zeroshot_scale_20seed.json)：`118,168` 字节，SHA-256 = `90fade3e8bb49c202b87b46afdb1793adda88c4e6b2541f8fbed984578e81070`
