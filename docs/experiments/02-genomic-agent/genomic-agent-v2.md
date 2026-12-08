# 严格同参数量基因发育异构体与反超对照研究（`genomic-agent-v2` / `2026-12-01`）

## 1. 实验定位、研究问题与源码/证据映射

[`genomic-agent-v1`](genomic-agent-v1.md) 虽然证实压缩短基因在连续因果流中大幅胜过冻结网络与手工三因子基线，但遗留了三项方法学混淆：`K=6`（`674` 参）与 `K=1`（`69` 参）参数规模悬殊近 10 倍；隐藏状态内部混有手写快慢双迹拆分（`W_fast + W_slow`）；以及将原始感官预测残差经 `W_err` 直连膜驱动反而干扰动作探查。

`genomic-agent-v2` 彻底重构代码底盘，将全部对比模型在成年期强制统一为**`64` 节点稀疏有向循环神经图 + `6,332` 条新生单迹局域突触槽**（非前馈 MLP），并在胚胎发育基因组维度上精确对齐至完全相同的整数规模（核心基准 **`280 == 280 == 280 == 280`**；跨尺度 **`140 / 280 / 560`**）。围绕 `7` 组 `n=20` 留出盲测（总计 **`2,420` 次正式运行，0 非有限值**），系统回答四个问题：

1. **预算分配对比（分化异构 vs 同质高阶局部规则）**：在同等 `280` 基因参数下，把有限基因编码花在“发育出不同细胞/突触角色（`morphogen_hetero`）”，还是花在“让全脑同质节点与同质突触共享一套更复杂的非线性局部改写公式（`homo_rich_rule`）”？
2. **纯粹去分化对照（`collapsed_homo`）**：保持网络代码与 `280` 参数完全逐字一致，仅在出生解码前强行将隐坐标压成全脑均值（`z = z.mean(dim=0)`）彻底消除细胞分化，从而分离“分化本身”在不同任务（0 延迟、带外部清零门控黑窗、6 时代反复回访）中的真实正/负贡献。
3. **黑窗因果记忆、预测梯度隔离与亚群因果分离**：在变长黑窗 `MultiScaleCausalWorld` 中检验 `zero_h_on_delay` 瞬间清零、`detach_pred_from_h` 预测头梯度截断（`exp2a`）及 25% 细胞亚群定向静默（`exp2b`），排查 `exp1b` 中无预测臂意外胜出之根因。
4. **跨尺度基因组缩放与 0 重训扩脑迁移**：检验 `140 -> 280 -> 560` 参扩展收益（`exp3a`），以及 `N_train=64` 学成基因组在零梯度微调下直接发育 `N ∈ {32, 48, 64, 96, 128}` 成年大脑（`2,172 .. 20,796` 突触）的零样本缩放迁移曲线（`exp3b`）。

### 源码与冻结证据映射表

| 模块 / 证据文件 | 路径 | 职责与核心内容 |
|---|---|---|
| 等参基因组族 | [`iso_genome.py`](../../../experiments/genomic_agent/iso_genome.py) | 定义 `SCALE_TIER_SPECS`（`140/280/560`）、`MorphogenHeteroGenome`、`DiscreteLowRankHeteroGenome`、`CollapsedMorphogenHomoGenome`、`IsoParamHomoRichRuleGenome`、出生重抽 `sample_birth_draws` 与 $\mu$P 发育函数 `develop_v2_organism` |
| 多尺度与 6 时代世界 | [`multi_scale_world.py`](../../../experiments/genomic_agent/multi_scale_world.py) | 实现 `MultiScaleCausalWorld`（5 时代 `840` 拍，含 `(1,2,4)` 拍黑窗与 `READY` 等待协议）与 `ContinualRevisit6EraWorld`（6 时代 `555` 拍 `r0->r1->r0->r2->r1->r0`） |
| 单迹有机体动力学 | [`v2_organism.py`](../../../experiments/genomic_agent/v2_organism.py) | 实现 `V2OrganismState`、端口不变精准度加权惊奇、`outcome_clear_gate`、`step_v2_organism`、同质 MLP 规则执行、`run_v2_embryonic_rollout` 与无反传 `run_v2_adult_life`（含 `zero_h_on_delay` / `lesion_mask` 钩子） |
| 向量化混合发育器 | [`v2_evolve.py`](../../../experiments/genomic_agent/v2_evolve.py) | 零 `deepcopy` 复用草稿基因组，在 `DEV_WORLD_SEEDS (5101..5105)` 上运行等预算 Meta-TBPTT + 多出生分块对偶 SNES |
| 第一阶段主线评测器 | [`v2_evaluate.py`](../../../experiments/genomic_agent/v2_evaluate.py) | 强制关闭 TF32 跑通 `exp1a` / `exp1b` 盲测与双端排列等变及 `continual-stats-v1` 审计 |
| 第二/三阶段消融缩放器 | [`v2_ablate_and_scale.py`](../../../experiments/genomic_agent/v2_ablate_and_scale.py) | 一键驱动 `exp2a`、`exp2b`、`exp2c`、`exp3a`、`exp3b` 全量实验 |
| 离线 CPU 回归单测 | [`test_genomic_agent_v2.py`](../../../experiments/genomic_agent/tests/test_genomic_agent_v2.py) | `7` 项单测：全阶整数参对齐、`280/280` 参非零梯度检查、成年禁反传与零别名、双世界双端等变 `< 1e-5`、0 重训缩脑及黑窗机制验证 |
| 冻结证据报告与 7 份 JSON | [`docs/evidence/genomic-agent-v2/README.md`](../../evidence/genomic-agent-v2/README.md) · [`exp1a`](../../evidence/genomic-agent-v2/exp1a_compositional_280p_20seed.json) · [`exp1b`](../../evidence/genomic-agent-v2/exp1b_multiscale_280p_20seed.json) · [`exp2a`](../../evidence/genomic-agent-v2/exp2a_multiscale_pred_detach_20seed.json) · [`exp2b`](../../evidence/genomic-agent-v2/exp2b_cell_lesions_20seed.json) · [`exp2c`](../../evidence/genomic-agent-v2/exp2c_continual_revisit_6era_20seed.json) · [`exp3a`](../../evidence/genomic-agent-v2/exp3a_isoparam_scaling_20seed.json) · [`exp3b`](../../evidence/genomic-agent-v2/exp3b_zeroshot_body_scale_20seed.json) | 7 组共 `2,420` 次留出运行正式归档（`0` 非有限值） |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 三类连续无重置因果流世界

所有世界均共享 [`world.py`](../../../experiments/genomic_agent/world.py) 的 `P=12, A=5` 接口、奇偶互斥的 `DEV_NOVEL_RULES`（`16` 条）与 `EVAL_UNSEEN_RULES`（`16` 条），每种子独立抽样物理端口/动作布局并严格隔离 `DEV_WORLD_SEEDS (5101..5105)` 与 `EVAL_WORLD_SEEDS (5201..5220)`：

1. **`CompositionalCausalWorld`（`v1_compositional`，`exp1a / 3a / 3b`）**：4 时代 `(140, 100, 100, 60)` 共 `400` 拍，规则链 `r0 -> r1 -> r2 -> r0`，详见 [`genomic-agent-v1.md`](genomic-agent-v1.md#21-compositionalcausalworldp12-a5-t400-连续流协议)。
2. **`MultiScaleCausalWorld`（`multiscale`，`exp1b / 2a / 2b / 3b`）**：5 时代 `(220, 190, 190, 120, 120)` 共 **`840` 拍**，规则链 `r0 -> r1 -> r2 -> r0 -> r1`。每试次包含四阶段：
   - `PHASE_CUE`（端口 `10..11 = [1.0, 0.0]`）：展示刺激；若选 `Probe`（得 `-0.04`）转入 `PHASE_ECHO`（`[0.7, 0.7]`）显露回声，若跳过则直接进入等待。
   - `PHASE_WAIT`（`[0.0, 0.0]`）：插入按 `delay_choices = (1, 2, 4)` 随机采样的**带高干扰白噪声黑窗**（端口 `0..9` 清零并叠加强噪声 `distractor_std = 0.03`，端口 `10..11` 保持净零 `distractor`），`premature_wait_penalty = 0.0`。
   - `PHASE_READY`（`[0.0, 1.0]`）：信号提示仍为黑窗（`0..3` 清零），必须在此时基于内部状态记忆提交动作：命中 `+1.0`，错答 `-1.25`（未探查歧义）/ `-0.80`（清晰/已探查），若在 `READY` 拍再次按 `Probe` 拖延重罚 `-1.45`（`stall_ready_penalty`）。
3. **`ContinualRevisit6EraWorld`（`continual_revisit_6era`，`exp2c`）**：6 时代 `(130, 100, 75, 100, 75, 75)` 共 **`555` 拍**，0 延迟不断电规则链 **`r0 -> r1_unseen -> r0 -> r2_signflip -> r1 -> r0`**，专门迫使智能体同时具备“快速学会新规则”与“多次穿梭后仍高保旧规则”能力。

### 2.2 7 组受控实验矩阵与指标定义

- **统一评测指标**：主指标仍为 `novel_steps_to_mastery`（**越低越好**，取 Era 1 与 Era 2（`exp2c` 为 Era 1 与 Era 3）达到连续 8 次提交命中率 $\ge 0.875$ 所需步数均值；`MultiScale` 封顶 `190.0`，0 延迟封顶 `100.0`）；核心辅助指标包括 `delay_commit_acc`（切后提交阶段总准确率）、`revisit_first4_acc`（`exp1b/2a` 汇总 Era 3 与 Era 4 各自前 4 次提交、`exp2c` 汇总 Era 2/4/5 各自前 4 次提交共 12 步准确率）、`old_return_first3_acc`、`post_switch_return`、`probe_efficiency`（$F_1$）、`pred_mse_drop`、`era0_late_acc` 与 `overall_return`。
- **7 组实验分工**：`exp1a`（`280p` 0 延迟 `180` 次）、`exp1b`（`280p` 多尺度黑窗 `220` 次）、`exp2a`（`detach_pred_from_h=True` + `init_tau_slope=0.35` 验证 `220` 次）、`exp2b`（4 套模型 × `5` 种 25% 细胞敲除 `480` 次）、`exp2c`（6 时代回访 `140` 次）、`exp3a`（`140/280/560` 等参缩放 `300` 次）、`exp3b`（`N=32..128` 0 重训双世界缩放 `880` 次）——合计 `2,420` 次留出评估。

---

## 3. 完整数学公式体系（严格对照源码核验）

以下方程均严格核对自 [`iso_genome.py`](../../../experiments/genomic_agent/iso_genome.py)、[`v2_organism.py`](../../../experiments/genomic_agent/v2_organism.py) 与 [`v2_evolve.py`](../../../experiments/genomic_agent/v2_evolve.py)。

### 3.1 连续形态发生素编码（`MorphogenHetero` / `CollapsedHomo`）与离散直通编码（`DiscreteLowRank`）

在 `MorphogenHeteroGenome` 中，令第 $i \in \{0,\dots,N-1\}$ 颗神经元位于一维等差坐标 $s_i = -1 + \frac{2i}{N-1} \in [-1, 1]$，经确定性零参数 4D 傅里叶-空间基 $\boldsymbol{\phi}(s_i) = [s_i, \sin(\pi s_i), \cos(\pi s_i), \sin(2\pi s_i)]^\top \in \mathbb{R}^4$ 映射为潜坐标 $\mathbf{z}_i \in (-1, 1)^{d_z}$（其中 `CollapsedMorphogenHomoGenome` 强行将其坍缩为全脑均值 $\bar{\mathbf{z}}$）：

$$
\mathbf{z}_i = \tanh\!\Big(W_{m2}\tanh(W_{m1}\boldsymbol{\phi}(s_i) + \mathbf{b}_{m1}) + \mathbf{b}_{m2}\Big), \qquad \mathbf{z}_i^{\text{collapsed}} = \frac{1}{N}\sum_{j=0}^{N-1}\mathbf{z}_j
$$

在 `DiscreteLowRankHeteroGenome`（`base=280` 专属）中，6 类离散原型 $\mathbf{z}_{\text{type}} = \tanh(P_{\text{raw}} P_{\text{proj}}^\top) \in \mathbb{R}^{6 \times 3}$ 按分位数软区间直通估计分配至神经元。两类异构体共享同一线性/双线性超解码器生成 27 维细胞原语与 9 维成对边原语：

$$
\mathbf{r}^{\text{cell}}_i = W_{\text{cell}}\mathbf{z}_i + \mathbf{b}_{\text{cell}} \in \mathbb{R}^{27}, \qquad \mathbf{r}^{\text{edge}}_{ij} = W_{\text{post}}\mathbf{z}_i + W_{\text{pre}}\mathbf{z}_j + W_{\text{bilin}}(\mathbf{z}_i \odot \mathbf{z}_j) + \mathbf{b}_{\text{edge}} \in \mathbb{R}^{9}
$$

随后由 `birth_seed` 重抽稀疏邻接（去掉 `v1` 的 `W_err_init`、`6,332` 突触槽）并施行 $\mu$P 扇入缩尺 $d_{\text{exp}, i} = \sqrt{\max(1, \sum_j p_{\text{conn}, ij})}$：

$$
M_{ij} = \mathbb{I}(u_{ij} < p_{\text{conn}, ij})(1 - \delta_{ij}), \qquad W_{\text{rec}, ij}^{(0)} = \frac{\mu_{\text{mag}, j}\,\text{ei}_j + \sigma_{\text{init}, ij} Z_{\text{rec}, ij}}{d_{\text{exp}, i}}\, M_{ij}
$$

### 3.2 端口不变精度加权惊奇与结果清零-解耦写入胞体动力学（`v2_organism.py`）

废除 `v1` 中依赖固定端口投影的 `W_err @ pred_err`，当 $t > 0$ 且启用世界预测时计算逐通道误差方差均值 $\mathbf{v}_{\text{err}}$（初值 `0.10`）归一化下的**标量新奇惊奇信号** `surprise_signal`（全端口置换绝对不变）：

$$
\mathbf{e}_t = \mathbf{x}_t - \hat{\mathbf{x}}_{t-1}, \qquad \text{norm\_surp}_t = \frac{1}{P}\sum_{p=1}^{P}\operatorname{ReLU}\!\left(\frac{e_{t,p}^2}{v_{\text{err}, p} + 0.02} - 1\right), \qquad \mathbf{v}_{\text{err}} \leftarrow 0.92\,\mathbf{v}_{\text{err}} + 0.08\,\mathbf{e}_t^2
$$

$$
\|\mathbf{e}_t\|_{\text{rms}} = s_e \sqrt{\overline{e_t^2} + 10^{-8}}, \qquad S_t = \|\mathbf{e}_t\|_{\text{rms}} + 0.6\,\text{norm\_surp}_t + 1.2\,\operatorname{ReLU}(\|\mathbf{e}_t\|_{\text{rms}} - \bar{e}_{t-1}), \qquad \bar{e}_t = 0.88\,\bar{e}_{t-1} + 0.12\,\|\mathbf{e}_t\|_{\text{rms}}
$$

在胞体端，引入受上拍强结果（$|r_{t-1}| > 0.12$）触发的慢状态门控清除 `outcome_clear_gate` $\mathbf{g}_{\text{clr}} \in (0, 0.95)^N$ 与去耦合平台写入增益 $w_{\text{gain}} = 0.55 + 0.45(1 - \boldsymbol{\tau})$：

$$
s_{\text{ev}, t} = \sigma\!\Big(20.0\,(|r_{t-1}| - 0.12)\Big), \qquad \mathbf{h}^{\text{car}}_t = \mathbf{h}_{t-1} \odot (\mathbf{1} - s_{\text{ev}, t}\,\mathbf{g}_{\text{clr}})
$$

$$
\mathbf{d}_t = \mathbf{g}\odot\Big((W_{\text{rec}}^{(0)} + W_{\text{rec},\Delta})\mathbf{h}^{\text{car}}_t + (W_{\text{in}}^{(0)} + W_{\text{in},\Delta})\mathbf{x}_t + S_t\,\mathbf{g}_{\text{surp}} + W_{\text{eff}}^{(0)}\mathbf{a}_{t-1} + Q_{\text{mem}}\mathbf{m}_{t-1} + \mathbf{b}_{\text{init}} + \mathbf{b}_{\text{homeo}}\Big)
$$

$$
\mathbf{h}_t = \Phi_{1.2}\!\Big(\boldsymbol{\tau}\odot \mathbf{h}^{\text{car}}_t + \big(0.55 + 0.45(\mathbf{1} - \boldsymbol{\tau})\big)\odot\tanh\!\big(\operatorname{ReLU}(\mathbf{d}_t - \gamma_{\text{inh}}\bar{d}_t\mathbf{1} - \gamma_{\text{std}}\sigma_d\mathbf{1})\big)\Big)
$$

### 3.3 事件门控奖赏矩标准化读出与 3D 调质放送（`v2_organism.py`）

记有效奖赏事件指示 $e_{\text{any}} = \mathbb{I}(|r_{t-1}| > 0.005)$，在奖赏事件发生拍更新各神经元基线均值与方差 $(\bar{\mathbf{h}}_{\text{rew}}, \mathbf{v}_{\text{rew}})$，合成标准化读出特征 $\mathbf{r}_{\text{feat}, t}$ 驱动策略对数与 3D 神经调质 $\mathbf{m}_t \in (-1, 1)^3$（其中同质对照 `homo_rich_rule` 叠加 `mod_mlp` 输出）：

$$
\bar{\mathbf{h}}_{\text{rew}} \leftarrow (1 - 0.08\,e_{\text{any}})\bar{\mathbf{h}}_{\text{rew}} + 0.08\,e_{\text{any}}\mathbf{h}_{t-1}, \qquad \mathbf{v}_{\text{rew}} \leftarrow (1 - 0.08\,e_{\text{any}})\mathbf{v}_{\text{rew}} + 0.08\,e_{\text{any}}(\mathbf{h}_{t-1} - \bar{\mathbf{h}}_{\text{rew}})^2
$$

$$
\mathbf{r}_{\text{feat}, t} = 0.70\tanh\!\left(\frac{\mathbf{h}_t - \bar{\mathbf{h}}_{\text{rew}}}{\sqrt{N\,\mathbf{v}_{\text{rew}} + 10^{-3}}}\right) + \frac{0.30}{\sqrt{N}}\mathbf{h}_t, \qquad \mathbf{m}_t = (\mathbf{1} - \boldsymbol{\alpha}_m)\odot\mathbf{m}_{t-1} + \boldsymbol{\alpha}_m\odot\tanh\!\left(\frac{1}{\sqrt{N}}Q_{\text{emit}}^\top \mathbf{h}_t + \text{td\_col}\,\mathbf{w}_r + \text{rpe}\,\mathbf{w}_{\text{rpe}} + S_t\mathbf{w}_s + \mathbf{b}_m + \Delta\mathbf{m}_{\text{mlp}}\right)
$$

### 3.4 统一单迹局部可塑性、`homo_rich_rule` 高阶 MLP 注入与 `detach_pred_from_h`（`v2_organism.py`）

彻底废除 `v1` 的快慢双迹，所有构型仅维护唯一增量矩阵 $W_{\text{rec}, \Delta}$ 与 $W_{\text{act}, \Delta}$。其中 `homo_rich_rule` 允许两套 2 层非线性 MLP（`rec_mlp` 映射 `(E_rec, h_post*h_pre, W_rec_delta, m_0, m_1, m_2) -> (Δ_drive, Δ_decay_logit)` 与 `act_mlp` 映射 7 维动作特征）对每条边作共形重塑，同时保持完全相同的平滑饱和与掩码更新架构：

$$
E_{\text{rec}} \leftarrow \Big(\lambda_{ij}E_{\text{rec}} + (1 - \lambda_{ij})(h_{t,i} h^{\text{car}}_{t, j} - \theta_{\text{ab}})\Big) M_{ij}, \qquad W_{\text{rec},\Delta} \leftarrow \Phi_{2.5}\!\Big(d^{\text{eff}}_{\text{rec}}\, W_{\text{rec},\Delta} + \eta_{\text{rec}}\big(\tanh(\mathbf{m}_t^\top \mathbf{g}^{\text{rec}}_{ij}) E_{\text{rec}} + g_{\text{rule}}\,\Delta^{\text{mlp}}_{\text{rec}}\big) - \eta_{\text{oja}} h_{t,i}^2 W_{\text{rec},\Delta}\Big) M_{ij}
$$

$$
E_{\text{act}} \leftarrow \lambda_{\text{act}} E_{\text{act}} + \mathbf{a}_{t-1} \otimes \mathbf{r}_{\text{feat}, t-1}, \qquad W_{\text{act},\Delta} \leftarrow \Phi_{2.5}\!\left(\big(1 - e_{\text{any}}(1 - d_{\text{act}}^{\text{eff}})\big) W_{\text{act},\Delta} + \frac{\eta_{\text{act}}}{\max(0.25, \|\mathbf{r}_{\text{feat}, t-1}\|_2^2)} \big(e_{\text{any}}(\mathbf{m}_t^\top Q_{\text{act}} - c_{\text{damp}}\ell_{t-1, a_{t-1}}) E_{\text{act}} + e_{\text{any}} g_{\text{rule}}\Delta^{\text{mlp}}_{\text{act}}\big)\right)
$$

下一步感官预测在 `exp2a` 以后可选截断对隐藏态反向求导：$\hat{\mathbf{x}}_{t+1} = (W_{\text{pred}}^{(0)} + W_{\text{pred}, \Delta})\,\mathbf{h}_{\text{pred\_in}} + W_{\text{pred\_act}}\,\mathbf{a}_t$，其中 $\mathbf{h}_{\text{pred\_in}} = \operatorname{stopgrad}(\mathbf{h}_t)$（当 `detach_pred_from_h = True`）。

### 3.5 分世界混合发育目标与多出生分块 NES（`v2_evolve.py`）

`run_v2_embryonic_rollout` 设截断窗 `50`、`gamma = 0.80`、预测损失权 `0.02`、熵权 `-0.015`。全局发育适应度 `compute_v2_dev_fitness` 按世界家族切换系数：

$$
\mathcal{F}_{\text{v2}} = \begin{cases} 1.6 R_{\text{sw}} + 0.9 \text{Acc}_{\text{old3}} + 0.8 F_1 + 0.6 \text{Acc}_{\text{e0}} - 0.020 S_{\text{nov}} + w_p \Delta\text{MSE}, & \text{v1\_compositional } (w_p = 0.45) \\ 1.5 R_{\text{sw}} + 0.8 \text{Acc}_{\text{del}} + 0.9 \text{Acc}_{\text{rev4}} + 0.7 F_1 + 0.5 \text{Acc}_{\text{e0}} - 0.015 S_{\text{nov}} + w_p \Delta\text{MSE}, & \text{multiscale } (w_p = 0.35 / 0.10) \\ 1.4 R_{\text{sw}} + 1.5 \text{Acc}_{\text{rev4}} + 0.8 F_1 + 0.5 \text{Acc}_{\text{e0}} - 0.018 S_{\text{nov}} + w_p \Delta\text{MSE}, & \text{continual\_revisit\_6era } (w_p = 0.35) \end{cases}
$$

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 严格整数等参结构分解（`small=140 / base=280 / large=560`，源自 [`iso_genome.py`](../../../experiments/genomic_agent/iso_genome.py)）

| 规模档 | `d_z` / `morph_h` | `Morphogen` / `Collapsed` 参数拆解 (`Enc + Dec + Global`) | `DiscreteLowRank` (`base` 专属) | `HomoRichRule` (`mod_h, rec_h, act_h`) 参数拆解 (`Base + MLPs + Gain`) | 成年突触槽位 (`N=64`) |
|---|---|---|---|---|---|
| **`small`** | `1` / `3` | `(12+3+3+1=19) + (27+27+27+9=90) + 31 = 140` | — | `(2,3,2)`: `67 + 21 + 29 + 22 + 1 = 140` | `6,332` |
| **`base`** | `3` / `6` | `(24+6+18+3=51) + (81+27+81+9=198) + 31 = 280` | `type_logits(6)+proto_raw(30)+proto_proj(15)=51` + `198 + 31 = 280` | `(6,9,7)`: `67 + 57 + 83 + 72 + 1 = 280` | `6,332` |
| **`large`** | `7` / `9` | `(36+9+63+7=115) + (189+27+189+9=414) + 31 = 560` | — | `(12,23,17)`: `67 + 111 + 209 + 172 + 1 = 560` | `6,332` |

*(注：在 `exp3b` 中，`N ∈ {32, 48, 64, 96, 128}` 对应的成年突触槽位分别为 `2,172`、`3,996`、`6,332`、`12,540`、`20,796`。)*

### 4.2 全部基因组张量初值、通道解码公式与固定常数明细

#### A. 编码器、超解码器与同质 MLP 参数张量初值（`Morphogen / LowRank / HomoRich`）

| 归属组件 | 全部参数变量名 | 形状 (`base` 档) | 精确初始化中心与方差（含对称破缺覆写） |
|---|---|---|---|
| **Morphogen 编码器 (`51p`)** | `morph_w1`, `morph_b1`, `morph_w2`, `morph_b2` | `(6,4), (6,), (3,6), (3,)` | $\mathcal{N}(0, 0.85^2), \mathcal{N}(0, 0.25^2), \mathcal{N}(0, 0.65^2), \mathcal{N}(0, 0.15^2)$ |
| **LowRank 编码器 (`51p`)** | `type_logits`, `proto_raw`, `proto_proj` | `(6,), (6,5), (3,5)` | `zeros(6)`；`proto_raw` $\mathcal{N}(0,0.75^2)$ 且列 0 置 `linspace(-1.4,1.4,6)`、列 1 前 4 置 `0.9` 后 2 置 `-1.1`；`proto_proj` $\mathcal{N}(0,0.65^2)$ |
| **共享细胞/边超解码器 (`198p`)** | `cell_w`, `cell_b`, `edge_post_w`, `edge_pre_w`, `edge_bilin_w`, `edge_b` | `(27,3), (27,), (9,3), (9,3), (9,3), (9,)` | `cell_w` $\mathcal{N}(0,0.22^2)$ 且覆写 `[0,0]=init_tau_slope` (`1.8` / `0.35` / `0.6`)、`[11,0]=1.2`、`[14,0]=-0.8`、`[16,-1]=1.5`、`[1,1]=1.2` (`d_z=1` 时 `[1,0]=-0.9`)；`cell_b = prior + N(0,0.04^2)`；`edge_*_w` $\mathcal{N}(0,0.15^2)$；`edge_b = prior + N(0,0.04^2)` |
| **HomoRichRule 主体 (`280p`)** | `homo_cell_vec(27)`, `homo_edge_vec(9)`, `mod_w1/b1/w2/b2(57)`, `rec_w1/b1/w2/b2(83)`, `act_w1/b1/w2/b2(72)`, `homo_rule_gain_raw(1)` | 见 4.1 | `homo_*_vec = prior + N(0,0.04^2)`；MLP `w1` $\mathcal{N}(0,0.25^2)$、`b1` $\mathcal{N}(0,0.10^2)$、`w2` $\mathcal{N}(0,0.20/0.18^2)$、`b2` $\mathcal{N}(0,0.05^2)$；`homo_rule_gain_raw = 0.0`（解码 `softplus`） |

#### B. 27 维细胞原语、9 维边原语与 31 维共享全局参数全表

| 索引 / 组 | 变量名（通道含义） | 先验初值 (`_priors` / 全局初值) | 精确源码解码公式与物理范围 |
|---|---|---|---|
| **Cell `0..5`** | `tau`, `ei_sign`, `homeo_target`, `homeo_rate`, `intrinsic_bias`, `gain` | `0.0, 0.0, 0.0, -2.0, 0.0, 0.8` | $0.03+0.91\sigma(\cdot)\in(0.03,0.94)$；$\tanh(2.5\cdot)$；$0.7\tanh(\cdot)$；$0.10\sigma(\cdot)$；$0.6\tanh(\cdot)$；$\operatorname{softplus}(\cdot)+0.15$ |
| **Cell `6..11`** | `sensory_read_gate`, `surprise_drive_gate`, `pred_write_gate`, `motor_read_gate`, `efference_gate`, `outcome_clear_gate` | `0.5, -1.2, 0.3, 0.5, 0.2, 0.4` | 前 4 与 `eff` 用 $\operatorname{softplus}(\cdot)$；`surprise_drive_gate` $= 0.45\tanh(\cdot)$；`outcome_clear_gate` $= 0.95\sigma(\cdot)\in(0,0.95)$ |
| **Cell `12..17`** | `in_lr`, `pred_lr`, `act_lr`, `act_elig_decay`, `act_decay`, `init_mag` | `-2.2, 0.4, 1.1, -1.1, 2.2, -1.6` | $0.05\operatorname{softplus}$；$0.50\operatorname{softplus}$；$0.90\operatorname{softplus}$；$0.95\sigma$；$0.55+0.449\sigma\in(0.55,0.999)$；$0.35\sigma$ |
| **Cell `18..26`** | `mod_emit_proj(18..20)`, `mod_mem_gain(21..23)`, `act_mod_gain(24..26)` | `0,0,0` / `0,0,0` / `0.9, 0.25, -0.1` | 全部恒等线性映射 $\in \mathbb{R}^3$ |
| **Edge `0..5`** | `conn_prob`, `init_std`, `elig_lambda`, `rec_decay`, `rec_lr`, `oja_decay` | `-0.8, -1.3, 0.5, 2.1, -2.0, -3.0` | $0.06+0.88\sigma$；$0.02+0.50\sigma$；$0.96\sigma$；$0.55+0.449\sigma\in(0.55,0.999)$；$0.45\operatorname{softplus}$；$0.15\operatorname{softplus}$ |
| **Edge `6..8`** | `rec_mod_gain` | `0.45, -0.20, 0.15` | 恒等映射 $\in \mathbb{R}^3$ |
| **Global (15p)** | `mod_tau_logit(3)`, `mod_from_{reward,rpe,surprise}(3×3)`, `mod_bias(3)` | `[2.2,0.8,-0.4]`, `[1.4,-0.2,0]`, `[0.7,0.3,0.1]`, `[-0.2,1.4,0.6]`, `[0,0,0]` | `mod_alpha` $= 0.10+0.85\sigma(\cdot)$；其余 `4` 组 3D 向量恒等映射 |
| **Global (16p)** | `init_interface_log_stds(4)`, `reward_pred_decay`, `action_temp`, `in_decay`, `pred_decay`, `pred_act_lr`, `pred_act_decay`, `pred_err_scale`, `lat_inh_gain`, `lat_std_gain`, `act_val_damp`, `td_gamma`, `act_thresh_ab` | `[2.2,-1.2,-3.0,-2.0]`, `-2.0`, `-2.6`, `2.8`, `3.8`, `0.2`, `4.0`, `0.3`, `1.4`, `1.1`, `-0.6`, `-0.4`, `0.0` | `stds` $= 0.03+2.80\sigma(\cdot)$；`r_dec` $= 0.02+0.40\sigma$；`T` $= 0.08+0.80\sigma$；`in_dec` $= 0.70+0.299\sigma$；`pred_dec`/`pa_dec` $= 0.85+0.1499\sigma$；`pa_lr` $= 0.60\operatorname{softplus}$；`err_sc` $= 0.2+2.5\sigma$；`lat_inh` $= 1.4\sigma$；`lat_std` $= 1.6\sigma$；`damp` $= 1.5\sigma$；`td_gamma` $= 0.80\sigma$；`thresh_ab` $= 0.4\tanh$ |

- **不可演化固定常数与手工基线/训练超参**：`mod_dim = 3`、`weight_bound = 3.0`（实际核心平滑壁 `1.2` / `1.5` / `2.5`）、`W_pred_act_init` 缩尺 $0.05/\sqrt{A}$。`build_v2_handcrafted_baseline` 固定 `p_conn=0.30, tau=0.45, outcome_clear_gate=0.5, act_decay=0.985, rec_decay=0.95, rec_lr=0.04, act_lr=0.70, action_temp=0.14`。训练配置 `V2TrainConfig` 默认：`v1_compositional` 与 `exp3a` 用 `meta=(10,5), evo=(28,14), pop_pairs=24, birth_reps=2`；`multiscale` 与 `exp2a` 用 `meta=(8,4), evo=(24,12), pop_pairs=22`；`exp2c` 用 `meta=(10,5), evo=(26,12), pop_pairs=24, init_tau_slope=0.6, detach_pred_from_h=True`。

---

## 5. 核心实测结果、消融控制与诚实边界

以下数值全部直接程序化核验自 `docs/evidence/genomic-agent-v2/` 下 `7` 份正式证据 JSON（`2,420` 次留出运行，0 非有限值）。

### 5.1 `exp1a`（0 延迟）、`exp1b`（黑窗）、`exp2a`（预测分离）与 `exp2c`（6 时代回访）主结果（均为 `280p` / `6,332` 突触）

| 实验组与对照臂 | `novel_steps` ↓ | `delay_commit_acc` ↑ | `revisit_first4` ↑ | `old_ret_first3` ↑ | `probe_eff` ↑ | `pred_mse_drop` ↑ | 关键统计结论 / `audit_flags` |
|---|---|---|---|---|---|---|---|
| **`exp1a` — `morphogen_hetero`** | `29.20 ± 3.92` | `0.8932` | — | **`0.5667`** | `0.5690` | `+0.4762` | `ablation_beats_primary = []`, `dp_max = 0.0` |
| `exp1a` — `collapsed_homo` | `29.075 ± 5.38` | `0.8823` | — | `0.4167` | **`0.5727`** | `+0.5517` | 步数打平（`p=0.974`），`old3` 低 `15 pp`（`p=0.072`） |
| `exp1a` — `homo_rich_rule` | `38.225 ± 5.87` | `0.8139` | — | `0.3167` | `0.3518` | `+0.4147` | 显著慢（`p_holm = 0.007286`, $d_z=+0.8143$），`old3 p=0.0337` |
| `exp1a` — `hetero_lowrank` / `no_pred` / `hc(0p)` / `frozen` / `shuf` | `29.30` / `32.90` / `43.45` / `100.0` / `95.125` | `0.8816` / `0.8749` / `0.5776` / `0.2286` / `0.1876` | — | `0.40` / `0.517` / `0.233` / `0.20` / `0.183` | `0.548` / `0.551` / `0.143` / `0.053` / `0.051` | `+0.555` / `0.0` / `+0.314` / `-0.009` / `-0.778` | `hc / frozen / shuf` 全显著崩溃（`p <= 0.000563`） |
| **`exp1b` — `morphogen_hetero` (原耦合)** | `114.075 ± 15.16` | `0.7085` | `0.4062` | `0.3000` | `0.4744` | `+0.2840` | **反超**：`ablation_beats_primary = ["collapsed_homo"]` |
| **`exp1b` — `collapsed_homo` (反超胜出)** | **`88.75 ± 8.03`** | **`0.7582`** | `0.4188` | `0.4167` | **`0.5053`** | `+0.3031` | 全脑统一慢 `τ=0.9121` 显著快于原全配（`p_holm = 0.007469`） |
| `exp1b` — `morphogen_no_world_pred` | `98.60 ± 13.48` | `0.7281` | **`0.5500`** | **`0.5000`** | `0.4908` | `0.0000` | 回访显著胜过原全配（`+14.37 pp, p=0.007446`） |
| `exp1b` — `zero_h_delay` (`morph` / `homo`) | `190.00 ± 0.00` | `0.2693` / `0.2650` | `0.2562` / `0.2750` | `0.1833` / `0.2333` | `0.1737` / `0.1596` | — | 清空 `h` 立即跌回随机线（`p = 2e-6`） |
| **`exp2a` — `morphogen_hetero_clean_pred`** | `109.85 ± 15.07` | `0.7133` | `0.4000` | `0.3833` | `0.4782` | `+0.2931` | 截断预测梯度后显著胜 `homo_rich_rule`（`131.525, p_holm=0.03698`）但仍负 `collapsed_homo`（`p_holm=0.030336`） |
| **`exp2c` (6 时代) — `morphogen_hetero`** | **`30.125 ± 4.55`** | **`0.9059`** | **`0.7792`** | **`0.7583`** | **`0.5822`** | `+0.4998` | 分化 `act_decay ∈ [0.7195, 0.9982]`；全员唯一高保 3 次反复回访 |
| `exp2c` — `collapsed_homo` | `33.00 ± 5.60` | `0.8584` | `0.5500` | `0.5667` | `0.5539` | **`+0.5028`** | 速度打平（`p=0.324`），**回访暴跌 `-22.92 pp`（`p_exact=0.003838`, $d_z=-0.73$）** |
| `exp2c` — `homo_rich_rule` / `hc(0p)` / `shuf` | `31.775` / `42.125` / `91.375` | `0.7084` / `0.6137` / `0.2795` | `0.2708` / `0.2708` / `0.2458` | `0.250` / `0.275` / `0.267` | `0.316` / `0.184` / `0.087` | `+0.410` / `+0.354` / `-0.684` | `homo_rich_rule` 回访几乎归零（`-50.83 pp, p=2e-6`） |

### 5.2 `exp2b`（25% 细胞敲除）、`exp3a`（参数缩放）与 `exp3b`（0 重训脑体积缩放）核心数据

1. **亚群因果双重分离（`exp2b`，`multiscale__morphogen_no_world_pred`）**：
   - `intact`（`steps=98.60, delay_acc=0.7281, rev4=0.5500, old3=0.5000`）；
   - **`drop_scaffold_25pct`**（最慢衰减四分位 `act_decay=0.9966, ps=0.0014`）：**回访 `rev4` 暴跌至 `0.4125`（`-13.75 pp, p=0.011475`）**，`old3` 跌至 `0.3833`，步数仅退至 `115.075`（持平随机敲除 `116.556`）；
   - **`drop_fast_plast_25pct`**（最快改写四分位 `act_decay=0.9591, ps=0.0376`）：**`rev4` 保持 `0.5188`（`p=0.5606`）、`old3=0.5500`**，但**新规则掌握步数严重恶化至 `128.175`（`+29.575`, `p=0.000536`）与 `delay_acc` 跌至 `0.6403`（`-8.78 pp, p=0.000126`）**。
   - 另：`multiscale__morphogen_hetero_coupled_orig` 敲除最快 25% `tau` 反而不跌分（`114.075 -> 108.325`），反证早先预测梯度耦合把部分细胞压废成了噪声源。
2. **严格等参规模曲线（`exp3a`，`v1_compositional`）**：
   - `small (140p)`：`morphogen 30.20` / `collapsed 29.90` / `homo_rich 34.85`（`p_exact = 0.03669`, `p_holm = 0.07338`）；
   - `base (280p)`：**`morphogen 29.20`** / `collapsed 29.075` / `homo_rich 38.225`（`p_holm = 0.003643`）；
   - `large (560p)`：`morphogen` 退化至 `36.675 ± 4.51`（`old3=0.35`），而 `collapsed_homo` 保持 `29.05`（名义反超 `p_exact = 0.048311`, `p_holm = 0.144934`），`homo_rich_rule` 为 `35.40`。
3. **0 重训扩脑规模曲线（`exp3b`，`280p` 训练于 `N=64` 直接迁移）**：
   - **`v1_compositional` 旧规则保持 `old_return_first3_acc`**：`morphogen_hetero` 单调飙升 `0.3500 (N=32) -> 0.5667 (N=48) -> 0.5667 (N=64) -> 0.6833 (N=96) -> 0.7667 (N=128)`，在 `N=128` 领先 `collapsed_homo`（`0.4667`, `p=0.004059`）与 `homo_rich_rule`（`0.2833`, `p=0.000122`；后者步数恶化至 `48.825` vs `33.40`）。*诚实注记*：在 `N=128` `v1_compositional` 上，`morphogen_hetero` 有 3 个种子因浮点内积重排在离散 `argmax` 临界跃变引发 `dual_perm_max_diff = 1.2892`（而 `multiscale N=128` 严格保持 `0.0`）。
   - **`multiscale` 变长黑窗掌握步数**：`morphogen_hetero` 单调加速 `131.925 (N=32) -> 110.20 (N=48) -> 109.85 (N=64) -> 97.975 (N=96) -> 92.575 (N=128)`，在 **`N=128` 反超 `collapsed_homo`**（`92.575` vs `95.75` 步，提交准率 `76.68% vs 75.07%`，回访 `43.75% vs 34.38%`, `p=0.0761`）。

### 5.3 诚实边界与核心结构局限

1. **单一黑窗任务里外部 `outcome_clear_gate` 让 `collapsed_homo` 反超**：因为单细胞自带基于外部强奖赏直接清除历史状态的 `outcome_clear_gate`，在只需要“保存数拍刺激 -> 奖赏到达后清零进入下一试次”的黑窗世界中，全脑同质超慢积分（`τ = 0.9121`）成了捷径并显著击败了 `morphogen_hetero`。
2. **`560p` 搜索维数天花板与 `dual_perm` `argmax` 离散跳变**：在固定 `28` 代演化预算下盲目扩大隐编码维度反引来退化；在 `N=128` 超大网络下，纯依赖连续线性预测矩阵也使得 `argmax` 对微小数位顺序变化敏感。
3. **转向坐标无关纯生物动力学或去生物化重构**：`morphogen` 仍依赖 `t=0` 注入的 1D 空间三角基函数坐标解码器，与无坐标自发分化（[`genomic-agent-v3`](genomic-agent-v3.md)）及后续去生物化纯局域图研究形成了清晰接力边界。

---

## 6. 完整可复现命令与验证门禁

1. **运行 `genomic-agent-v2` 全套 `7` 项 CPU 离线单测**（全整数参核验、`280/280` 参非零梯度、成年零反传与双世界 `< 1e-5` 等变）：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_genomic_agent_v2.py
```

2. **复现第一阶段主线基准 `exp1a` 与 `exp1b`（CUDA，强制关闭 TF32）**：

```powershell
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind v1_compositional --tier base --device cuda --output data/genomic-agent-v2/exp1a_compositional_280p_20seed.json
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind multiscale --tier base --device cuda --output data/genomic-agent-v2/exp1b_multiscale_280p_20seed.json
```

3. **一键复现第二+三阶段完整套件（`exp2a ~ exp3b`）与文档链接门禁**：

```powershell
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_ablate_and_scale --exp all --device cuda --data-dir data/genomic-agent-v2 --ckpt-dir data/genomic-agent-v2/checkpoints
.\.venv\Scripts\python.exe -B scripts/check_docs.py
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/evidence/genomic-agent-v2/README.md
```
