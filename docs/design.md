# 项目核心设计文档：目标原则、极简图架构与无读出统一空间组织

> **本页专注架构设计、数学定义与演进决策，不堆砌具体实验跑分表格。**（更新于 `2026-12-17`）  
> - **实验实测全表与原始汇总**：[minimal-graph-v1（减法与底牌）](evidence/minimal-graph-v1/README.md) · [minimal-graph-v2（照妖镜 A/B + 对称 Q-TD）](evidence/minimal-graph-v2/README.md) · [spatial-readout-free-v1（空间蓝图与无读出组织）](evidence/spatial-readout-free-v1/README.md) · [true-step-act-wb-v1（真步进稠密基线）](evidence/true-step-act-wb-v1/README.md) · [minimal-flow-toy-v1（无补丁守恒流场玩具）](evidence/minimal-flow-toy-v1/README.md) · [highres-fluid-v1（无界高分辨率空间流场）](evidence/highres-fluid-v1/README.md) · [laminar-fluid-18d-v1（18D 层流矢量场）](evidence/laminar-fluid-18d-v1/README.md) · [mac-ns-fluid-v1（8×8×8 MAC NS 与闭环/封闭盒流体）](evidence/mac-ns-fluid-v1/README.md) · [celltype-graph-v5（V0–V5 82 臂基线）](evidence/celltype-graph-v5/README.md) · [**celltype-graph-v52（06-celltype-graph V0–V5.2 86 臂统一汇总与看板）**](evidence/celltype-graph-v52/README.md) · [实验总索引](experiments.md)；  
> - **全部缩写、数学符号与变量字典**见 [全仓参数与符号总定义表 `graph-parameter-terms.md`](graph-parameter-terms.md)；项目概览与当前开放问题见 [README.md](../README.md)；文献核验见 [reference.md](reference.md)；历史早期档案已封存于 Git Tag `archive/pre-v3-2026-12-01`。

---

<a id="研究目标"></a>
<a id="愿景建议与证据的层次"></a>

## 一、核心目标、五词原则与七条死规矩

我们要构建和验证的核心问题已剥离多余的生物学拟真，收敛为**五个极简支柱**：

> **极简压缩基因 -> 稀疏有向循环图 -> 成年纯局部自修改 -> 全程零反向传播 -> 零样本可扩容**
>
> 即：**一个出生时没有任何任务记忆的稀疏有向循环图，能否只靠极少数全局与分块基因标量初始化出边连接和局部改写规则，在断掉全部反向传播的连续无重置生活流里，只用局部状态与局域信号边行动边自我重塑——让图内循环动力学与内部边自修改真正担起时序计算与表征重组重任，并在节点规模放大时零重训直接迁移？**

明确放弃两条曾走偏的复杂化路径：
- **放弃生物学拟真（No Bio Cosplay）**：不以模拟 Dale E/I 强制极性、GABA 2 阶分流电导、多巴胺/去甲肾上腺素 ODE、RC 电导多亚步积分或空间反应扩散 GRN 为目的；一切机制取舍完全由数学必要性与受控因果消融决定。
- **放弃无依据对称假设**：图的内部循环与接口拓扑本质是一般**有向**稀疏图，不强加无向对称限制。

为了防止模型靠外部提示、多辅助损失或低成本替代方案蒙混过关，以下**七条死规矩**约束所有主线研究：

1. **脑主体必须是带状态的稀疏有向循环图，且必须用基线证明其不可替代**  
   隐藏状态 `h` 跨拍连续演化，图连通包含 `S -> I`、`I -> I`、`M -> I`、`I -> M`。必须长期并跑**无循环单点门控靶子（`NoRec_8_diag`）**与**仅读出可塑靶子（`ReadoutOnly_12`）**作对照；凡主模型没拉开实质差距，一律视为该图动力学/内部塑形尚未真正派上用场。
2. **基因组极简、每次出生随机重抽、严禁继承任务权重**  
   基因仅编码低维宏观标量规律，参数量远小于成年边槽位。每次运行按全新 `birth_seed` 从零重抽稀疏连接与初值权重，严禁跨生命迁移具体任务权重。
3. **成年期彻底断奶，100% 关闭反向传播与离线回放**  
   演化搜索仅限隔离开发种子（`5101..5105`）；一旦进入成年生命与留出测试集（`5201..5220`），全程在 `torch.no_grad()` 下纯前向逐拍推进，严禁梯度反向传播、离线回放队列与测试期演化微调。
4. **严禁任务/时代边界提示，必须通过纯 FP32 双端排列精确等变与阴性对照**  
   连续流不断电、不重置状态、不传入 `era_id`；必须在关闭 TF32 的纯 FP32（`allow_tf32=False`）下同时随机打乱感官端口与动作通道通过 `dual_perm_max_diff == 0.0`（或 `< 1e-5`）检验，并在奖赏置乱（`shuffled_reward`）与去塑性下退化。
5. **等预算诚实配对，输掉或打平的简化组必须正面置顶**  
   一切对照必须在开发演化预算与世界种子集上严格拉平，使用 $2^{20}$ 精确配对置换与 Holm-Bonferroni / BH-FDR 多重校正配合多随机种子重复检验，严禁挑有利切片 hide failure。
6. **把“瞬时状态记忆”、“突触持久学习”和“长程防饱和/零样本扩容”拆开做因果检验**  
   任何合格底盘必须独立经受无惩罚省略、等待态清零（`zero_h_wait`）、恒定代谢税平移、25% 细胞随机损伤、脑死亡零偏置校验、跨倍长寿命稳态检验以及 `N=32..128` 零样本规模曲线。
7. **绝不硬写显式感官预测拐杖（禁止外加感官预测头 / 重建误差）**  
   **严禁**手写独立感官预测器 `||W_pred h - x_{t+1}||^2` 作为辅助损失或隐藏层强加局部误差来源。强制预测原始输入极易陷入白噪声波动与周期无意义灯柱的 **Noisy TV 陷阱**，且破坏统一图的极简性。智能体对未见未来的预判应当由生存奖惩与无反传局部信用原语**自发演化涌现**。

<a id="目标假说与实现选择"></a>

### 经验与因果验证口径

本项目把**参数**统一定义为全部偏置、接线和权重，并在发育模型中严格区分**压缩基因组参数**与**出生重抽的成年边槽位**（详尽计数口径见 [graph-parameter-terms.md](graph-parameter-terms.md)）。保留运行状态、保存旧经历、更新长期连接是三件不同的事，必须用控制干预拆开验证：

| 要分清的问题 | 有说服力的检验 |
|---|---|
| 这一条命令是否被记住 | 提示出现一次，此后保持相同输入和回执。只交换等待中途的内部状态，或按延迟前 `zero_h_wait` / `zero_h_on_delay` 清空瞬时活动，看后续行动是否随之改变。 |
| 一个技能是否真的学会 | 在隔离留出世界上让模型不断电自行启动、等候、试探和出手，同步验证纯 FP32 双端端口置换等变（`dual_perm`）与反馈置乱阴性对照（`shuffled_feedback`）。 |
| 旧规则是否保住 | 先确认撤出前已习得，继续练习其他规则，在旧规则突袭回访的前几步直接复测（如 `old_return_first3_acc` 与 `revisit_first4_acc`），并与亚群定向静默对照。 |
| 旧经验是否帮助学新事物 | 让新规则与旧规则部分重合、部分冲突。同基因参数、同边槽位、同训练预算比较有相关前史与无相关前史、真循环/内部塑形组与无循环/仅读出对照。 |

---

<a id="路线演进与放弃手工补丁的原因"></a>

## 二、设计演进脉络

1. **手工补丁期（`self-evolving-v1 ~ v6`）**：依次探索过正交投影防遗忘、快慢权重双分、好奇心探索与双隔室树突（详见 [v6 报告](evidence/self-evolving-v6/README.md) 与 [外标基线](evidence/continual-standard-v1/README.md)），查明逐点加补丁始终存在“此消彼长”天花板，促使路线转向基因发育。
2. **生物拟真发育期（`genomic-agent-v1 / v2 / v3`）**：[v2](evidence/genomic-agent-v2/README.md) 对齐了等参对照；[v3 阶段 1.5](evidence/genomic-agent-v3/README.md) 因自审暴露出 `8` 项隐性脚手架于 `2026-12-02` 标作历史作废，随后在 [v3_genome.py](../experiments/genomic_agent/v3_genome.py)、[v3_organism.py](../experiments/genomic_agent/v3_organism.py) 与 [v3_cuda_kernel.py](../experiments/genomic_agent/v3_cuda_kernel.py) 重建了清零拐杖的四方程生物 RC 版，但仍留有近 280 维生理机制拟合。
3. **去生物化极简减法期（`2026-12-03`，`minimal-graph-v1`）**：暂缓对 `v3_*.py` 动刀，独立编写极简无反传步核 [minimal_cuda_kernel.py](../experiments/genomic_agent/minimal_cuda_kernel.py) 与三套递进消融实验，把承重部件压清到核心骨架，并用 `NoRec_8_diag` 彻底测清“原世界太简单 + 原底盘三硬伤”（见 [minimal-graph-v1 证据报告](evidence/minimal-graph-v1/README.md)）。
4. **照妖镜基准与 1 跳对称参考底盘（`2026-12-03`，`minimal-graph-v2`）**：建立 [litmus_worlds.py](../experiments/genomic_agent/litmus_worlds.py)（时序分心 XOR `mirror_a` 与高维噪海漂移 `mirror_b`）及 5 步 `Q-TD` 步核 [minimal_v2_kernel.py](../experiments/genomic_agent/minimal_v2_kernel.py)，首次把无循环与仅读出基线在严格统计下拉开大差距；但同时审出该底盘依赖 1 跳对称回传 $W_{MI}^T$ 与 `mirror_a/b` 的 `2/4` 动作盲猜漏洞（见 [minimal-graph-v2 证据报告](evidence/minimal-graph-v2/README.md)）。
5. **Route-B 空间高斯场局域探索与特权读出证伪（`2026-12-03`，`spatial-local-probe`）**：引入 `2D` 圆柱流形 $(z_i, c_i) \in [0, 1] \times S^1$、有序 $G=4$ 高斯发育蓝图与全融合 L2 常驻核 [spatial_local_kernel.py](../experiments/genomic_agent/spatial_local_kernel.py)（提速 ~`6.4×`），同时搭建 4 动作严格平衡的 `mirror_s`；结果 `SpatialB_FrozenInternal` 直接与 `SpatialB_Blueprint_G4` 打平，正面证明独立特权读出层 `W_MI` 本身就是最大偷懒拐杖（见 [spatial-readout-free-v1 Part I](evidence/spatial-readout-free-v1/README.md)）。
6. **无读出统一空间组织（`2026-12-03`，`readout-free-probe`）**：**彻底砍掉 `W_MI` 与独立 `TD(0)` 价值头**，构建全同构阵列 $N_{\text{tot}} = N_{\text{int}} + A$（[readout_free_kernel.py](../experiments/genomic_agent/readout_free_kernel.py)）及 `3 信号 + 13 噪` 4 动作平衡试金石 `mirror_b4`，结合尺度不变稀疏正半波 RMS 侧抑制 `u_rms_pos` 与逐边 `Edge-RMS` 步长自校准，首次实现**零权重回传、零特权读出**下纯局域 `Hebb` 在高噪海中的真实内部去噪（`SNR` 超越对称回传组）（见 [spatial-readout-free-v1 Part II](evidence/spatial-readout-free-v1/README.md)）。
7. **极简真步进稠密基线与无补丁守恒流场校验（`2026-12-04`，`true-step-act-wb-v1` & `minimal-flow-toy-v1`）**：先在全连接直连 [unified_tissue_kernel.py](../experiments/genomic_agent/unified_tissue_kernel.py) 实证极简 `3D/4D` 基因真展开深度与 `freeze_middle` 读出依赖边界（见 [true-step-act-wb-v1](evidence/true-step-act-wb-v1/README.md)）；随后在独立原型 [minimal_flow_toy.py](../experiments/genomic_agent/minimal_flow_toy.py) 验证三方程质量守恒流场 + $G=3$ 核团发育 + 流场潮汐驱动，证实纯零反传局部演化的极限与 `BPTTBoot` 先验记忆依赖（见 [minimal-flow-toy-v1](evidence/minimal-flow-toy-v1/README.md)）。
8. **高分辨率无界全演化空间流场与 18D 层流矢量场（`2026-12-05`，`highres-fluid-v1` & `laminar-fluid-18d-v1`）**：在前导 Metropolis 核流体 [kernel_fluid_probe.py](../experiments/genomic_agent/kernel_fluid_probe.py) 与对称密度流体 [highres_fluid_kernel.py](../experiments/genomic_agent/highres_fluid_kernel.py) 之上，进一步以减法重构 [laminar_fluid_kernel.py](../experiments/genomic_agent/laminar_fluid_kernel.py) + 18D Speciated SHADE [highres_fluid_genetics.py](../experiments/genomic_agent/highres_fluid_genetics.py) 消除了 `mirror_b4` 种子分化并定位出 `O(h⁴)` 深度断流坍缩（见 [highres-fluid-v1](evidence/highres-fluid-v1/README.md) 与 [laminar-fluid-18d-v1](evidence/laminar-fluid-18d-v1/README.md)）。
9. **8×8×8 交错网格 Navier-Stokes 与闭环/封闭盒子流体神经网络（`2026-12-06`–`2026-12-07`，`mac-ns-fluid-v1`）**：通过 `h_bar` 中心化（V0）打破后半区静默断流，在 8×8×8 MAC 交错网格频谱投影流体与 L2 束流融合核之上对照开环三臂 `A/B/C`（[mac_ns_v2_abc.py](../experiments/genomic_agent/mac_ns_v2_abc.py)），拆穿感官泵压的“开环退化”后移除感官压力源、恢复双向神经元体力与 `P2G` 散射（[mac_ns_v3_neuforce.py](../experiments/genomic_agent/mac_ns_v3_neuforce.py)）首次证实**真因果流体耦合**，进一步通过 3D 可视化诊断出周期 `y/z` 均匀风模态病根并重构为六壁封闭盒子 `[0, 1]^3`（[mac_ns_v4_box.py](../experiments/genomic_agent/mac_ns_v4_box.py)，见 [mac-ns-fluid-v1](evidence/mac-ns-fluid-v1/README.md)）。
10. **MAC NS V5–V10-A 演进与流场无独立因果增益裁决（`2026-12-07`–`2026-12-12`，`mac-ns-fluid-v1` V5–V10-A）**：从高密度 `768/K=8`（[mac_ns_v5_box768.py](../experiments/genomic_agent/mac_ns_v5_box768.py)）、`S/M` 虚空源汇封闭盒与 `16³ / mirror_a` 非正规数暗自激审计（[mac_ns_v6_ioflow.py](../experiments/genomic_agent/mac_ns_v6_ioflow.py) · [mac_ns_v6_grid16.py](../experiments/genomic_agent/mac_ns_v6_grid16.py)）、V7 Pure-NS / Leaky / `51D` 多核团 `pulse` 重构（[mac_ns_v7_pure.py](../experiments/genomic_agent/mac_ns_v7_pure.py)）、撤除前向流阻的三臂局域信用对照（[mac_ns_v8_credit.py](../experiments/genomic_agent/mac_ns_v8_credit.py)），经 V9 撤除 Softmax/护栏转入 `51D` 纯出端顺流门控 + `ep3_a4` + 零退火零先验四岛 GA `meta4i_v3`（[mac_ns_v9_outgoing.py](../experiments/genomic_agent/mac_ns_v9_outgoing.py) · [mac_ns_v9_ga.py](../experiments/genomic_agent/mac_ns_v9_ga.py)），推进至 V10-A `416D` 七块拼图发育与近端 L2 瓶颈回写（[mac_ns_v10a_puzzle.py](../experiments/genomic_agent/mac_ns_v10a_puzzle.py)）；两轮统一 `ep3_a4` 对照双向实锤非欧拼图发育拓扑是真承重墙（退回 `euclid_topo` 显著暴跌），同时实锤 V8 与 V10-A 全臂在 `frozen_fluid` 下均无显著独立因果增益（见 [V8](experiments/05-mac-navier-stokes/mac-ns-v8-local-credit.md) · [V9](experiments/05-mac-navier-stokes/mac-ns-v9-outgoing.md) · [V10-A](experiments/05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md)），直接裁定主线彻底剥离 3D 流场。
11. **无流体多细胞类型稀疏有向图与连续具身闭环（`2026-12-13`–`2026-12-17`，`06-celltype-graph` V0–V5.2 共 `86` 臂全量完训收官；代码全量迁入三层正交平台 `experiments/evo/`）**：将研究重构整合入三层正交平台 [experiments/evo/](../experiments/evo/README.md)（`brains/ × worlds/ × ops/` + `presets.py / runner.py` + 4 页看板），死守 `32 选 12` 局部近邻与零 `S -> M` 直连，沿 V0（`425D` 5 类细胞 + 固定 `typed` 器官区）、V1（`455D` 严格 Dale `Exc/Inhib` + 三路激活 + `BLX-0.30`）、V2（`156D / 216D` 纯减法重构 + 三类 `f_plast` + LIF 6 缺陷修复）、V3（连续二维 `PondWorld` $D_b \equiv 1$ 闭环 + 普通化右壁运动神经元 + 共享基底/残差 `f_plast`）、V4（`183D` 喂裸 3D 输入的共享原味 2D GRU + 逐节点 `s_W` 凸包锁界 + 全维 DE/三路细粒度杂交）推进至 V5（`412D` 方案甲：固定 `20/4` 解剖端口与鱼嘴前移 $r_{\text{mouth}}=0.14$、外部 `r_env` 彻底退出大脑改由左壁 `Zone 4` 原味双通道内感受输入、恢复轻量 `G=4` 核团 + `W_film` + $\pi$-均值半局部与右壁 `2×4` 全局广播口、纯非负 $w \in [0, 1]$ 胞体单乘 `s_W`、双型独立 `105D 4-GLU` 与 `u_rew` 环形重连），并由 [dashboard/interface.py](../experiments/evo/dashboard/interface.py) 与 [dashboard/builder.py](../experiments/evo/dashboard/builder.py)（`Overview` + `Brain / Ops / World`）完成 V0–V5.2 共 `86` 臂统一封装归档（见 [celltype-graph-v52 证据](evidence/celltype-graph-v52/README.md) · [V5.2 报告](experiments/06-celltype-graph/celltype-graph-v52.md) · [V5 报告](experiments/06-celltype-graph/celltype-graph-v5.md) · [V4 报告](experiments/06-celltype-graph/celltype-graph-v4.md)）。V5 首次在零外部 `r_env` 下验证游鱼自产全局广播负价警报因果闭环，同时实证冷启动悬崖、单型极化与单核塌缩瓶颈；**V5.1（[celltype-graph-v51.md](experiments/06-celltype-graph/celltype-graph-v51.md)）** 冻结 `412D` 大脑接入 `PondWorld-V5.1` 与 `ga_natural` 完训后，经多路审计定位迁移出生种子硬编码叠加“过饱极值错位 / Zone 4 假阳性 / 平局年龄塌缩与底噪锁死”底层冲突；**V5.2（[celltype-graph-v52.md](experiments/06-celltype-graph/celltype-graph-v52.md)）** 继续冻结 `412D` 大脑从第一性原理重写 `pond_satiety` 与 `ga_spatial`，全量完训验证两臂均摆脱冷启动僵局并在终代保持持续爬坡，同时借助源码级基因解码发现 `Inhib` 在缺乏抗冲突生态压力时被复用为低增益硬件开关、以及运行时换边被主动关停的机理边界。

---

## 三、现行极简有向图底盘的数学定义（`minimal-graph-v1`）

### 3.1 统一有向图与出生尺度归一化

全图顶点统一排布为 $V = P + N + A$（$S$ 感官端口 $P$、$I$ 内部节点 $N$、$M$ 动作端口 $A$），全部前向、状态更新与可塑性均封装在单次同步步进核 [minimal_cuda_kernel.py](../experiments/genomic_agent/minimal_cuda_kernel.py) 中：
- **拓扑邻接掩码 $A^{\text{valid}}$**：`I<-S`、`I<-M`、`M<-I` 保持密连，内部循环 `I<-I`（去自环）按演化连接概率 $p_{\text{conn}} \in (0.05, 0.95)$ 稀疏采样。
- **双层权重复合**：任意连接有效权重均由**出生固化随机骨架**与**成年就地改写增量**叠加而成：
  $$W_{\text{eff}} = W_{\text{init}} + W_d$$
- **$\mu$P 风格出生缩尺（支撑跨体量零样本迁移与损伤鲁棒性）**：各入度块的初值标准差按出生期望扇入平方根倒数缩放 $W_{\text{init}}[blk] \sim \mathcal{N}(0, \sigma_{\text{init},blk}^2 / d_{\text{exp},blk})$，可塑性学率按期望扇入倒数固定缩放 $\eta_{blk} / d_{\text{exp},blk}$——该扇入值在出生时固化，成年期遭遇细胞敲除或扩展 $N$ 时均不发生重标定漂移。

### 3.2 现行极简前向与 1 步因果可塑性方程

从最初 21 参原型中经严格消融保留 `5` 项承重组件并削去多余的 `E` 资格迹矩阵、1D 节点特征向量 $z_i$ 及冗杂调质通道后，15 参有向图基线（`Compact_15_fixT`，按 4 个有向块 `IS / II / IM / MI` 分别解码初值方差 $\sigma$ 与学率 $\eta$）定义如下：

1. **感官幅度门控状态积分**：
   $$s_i = \operatorname{sorted\_sum}_p(W_{\text{eff}}[i, p] x_{t,p}),\qquad u_i = s_i + \sum_{j \in I} W_{\text{eff}}[i, j]\,\tilde{h}_{t-1,j} + \operatorname{sorted\_sum}_m(W_{\text{eff}}[i, m] a_{t-1,m})$$
   $$\alpha_i = \sigma\!\big(w_a + w_c |s_i|\big),\qquad h_{t,i} = (1 - \alpha_i) h_{t-1,i} + \alpha_i \tanh(u_i)$$
2. **局部慢去直流均值**：
   $$\bar{h}_{t,i} = (1 - \alpha_{\text{ema}})\bar{h}_{t-1,i} + \alpha_{\text{ema}} h_{t,i},\qquad \tilde{h}_{t,i} = h_{t,i} - \bar{h}_{t,i}$$
3. **零参数纯突触自价值与在线 `TD(0)`**：
   $$Q_{t,m} = \sum_{i \in I} W_{\text{eff}}[m, i]\,\tilde{h}_{t,i},\qquad \pi_t = \operatorname{softmax}(Q_t / T),\quad (T=0.05)$$
   $$V_t = \operatorname{sorted\_sum}_m\big(\pi_{t,m} \cdot 2\tanh(0.5\, Q_{t,m})\big) + v_0,\qquad \delta_t = \operatorname{clip}\big(r_{t-1} + \gamma V_t - V_{t-1},\; -3,\; 3\big)$$
   $$v_0 \leftarrow \operatorname{clip}(v_0 + \alpha_v \delta_t,\; -3,\; 3)$$
4. **1 步严格因果局部权重改写（无资格迹、无反向梯度）**：  
   取上拍末端有效迹 $\text{tr}_{uv}(t-1) = \text{post}_u(t-1)\cdot\text{pre}_v(t-1)$，在当前惊奇调制与轻量防饱和衰减小步 $\rho_0 |\tanh(\delta_t)|$ 下就地更新并限幅于 $[-3, 3]$：
   $$W_{d,uv} \leftarrow \operatorname{clip}\!\Big(\big(1 - \min(0.99, \rho_0 |\tanh(\delta_t)|)\big) W_{d,uv} + \eta_{uv}\tanh(\delta_t)\,\text{tr}_{uv}(t-1),\; -3,\; 3\Big)\cdot A^{\text{valid}}_{uv}$$

**单拍严格因果 5 步执行序**（从 `t` 拍开始到结束，杜绝任何 `t` 与 `t-1` 下标混淆或未来信息泄漏）：  
`① 读入 x_t 与 r_{t-1} -> ② 用当前 W_eff = W_init + W_d 与上拍状态算 h_t、hc_t -> ③ 更新前读纯突触 V_t^pre 并算 delta_t、就地更新 v_0 -> ④ 严格只用上拍末端迹 tr(t-1) 更新 W_d -> ⑤ 用更新后 W_eff 读出 Q_t、采样 a_t、重算 V_t^post 并轮转 prev 缓存`。

### 3.3 诚实基准对照组的结构定义

为客观检验上述有向图究竟是否真正用上了“循环边”与“内部自修改”，设计并锁定两组剥离靶子：
- **`ReadoutOnly_12`（水库对照组）**：保留完整 $W_{\text{init}}$ 有向图（含 `I<-I` 与 `I<-M`），仅将内部三块学习率强制清零（$\eta_{IS} = \eta_{II} = \eta_{IM} = 0$），只允许读出层 `M<-I` 学习。
- **`NoRec_8_diag`（极端 8 参无循环靶子）**：物理切除图内所有循环边（$A^{\text{valid}}[I\leftarrow I]=0$）、动作回馈边（$A^{\text{valid}}[I\leftarrow M]=0$）、初始读出权（$W_{\text{init}}[M\leftarrow I]=0$）以及所有内部可塑性，使系统严格退化为**“随机感官展开 `W_IS` + 单节点事件门控锁存器 + `ema` 去直流 + 线性读出 TD(0)”**的 8 参数极限下界。

> 在当前基准流上的全部受控消融结论、9 项因果检验及长寿命对比数字均已移至 [minimal-graph-v1 证据报告](evidence/minimal-graph-v1/README.md)；结果显示，`NoRec_8_diag` 在现行基准与 OOD 迁移上均已打平甚至微幅占优（仅在 4 倍长寿命下出现读出边先触及 `3.0` 截断上限的迹象），彻底揭示了下节的两重根本瓶颈。

---

<a id="实现选择仍然开放"></a>

## 四、双重机理诊断与人工拐杖清零台账

### 4.1 为什么现有底盘用不上稀疏循环与内部自修改？—— 模型自身的三大结构硬伤

1. **硬伤一：单一感官门控把“内部循环时钟”一起掐死了**  
   更新律 `h_new = (1 - alpha_i) * h_old + alpha_i * tanh(s_sum + i_sum + m_sum)` 用同一个基于外刺激响度的开关 `alpha_i(|s_sum_i|)` 同时锁住了外部写入与内部循环。静默等待期 $\alpha_i \ll 1$ 直接将 `i_sum` 乘零停表，使图在无外部信号时无法进行多步推演或计数；外部信号一来又用 $\alpha_i \approx 1$ 瞬间覆写整颗节点，遇到与正信号等幅的无意义分心帧即失忆——系统完全缺乏根据内部上下文决定“写或不写”的控制能力。
2. **硬伤二：一刀切慢去均值抹杀跨时代上下文，且隐状态对奖惩全盲**  
   统一的 `hc = h - h_ema` 是时间常数固定在十余步的高通滤波器，强行清掉了单回合均值，代价是把任何跨回合维持规则语境的慢上下文削为零；同时前向积分对 `prev_reward` 与惊奇 `delta` 全盲，导致智能体无法在动态隐藏态中察觉成败转折、只能靠覆盖读出权重反复重启。
3. **硬伤三：内部自修改缺乏局部“信用方向盘”**  
   现行三因子律 `tanh(delta) * post * pre` 在读出层 `M<-I` 奏效，因为突触后活动 `a_m` 本身就是带探索噪声的 one-hot 责任指示器；然而在 `I<-S / I<-I / I<-M` 内部边上，全部内部节点仅共用同一全局 1-bit 标量 `delta`，没有各自独立的升高/降低归因方向。硬调高内部学率只会将随机展开的高维感官特征涂抹成低秩塌缩。

### 4.2 现有测试基准自身的三大简化要害

1. **单帧即线性可分**：`CUE` 本质只是 4 个离散组合状态，高增益随机投影进 `64` 维 `tanh` 后已直接可分，不逼出任何内部表征重组；
2. **等待期无等幅扰动且无需时序演算**：每回合本质仅需**采样保持**最后一帧有效快照，这恰好是单点漏桶锁存器在数学上的绝对最优域；
3. **规则切换无共享隐结构**：时代变迁接近独立重排查表，浅层读出层重学比维护内部状态迁移更省事。

### 4.3 “人工拐杖”清零与红线台账

| 审计条目 | 排除对象 | 设计定性与处置结论 |
|---|---|---|
| **1–8. 早期 `v3` 阶段 1.5 的 8 项隐性脚手架**（`2026-12-02` 清理） | 器官区块表与硬边界偏置、预布线调质语义通道、两遍 `h_pre` 反事实倒带、`logsumexp` 伪价值 / `r_avg` 均奖漂移 / 外挂动作偏置 `b_m`、免费全局方差压制与 `r_mem` 写扼流、负稳态目标与全局敲除重标定、分器官三分支可塑性 + 离散 `topk`、7 项人工拼盘适应度 | **永久废弃**（见 `v3` 历史作废提示）。 |
| **9. 显式感官预测头 / 预测重建损失**（`2026-12-03` 红线新增） | 独立感官预测矩阵与 `||W_pred h - x_{t+1}||^2` 作为辅助损失或隐藏层固定误差信号 | **明确禁止当成默认拐杖**：免疫不了白噪与无关周期信号导致的 Noisy TV 陷阱，也破坏单一有向图法则统一性。 |
| **10. 独立特权读出层 `W_MI`（高维浅层捷径）**（`2026-12-03` Route-B 实证新增） | 把带高学率重塑权的 `W_MI` 从统一神经组织剥离出去，仅靠高增益 `tanh` + 末层线性拟合直接出动作 | **正式剔除出主路线**：经 `SpatialB_FrozenInternal` 实证，只要 `W_MI` 存在，演化即拒绝训练内部循环与内部自修改；主线全面转向无读出统一阵列 $N_{\text{tot}} = N_{\text{int}} + A$。 |
| **11. 非满秩动作时代盲排除漏洞**（`2026-12-03` 基准审计新增） | 每时代只启用 4 个候选动作中的 2 个（如早期 `mirror_a` / `mirror_b`） | **降级为补充对照基准**：该设计会使 `omit_sensory` 盲猜仍拿 `0.43–0.49`；所有新生硬门槛评测统一改用严密 4 动作均衡的 `mirror_s` 与 `mirror_b4`（保证 `omit_sensory == 0.2500`）。 |

---

## 五、照妖镜测试谱系与统一无读出空间组织前沿设计

> [!NOTE]
> **当前演进态势声明（`2026-12-17`）**：`mac-ns-fluid-v1`（V0–V10-A）已完成闭环验证并裁定 3D 流场无独立因果增益；主线已全面整合入三层正交演化平台 [experiments/evo/](../experiments/evo/README.md)（`brains/ × worlds/ × ops/` + `presets.py / runner.py` + 4 页看板）。目前 **V0–V5 共 `82` 臂已全量完训收官**，并由 [dashboard/interface.py](../experiments/evo/dashboard/interface.py) 与 [dashboard/builder.py](../experiments/evo/dashboard/builder.py) 统一归档至 [celltype-graph-v5](evidence/celltype-graph-v5/README.md)（最新 **V5 `412D` 方案甲（§5.16）** 完成 AutoDL `12` 臂 × `2,560` 代全量实测，完整实证表见 [celltype-graph-v5.md](experiments/06-celltype-graph/celltype-graph-v5.md)）；围绕 V5 暴露的冷启动悬崖、`100% Exc` 极化、单核塌缩与浓雾起搏器依赖，现已完成 **V5.1（§5.17，见 [celltype-graph-v51.md](experiments/06-celltype-graph/celltype-graph-v51.md)）** 源码、RTX 4060 Ti Stage 0 五门禁预检与 `50` 文件打包，并已并入 `evo` `8` 套 `87` 项单元测试体系，尚未开训。

### 5.1 照妖镜世界谱系：从 A/B 初版到 4 动作严格平衡试金石（`mirror_s` / `mirror_b4`）

1. **`mirror_a`（`TemporalXORDistractorWorld`, `P=12, A=4, T=2160`）**：`CUE1`（端口 `0..1` 反对称 `±1`）$\to d \in \{1,2\}$ 拍同能量干扰（端口 `2..3`）$\to$ `CUE2`（**复用同组端口 `0..1`**）$\to$ `READY` 提交时代映射的 $c_1 \cdot c_2$ 异或结果；从数学上将无循环 `NoRec_8_diag` 的时间异或上界锁死在可加极限。
2. **`mirror_b`（`SubspaceDriftWorld`, `P=16, A=4, T=1800, xor2_4act`）**：每时代仅 `2/16` 未知端口决定标签，其余 `14` 通道填等幅 `±1` Rademacher 白噪，逼出内部子空间权值重排 `SNR`。因 `mirror_a/b` 每时代只启用 2/4 动作，存在 `omit_sensory ~0.45..0.49` 漏洞，故进一步构造下述两大严格平衡基准：
3. **`mirror_s` / `mirror_s_long`（`StructuredRevisitWorld`, `P=16, A=4, T=1080 / 3600`）**：严格均衡使用全部 `4` 个离散动作且跨 `r0 -> r1 -> r0` 执行错排切换，将线性脊回归天花板压低至 `0.31`、`omit_sensory` 严格锁在 `0.2500`（`frozen_ro64_tanh = 0.9995`），专门检验无特权读出底盘仅靠自组织空间竞争能否拿下非线性组合。
4. **`mirror_b4`（`RotatingSubspace4ClassWorld`, `P=16, A=4, T=3600`）**：每时代仅 **`3` 个活跃输入通道**构成双异或 4 分类、其余 **`13/16`** 全为等幅随机噪点且 4 动作完全均衡，使线性脊回归仅 `0.244`、**固定 64 维随机特征 `frozen_ro64_tanh` 亦被压死至 `0.3555`**、`omit_sensory` 严格 `0.2500`，成为测试**真无反传内部去噪与跨时代重组**的最硬试金石。

### 5.2 已实证的参考天际线：`minimal-graph-v2`（1 跳对称回传 Q-TD 底盘）

面向解决 `minimal-graph-v1` 的三大结构短板，[minimal_v2_kernel.py](../experiments/genomic_agent/minimal_v2_kernel.py) 先行实证了保留对称权重转置回传的参考底盘（仅作机制上限标尺）：
- **前向线性泄漏与奖励惊奇注入**：删除 `alpha(|s_sum|)` 门控与高频 `h_ema`，允许自环并仅喂入截断惊奇双曲正切 $w_\delta \tanh(\delta_{t-1})$（严格隔离常数代谢偏移）：
  $$u_{t,i} = \operatorname{sorted\_sum}_p\!\left(\frac{W_{IS,ip}}{\sqrt{P}} x_{t,p}\right) + \sum_{j \in I}\frac{W_{II,ij}}{\sqrt{d_{II}}} h_{t-1,j} + \operatorname{sorted\_sum}_m\!\left(\frac{W_{IM,im}}{\sqrt{A}} a_{t-1,m}\right) + w_{\delta}\tanh(\delta_{t-1}) + b_i$$
  $$h_{t,i} = \big((1 - \alpha)\,h_{t-1,i} + \alpha\,\tanh(u_{t,i})\big)\cdot \text{lm}_i$$
- **零偏置 `Q-TD` 与显式 $\mu$P 宽度闭合**：
  $$Q^{\text{rel}}_{t,m} = \frac{1}{N}\sum_{i \in I}\tilde{W}_{d,mi}\, h_{t,i},\qquad V_t = \operatorname{sorted\_sum}_m\big(\pi_{t,m}\, Q^{\text{rel}}_{t,m}\big) + v_0,\qquad \delta_t = \operatorname{clip}\!\Big(r_{t-1} + \gamma V_t - (Q^{\text{rel}}_{t-1, a_{t-1}} + v_0),\; -3,\; 3\Big)$$
- **1 跳对称回传 $m_i$ 与边局部自适应**：计算 $e_m = \delta_t a_{t-1,m}$、对称读出回传信用 $m_i = \operatorname{sorted\_sum}_m(\tilde{W}_{d,mi} e_m)$，乘以 0 额外参数灵敏度迹 $e_{uv}(t)$ 得驱动梯度 $g_{uv} = m_u e_{uv}$，再用局域一二阶矩 $(M_{uv}, V_{uv})$ 与惊奇门槛 $|\tanh(\delta_t)|$ 更新 $W_d$（完整数据见 [minimal-graph-v2 证据报告](evidence/minimal-graph-v2/README.md)）。

### 5.3 现行前沿设计：**无读出统一空间组织（`readout-free`）**

针对 `spatial-local-probe` 揭露的“**特权 `W_MI` 截胡一切内部学习**”教训，[readout_free_kernel.py](../experiments/genomic_agent/readout_free_kernel.py) **彻底取消独立 `W_MI` 与独立 `Q-head`**，建立纯前向、无转置回传、时空局部可微发育的统一组织模型：

1. **统一神经阵列与 $2\text{D}$ 圆柱体高斯发育蓝图**：
   - 将全部 $N_{\text{tot}} = N_{\text{int}} + A$ 个节点统一排入唯一阵列（无外部读出层）：内部节点赋予 2D 圆柱坐标 $(z_i, c_i) \in [0, 1] \times S^1$（含 `15%` Fibonacci 底层铺底 + `85%` 最大余数配比、黄金分割步长 $\phi$ 交错排序保敲除空间均衡）；$A$ 个边界运动单元固定安放于出口端面 $(z_m=1.0, c_m=(m+0.5)/A)$ 且全参数跨动作严格轴对称。
   - 演化仅优化 $G=4$ 个序化高斯核中心 $\mu_{z,0}<\dots<\mu_{z,3}$、半径 $\sigma_k$、密度配比 $w_k$ 及核特性模板 $(\alpha_k, \eta_{\text{lr},k}, \eta_{\text{fat},k}, c_{0,k})$，出生瞬间经圆柱高斯距离核 $\pi_{ik} = \exp(-d_{\text{cyl}}^2/(2\sigma_k^2)) / \sum_g(\cdot)$ 自动插值出分区神经性质（且按出生固定扇入 `inv_d = 1/d_exp` 严格保持 $\mu$P 尺度不变性）。
   - **稀疏空间连边**：$p_{IS}(i) = \exp(-z_i^2 / 2\sigma_s^2)$，$p_{\text{exit}}(i) = \exp(-(1-z_i)^2 / 2\sigma_m^2)$，$p_{II}(i,j) = \exp(-d_{\text{cyl}}(i, j; \text{drift}_z)^2 / 2r_{\text{loc}}^2)$；**严格禁止 `S->M` 捷径与 `M->M` 权值连边**，且仅 `exit_flag == 1` 的出口区内部节点连接至运动单位 $M$。

2. **单拍 `k_inner=2` 微步竞赛、正半波 RMS 侧抑制与纯局部因果 4 步律**：
   - **① 微步整合与尺度不变 `u_rms_pos` 稀疏侧抑制（重复 $k_{\text{inner}}=2$ 微步）**：
     $$u_i = \operatorname{sorted\_sum}_p(W_{\text{eff}}[i,p] x_{t,p}) + \sum_{j \in I} W_{\text{eff}}[i,j] h_{\text{sub},j} + \operatorname{sorted\_sum}_m(W_{\text{eff}}[i,m] a_{t-1,m}) + w_\delta\tanh(\delta_{t-1}) + b_{\text{init},i}$$
     $$u_{\text{rms},i}^+ = \sqrt{\sum_{k \in \text{comp}(i)} \text{comp\_w}_{ik}\,\max(0, u_k)^2 + 10^{-8}},\qquad u_{\text{net},i} = u_i - \gamma_{\text{inh}}\, u_{\text{rms},i}^+ - \theta_i$$
     $$\text{act}_{\text{clean},i} = \max\big(0, \tanh(u_{\text{net},i})\big),\qquad \text{act}_{\text{noisy},i} = \max\big(0, \tanh(u_{\text{net},i} + \sigma_\xi \xi_i)\big)$$
     $$\Delta h_{\text{sub},i} = \begin{cases} \alpha_{\text{sub},i}(\text{act}_{\text{noisy},i} - \text{act}_{\text{clean},i})\cdot\text{lm}_i, & \text{NP 探索模式} \\ \text{act}_{\text{clean},i}\cdot\text{lm}_i, & \text{纯局域 Hebb 模式} \end{cases}$$
     $$h_i \leftarrow \big((1 - \alpha_{\text{sub},i}) h_i + \alpha_{\text{sub},i}\,\text{act}_{\cdot,i}\big)\cdot \text{lm}_i,\qquad \alpha_{\text{sub},i} = 1 - (1 - \alpha_i)^{1/k_{\text{inner}}}$$
   - **② 全阵列统一无反传三因子自修改 + `Edge-RMS` + 内星归一化（涵盖 `I` 与 `M` 所有合法有向边，当 $t \ge 1$）**：
     $$\delta_t = \operatorname{clip}(r_{t-1} - v_0,\; -3,\; 3),\qquad v_0 \leftarrow \operatorname{clip}(v_0 + v_{\text{lr}}\delta_t,\; -3,\; 3)$$
     $$\theta_i \leftarrow \operatorname{clip}\big((1-\lambda_\theta)\theta_i - \eta_{\text{fat},i}\delta_t h_{t-1,i},\; 0,\; 8\big)\cdot\text{lm}_i,\qquad \text{mod}_i = \begin{cases} \tanh(\delta_t), & \text{NP} \\ c_{0,i} + \tanh(\delta_t), & \text{Hebb} \end{cases}$$
     $$k_{w} = 1 - \min(0.99, \rho_0|\tanh(\delta_t)|),\qquad k_{\text{inst},i} = \frac{1}{1 + 0.25\,\eta_{\text{lr},i}|\text{mod}_i|\,e_{\text{post},i}}$$
     $$g_{uv} = \text{mod}_u \cdot E_{uv},\qquad V_{uv} \leftarrow \beta_2 V_{uv} + (1-\beta_2) g_{uv}^2,\qquad W_{d,uv} \leftarrow \operatorname{clip}\!\left(k_w k_{\text{inst},u} W_{d,uv} + k_{\text{inst},u}\eta_{\text{lr},u}\frac{g_{uv}}{\sqrt{\frac{V_{uv}}{1-\beta_2^t}} + 10^{-4}},\; -C_{\text{cap}},\; C_{\text{cap}}\right)$$
   - **③ 更新后边界运动单位直接竞争采样（零独立读出层）**：
     $$u_m = \sum_{j \in I} W_{\text{eff}}[m,j] h_{t,j},\qquad u_{\text{rms},m}^+ = \sqrt{\operatorname{sorted\_sum}_{k \neq m}\big(\tfrac{1}{A-1}\max(0,u_k)^2\big)+10^{-8}},\qquad u_{\text{net},m} = (u_m - \gamma_{\text{inh}} u_{\text{rms},m}^+ - \theta_m)\cdot\text{lm}_m$$
     $$\pi_m = \frac{\exp(u_{\text{net},m}/T)}{\operatorname{sorted\_sum}_k \exp(u_{\text{net},k}/T)},\qquad a_t \sim \text{Gumbel-Max}(\pi),\qquad \Delta h_m = \begin{cases} (a_m - \pi_m)\,\text{lm}_m, & \text{NP} \\ a_m\,\text{lm}_m, & \text{Hebb} \end{cases}$$
   - **④ 统一拍末局域资格迹与突触后活跃积分轮转**：
     $$e_{\text{post},i} \leftarrow \big((1-\alpha_i)e_{\text{post},i} + \alpha_i |\Delta h_i|\big)\cdot\text{lm}_i,\qquad E_{uv} \leftarrow (1-\alpha_u)E_{uv} + \alpha_u\,\Delta h_u\,\text{pre}_v$$

> **本节符号就地速查**（完整定义与取值域见 [graph-parameter-terms.md](graph-parameter-terms.md)）：
> - $N_{\text{tot}}=N_{\text{int}}+A$：总神经元数与内部/运动分配；$(z_i,c_i)\in[0,1]\times S^1$：圆柱轴向/环向坐标；$d_{\text{cyl}}$：圆柱流形距离；$\sigma_s,\sigma_m,r_{\text{loc}},r_{\text{comp}},\text{drift}_z$：感官带宽、出口带宽、局域连接半径、局部侧抑制半径与前向偏爱位移；
> - $u_{\text{rms},i}^+$：去自环局部竞争正半波均方根抑制场；$\gamma_{\text{inh}}$：侧抑制系数；$\theta_i,\lambda_\theta,\eta_{\text{fat},i}$：神经元动态疲劳阈值、阈值自然衰退率与疲劳调节强度；$\text{lm}_i$：物理存活掩码；$\alpha_i,\alpha_{\text{sub},i}$：主时间/微步整合漏率；
> - $\xi_i,\sigma_\xi$：Rademacher 随机微扰与微扰振幅（`NP` 专用）；$c_{0,i}$：纯局域赫布共激活偏置（`Hebb` 专用）；$k_w, k_{\text{inst},i}, e_{\text{post},i}$：防饱和衰减、基于突触后总活动的局部内星稳态收缩因子与后向活跃积分；$E_{uv}, g_{uv}, V_{uv}, \beta_2, \eta_{\text{lr},u}, C_{\text{cap}}$：因果合意迹、局部驱动、逐边 RMS 二阶状态、矩衰变率、局域学率与硬裁剪壁；$v_0, v_{\text{lr}}, \delta_t$：全局纯滑动奖赏均值基线、学率与截断惊讶信号；$T$：策略温度。

#### 实证定调的下一步待攻克三大科学难题

1. **融合低噪信号分配与高噪自组织去噪、并彻底淘汰有害的逐拍白噪声**：在 `readout-free` 中 `NP` 死于高噪而纯 `Hebb` 受限于种子方差；随后 `highres-fluid-v1` 在零界演化中进一步证实微扰白噪声（`2D_Fluid_EvolvedNoise`）会系统性淹没细微局部迹且难以靠对角 NES 归零，证明稳定信用分配不能建立在无约束白噪声上。
2. **解耦长时保护（`rev4`）与平均总收益短视坍缩，并堵住 `DEV` 静态作弊捷径**：除早先 `lambda_th -> 0.08` 短视外，`highres-fluid-v1` 还暴露出高维基因（如 `56D MultiNuclei`）可退化成饱和常输出以背诵少数静态 `DEV` 世界的作弊路径。后续需配合动态重抽 `DEV` 世界种子与跨阶段保旧压力测试。
3. **非正交物理旋钮约简与高维进化器升级（超越稠密与对称回传天际线）**：当前 20 维稀疏 3D 流场含多个手写耦合系数，使 32 子代对角 NES 难以稳定穿越参数峡谷，且纯稀疏 `3D_Fluid_Matched` 在 `mirror_b4 / mirror_s_long` 上仍落后于允许直连的 `true-step-act-wb-v1` 与对称 `V2_Full_18`。需先做物理无量纲约简 + 引入允许演化精确关断的可触零编码 + 协方差进化器后再冲击正式重构 `v3_*.py`。

### 5.4 高分辨率无界全演化空间流场扩展（`highres-fluid-v1`）

为解除低分辨率（`N_mid=64`）与固定内步深（`D=8`）的双重束缚，[highres_fluid_kernel.py](../experiments/genomic_agent/highres_fluid_kernel.py) 在 [0, 1]$_x \times S^1$（2D）与 $[0, 1]_x \times T^2$（3D）上扩展出纯物理三方程对称图组织（完整方程与实验详表见 [highres-fluid-v1 证据报告](evidence/highres-fluid-v1/README.md)）：
1. **双稀疏精确对称静态图**：固定 $N_{\text{mid}}=192$、$K_{\text{SYN}}=32$ 与严格对称无向流场邻域 $K_{\text{FL}} \le 32$，严禁任何 `S -> M` 直连捷径；
2. **自然数学域全无界基因组**：舍弃一切人工区间截断，比例率采用 $\sigma(\cdot) \in (0,1)$、正物理尺度和速率采用 $\exp(\cdot) \in (0,+\infty)$、时间展开微步深采用 $D_b = \max(1, \operatorname{round}(\exp(g_{12})))$（按 $D_b$ 批内排序分段执行），其余均值偏置与基线下界处于 $\mathbb{R}$；
3. **双向因果交错迹与有界吸引子稳态**：突触前流场速度导向增强 $\alpha_{j\to i} = \max(0.05, 1 + c_\alpha \hat{v}_i\cdot\hat{u}_{j\to i})$ 注入极简二阶因果滤波迹 `(c, e)`，在提交拍受动态阈值稳态 $\theta_i$ 与指数目标吸引子 $w_{\text{scale},i}\operatorname{sign}(\delta e_{ij})$ 约束下原地更新，并伴随严格质量守恒 $\sum_i \rho_i \equiv N_{\text{tis}}$ 的对称拉流平流更新。

### 5.5 极简非对称 3D 层流矢量场与 18D 解耦演进（`laminar-fluid-18d-v1`）

针对 `highres-fluid-v1` 的冗余复杂性与非正交耦合瓶颈，[laminar_fluid_kernel.py](../experiments/genomic_agent/laminar_fluid_kernel.py) 与 [highres_fluid_genetics.py](../experiments/genomic_agent/highres_fluid_genetics.py) 实施彻底“减法重构”（完整实测见 [laminar-fluid-18d-v1 证据报告](evidence/laminar-fluid-18d-v1/README.md)）：
1. **减法层流物理方程**：彻底废除标量密度 $\rho$、质量守恒平流、压力梯度 $c_p$、对称无向流体图 `fl_nb`、`l_field`、`h_bar / lam_bar`、`cov_mix`、`r_floor` 与 `0.05` 硬下限；仅保留单一有向稀疏突触邻域 `syn_nb`（$K_{\text{SYN}}=32$，`s_to_m_shortcuts=0`）、有向层流黏性混合 $\vec{v}_{\text{lam},i} = (1-\mu_{\text{visc},i})\vec{v}_i + \mu_{\text{visc},i}\tilde{\vec{v}}_{\text{nb},i}$、带符号无界正/抑双驱动 $c_{f,\text{pos}}, c_{f,\text{neg}} \in \mathbb{R}$（正推/负阻尼/`0` 静止）、无截断矢量定向增益 $\alpha_{j\to i}=\exp(c_\alpha \hat{v}_i\cdot\hat{u}_{j\to i})$、双极负逻辑迹 $s_{\text{trace},i}=h_i^+-\beta_{\text{neg},i}h_i^-$ 与局部流速门控靶向可塑性 $\gamma_{ij}=\eta_{w,i}\|\vec{v}_i\||\delta e_{ij}|$；
2. **18D 三块正交基因 + Speciated SHADE**：按试次时间常数正交折算 `eta_th_trial, lam_th_trial, lam_c_trial, lam_e_trial` 及无界 `headroom / lr_abs / beta_neg / mu_visc / c_f_pos_ss / c_f_neg_ss / c_alpha`，配合归一化表型动态分种 `current-to-pbest/1`、动态重抽隔离 `dev` 与静态 `VAL_DEV_SEEDS` 选冠、延寿至 `era_len=2400`；
3. **机理定位（深度断流 `O(h⁴)` 坍缩）**：时间平均流场骨架虽已收稳，但沿深度 $x\in[0,1]$ 因半波整流衰减叠加 `push` 与 `e` 乘积形成 `O(h⁴)` 马太效应，导致 $x>0.6$ 及全部运动出口层流速与改变量趋近于零，明确下一步核心机理修正方向。

### 5.6 交错网格 Navier-Stokes 与闭环/封闭盒/虚空源汇耦合演进（`mac-ns-fluid-v1`）

为打破 18D 层流沿深度的 `O(h⁴)` 断流衰减，并在三维宏观物理场上实现非局部压力传播与可塑性耦合，研究沿 V0 -> V1 -> V2 -> V3 -> V4 -> V5 -> V6 受控推进，并经由统一接口与渲染器 [mac_ns_interface.py](../experiments/genomic_agent/mac_ns_interface.py) / [mac_ns_dashboard.py](../experiments/genomic_agent/mac_ns_dashboard.py) 完成统一封装与对比可视化（全表数值、深度诊断与统一 3D 看板见 [mac-ns-fluid-v1 证据报告](evidence/mac-ns-fluid-v1/README.md)）：

1. **V0 稳态滑窗中心化 `h_bar` 突破**：在前向活性端引入节点自维护慢滑动基线 $\bar{h}_i \leftarrow (1-\lambda_{\bar{h}})\bar{h}_i + \lambda_{\bar{h}}\tilde{u}_i$（与局部门控突触去直流结合），以平衡稳态唤醒深层节点传播并消除单极沉默。
2. **V1/V2 8×8×8 MAC 交错网格不可压 Navier-Stokes 与开环退化诊断**：在 `8×8×8` Staggered MAC 网格上用精确正交特征模态（`DST-I` 法向边界 + `DCT-II` 周期切向，`div=0` 零截断投影、半拉格朗日回溯与三维扩散阻尼 $\nu, \mu_{\text{visc}}, \gamma_p$）耦合 L2 常驻突触矩阵，并将内部特征维度扩展为 Arm A (`23D`, 纯 `c_in * P2G(|obs|)`)、Arm B (`24D`, 带符号 `c_sgn * P2G(obs)`) 与 Arm C (`36D`, 被动双极染料 `C+ / C-` 输运)；受控冻结实验 `frozen_fluid` 实证 V2 开环感官泵压存在“流场冻结不掉分”的开环退化特征，证明仅凭感官外力不足以令流体参与实时计算。
3. **V3 闭环神经体力（25D `mac_ns_v3_neuforce.py`）与周期均匀风病根**：完全移除感官壁压力源（`S_p = 0`、取消 `c_in`），仅由内部/运动神经元的正激活 $h_i^+$ 与负抑制态 $h_i^-$ 经三线性 `P2G` 向 8×8×8 流体施加沿局部因果通量 $\vec{j}_i$ 与速度方向的三维体力（受无界 $c_{f,\text{pos}}, c_{f,\text{neg}} \in \mathbb{R}$ 与饱和阈值 $j_{\text{sat}}$ 控制），流体内部完全通过散度压 $-\nabla \cdot \vec{v}$ 自生压力梯度。冻结与去力消融首次证实神经网络对流场的强真实因果依赖；但 3D 流场交互检查揭示两重物理隐患：（a）`196` 个离散单元在 `512` 体素中存在稀疏空置叠加极低 `h_target`；（b）`[0, 1]_x × T^2` 的周期 `y/z` 边界存在零耗散 zero-wavenumber `(0,0,0)` 横向 `(vy, vz)` 常风模态，导致演化收束于绕环面平移的全局均匀风而丧失局部三维空间旋度分化。
4. **V4 六壁刚性封闭盒子 `[0, 1]^3`（25D `mac_ns_v4_box.py`）与三类分裂诊断**：保持同参数维度 `25D` 做纯净单因子拓扑替换——全部三轴边界替换为不可穿透刚性自由滑移墙（`vx(x=0,1)=0`, `vy(y=0,1)=0`, `vz(z=0,1)=0`，三轴分别采用精确混合正余弦 `DST-I / DCT-II` 谱投影并物理移除 `(0,0,0)` 速度直流模式，且 `K_SYN=32` 与 `P2G / 半拉格朗日 / G2P` 改用欧氏 `[0, 1]^3` 边界钳位，绝不跨墙传送）。完整 3 种子 × 80 代留出评测实证：封死全局环风后，封闭盒 `Eval 2400 late3` 平均为 `0.47223`（低于 V3 `0.53222`），三种子呈现显著分裂——`V4_s2` 自发形成真实三维涡旋（`curl_rms=0.2568, spatial_div=0.9591`）但收敛至保守低耦合 `beta_flow_pl=0.2964` 躲避刚壁回波；`V4_s1` 真正强依赖流场（`frz=-0.2198`）却在高粘滞与饱和平抑下退化为准一维 x-喷流；`V4_s0` 通过 `beta_flow_pl=0.0940` 旁路流体。
5. **V5 高密度探索（`768/K=8` [mac_ns_v5_box768.py](../experiments/genomic_agent/mac_ns_v5_box768.py)）与 V6 边界 S/M 虚空源汇封闭盒（29D [mac_ns_v6_ioflow.py](../experiments/genomic_agent/mac_ns_v6_ioflow.py) / `16³` 扩展 [mac_ns_v6_grid16.py](../experiments/genomic_agent/mac_ns_v6_grid16.py)）**：`V5` 提高节点密度至 `768/K=8` 无 IO 源汇时三颗探索种子均冷启动退化；`V6` 改在不可穿透盒内的 `S(x=0)` 与 `M(x=1)` 端口引入 4 个连续性方程局部体积源/汇基因 $c_{\text{io,s}}^{+/-}, c_{\text{io,m}}^{+/-} \in \mathbb{R}$（“虚空借流/还流”：$q_S = c_{\text{io,s}}^+ x^+ + c_{\text{io,s}}^- x^-$，$q_M = c_{\text{io,m}}^+ h^+ + c_{\text{io,m}}^- h^-$，同时保留中层体力并另备妥 `16×16×16` 纯 FP32 `0B spill` 谱投影内核）。在 `mirror_s_long` 上完成 3 种子 × 160 代全量盲测（`Eval 2400 late3=0.59848`），消融揭示：`zero_io` 骤降 `-22.6%..-24.7%` 而 `zero_mid` 仅波动 `-0.06%..-0.93%`；同时收敛与深度拆解确诊 `box192_k32`（`3.62` 跳）的 `l_syn` 长边捷径加上零记忆直线任务本身，使边界线性压差即可导通 `87%–93%` 有效边并使试次尾段空转 `32%–56%`。这直接导出下一步：用纯局部 `K=8`（9–12 跳）`16³` 深图与真正需要跨时间记忆/条件路由的基准（`mirror_a`）逼出非平凡深层内部流体计算。同时，纯局部 `K=8` `16³` 拓扑（`box768_k8_local_g16`）已装配 64 次确定性断链重抽（严保 `s_to_m_shortcuts=0, s_out_min>=1, unreachable_pairs=0`），并已将 `mirror_a` 稀疏时序异或流及 `omit_cue1 / frozen_fluid` 因果消融钩子统一接入两套 V6 核。

### 5.7 极简纯正五核心（V7 Pure-NS）及膜记忆 / 多核团分化扩展

在审出 V6 `16³ / mirror_a` 存在由 `h_target / theta` 稳态补丁叠加未归一化 `w_scale` 触发的 FP32 非正规数“$D=1$ 暗自激”及 `mirror_a` `2/4` 动作漏洞后，[mac_ns_v7_pure.py](../experiments/genomic_agent/mac_ns_v7_pure.py) 及其硬件分卡引擎 [mac_ns_v7_kernel_sm89.py](../experiments/genomic_agent/mac_ns_v7_kernel_sm89.py)（RTX 4060 Ti）、[mac_ns_v7_kernel_sm120.py](../experiments/genomic_agent/mac_ns_v7_kernel_sm120.py)（RTX PRO 6000）推进了三阶极简架构重构（详细公式与实测见 [V7 Pure-NS](experiments/05-mac-navier-stokes/mac-ns-v7-pure-ns.md) 与 [V7-Leaky / MultiNuclei](experiments/05-mac-navier-stokes/mac-ns-v7-leaky-multinuclei.md)）：

1. **V7 Pure-NS 14D 五核心与 `mirror_a4` 严格均衡基准**：在 `BalancedTemporalJoint4World`（4 类先验各 `25%`，发育/评估按奇偶群 $A_4 / S_4\setminus A_4$ 全错排隔离）上，彻底剥离 `theta_i / h_target / h_bar / c_{ir} / l_syn / headroom / v_sat / j_sat / c_s / gamma_p` 等全部 `11` 类遗留补丁，仅保留“纯欧氏 `768/K=8/16³` 拓扑与纯高斯初权 + 严格 Chorin 散度投影 $16^3$ 封闭盒 + 半波流向门控 $\max(0, \mathbf{v}_i\cdot\mathbf{u}_{j\to i})$ 与零偏置 $\max(0,\tanh)$ + `S/M` 虚空源汇与单位方向中层体力 + 一阶局部三因子可塑性与唯一正值最大胜出读出”，从数学源头封死一切零感官暗自激与 `0`-号电机平手白嫖通道，并支持持续输入 `clamped` 与单拍脉冲 `pulse`（仅 $\tau=0$ 注入输入）两种严苛物理考验。
2. **V7-Leaky 15D 纯泄漏膜电位与实时时间解耦**：针对单拍脉冲下 $11.5$ 跳连乘衰减归零与微步级资格迹绑定 $D$ 扭曲时间尺度问题，加入零稳态阈值的纯一阶膜积分 $u_i^+ = (1 - \lambda_u)u_i + z_i$（$\lambda_u \to 1$ 严格退化为 14D），同时将资格迹改按外拍时间常数 $\lambda_e = \lambda_{e,\text{tick}}/D$ 与微步展开深度彻底解耦。
3. **V7-Leaky-MultiNuclei 51D 固定点阵与高斯核团完整分化**：针对纯均匀随机撒点无法演化区域化专业分工的问题，构造 **`6×6×6 = 216` 确定性固定间距立方背景点阵（`28.125%`）+ `G=3` 封闭盒反射高斯核团（`552` 前景神经元）**，将全 `7` 项逐神经元特性（$\sigma_{w0}, a_{\text{act}}, c_f, \lambda_u, \eta_w, \lambda_{e,\text{tick}}, \lambda_w$）在原基因空间以高斯 RBF 权重（$w_{\text{bg}}=1$）做差分平滑凸插值并经只读 L1 `__ldg` 张量打包注入 CUDA 内核（零额外共享内存开销），同时借助精确 2-切片 `(ix=0,15)` $q_{\text{io}}$ 谱投影与无 bank 冲突填充对齐 `sm89/sm120` 硬件拓扑（与 `legacy` 保持纯 FP32 `max|dh| = 0.0` 比特等价）。

### 5.8 V8 局部信用三臂对照的架构设计定位与退简转向

针对 V7（14D/15D/51D）受前向流场半波连乘衰减与非负一阶迹锁死问题，[mac_ns_v8_credit.py](../experiments/genomic_agent/mac_ns_v8_credit.py) 及其硬件分卡引擎 [mac_ns_v8_kernel.py](../experiments/genomic_agent/mac_ns_v8_kernel.py)（`4060ti` / `l4` / `sm120`）以 51D 多核团为基底构建递进对照架构（详细公式、全维解码表与 15 种子实测见 [V8 局部信用文档](experiments/05-mac-navier-stokes/mac-ns-v8-local-credit.md)）：
1. **彻底移除前向流场点乘并启用三臂递增局域信用（`Arm A 54D / Arm B 56D / Arm C 56D`）**：前向网络改用零偏置双极 $\tanh$ 泄漏积分消除暗自激与死节点；运动端引入等变 Gumbel-Max Softmax 策略残差 $(a_m - \pi_m)$ 与外步解耦高通迹 + RMS/Oja 稳态更新，在三臂上依次叠加背景流速门控（Arm A）、运动壁零净通量 16³ 泊松奖励回波 $\mathbf{v}^{\text{fb}}$ 调制（Arm B）以及双相耦合微推对比 $L_i^{\text{nudge}} = h_i^{\text{nudge}} - h_i^{\text{free}}$（Arm C）。
2. **关键机理诊断与下一步极简重构定调**：三臂 15 种子盲测表明，虽然“无前向流阻 + 局部对比信号”成功打破了 V7 停学僵局，但 V8 同时暴露了四类结构冗余——运动端独立 Softmax/Gumbel/策略梯度变相恢复了特权读出、多层可塑性补丁叠床架屋、Arm C 的暂停快照倒带微推违背连续流自然性、以及单拍边壁泊松回波经三维平滑后未能赋予 16³ 流场真实因果信噪比。据此定调下一阶段重构重回 **V7 51D 基底**：取消一切 Softmax/RMS/Oja 与 `D`/基因盒式护栏、保留双符号直观直读、将权重改挂发送者出端并完全撤出前向流场干涉，使三维流场纯粹服务于出端局部可塑性河道调度与因果验证。

### 5.9 V9 纯出端演化、3 情节入口脉冲 (`ep3_a4`) 与实数遗传算法重构

> 详细源码、数学定义与验证命令见 [experiments/05-mac-navier-stokes/mac-ns-v9-outgoing.md](experiments/05-mac-navier-stokes/mac-ns-v9-outgoing.md)。

1. **51D 纯出端局部架构与双口双符号直读（Zero Softmax / Zero Guardrails）**：回到无盒式边界、无 `D <= 64` 截断的 V7 51D 多核团纯 FP32 空间；权重改挂发送者出端 $W_{i \to k_r}$（$N_{\text{send}} = 784, K_{\text{syn}} = 8$），取消一切前向流场点乘门控与 Softmax/Gumbel/RMS/Oja 包装；出口墙 `x=1` 上 2 个无碰撞对称端口直接以双符号象限解码 $4$ 类动作 $a = 2\,\mathbb{I}[h_{\text{mot},0} > 0] + \mathbb{I}[h_{\text{mot},1} > 0]$；三维 $16^3$ 流场仅通过发送者本地顺流门控 $g_{\text{flow}, i \to k_r} = \max(0, \hat{\mathbf{v}}_i \cdot \mathbf{u}_{i \to k_r})$ 同时调控出边更新与遗忘，并对运动出口墙通量执行 `Arm A (act)` vs `Arm B (rpe)` 严格单因子对照。
2. **三情节入口上下文脉冲协议 (`ep3_a4`)**：以 `KLEIN4_NONID` 生成 3 组受保护偶置换互斥规则；每个试次首拍进入 `PHASE_CTX = 4`，仅该拍在逻辑感官端口 `6..11` 注入 1-tick 上下文脉冲指示当前情节 $e \in \{0,1,2\}$；前 `60%` 为 `20..40` 试次短块轮换（不计入主适应度），后 `40%` 为逐试次独立随机混合考场。
3. **干净四岛实数遗传算法 (`meta4i_v3`) 与纯教科书 GA (`run_textbook_ga`)**：针对差分放大发散、单代运气锁死以及模拟退火/绝对分数先验破坏仿射不变性的病灶，在 [mac_ns_v9_ga.py](../experiments/genomic_agent/mac_ns_v9_ga.py) 中并行提供纯 5 步教科书 GA（`run_textbook_ga`）与零退火、零分数先验四岛 **`meta4i_v3`**——同代父子全重测、`4` 岛并行环状迁徙、功能块与方差非发散 **`BLX-0.30`**（严格低于 $\alpha_c \approx 0.366$ 临界值，零基因截断下杜绝 `BLX × FP-Div` 中性维度指数爆冲）/ 整块保护 `DE` 混合繁殖，并以“验证精英（`12.5%`）+ 中位数准入新人（`8.3%`）+ `k=3` 锦标赛（`~66.7%`）+ 上半区最远点多样性（`12.5%`）”替代玻尔兹曼退火，严格满足对任意 $a f + b\ (a>0)$ 正仿射不变。
4. **`gpu-g4` (`sm_120`) 持续寄存器驻留设计**：通过 `REG_MID_OUT` 将 768 中层出边状态常驻寄存器、用 `d_inv_lap_4096` 与 `__match_any_sync` warp 聚合 P2G 消除全局 `g_fc` 并配合 `suggest_g4_chunk_trials == total_ticks` 实现无头整段单次发射。

### 5.10 V10-A 416D 串-并浅层拼图发育与全图瓶颈回写

> 详细数学公式、基因全表、双轮 360 代实测与复现命令见 [experiments/05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md](experiments/05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md)。

1. **单变量发育增容边界（运行期热循环 100% 沿用 V9）**：成年生命期的前向动力学、两口双符号直读、`16³` 封闭盒 Chorin 投影与出端顺流三因子局部可塑性零改动（通过逐个体 `geom_id_b` 复用 `0 B` spill NVRTC 内核，微步计算零额外开销），单因子隔离“基因发育编码 + 跨代瓶颈回写”的净贡献。
2. **七块可重组拼图基因组（`416D`）与零初态 V9 精确退化**：由 `16D` 物理/距离底盘 + `4` 个按 `x` 轴规范排序（`canonicalize_nuclei_by_x`）的 3D 高斯核团（`48D`）+ 前级 `6->6->3` 窄接口细胞分化微网 $g_{\text{cell}}$ 与节点线性调制 $W_{\text{node}}$（`84D`）+ `4` 条并行相加 `10->5->2` 接线小网 $f_{\text{wire}}^{(0..3)}$（`268D`）构成；末层全零初始化时精确退化为 V9 欧氏 8 近邻与零均值白噪声出生。
3. **全图统一选边、强制模块化杂交与跨世界瓶颈回写**：取消人为 `S/I/M` 特殊条款，对全部 `784` 发送节点统一执行 `24 选 8` 非欧拓扑择优与结构化出生均值 $\mu_{i\to j}$（严守零 `S->M` 直连与双端等变）；微网块仅整块跨父代互换（含 `ga_de_step_v3` 整块保护）并监控 `mixability` 协议兼容性；跨 4 个随机端口世界的全图权重改变量 $\Delta W$ 仅在代际繁育期经尺度自适应近端 L2 瓶颈（`~103:1`）压缩生成竞选子代，成年与留出测试期 100% 关闭梯度。

### 5.11 脱离 3D 流场：5 类极简神经元稀疏有向图与固定器官区（`06-celltype-graph` V0）

> 详细数学公式、425D 全维解码表、12 臂完整盲测与图可达性取证见 [experiments/06-celltype-graph/celltype-graph-v0.md](experiments/06-celltype-graph/celltype-graph-v0.md)。

1. **彻底移除 3D 流体，聚焦纯稀疏有向图与 5 类极简细胞分工**：针对阶段 05 全线证实 `frozen_fluid` 无显著独立增益而拼图发育拓扑本身构成核心承重墙的事实，[brains/celltype_v0.py](../experiments/evo/brains/celltype_v0.py) 与零依赖纯 FP32 内核 [brains/celltype_v0_kernel.py](../experiments/evo/brains/celltype_v0_kernel.py)（`0 B` spill，支持动态 $N_{\text{mid}}$ 零样本扩缩）完全去除三维流场，改用 `425D` 七块拼图基因组在 3D 盒内发育出固定接收端入度 $K_{\text{in}}=12$（`32 选 12`，零自环、零 `S -> M` 直连）的稀疏图，并将中层节点经 $W_{\text{type}}\mathbf{z}_n + \mathbf{b}_{\text{type}}$ 离散分化为 5 类极简细胞：`Drive`（线性驱动）、`Mul`（乘性增益 $1+\tanh(z^{\text{mul}})$）、`Gate`（时间常数门控 $\sigma(\operatorname{logit}\lambda_u + z^{\text{gate}})$）、`Inhib`（非负权除性抑制 $1/(1+z^{\text{inh}})$）与 `Mod`（提交拍接收运动传出副本 $W^{\text{mod}}\mathbf{d}_M$ 调制中层局部信用信号 $L_j$，成年期冻结）。
2. **固定感官器官区（`typed`）与三套动作读出对照架构**：在左壁 $x=0$ 上显式区分观测器官区（槽位 `0..9`，`CUE1 / DIST / CUE2` 区内共享置换以堵死物理旁路）与上下文器官区（槽位 `10..15`，`CTX` 区内独立置换），并与 `full_perm` 全 16 口洗牌对照；右壁 $x=1$ 同底盘并行支持直接 4 口 `ro4_direct`、双口双符号 `ro2_sign` 与排序求和代数 Soft-WTA `ro4_wta` 三套读出，严格守住暗室归零与双端置换精确等变。
3. **V0 关键机理诊断与 V1 破局焦点**：12 臂受控盲测与图可达性审计揭示了两项根本机理约束——（a）非 `Drive` 细胞不输出 $z^{\text{drv}}$ 却与 `Drive` 同池争夺固定 12 条入边，容易引发前向驱动链断裂，迫使演化将 `Inhib / Gate / Mod` 直接灭绝或把 `Mul` 驱逐隔离至无驱动空间死角；同时成年冻结的 `Mod` 随机投影无法追踪逐世界翻转的动作置换；（b）虽然去流场稀疏图已实锤真中间层可塑性承重与高内部信噪比，但两体相关资格迹 $e \mathrel{+}= h_j h_i / D$ 叠加全局标量奖惩仍无法解开跨拍条件绑定（`CTX × CUE1 × CUE2`）与延迟异或，构成下一代 V1 的核心攻关目标。

### 5.12 零拐杖真分家与三路激活平台（`06-celltype-graph` V1）

> 详细公式、455D 基因解码表、10 臂完整实测与消融审计见 [experiments/06-celltype-graph/celltype-graph-v1.md](experiments/06-celltype-graph/celltype-graph-v1.md)，三层正交平台见 [experiments/evo/](../experiments/evo/README.md)。

1. **双记忆物理边界（死守严格局部拓扑）**：坚持工作记忆由局部三维空间中的激活流动承载、长期记忆沉淀于突触参数 $W$；严守接收端 `32 选 12` 局部近邻、零自环、零 `S -> M` 直连与零 `W_mod_in` 全局捷径，绝不引入长程捷径破坏工作记忆流动。
2. **严格 Dale 细胞真分家与独立类型基础参数（`455D`）**：中层将兴奋推波 `Exc`（纯非负权 $W \ge 0$）与抑制刹车 `Inhib`（纯非负权减性抑制 $-W h$）彻底拆开，以物理规律本身逼出 E/I 共存而不插任何比例或槽位拐杖；5 类细胞（`Exc / Inhib / Mul / Gate / Mod`）及运动口各持独立 6D 基础参数（`type6[0..4]` + `mot6`），并撤除对 `Mod` 的前向禁令与成年冻结，使其成为完整局部可塑神经元；全 455 维保持零硬截断，配合 `meta4i_v3` 的方差非发散 `BLX-0.30` 从数学根源杜绝空核团中性维度爆冲。
3. **三路静止平台与差分迹单因子对照**：统一直接读出 `ro4_direct`（增加严格唯一最大值平票拒判 `tie_cnt == 1`，保无条件严格 $M_4$ 等变），同底盘正面对比双向 `BiTanh`、单边 `0` 左侧平线 `PosTanh`（$\max(0,\tanh)$）与硬复位脉冲 `LIF`（$\mathbb{I}[a_{\text{act}} u > 1]$ + 1 行 STDP 前迹），并配对验证零新增参数的差分赫布迹 $(h_j^+ - h_j) p_i$。
4. **V1 机理归因结论（指导 V2 减法重构与后续架构取舍）**：全 10 臂受控实测确立四条结构性物理认知——（a）在双向 `BiTanh` 基底上严格拆开 Dale E/I 并赋予独立类型参数，能够无拐杖自发涌现高因果承重的慢兴奋/快抑制分工与上下文响应；（b）`BLX-0.30` 零截断彻底消除中性维度爆冲并维持健康成体权重尺度；（c）单边截断 `PosTanh` 虽归零负负得正假关联并搭配差分赫布迹提升内部信噪比，却因截断负电位压死减性抑制而失去 E/I 协同，同时 5 类同池开放时早期单类 `Exc` 抢跑仍会挤垮辅助细胞分化；（d）V1 的 LIF 实测阴性暴露了 6 项具体实现缺陷（凸积分 `* lam_u` 缩水与通用初始化导致出生脑死悬崖、`a_act × W` 共线、4 选 1 偏态下 `tanh(kappa_delta*(r-r_bar))` 诱发负偏置反赫布自杀、无归一化前迹饱和、末微步瞬时 `rho` 漏检衰减及 `Inhib` 资格迹未对齐负号），须经纯减法修复后再作公平物理裁决。

### 5.13 全员统一纯减法与每外拍三类独立 `f_plast`（`06-celltype-graph` V2 终版：`156D hand / 216D mlp`）

> 详细公式、`156D / 216D` 基因解码表、12 臂受控矩阵与零漂移内核优化见 [experiments/06-celltype-graph/celltype-graph-v2.md](experiments/06-celltype-graph/celltype-graph-v2.md)，源码见 [brains/celltype_v2.py](../experiments/evo/brains/celltype_v2.py) · [brains/celltype_v2_kernel.py](../experiments/evo/brains/celltype_v2_kernel.py) · [runner.py](../experiments/evo/runner.py)（`--preset v2`）。

1. **全员统一结构与前向减法（`455D -> 156D hand`，精简 `65.7%`）**：彻底移除 4 个 3D 高斯核团与核团重排、移除 `Mul / Gate / Mod` 三类辅助细胞、移除 `kappa_delta` 与 `beta_glob`，并将 `4` 条冗余并行接线小网收敛为单条 `f_wire`（`10 -> 5 (tanh) -> 2`）；同时在全部三种激活平台（`BiTanh / PosTanh / LIF`）上统一砍除 `a_act`（全员固定 $a_{\text{act}} \equiv 1.0$）与输入前 `* lam_u`，共享完全同一行 RC 漏积分膜方程 $u^{\text{pre}}_j = (1 - \lambda_{u,j}) u_j + z^{\text{drv}}_j$，彼此唯一差别压缩至 1 行激活非线性。中层节点在均匀三维盒 $U(0.02, 0.98)^3$ 中确定性发育，以 $\mathbf{c}_n = [2x_n-1, 2y_n-1, 2z_n-1, \xi_n]$ 直接驱动 $g_{\text{cell}}$（`4 -> 6 -> 3`）分化纯 2 类 Dale `Exc (0) / Inhib (1)`，每类及运动口各持 `5D` 基础参数（`[log_sw0, logit_lam_u, log_eta_w, logit_lam_e_tick, logit_lam_w]`）配 `W_node (5×3)`；`hand` 基因组按 `Block 0 (0..18) / Block 1 (19..88) / Block 2 (89..155)` 划分并保护整块 `V2_HAND_WHOLE_BLOCKS = (1, 2)`。
2. **LIF 6 大 Bug 纯减法修复（零新生物拐杖）**：LIF 中层固定阈值 `1.0` 配有界 EMA 前迹 $p^{+} = (1 - \lambda_{\text{pre}}) p + \lambda_{\text{pre}} h^{+}$（感官同步 EMA 归一化）、仅在 `gen = 0` 校准初始散播区（`gen > 0` 零硬截断）；资格迹引入 Dale 物理极性符号 $\text{sgn}_{j,r} = -1$（`Inhib`）或 $+1$（`Exc / SensMot`）；活动率衰减改用整拍均率 $\bar{\rho}_j = \frac{1}{D_b}\sum_\tau \rho_{j,\tau}$（中层累加 $h_j^+$、运动口累加 $\tanh(u_j^+)$）；提交结算取消外层 `tanh` 回归无偏线性 RPE $\delta = r_{\text{eff}} - \bar{r}$（4 选 1 天然满足 $\mathbb{E}[\delta] \equiv 0$ 且严格守住 `tax_neg005`）。
3. **每外拍三类独立纯自由 `3 × 20D = 60D f_plast`（`216D mlp`）头对头对打手写解析律（`156D hand`）**：
   - `PLAST_HAND (0)` 仅在结算拍执行 $(1 - \lambda_{w,j}\bar{\rho}_j^2) W_{j,r} + \eta_{w,j}\tanh(L_j e_{j,r})$；
   - `PLAST_MLP (1)` 追加 3 个整块保护的可塑性子网块（`Block 3: 156..175` `f_plast_exc`、`Block 4: 176..195` `f_plast_inhib`、`Block 5: 196..215` `f_plast_mot`，`V2_MLP_WHOLE_BLOCKS = (1, 2, 3, 4, 5)`），每套为无偏置 `4 -> 4 (tanh) -> 1` 自由局部小网 $f_{\text{plast}}^{(p)}$（$p \in \{0:\text{Exc}, 1:\text{Inhib}, 2:\text{Motor}\}$），以纯局部四元组 $\mathbf{x}_{j,r} = [L_j e_{j,r},\; e_{j,r},\; |e_{j,r}| W_{j,r},\; \bar{\rho}_j^2 W_{j,r}]$ 在**全部外拍每拍均跑**（非结算/死电机拍 $L_j = 0$ 仍可做无监督局部表征塑形；$e_{j,r} = 0$ 且 $\bar{\rho}_j = 0$ 时严格零漂移跳过保暗室归零与静默突触零覆写；全部 $W^{(2)}_{\text{pl},p} = \mathbf{0}$ 精确退化为 `no_plast`），更新 $W_{j,r}^{+} = W_{j,r} + \eta_{w,j}\tanh(f_{\text{plast}}^{(p_j)}(\mathbf{x}_{j,r}))$ 后接 Dale 非负投影；
   - 核函数层通过单一 `float4` `n_p4` 加载、`edge_flags` 位掩码与 `6 × uint32_t`（`ushort2`）打包 `pk6[6]`、线程 `0..59` 一次性协作加载 `240 B` SMEM 驻留 3 套 `f_plast` 权重（按 `pl_id = node_type[j]` 无分支直索引）、无发散统一展开 `v2_eval_fplast` 与 `N = 1152` 阶梯 `bt = (768, 640, 512, 384)` 启动回退，确保全 `192` 个滚动核变体 + `4` 尺度 `dev_wire_fused`（共 `196` 核）在 `sm_89 / sm_120` 严格 `0 B` spill，统一在 `3 激活 × 2 迹 × 2 可塑性` 12 臂上开展受控裁决。
4. **V2 机理归因结论（指导下一代 V3 架构收口）**：12 臂全因子受控对照确立三条清晰的结构性物理边界——（a）全员去核团、去 `a_act` 与去 `* lam_u` 的纯减法底盘配合双向 `BiTanh` 与每外拍自由可塑性小网 `f_plast`，能够在零手工公式前提下自发重新演化出“三因子奖惩赫布 + 活动率 Oja 稳态刹车”并显著强化上下文脉冲门控，同时保持极度收敛的成体权重尺度；（b）三套完全独立随机初始化的 `20D f_plast` 使同时命中正学习与稳态刹车的冷启动概率呈三次方衰减，需在下一代改为“共享基底可塑性小网 + 零中心微幅类型残差”以保留类型分化能力并根除冷启动彩票；（c）裸单变量硬阶跃 LIF 在开启在线权重可塑性后处于零宽分支比临界刀刃（权略降即全网链式熄火受罚、权拉高则退入常亮癫痫掩体存活），若继续推进硬脉冲路线须补入零目标发放率的纯物理短时突触耗竭（STD）负反馈刹车；此外，直接 `argmax` 读出对运动端正倍乘尺度不变，需防范运动端弱衰减下出现的线性权飘。

### 5.14 纯真拍连续池塘小世界与无特权运动神经元（`06-celltype-graph` V3）与统一接口封装

> 详细公式、`150D / 210D` 基因解码全表、24 臂全量实测、Top-4 加试、成体权重审计与复现命令见 [experiments/06-celltype-graph/celltype-graph-v3.md](experiments/06-celltype-graph/celltype-graph-v3.md)，跨版本统一接口与离线看板见 [dashboard/interface.py](../experiments/evo/dashboard/interface.py) · [dashboard/builder.py](../experiments/evo/dashboard/builder.py)。

1. **废除微拍 $D_b$ 与 `argmax` 读出，转入 $D_b \equiv 1$ 同步闭环连续小世界 `PondWorld`**：彻底取消 `log_d_ticks`、`ready` 门控与离散试次；每一真拍 $t \in \{0, \dots, 7199\}$ 严格同步完成“感官采样（`Zone 0/1` A/B 宽嗅羽 × 平滑浓雾 + `Zone 2` 墙体触须 + `Zone 3` 无标签平滑季节通道）→ 全脑统一 RC 前向推进 `1` 步 → 右壁连续肌力输出 → 2D 池塘阻尼惯性动力学（全向 `jelly` vs 差速第一视角 `fish`）+ $C^1$ 紧支四次摄食核 − 二次肌肉耗能 → 实时线性 RPE 与全脑局部可塑性更新”。
2. **右壁运动神经元 100% 普通化（`150D hand / 210D mlp`，全脑零 `j >= N_mid` 特例）**：彻底删除独立 `mot5`、独立 `Δf_plast_mot` 与特殊对比输出公式 $d_M$；右壁 4 个神经元与中层执行完全一致的 `g_cell` 2 类 Dale 分化（含 `M -> I / M -> M` 边）、完全一致的激活平台（`BiTanh / PosTanh / LIF`）、完全一致的局部资格迹与局部调制 $L_j \equiv \delta(t)$，仅通过空间位置 $x = 1$ 经 $W_{\text{node}}\mathbf{z}_j$ 自主分化动力学并支付肌肉做功成本（从物理底层终结运动端 `argmax` 权爆与 `LIF -1.00` 癫痫悬崖）。
3. **共享基底 + 2 类零中心残差 `f_plast`（`210D mlp`）与片上物理融合核**：将 `Block 3 [150:210]` 封装为 1 套共享基底 `f_plast_base (20D)` 与 `Exc / Inhib` 2 套零中心微幅类型残差（启动前叠加进 `160 B` SMEM，以线性代价保留类型分化同时消除冷启动彩票）；NVRTC 内核（`v3_pond_k12_fp32_v2_warp_pipe`，严格 `--fmad=false`）在 `336 B` 片上池塘 SMEM 基础上采用 32-lane warp 并行感官计算与两阶段流水线再生实现 `388/388` 核 `0 B` spill。
4. **全系列统一接口与通用诊断范式（V0–V5.2）**：[dashboard/interface.py](../experiments/evo/dashboard/interface.py) 注册 `V0 / V1 / V2 / V3 / V4 / V5 / V5.1 / V5.2` 共 `86` 个标准实验臂（及 `evo` 自定义组合），统一暴露运行时模型调度与归档归一化分析（对称 `Exc/Inhib` 去中性化后半程参数 Spearman $\rho$ 趋势分类识别“伪平台”、V3–V5.2 12 段成体 `(e, W / w, rewire, g0, g1)` 稳态/权爆/冻结分型、`f_plast` 原点雅可比与 2D GRU / `4-GLU` 主导型分位数、广播解码以及池塘动趋向性提取），并由模块化 4 页看板 [dashboard/builder.py](../experiments/evo/dashboard/builder.py)（`Overview` + `pages_{brain,ops,world}.py`）生成零外部依赖交互看板 [celltype_dashboard.html](evidence/celltype-graph-v52/celltype_dashboard.html)（前序档案见 [celltype-graph-v5](evidence/celltype-graph-v5/README.md)、[celltype-graph-v4](evidence/celltype-graph-v4/README.md) 与 [celltype-graph-v1](evidence/celltype-graph-v1/README.md)）。

### 5.15 减法收口、零手工特征原味 2D GRU 与全维细粒度杂交（`06-celltype-graph` V4）

> 详细数学方程、`183D` 全维解码全表、`12 臂 × 2,560 代` 全量实测、2D GRU 涌现机理与复现命令见 [experiments/06-celltype-graph/celltype-graph-v4.md](experiments/06-celltype-graph/celltype-graph-v4.md)，源码见 [brains/celltype_v4.py](../experiments/evo/brains/celltype_v4.py) · [brains/celltype_v4_kernel.py](../experiments/evo/brains/celltype_v4_kernel.py) · [runner.py](../experiments/evo/runner.py)（`--preset v4`）。

1. **四处真减法与统一 `183D` 基因体系（彻底告别 `hand` / `r_bar` / `lam_w` / `tanh(y_pl)`）**：全网撤销 `hand` 律与 `lam_r / r_bar` 奖励基线（`-1D`）、删去已成死代码的 `lam_w`（`-5D`）、将 V3 的 `base + d_exc + d_inhib (60D)` 合并为全脑共享 **1 套原味 2D GRU（`34D`, `-26D`）**，全三激活 `BiTanh / PosTanh / LIF` 强制对齐统一 `183D` 基因与统一纯 FP32 (`--fmad=false`, `136 B` SMEM) 滚动核（`100%` 复用 V3 `PondWorld` 动力学与零特权 `N_tis = N_mid + 4` 组织结构）。
2. **纯裸 3D 局部输入与逐节点 `s_W` 凸包更新不变量**：仅以原始三元组 $\mathbf{x}_{j,r}(t) = [\text{sgn}_{j,r}\, p^{\text{in}}_{t, i_r},\; \psi_{t,j},\; r_{\text{plast}}(t)]^\top$ 驱动标准 Cho-2014 2D GRU 演化二维突触状态 $\mathbf{s}_{j,r}(t) = [e_{j,r}(t), W_{j,r}(t)]^\top$（零手工乘积 $\delta e / |e|W / \rho^2 W$、零外置指数资格迹）；逐节点 `n_p4 = [lam_u, s_W, b_ze, b_zW]` 独立配置每节点更新门偏置与权重目标尺标 $s_{W,j}$，使 $e_{j,r}(t)$ 严格有界于 $(-1, 1)$ 凸包、$W_{j,r}(t)$ 严格有界于 $[-s_{W,j}, s_{W,j}]$ 后接 Dale 非负投影，从数学结构上根治早衰冻结与 $10^9$ 权爆并严格守住 `omit_sens == 0.0` 与 `dual_perm == 0.0`。
3. **全维 `DE` 解封与三路细粒度混合杂交（`V4_WHOLE_BLOCKS = ()`）**：利用 2D GRU 隐藏空间不存在置换对称性的特点，彻底撤除 V0–V3 的整块保护封锁，采用 `40% 单基因均匀交叉 + 40% BLX-0.30 + 20% 整块互换` 并开放全 183D 连续 `DE` 跳跃。机理归因揭示：原味 2D GRU 在无反传长程演化下能自发分化出“抑制态 `e` 寄存器 + 瞬时脱抑制/加抑制阀门”“纯兴奋 `e × r` 符号翻转”与“无状态 win-stay-lose-shift”等异质机理，使 `state` 全面反超 `diff` 并大幅抬升能力上限；同时实证开放了三道清晰物理前沿——`fish` 非完整差速动力学与随机运动置换下的出生锁死、冠军臂向纯 `Exc` 或纯 `Inhib` 单型极化而非真 E/I 协同，以及无标签季 2 上下文门控与 `revisit_240` 旧规守恒仍待突破。

### 5.16 固定解剖、原味双通道内感受、核团 $\pi$-均值与右壁 `2×4` 调质、纯非负胞体 `s_W` 及双型 `4-GLU` 配 `u_rew` 换边（`06-celltype-graph` V5，`412D` 方案甲已全量完训归档）

> **当前状态**：**已完成 [worlds/pond_v5.py](../experiments/evo/worlds/pond_v5.py) · [brains/celltype_v5.py](../experiments/evo/brains/celltype_v5.py) · [brains/celltype_v5_kernel.py](../experiments/evo/brains/celltype_v5_kernel.py) · [runner.py](../experiments/evo/runner.py) 源码、[tests/test_brain_v5.py](../experiments/evo/tests/test_brain_v5.py) `11` 项离线单测、RTX 4060 Ti Stage 0 五门禁、`12 臂 × 2,560` 代 AutoDL 全量演化评测与 [V0–V5 `82` 臂看板](evidence/celltype-graph-v5/README.md)归档**。完整实测排行榜、13 项因果消融、内生广播互相关解码、跨检查点探针与 `11/12` 冷启动失灵诊断见 [experiments/06-celltype-graph/celltype-graph-v5.md](experiments/06-celltype-graph/celltype-graph-v5.md)（定性机理归纳：固定解剖配鱼嘴前移结合脉冲低耗物理体制与中期换边脚手架可摆脱游鱼赌博分裂并自发产出滞后 `2–5` 拍的负价毒物警报广播，同时实证全脑无外部 `r_env` 下 `412D` 冷启动悬崖、单型极化与无互斥约束高斯核单核塌缩三大开放问题）。

1. **彻底固定具身解剖端口与鱼嘴前移物理摄食（$r_{\text{mouth}} = 0.14$，零奖励塑形）**：常态训练、验证与盲测中彻底取消感官/运动每世随机洗牌，固定左壁 `20` 口与右壁第 1 排 `4` 肌肉口解剖映射（$\pi_S \equiv \text{id}_{20},\; \pi_M \equiv \text{id}_4$，`dual_perm == 0.0` 算子仅留于 Stage 0 校验算法等变性）；`jelly` 初始感官与推进角保持体轴一致 $\theta_w = \psi_w = \theta_0$；`fish` 真实摄食接触点前移至鱼嘴前端 $\mathbf{p}_{\text{eat}}(t+1) = \mathbf{p}_{t+1} + 0.14\,(\cos\theta_{t+1}, \sin\theta_{t+1})^\top$，斑块初半径 $r_m \sim U[0.64, 0.74]$ 经三角不等式 $r_m - r_{\text{mouth}} \ge 0.50 > R_{\text{eat}} = 0.48$ 严格保证初态零摄食与 `omit_sens == 0.0`，根除 V4 游鱼 `inv_mot_perm` 赌博分裂与转向零梯度盲区。
2. **外部标量 `r_env(t)` 彻底退出大脑，左壁扩增 `Zone 4` 原味双通道内感受（`P = 20`，`5 × 4` 网格）**：`Zone 0..3` 沿用 A/B 嗅羽、近墙触须与平滑季节通道；新增行 `4`（口 `16..19`）在 $t = 0$ 置 `0.0`、$t \ge 1$ **零人工缩放系数**直接输入上一物理步 $t-1$ 原生非负营养/毒物感受（记 $r_A(\tau) = (R_0 + R_1) + R_2,\; r_B(\tau) = (R_3 + R_4) + R_5$，不向大脑输入墙体撞击力或肌肉功耗）：
   $$G_{\text{food}}(\tau) = \max(0, s_{\text{val}}(\tau))\, r_A(\tau) + \max(0, -s_{\text{val}}(\tau))\, r_B(\tau), \quad G_{\text{poison}}(\tau) = \max(0, -s_{\text{val}}(\tau))\, r_A(\tau) + \max(0, s_{\text{val}}(\tau))\, r_B(\tau)$$
   $$x^{\text{raw}}_{16}(t) = x^{\text{raw}}_{17}(t) = G_{\text{food}}(t-1),\qquad x^{\text{raw}}_{18}(t) = x^{\text{raw}}_{19}(t) = G_{\text{poison}}(t-1)$$
   外环净回报 $r_{\text{env}}(t) = (G_{\text{food}}(t) - G_{\text{poison}}(t)) - E_{\text{eff}}(t)$ 仅用于进化评估 $J_{\text{life}}$，**绝不进入任何神经元或突触**；由反演对称（$s_0^* = -s_0$）确立新反作弊定理 $\mathbb{E}_w[J_{\text{life}}(\texttt{omit\_intero})] = -\mathbb{E}_w[E_{\text{eff}}(t)] \le 0$，并与 `no_plast` / `shuf_intero` / `zero_h_fog` 联合拆解先天反射与在线突触记忆。
3. **100% 纯中层组织、`G = 4` 核团 $\pi$-加权半局部均值（0 新增端口）与右壁固定 `2 × 4` 普通输出端口（$N_{\text{out}} = 8$）**：中层 $j < N_{\text{mid}}$（默认 `768`：`216` 背景立方格点 + `552` 前景按最大余数分配至 `G = 4` 个反射 3D 高斯核团）**无任何新增盒内端口**，直接在中层统计 4 核团 $\pi$-加权突触前迹均值 $\bar{p}^{\text{nuc}}_k(t) = \frac{\sum_{j<N_{\text{mid}}} \pi_{j,k+1} p_{t,j}}{\max(\sum_{j<N_{\text{mid}}} \pi_{j,k+1}, 10^{-6})}$ 并向全组织分发 $m_{\text{semi}, j}(t) = (\pi_{j,1}\bar{p}^{\text{nuc}}_0 + \pi_{j,2}\bar{p}^{\text{nuc}}_1) + (\pi_{j,3}\bar{p}^{\text{nuc}}_2 + \pi_{j,4}\bar{p}^{\text{nuc}}_3)$；右壁 $x = 1$ 固定排布 `2 × 4` 普通输出神经元（`N_tis = N_mid + 8 = 776`，`N_src = 796`，全部 `j >= N_mid` 在 `cand32_pk` 永久排除 `i < 20`）：第 1 排 `z=0.25` 固定 `4` 肌肉，第 2 排 `z=0.75` 为 `4` 颗全局广播神经元，两两均值构成 `2` 路全局调质 $g_0 = 0.5(p_{N_{\text{mid}}+4}+p_{N_{\text{mid}}+5}),\; g_1 = 0.5(p_{N_{\text{mid}}+6}+p_{N_{\text{mid}}+7})$。双尺度调质 $(m_{\text{semi}, j}, g_0, g_1)$ **仅接入局部可塑性输入**，绝不入 `z_drv`；`canonicalize_v5_genome` 仅按 $\mu_x$ 升序重排 `Block 1` 4 核团并同步置换 `W1_cell[:, 3:7]`（因出生噪声绑定下标而严格保证规范化幂等性与交叉对齐）。
4. **纯非负 $w \in [0, 1]$、胞体单乘 $s_W$、节点 4 参动态 + `FiLM` 与双型独立 `105D 4-GLU` 配直出 `u_rew` 换边头**：彻底取消 $w$ 负半轴与标度裁剪截断，初权 $w_{j,r}(0) = \tanh(|\Delta\mu_{i_r\to j} + \sigma_{w0, c_j}\varepsilon_{j,r}|) \in [0, 1)$（$\sigma_{w0, c_j}$ 留回 `Block 0` 类型级），前向仅在胞体乘 1 次 $s_{W,j}$：$z^{\text{drv}}_{t,j} = s_{W,j}(\sum_{\text{kind}=0} w_{j,r} h^{\text{in}}_{t,i_r} - \sum_{\text{kind}=1} w_{j,r} h^{\text{in}}_{t,i_r})$（含左壁感官边统一 Dale 非负）；`raw4_j = type5_{c_j}[1:5] + W_node z_j`（`W_node 4×3`）解码 `[lam_u, s_W, b_fe, b_fW]` 打成唯一 `float4 n_dyn4`，`W_film (4×3)` 产 $\boldsymbol{\beta}^{\text{node}}_j$ 打成 `n_film4`。8D 局部输入 $\mathbf{v}_{j,r} = [\text{sgn}_{j,r} p^{\text{in}}, h_t, \Delta h_t, m_{\text{semi}, j}, g_0, g_1, e, w]$ 在循环外算 `pre_inv`、循环内算 `pre_edge`，经按 `Exc / Inhib` 各自独立的 `105D H=4` 双线性 GLU（$\mathbf{q} = \tanh(a)\odot\tanh(b)$）、解耦遗忘/写入门 $(f, i)$（`b_i` 为类型级 2D 参数）与标量换边头 $u_{\text{rew}}$ 驱动：当 `rewire_mode` 且 $u_{\text{rew}} > 0$（按 $r=0..11$）时，沿 `cand32_pk` 环形游标换入首个未占邻居并重置 `(e=0, w=0)` 静默试探；否则更新 $e \in [-1, 1],\; w \in [0, 1]$。
5. **统一 `412D` 六块全维细粒度杂交、消融同口径与四大数学不变量**：`12 + 20 + 103 + 67 + 105 + 105 = 412D` 在 `2 机身 × 3 激活 × {static, rewire}` 共 `12` 臂间全对称共享（`V5_WHOLE_BLOCKS = ()` 全维 `DE` + 三路混合杂交，`13` 项配对消融中 `freeze_mid_plast` 与 `zero_h_fog` 均覆盖 $j < N_{\text{mid}}$ 与 $j \ge N_{\text{mid}}+4$ 仅豁免 4 肌肉口）；数学上严格守住：$e \in [-1, 1]$、$w \in [0, 1]$ 与有效电导 $s_{W,j} w \in [0, s_{W,j}]$ 有界不爆炸、暗室 `omit_sens == 0.0`、内感受反演 `omit_intero <= 0`、以及动态换边下纯 FP32 `dual_perm == 0.0` 逐拍比特等变。

### 5.17 零改脑双轮靶向迭代：`PondWorld-V5.1` 双营养稳态 + `ga_natural` 自然空间进化外环（`06-celltype-graph` V5.1，已完训并审计定性）

> **当前状态**：**100% 冻结 [brains/celltype_v5.py](../experiments/evo/brains/celltype_v5.py) 统一 `412D` 方案甲大脑**，已完成 [worlds/pond_homeostat.py](../experiments/evo/worlds/pond_homeostat.py) · [ops/ga_natural.py](../experiments/evo/ops/ga_natural.py) · [brains/celltype_v5_kernel.py](../experiments/evo/brains/celltype_v5_kernel.py) · [presets.py](../experiments/evo/presets.py) · [runner.py](../experiments/evo/runner.py) 源码、Stage 0 五门禁与云端 `2 臂 × 5,120` 代全量完训归档，并经四路只读审计定性，已并入 [V0–V5.2 `86` 臂看板](evidence/celltype-graph-v52/README.md)（完整数学推导、实测与审计记录见 [experiments/06-celltype-graph/celltype-graph-v51.md](experiments/06-celltype-graph/celltype-graph-v51.md)）。

1. **精简 `2` 臂纯游鱼 `rewire` 矩阵（`32` NVRTC 核、`5,120` 代）**：移除违背 Dale 非负约束的 `BiTanh`、`0/6` 破局的 `Jelly` 及可由演化退化的独立 `static` 训练臂（保留 `no_rewire` 配对消融），聚焦 **`ALL_V51_ARMS = ("v51_fish_postanh_rewire", "v51_fish_lif_rewire")`** 单种子（`seed=0`, `evo_gens=5,120`, 评估里程碑 `(2560, 5120)`），滚动核减半至 `32` 变体（复用 V5 `4` 发育核，全数 `0 B` spill）。
2. **`PondWorld-V5.1`（无雾 + 双营养稳态 + 胀满毒害 + 单次中寿反转）**：恒置 $v_{\text{fog}}(t) \equiv 1.0$ 根除 `120` 拍起搏器作弊，并将耗能系数下调至 `c_effort = 0.0020`；保留物理移动与鱼嘴前移 $r_{\text{mouth}}=0.14$，但把绑定改为于 $t_{\text{mod}} = t \operatorname{mod} 7200$ 的 `[3585, 3615)` 窗口单次余弦平滑反转 $u_s(t)$；机体维持双内禀营养储备 $(S_1, S_2) \in [0, 1]^2$（初值 $S_1(0)=0.35,\, S_2(0)=0.75$，基准代谢 `0.0055`，同化 `0.045`，过饱阈值 `0.65`）：
   $$S_k^{\text{pre}} = \max(0, S_k(t) - 0.0055),\quad u_k = \min(1 - S_k^{\text{pre}}, 0.045\,g_k),\quad b_k = 0.045\,g_k \operatorname{clip}\!\left(\frac{S_k^{\text{pre}} - 0.65}{0.35}, 0, 1\right) + \max(0, 0.045\,g_k - u_k)$$
   $$S_k(t+1) = S_k^{\text{pre}} + u_k,\qquad r_{\text{env}}(t) = 0.16\,\bigl(0.85\min(S_1, S_2) + 0.15\cdot\tfrac{S_1+S_2}{2}\bigr) - 2.50(b_1 + b_2) - e_{\text{eff}}(t)$$
   `Zone 3 (12..15)` 传入饥渴驱力 `[d_1, d_1, d_2, d_2]`（$d_k = 1 - S_k$，`omit_ctx / omit_body` 置零）；`Zone 4 (16..19)` 传入上一拍原味 `[g_relief, g_relief, g_distress, g_distress]`（$g_{\text{relief}}=(u_1+u_2)/0.045$, $g_{\text{distress}}=(b_1+b_2)/0.045$，`omit_intero / omit_body` 置零，`r_env / e_eff` 绝不入脑）。同一种嗅羽随内禀稳态在“补缺良药”与“过饱毒药”间平滑切换，产生对 `Inhib` 抑制控制、核团分区与长程记忆（配合 `zero_h_mid` @ `t > 0 && t % 600 == 0` 对非肌神经元清零）的真实生态刚需。
3. **`ga_natural`（纯粹黑盒、零脑索引先验、100% 相位不变自然空间遗传外环）**：以 `8 × 24` 二维周期环面种群（`n_pop = 192`）彻底取代人工分岛迁移、筛选漏斗与表型配额，从第 `1` 代到第 `5,120` 代执行完全统一的自然循环：（a）每名个体携带 `5` 维对数分布元基因 `(l_geo, l_gen, p_mut, sigma_mut, nu_tail)`，经中点叠加 `meta_tau = 0.15` 扰动与光滑三角波反射遗传；（b）有界稳健遗传距 $d_{\text{gen}}(i,j) = \frac{1}{D}\sum_{m=0}^{D-1}\tanh(|x_{i,m}-x_{j,m}| / s_m) \in [0, 1)$（$s_m = \max(10^{-4}, \operatorname{IQR}, 0.5\operatorname{std}, 0.05\,b_m)$）使外环自动免疫中性片段 $\pm 10^6$ 漂移；（c）禁自交双光滑生殖隔离择偶核 $P_{\text{mate}}(i\to j) \propto \mathbb{I}[j\neq i]\, K_{\text{geo}}\, K_{\text{gen}}\, W_{\text{fit}}(j)$（双边 $\ell_{\text{gen},i}\ell_{\text{gen},j}$ 与仿射不变排名权 $W_{\text{fit}} = \exp(-2.5\, r_j)$）；（d）严格零外推同源片段交叉（`cross_mean = 3.0`，逐位点等位基因精确拷贝）+ 环面加权局域标准差 $\sigma_{\text{loc}}$ 驱动的重尾 Student-$t$ 变异（`[-20, 20]` 裁剪、零硬基因截断）；（e）同季 `2N` 竞争 + Weibull 衰老死亡 $P_{\text{die}}(\text{age}) = 1 - \exp(-(\text{age} / 25.0)^2)$ 与半径 `1.5` 环面邻域繁衍定殖，以及严格只读的被动 `observer_hof` 与终局 `8` 种子 `VAL_DEV` 选冠。

### 5.18 冻结大脑下的第一性原理重写：`pond_satiety` 双变量饱腹-健康世界 + `ga_spatial` 极简拉伸环面外环（`06-celltype-graph` V5.2，已完训归档）

> **当前状态**：继续 **100% 冻结 [brains/celltype_v5.py](../experiments/evo/brains/celltype_v5.py) 统一 `412D` 方案甲大脑**，已完成 [worlds/pond_satiety.py](../experiments/evo/worlds/pond_satiety.py) · [ops/ga_spatial.py](../experiments/evo/ops/ga_spatial.py) 与 `--preset v52` 的 `2 臂 × 5,120` 代云端全量演化、留出盲测、`13` 项消融、`3` 项加试及 [V0–V5.2 `86` 臂证据包](evidence/celltype-graph-v52/README.md)归档（完整方程、量化实测与基因级根因分析见 [experiments/06-celltype-graph/celltype-graph-v52.md](experiments/06-celltype-graph/celltype-graph-v52.md)）。

V5.1 审计表明其双营养稳态世界存在“稳态极值落在过饱侧”“缓解/痛苦信号方向与外环奖惩相反”“初期增强觅食即被重罚”三处结构缺陷，`ga_natural` 的元基因、遗传距离核与局部方差缩放在种群收敛后被底噪主导，平局换代使种群年龄塌缩、衰老机制失效。V5.2 因此不修补参数，而是把世界与外环各自删减到最少的必要原语：

1. **`pond_satiety` 只保留饱腹度 $s \in [0, 1]$ 与健康积分 $H$ 两个生理变量**：运动功耗并入饱腹消耗 $s^{\text{pre}} = \max(0, s - (\delta_{\text{bmr}} + c_{\text{eff}}\sum_k m_k^2))$，食物同化后截顶并单独记溢出 $o$；健康率取严格单峰光滑形式 $f_{\text{sat}}(s, o) = 1 - k(s)(s - 0.5)^2 - k_{\text{hi}}\,o$（饥饿侧 $k_{\text{lo}}$ 更陡），使“在 $s = 0.5$ 附近停食”成为唯一最优，毒物直接按倍数扣健康，外环适应度 $J_{\text{life}} = H(T)/T$ 且绝不入脑。
2. **内感受与外环奖惩同号**：`Zone 3` 直接给出 $[s, s, 1-s, 1-s]$，`Zone 4` 由同拍健康率增量 $d_{\text{eat}} = f_{\text{sat}}(s_{t+1}, o) - f_{\text{sat}}(s^{\text{pre}}, 0) - c_{\text{pois}}\,g_{\text{pois}}$ 经 $\tanh$ 拆成互斥的好/坏两路；不进食时严格为零，过饱侧进食只报“坏”。气味-食物绑定按固定周期多次翻转，每次翻转为带中点偏移的对称余弦过渡，在任意寿命长度上连续且无零营养拍。
3. **`ga_spatial` 只保留四个机制**：拉伸环面 `3 × 3` Moore 邻域内按 `ema` 做标准差归一化 softmax 择偶（零全局排名）；每个子代独立抽取重尾幅度决定的片段交叉率，连续覆盖克隆、长片段与近均匀交叉；变异个数与变异步长取两个固定重尾分布（个数可为零、步长不截幅且只按初始化边界缩放）；重叠世代下 Weibull 衰老空位由邻域最优子代定殖，存活个体只会被自身子代以“超过父代一个四分位距噪声边际”的方式替换，克隆永不杀父。终选在空间分区代表与全局老练个体中去重，并在未见出生种子上无泄漏复评，不设名人堂。
4. **完训机理归纳（定性规律与结构边界）**：实证确认零改脑的前提下仅通过连续垫脚石物理与去噪后局部空间遗传外环即可解除冷启动死锁与年龄/方差塌缩，令不同激活体制自发分化为两条稳定闭环路径——稀疏脉冲路线锚定 `Zone 3` 读数与生理需求广播实现跨翻转零样本缩放与损毁保持，稠密单边连续路线锚定 `Zone 4` 反馈与半局部核团广播协同但依赖原尺寸电流平衡；同时两项零消融的源码级解码定位出更深一层的科学事实：当环境尚未迫使智能体在正驱动下执行快速反相急刹冲突选择时，演化会将 `Inhib` 类别劫持为低胞体增益静音开关并主动将换边头偏置锁负，从而无需真正的活跃脉冲抑制与终态换边即可满足任务需求。

---

## 六、仓库五层文档职责与维护规矩

| 层级 | 文件 | 职责边界（严禁串层堆砌） |
|---|---|---|
| **1. 首页总览** | [README.md](../README.md) | 放研究愿景、当前研究状态卡片、三大开放科学瓶颈与一键运行/目录入口。 |
| **2. 纯净设计** | **`docs/design.md`（本页）** | 只放五词宗旨、科学死规矩、数学方程定义、机理诊断、拐杖清零线与现行架构前沿设计；**严禁再往本页堆实验跑分明细表**。 |
| **3. 术语符号字典** | [graph-parameter-terms.md](graph-parameter-terms.md) | 全仓唯一权威字典：严格定义全部缩写、数学符号、代码变量、测试世界、实验臂、诊断与统计指标。 |
| **4. 实验索引** | [experiments.md](experiments.md) | 串联历轮时间线脉络与各期实验一句话结论地图，逐轮导向各期正式报告。 |
| **5. 正式证据** | [evidence/](evidence/README.md) | 按 `evidence/<study>/README.md` + 原始汇总 JSON 独立归档每一轮受控实验的全部原始数值、统计检验、CI 与消融详表。 |

> [!IMPORTANT]
> **活文档同步硬规矩**：以后凡修改核心机制方程、增加新受控实验证据包、新增缩写/符号或正式重构 `experiments/` 与 `scripts/` 模块，必须在同一次变更中按上述五层职责精确分流更新，并同时运行 `python -B scripts/check_docs.py` 与针对新增证据页的 `python -B scripts/check_docs.py --verbose ...` 保证全仓零断链。
