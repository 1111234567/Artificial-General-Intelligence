<a id="agi"></a>

# agi · 持续学习研究

我们想搞清楚一个核心问题：**一个从简单结构出发的智能体，能不能在连续时间里不断电活着，边行动边猜下一步会发生什么，靠自己长出的神经分工记住老本事、同时越学越快？**

> **找任何核心设计、死规矩、代码“人工拐杖”和下一步怎么推进，直接看项目唯一核心活文档：[docs/design.md](docs/design.md)。**  
> 2026-12-01 之前的十月–十一月全部淘汰旧框架（`src/`、`test/`、`pulse_game` 及早期历史实验/旧单轮报告）均已完整封存于远端 Git Tag `archive/pre-v3-2026-12-01`，`main` 分支仅保留清晰清爽的现行活跃主线。

<a id="目前测到了什么"></a>

## 我们在追什么，现在走到哪一步

早期我们做过手写局部规则与高维生物拟真基因组（`self-evolving-v1~v6`、`genomic-agent-v1/v2`），在 `2026-12-02` 全面清理 `8` 项隐性拐杖（同时将 `v3` 阶段 1.5 标为历史作废归档）后，主线截至 `2026-12-14` 已将全部 **`29` 个独立实验的完整数学公式、全维基因解码表、实测与复现命令** 按 `6` 阶段整理至 [`docs/experiments/`](docs/experiments/06-celltype-graph/celltype-graph-v2.md)，对应的 **13 套冻结 JSON / HTML 证据档案** 保存在 [docs/evidence/](docs/evidence/README.md)（全部缩写/符号/变量完整定义见 [术语与符号字典](docs/graph-parameter-terms.md)）：

| 阶段与定位 | 做了什么与实测边界 | 入口 |
|---|---|---|
| **当前唯一纯净设计** | 五词极简范式、七条死规矩、拐杖清零台账与**无读出统一空间组织 + 高分辨率无界/层流/交错网格 MAC NS + 阶段 06 无流体多细胞类型稀疏有向图（V0 / V1 / V2）**数学定义（不含实验跑分表） | [**docs/design.md**](docs/design.md) · [**术语符号总表**](docs/graph-parameter-terms.md) |
| **最新前沿：`06-celltype-graph` V0 / V1 / V2 12 臂全量收官（独立包 `experiments/celltype_graph/`）** | 彻底去掉 3D 流体，严守局部 3D 拓扑与零 `S->M` 直连：<br>1）**V2 终版（全员统一减法 `156D hand / 216D mlp` + 每外拍三类独立 `f_plast_{exc,inhib,mot}` + `3 激活 × 2 迹 × 2 可塑性` 12 臂 420 代，Colab `gpu-g4` `2.02 h` 全量收官）**：全员三激活统一砍除 `a_act` 与 `* lam_u`（共享 `u_pre=(1-lam_u)*u+z_drv`），砍除 4 核团、`Mul/Gate/Mod`、`kappa_delta`、`beta_glob` 与 3 条冗余 `f_wire`，修复 LIF 6 大 Bug（`gen=0` 存活率由 `12%` 跃升至 `51.6%`）并配 3 套独立无偏置 `20D f_plast` 与全 `196/196` 核 `0 B` spill（`sm_89 / sm_120`）。盲测结果：**#1 `v2_bitanh_diff_mlp` 创无流体全专题新高 `MIX-2400 = 0.3696`**（较 V1 冠军 `+4.15 pp`，`minEp = 0.2571`、**`omit_ctx = -6.77 pp p=2.1e-5`** 达 V1 近 4 倍、`freeze_mid -12.15 pp`、`mirror_a4 = 0.4397`、跨 $N \in \{384,768,1152\}$ `0.3550–0.3696`），**首次在零手工公式下由纯自由 `f_plast` 自发重新演化出三因子赫布 + Oja 稳态刹车**（`Inh [+9.22 L*e, -14.40 rho^2*W]`、`Mot [+17.32 L*e, -4.40 rho^2*W]`），420 代仍陡峭爬升（`+0.0365`）且成体 7,200 拍权重极度干净收敛（`|W_mid|max = 0.178`, `|W_mot|max = 0.061`）；**#2 `v2_bitanh_diff_hand = 0.3634`**（`mirror_a4 = 0.4536`，但成体审计抓获运动端 `argmax` 权飘至 `734`）与 **#3 `v2_bitanh_state_hand = 0.3569`**（真 E/I 共存 `[34, 695]`、`ablate_inhib -31.67 pp`、成体干净 `<=0.91`）同步刷新纪录；同时诚实实锤两道结构根因——3 套独立随机 `20D f_plast` 致冷启动概率跌至 $\approx 1/512$（其余 5/6 `mlp` 臂未破线），裸单变量硬阶跃 LIF 在在线可塑性下因零宽临界刀刃将 4/4 LIF 臂赶入 `always_1 = 56%–100%` 癫痫掩体。<br>2）**V1（`455D` 严格 Dale E/I 真分家 + `BLX-0.30` 零截断，G4 `1.41 h` 收官）**：#1 `v1_bitanh_ei = 0.3281` 首次实锤抑制神经元真因果分工（`ablate_inhib -5.20 pp`、`omit_ctx -1.70 pp`），`BLX-0.30` 彻底治住基因爆冲。<br>3）**V0（`425D` 12 臂收官）**：Top-5 `0.3033–0.3109` 反超带流场 V10-A (`0.2986`)，`ro4_direct` 完胜，并锁定 V0 缺 0 平台与死角隔离根因。 | [**V2 12 臂完整实测**](docs/experiments/06-celltype-graph/celltype-graph-v2.md) · [V1 10 臂完整实测](docs/experiments/06-celltype-graph/celltype-graph-v1.md) · [V0 12 臂完整报告](docs/experiments/06-celltype-graph/celltype-graph-v0.md) · [celltype_graph 代码](experiments/celltype_graph/README.md) |
| **前序前沿：`mac-ns-fluid-v1` (V0–V10-A)** | 完成两轮统一 **`ep3_a4` 脉冲（`360` 代 / `pop=192` / `era=2400`）** 的 **V8 / V9 / V10-A 七臂头对头 `gpu-g4` 正式盲测**（首轮 `meta4i_v2`、次轮零模拟退火零分数先验 **`meta4i_v3`**，格局高度复现）：**V8** 在两轮均居首位（`v2`: `A 0.3113 / B 0.3488 / C 0.3521`；`v3`: **`A 0.3226 (+1.13%, omit_ctx -3.42% p=8.2e-5)`** / `B 0.3218` / **`C 0.3375`**，全员 `omit_ctx / omit_cue1` 显著但依赖 Softmax/对比且 `frozen_fluid` 不显著）；**V9（`51D` 出端 + 2 口双符号直读）** 两轮均卡死 25% 随机线（`v2: 0.2415 / 0.2586`；`v3: 0.2526 / 0.2576`），彻底排除优化器归因；**V10-A（`416D` 七块拼图发育 + 全图瓶颈回写）** 在 100% 沿用 V9_A 物理核（`0%` 微步开销、`0B spill`）下两轮稳定拉升至 **`v10a_ga = 0.3017 / 0.2986`** 与 **`v10a_wb = 0.2921 / 0.2917`**（`minEp = 0.1660 / 0.1772`，`v3` `wb` 演化出 `omit_cue1 -4.00% p=4e-6`），`mixability` 达 `0.78–0.94 (100%)`，退回欧氏连线 **`euclid_topo`** 两轮全数暴跌 `-3.84%..-5.38% (p <= 6e-6)` 形成双向因果闭环；同时诚实实锤 `zero_birth_mu`、`v10a omit_ctx` 与全 7 臂 `frozen_fluid` 均未达正向显著 | [V10-A 拼图发育实测](docs/experiments/05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md) · [V9 出端/GA/ep3 文档](docs/experiments/05-mac-navier-stokes/mac-ns-v9-outgoing.md) · [V8 局部信用文档](docs/experiments/05-mac-navier-stokes/mac-ns-v8-local-credit.md) · [V7-Leaky / 多核团](docs/experiments/05-mac-navier-stokes/mac-ns-v7-leaky-multinuclei.md) · [V0–V6 文档](docs/README.md) |
| **减法层流基准：`laminar-fluid-18d-v1`** | 在 `highres-fluid-v1` 基础上彻底砍除 `rho / fl_nb / c_p / 0.05` 截断，重构 `TPN=4` 寄存器常驻 NVRTC 内核（双卡 `0B spill`, `dual_perm=0.0`, `s_to_m=0`）+ 正交 **18D 三块基因组**（无界带符号正/抑双驱动、`beta_neg`、解耦 `mu_visc / lam_c / lam_e / lam_th`、动态 `D_b`）+ **Speciated SHADE** + 动态 `dev` + `era_len=2400`，双卡 LPT（`1475.66 s, balance=0.8799`）彻底消除 `mirror_b4` 种子分化：`mirror_b4` 盲测 **`0.31211`（`-0.37578`，对齐 `3×1200` `0.28585 > 0.26166`）**、`mirror_s_long` 达 **`0.42378`（`-0.15244`，`s0` E2 峰 `0.5187`；对齐 `3×1200` `0.37680 > 0.32733`）**，主口径均超越稠密直连 `true-step-act-wb-v1` 且五项因果控制全过；同时三维度诊断精确锁定沿深度 $x > 0.6$（含 `motor` 层）因半波衰减与 `O(h⁴)` 马太效应导致流速和学习归零的**深度断流坍缩** | [laminar-fluid-18d-v1 证据报告](docs/evidence/laminar-fluid-18d-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **前序流场对照：`highres-fluid-v1`** | NVRTC v2 八核 `0B spill`、$N_{\text{mid}}=192, K_{\text{SYN}}=32, K_{\text{FL}}=32$、`s_to_m_shortcuts=0`、**全自然域映射（零上下界）且时间步深 $D_b \ge 1$ 交由基因演化**，经双卡并行盲测（`EVAL n=20`）：`3D_Fluid_Matched`（`20D`，$D=[18..54]$）在 `mirror_s_long`（`-0.34534 / 0.32733`）压倒 `2D_Fluid_HighRes`（`-0.39745`, `p_holm=1.2e-5`）与 `2D_NoFluid_HighRes`（`-0.40700`），且**成为 `mirror_b4` 前序唯一破随机线臂**（`-0.47668 / 0.26166`, `p_holm=2e-5`）并通过控制；同时证实 `2D_Fluid_EvolvedNoise` 纯有害（`-0.49900`）与 `56D MultiNuclei` 常量输出过拟合 | [highres-fluid-v1 证据报告](docs/evidence/highres-fluid-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **反传与稠密对照：`minimal-flow-toy-v1` & `true-step-act-wb-v1`** | ① `minimal-flow-toy-v1`（`222.68 s`）证实无先验下仅靠三方程质量守恒流场潮汐 5 臂停在随机线（`0.240–0.252`），`BPTTBoot`（`0.315–0.343`）则暴露源于 `r0` 初权记忆（`no_plasticity` 仍达 `0.494`）；② `true-step-act-wb-v1`（`1295.29 s`）测出稠密全连无自环 `act(W h + b)` 在 `mirror_s_long`（`0.40834`）与 `mirror_b4`（`0.30004`）上界，但 `freeze_middle` 对照无损甚至反超（`p=0.0103`），证明 `S->M` 直连会让学习缩回表层读出 | [**minimal-flow-toy-v1**](docs/evidence/minimal-flow-toy-v1/README.md) · [**true-step-act-wb-v1**](docs/evidence/true-step-act-wb-v1/README.md) |
| **前序阶段四：`spatial-readout-free-v1`** | 先用 Route-B 空间高斯蓝图 + `mirror_s` 揭露“特权独立读出层 `W_MI` 截胡内部塑形”及“`mirror_a/b` `2/4` 动作盲排除漏洞”；随后**彻底砍掉 `W_MI`** 构建 $N_{\text{tot}}=60 I + 4 M$ 无读出统一空间组织 + 正半波稀疏侧抑制 `u_rms_pos` + 逐边 `Edge-RMS`：`RF_Blueprint_NP` 在严密 4 动作 `mirror_s` (`0.6605`) 与 `mirror_s_long` (`0.8430`, `N=128` 扩至 `0.8853`) 超越 `RF_MotorOnly` 与 `V2_Full_18`（`mirror_s`），而**纯局域 `RF_Blueprint_Hebb`** 在 13/16 高噪 `mirror_b4` 上以 `0.3778` 击败 `RF_MotorOnly`（`p_holm=0.00002`）并将内部 `SNR` 拉到 `2.30×`（反超对称回传 `V2_Full_18` 的 `2.14×`） | [**spatial-readout-free-v1 证据报告**](docs/evidence/spatial-readout-free-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **照妖镜与减法基线：`minimal-graph-v1 / v2`** | `v1` 三轮受控减法确立 `5` 根承重墙并由 `NoRec_8_diag` 暴露旧任务与旧律极限；`v2` 建立照妖镜 `mirror_a / mirror_b` 并证 `V2_Full_18`（1 跳对称回传 `Q-TD`）在 `mirror_b` 达 `0.8167` 碾压无循环 `0.4338`，同时确立为有回传参照天际线；早先 `v3` 阶段 1.5 已标作废归档 | [v2 证据报告](docs/evidence/minimal-graph-v2/README.md) · [v1 证据报告](docs/evidence/minimal-graph-v1/README.md) · [v3 历史归档](docs/evidence/genomic-agent-v3/README.md) · [v2 生物等参](docs/evidence/genomic-agent-v2/README.md) |
| **当前外标基准**：`continual-standard-v1` & `v6` | 三条外部公开序列（Fashion/PMNIST 延迟与 RotMNIST 旋转）`n=20` 隔离评测：`v6` 消除了 `A=8` 掌握期负迁移、并在高干扰 `seq_pmnist_delay` 跑赢同骨架 BPTT；但零延迟旋转仍落后全反传天际线 | [外标基准代码](experiments/continual_benchmark/README.md) · [评测标准 v1](docs/benchmark-standard-v1.md) · [v6 证据报告](docs/evidence/self-evolving-v6/README.md) · [8 臂基线报告](docs/evidence/continual-standard-v1/README.md) |
| **历史档案**：10 月–11 月全套旧实验 | 早期 LIF/GRU/RTRL、`two-site-v1`、`self-evolving-v1~v5` 及旧单轮报告 | Git Tag `archive/pre-v3-2026-12-01`（历史脉络摘要见 [实验总索引](docs/experiments.md)） |

## 当前开放问题

结合截至 `2026-12-14` 的无读出统一空间组织（`spatial-readout-free-v1`）、稠密基线（`true-step-act-wb-v1`）、高分辨率/18D 层流（`highres-fluid-v1`、`laminar-fluid-18d-v1`）、MAC Navier-Stokes V0–V10-A（`mac-ns-fluid-v1`）与最新无流体多细胞类型稀疏有向图（[`06-celltype-graph` V0 / V1 / V2](docs/experiments/06-celltype-graph/celltype-graph-v2.md)）全量实证与减法演进，当前核心开放科学瓶颈为（详尽公式与剖析见 [docs/design.md](docs/design.md)）：

1. **如何破开“两体相关迹 + 全局标量奖惩”在三拍延迟异或（`omit_cue1`）与高噪 `mirror_b4` 上的硬上限，并破解自由可塑性 `f_plast` 的冷启动彩票与硬脉冲 LIF 零宽临界刀刃？**  
   最新 [06-celltype-graph V2](docs/experiments/06-celltype-graph/celltype-graph-v2.md) 12 臂 × 420 代全量盲测已取得里程碑突破：**#1 `v2_bitanh_diff_mlp` 将无流体新高推至 `MIX-2400 = 0.3696`（`minEp = 0.2571`、`omit_ctx = -6.77 pp p=2.1e-5`）**，首次在零手工公式下由纯自由 `f_plast` 自主重新演化出三因子赫布 + Oja 稳态刹车、420 代仍在陡爬且成体权重极其健康（`|W_mid|max = 0.178`），同时 `#2/#3` 将零样本 `mirror_a4` 推高至 `0.4536 / 0.4524`；但也精准暴露了三道硬边界：（a）`omit_cue1` 全员仍不显著、`mirror_b4` 行为精度仍卡 `25%`（`PosTanh` 权重 SNR 已达 `15.74×` 却未能转成行为解）；（b）3 套独立随机 `20D f_plast` 使冷启动同时命中概率跌至 $\approx 1/512$（5/6 `mlp` 臂未破线，下代需改“1 套共享基底 + 微幅类型残差”消除指数运气依赖）；（c）即便修完 V1 全部 6 项 Bug 并把 `gen=0` 存活率拉到 `51.6%`，裸硬阶跃 LIF 在在线可塑性下仍因零宽临界刀刃全员躲入 `always_1 = 56%–100%` 癫痫掩体（若继续推 LIF 需补零目标发放率的物理 STD 囊泡耗竭刹车）。
2. **怎么让智能体真正在突袭回访前 4 拍（`rev4`）守住旧规则，而不是一律演化成快删重学？**  
   从早先 `V2_Full_18`、无读出 `readout-free-probe` 到 `highres-fluid-v1`（`rev4 = 0.239–0.252`）、`laminar-fluid-18d-v1`（`mirror_s_long rev4 = 0.1656`）及 `mac-ns-fluid-v1`（`Arm C rev4 = 0.1396`, `V3 rev4 = 0.1438`），单目标后期或总回报均倾向把快速塑形参数推向覆盖旧记忆；如何在无任务边界提示下分化出慢巩固记忆流形或局部慢亚群仍是关键难点。
3. **跨全套严苛基准综合胜过对称回传与稠密直连天际线并正式替代 `v3_*.py` 的最终落库门槛**：  
   只有当无反传、无独立 `W_MI` / `S->M` 捷径且不依赖 `BPTTBoot` 先验的新一代空间封闭盒流体组织在解开双向局部耦合与 `rev4`、`N=32..128` 跨体量扩容及全部破坏性因果控制上全面超越 `V2_Full_18` 与 `true-step-act-wb-v1`，且严守纯 FP32 `dual_perm_max_diff == 0.0` 时，才正式重构 `v3_*.py`。

<a id="文档与目录"></a>

## 精简后仓库怎么找东西

| 你想看什么 | 入口 |
|---|---|
| **核心设计与分阶段实验文档** | [核心活文档 `docs/design.md`](docs/design.md) · [**29 份分阶段实验公式文档总目录**](docs/README.md) · [实验总索引 `experiments.md`](docs/experiments.md) |
| **活跃实验代码包** | [实验代码目录](experiments/README.md) · [**多细胞稀疏图 `celltype_graph`**](experiments/celltype_graph/README.md) · [基因发育 `genomic_agent`](experiments/genomic_agent/README.md) · [外部持续学习基准 `continual_benchmark`](experiments/continual_benchmark/README.md) |
| **入门小实验（纯 CPU）** | [labs 入门实验索引](labs/README.md)（[lab01_reservoir](labs/lab01_reservoir/README.md) · [lab02_recurrent](labs/lab02_recurrent/README.md)） |
| **冻结 JSON/HTML 证据档案库** | [冻结证据清单目录 `docs/evidence/`](docs/evidence/README.md) · [参考文献核验](docs/reference.md) · [图模型参数术语](docs/graph-parameter-terms.md) · [变更记录](CHANGELOG.md) |
| **维护脚本与本机数据** | [工具与调度器说明](scripts/README.md) · [本机数据索引](data/README.md) |

<a id="最少命令"></a>

## 本机查看与校验

在仓库根目录运行以下命令，分别校验全仓文档链接、运行全套活跃单元测试（13 组离线/快速校验），或通过调度器查看工作模式：

```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments scripts labs
.\.venv\Scripts\python.exe -B scripts/dual_gpu.py pytest --mode local
# 如需检出 2026-12-01 精简前的全套历史目录：
git checkout archive/pre-v3-2026-12-01
```
