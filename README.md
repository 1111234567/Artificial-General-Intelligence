<a id="agi"></a>

# agi · 持续学习研究

我们想搞清楚一个核心问题：**一个从简单结构出发的智能体，能不能在连续时间里不断电活着，边行动边猜下一步会发生什么，靠自己长出的神经分工记住老本事、同时越学越快？**

> **找任何核心设计、死规矩、代码“人工拐杖”和下一步怎么推进，直接看项目唯一核心活文档：[docs/design.md](docs/design.md)。**  
> 2026-12-01 之前的十月–十一月全部淘汰旧框架（`src/`、`test/`、`pulse_game` 及早期历史实验/旧单轮报告）均已完整封存于远端 Git Tag `archive/pre-v3-2026-12-01`，`main` 分支仅保留清晰清爽的现行活跃主线。

<a id="目前测到了什么"></a>

## 我们在追什么，现在走到哪一步

早期我们做过手写局部规则与高维生物拟真基因组（`self-evolving-v1~v6`、`genomic-agent-v1/v2`），在 `2026-12-02` 全面清理 `8` 项隐性拐杖（同时将 `v3` 阶段 1.5 标为历史作废归档）后，主线截至 `2026-12-07` 沿着**极简基因 · 稀疏有向循环图 · 成年局部自修改 · 零反传 · 零样本可扩容**完成并全量归档了 **13 项可复现实验证据**（全部缩写/符号/变量完整定义见 [术语与符号字典](docs/graph-parameter-terms.md)）：

| 阶段与定位 | 做了什么与实测边界 | 入口 |
|---|---|---|
| **当前唯一纯净设计** | 五词极简范式、七条死规矩、拐杖清零台账与**无读出统一空间组织 + 高分辨率无界/层流/8×8×8 MAC NS 稀疏流场**数学定义（不含实验跑分表） | [**docs/design.md**](docs/design.md) · [**术语符号总表**](docs/graph-parameter-terms.md) |
| **最新前沿：`mac-ns-fluid-v1`** | 在 18D 层流之后推进 8×8×8 / 16×16×16 Staggered MAC Navier-Stokes 耦合研究（`mirror_s_long, s_to_m=0`）：**V0–V2** 从 `h_bar` 中心化（`0.45531`）与 MAC NS 破 `0.53` 推进至 `Arm C`（`0.59654`），并经 `frozen_fluid` 拆穿开环退化；**V3**（`25D`）首次实现真流体因果耦合但受限于周期均匀风；**V4**（六壁封闭盒, `Eval 2400 late3=0.47223`）封死环风并揭露策略分裂；**V5**（[mac_ns_v5_box768.py](experiments/genomic_agent/mac_ns_v5_box768.py), `768/K=8`）出现冷启动死胎（`val≈-0.49`）；**V6**（[mac_ns_v6_ioflow.py](experiments/genomic_agent/mac_ns_v6_ioflow.py), `29D`, 边界 `S/M` 虚空源汇 + 备妥 16³ 核 [mac_ns_v6_grid16.py](experiments/genomic_agent/mac_ns_v6_grid16.py)）3 种子 × 160 代实测 `Eval 1200 late3=0.56328 / Eval 2400 late3=0.59848`（去 IO 掉 `-22.6%..-24.7%`、去中层体力仅 `-0.06%..-0.93%`），并诊断出浅层长边（`3.62` 跳）与尾拍空转问题；现已将 `V6` 扩展接入 `mirror_a` 跨干扰期时序异或流（含 `omit_cue1 / frozen_fluid` 消融与安全 `--chunk-trials`）及纯局部 `K=8` `16³`（`box768_k8_local_g16`，64 次断链自动重抽保连通），统一封装于 [mac_ns_interface.py](experiments/genomic_agent/mac_ns_interface.py)、18 模型 3D 看板 [flow_3d_unified.html](docs/evidence/mac-ns-fluid-v1/flow_3d_unified.html) 与 [V6 深度看板](docs/evidence/mac-ns-fluid-v1/v6_convergence_depth.html) | [**mac-ns-fluid-v1 证据报告**](docs/evidence/mac-ns-fluid-v1/README.md) · [统一 3D 看板](docs/evidence/mac-ns-fluid-v1/flow_3d_unified.html) · [V6 深度诊断](docs/evidence/mac-ns-fluid-v1/v6_convergence_depth.html) |
| **减法层流基准：`laminar-fluid-18d-v1`** | 在 `highres-fluid-v1` 基础上彻底砍除 `rho / fl_nb / c_p / 0.05` 截断，重构 `TPN=4` 寄存器常驻 NVRTC 内核（双卡 `0B spill`, `dual_perm=0.0`, `s_to_m=0`）+ 正交 **18D 三块基因组**（无界带符号正/抑双驱动、`beta_neg`、解耦 `mu_visc / lam_c / lam_e / lam_th`、动态 `D_b`）+ **Speciated SHADE** + 动态 `dev` + `era_len=2400`，双卡 LPT（`1475.66 s, balance=0.8799`）彻底消除 `mirror_b4` 种子分化：`mirror_b4` 盲测 **`0.31211`（`-0.37578`，对齐 `3×1200` `0.28585 > 0.26166`）**、`mirror_s_long` 达 **`0.42378`（`-0.15244`，`s0` E2 峰 `0.5187`；对齐 `3×1200` `0.37680 > 0.32733`）**，主口径均超越稠密直连 `true-step-act-wb-v1` 且五项因果控制全过；同时三维度诊断精确锁定沿深度 $x > 0.6$（含 `motor` 层）因半波衰减与 `O(h⁴)` 马太效应导致流速和学习归零的**深度断流坍缩** | [laminar-fluid-18d-v1 证据报告](docs/evidence/laminar-fluid-18d-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **前序流场对照：`highres-fluid-v1`** | NVRTC v2 八核 `0B spill`、$N_{\text{mid}}=192, K_{\text{SYN}}=32, K_{\text{FL}}=32$、`s_to_m_shortcuts=0`、**全自然域映射（零上下界）且时间步深 $D_b \ge 1$ 交由基因演化**，经双卡并行盲测（`EVAL n=20`）：`3D_Fluid_Matched`（`20D`，$D=[18..54]$）在 `mirror_s_long`（`-0.34534 / 0.32733`）压倒 `2D_Fluid_HighRes`（`-0.39745`, `p_holm=1.2e-5`）与 `2D_NoFluid_HighRes`（`-0.40700`），且**成为 `mirror_b4` 前序唯一破随机线臂**（`-0.47668 / 0.26166`, `p_holm=2e-5`）并通过控制；同时证实 `2D_Fluid_EvolvedNoise` 纯有害（`-0.49900`）与 `56D MultiNuclei` 常量输出过拟合 | [highres-fluid-v1 证据报告](docs/evidence/highres-fluid-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **反传与稠密对照：`minimal-flow-toy-v1` & `true-step-act-wb-v1`** | ① `minimal-flow-toy-v1`（`222.68 s`）证实无先验下仅靠三方程质量守恒流场潮汐 5 臂停在随机线（`0.240–0.252`），`BPTTBoot`（`0.315–0.343`）则暴露源于 `r0` 初权记忆（`no_plasticity` 仍达 `0.494`）；② `true-step-act-wb-v1`（`1295.29 s`）测出稠密全连无自环 `act(W h + b)` 在 `mirror_s_long`（`0.40834`）与 `mirror_b4`（`0.30004`）上界，但 `freeze_middle` 对照无损甚至反超（`p=0.0103`），证明 `S->M` 直连会让学习缩回表层读出 | [**minimal-flow-toy-v1**](docs/evidence/minimal-flow-toy-v1/README.md) · [**true-step-act-wb-v1**](docs/evidence/true-step-act-wb-v1/README.md) |
| **前序阶段四：`spatial-readout-free-v1`** | 先用 Route-B 空间高斯蓝图 + `mirror_s` 揭露“特权独立读出层 `W_MI` 截胡内部塑形”及“`mirror_a/b` `2/4` 动作盲排除漏洞”；随后**彻底砍掉 `W_MI`** 构建 $N_{\text{tot}}=60 I + 4 M$ 无读出统一空间组织 + 正半波稀疏侧抑制 `u_rms_pos` + 逐边 `Edge-RMS`：`RF_Blueprint_NP` 在严密 4 动作 `mirror_s` (`0.6605`) 与 `mirror_s_long` (`0.8430`, `N=128` 扩至 `0.8853`) 超越 `RF_MotorOnly` 与 `V2_Full_18`（`mirror_s`），而**纯局域 `RF_Blueprint_Hebb`** 在 13/16 高噪 `mirror_b4` 上以 `0.3778` 击败 `RF_MotorOnly`（`p_holm=0.00002`）并将内部 `SNR` 拉到 `2.30×`（反超对称回传 `V2_Full_18` 的 `2.14×`） | [**spatial-readout-free-v1 证据报告**](docs/evidence/spatial-readout-free-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **照妖镜与减法基线：`minimal-graph-v1 / v2`** | `v1` 三轮受控减法确立 `5` 根承重墙并由 `NoRec_8_diag` 暴露旧任务与旧律极限；`v2` 建立照妖镜 `mirror_a / mirror_b` 并证 `V2_Full_18`（1 跳对称回传 `Q-TD`）在 `mirror_b` 达 `0.8167` 碾压无循环 `0.4338`，同时确立为有回传参照天际线；早先 `v3` 阶段 1.5 已标作废归档 | [v2 证据报告](docs/evidence/minimal-graph-v2/README.md) · [v1 证据报告](docs/evidence/minimal-graph-v1/README.md) · [v3 历史归档](docs/evidence/genomic-agent-v3/README.md) · [v2 生物等参](docs/evidence/genomic-agent-v2/README.md) |
| **当前外标基准**：`continual-standard-v1` & `v6` | 三条外部公开序列（Fashion/PMNIST 延迟与 RotMNIST 旋转）`n=20` 隔离评测：`v6` 消除了 `A=8` 掌握期负迁移、并在高干扰 `seq_pmnist_delay` 跑赢同骨架 BPTT；但零延迟旋转仍落后全反传天际线 | [外标基准代码](experiments/continual_benchmark/README.md) · [评测标准 v1](docs/benchmark-standard-v1.md) · [v6 证据报告](docs/evidence/self-evolving-v6/README.md) · [8 臂基线报告](docs/evidence/continual-standard-v1/README.md) |
| **历史档案**：10 月–11 月全套旧实验 | 早期 LIF/GRU/RTRL、`two-site-v1`、`self-evolving-v1~v5` 及旧单轮报告 | Git Tag `archive/pre-v3-2026-12-01`（历史脉络摘要见 [实验总索引](docs/experiments.md)） |

## 当前开放问题

结合截至 `2026-12-07` 的无读出统一空间组织（`spatial-readout-free-v1`）、稠密基线（`true-step-act-wb-v1`）、高分辨率/18D 层流（`highres-fluid-v1`、`laminar-fluid-18d-v1`）与 8×8×8 MAC Navier-Stokes（`mac-ns-fluid-v1`）实证结果，当前核心开放科学瓶颈为（详尽公式与剖析见 [docs/design.md](docs/design.md)）：

1. **突破“线性势流躺赢”与克服封闭盒浅层长边退化，让内部神经体力真正承担动态条件路由**：  
   V0–V4 已确立闭盒真因果流场；进一步在 `V5`（`768/K=8` 冷启动退化）与 `V6`（边界 `S/M` 虚空源汇 29D `192/K=32`，`Eval 2400 late3=0.59848`）中看到，只要任务本身是零记忆直出映射且存在长边捷径（`3.62` 跳），边界压差就能把 `87%–93%` 有效边直接顺向导通并使中层体力闲置（`zero_mid < 1%`）、试次尾段 `32%–56%` 拍空转。目前已落地 `mirror_a` 跨干扰期时序异或流与纯局部 `K=8` `16³`（`box768_k8_local_g16`，64 次断链自动重抽保连通）用于逼出深层时间记忆与内部流体计算（探索性 `K=32` Mirror A 已暴露突触跨度 `2.14h–2.58h` 与流体格尺错配及 `D=1` 捷径塌缩）。
2. **怎么让智能体真正在突袭回访前 4 拍（`rev4`）守住旧规则，而不是一律演化成快删重学？**  
   从早先 `V2_Full_18`、无读出 `readout-free-probe` 到 `highres-fluid-v1`（`rev4 = 0.239–0.252`）、`laminar-fluid-18d-v1`（`mirror_s_long rev4 = 0.1656`）及 `mac-ns-fluid-v1`（`Arm C rev4 = 0.1396`, `V3 rev4 = 0.1438`），单目标后期或总回报均倾向把快速塑形参数推向覆盖旧记忆；如何在无任务边界提示下分化出慢巩固记忆流形或局部慢亚群仍是关键难点。
3. **跨全套严苛基准综合胜过对称回传与稠密直连天际线并正式替代 `v3_*.py` 的最终落库门槛**：  
   只有当无反传、无独立 `W_MI` / `S->M` 捷径且不依赖 `BPTTBoot` 先验的新一代空间封闭盒流体组织在解开双向局部耦合与 `rev4`、`N=32..128` 跨体量扩容及全部破坏性因果控制上全面超越 `V2_Full_18` 与 `true-step-act-wb-v1`，且严守纯 FP32 `dual_perm_max_diff == 0.0` 时，才正式重构 `v3_*.py`。

<a id="文档与目录"></a>

## 精简后仓库怎么找东西

| 你想看什么 | 入口 |
|---|---|
| **核心设计与演进地图** | [核心活文档 `docs/design.md`](docs/design.md) · [实验总索引](docs/experiments.md) · [文档目录](docs/README.md) |
| **活跃实验代码包** | [实验代码目录](experiments/README.md) · [基因发育 `genomic_agent`](experiments/genomic_agent/README.md) · [外部持续学习基准 `continual_benchmark`](experiments/continual_benchmark/README.md) |
| **入门小实验（纯 CPU）** | [labs 入门实验索引](labs/README.md)（[lab01_reservoir](labs/lab01_reservoir/README.md) · [lab02_recurrent](labs/lab02_recurrent/README.md)） |
| **正式证据与文献边界** | [证据目录](docs/evidence/README.md) · [参考文献核验](docs/reference.md) · [图模型参数术语](docs/graph-parameter-terms.md) · [变更记录](CHANGELOG.md) |
| **维护脚本与本机数据** | [工具与调度器说明](scripts/README.md) · [本机数据索引](data/README.md) |

<a id="最少命令"></a>

## 本机查看与校验

在仓库根目录运行以下命令，分别校验全仓文档链接、运行全套活跃单元测试（9 组共 60 项离线/快速校验），或通过调度器查看工作模式：

```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q
.\.venv\Scripts\python.exe -B scripts/dual_gpu.py pytest --mode local
# 如需检出 2026-12-01 精简前的全套历史目录：
git checkout archive/pre-v3-2026-12-01
```
