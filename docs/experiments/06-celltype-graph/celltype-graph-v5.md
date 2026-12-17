# 实验 `celltype-graph-v5`：固定具身解剖与鱼嘴前移、原味双通道内感受与自产双尺度调质、纯非负胞体 `s_W`、双型 `4-GLU` 解耦门配直出 `u_rew` 环形换边（`412D` 统一基因维 × `12` 臂 × `2,560` 代方案）

> **实验代号**：`celltype-graph-v5`（专题 `06-celltype-graph` V5；`12` 臂全对称受控矩阵 `2 机身 (jelly / fish) × 3 激活 (BiTanh / PosTanh / LIF) × 2 连接体制 (static / rewire)`，全员统一 **`412D`** 基因维数、纯 2 类 `Exc / Inhib`、**感官/运动解剖端口彻底固定**、`P = 20`（`16` 外感受 + `4` 原味 `[G_food, G_food, G_poison, G_poison]` 内感受）、`N_mid = 768` 纯中层组织（零新增盒内端口）、右壁固定 `2 × 4` 普通输出神经元（`N_out = 8`：`4` 肌肉 + `4` 全局广播神经元两两均值构成 `2` 路调质 $g_0, g_1$）、恢复轻量 `G = 4` 个 3D 高斯核团（`Block 1` 20D，半局部广播取中层 $\pi$-加权群体均值 $\bar{p}^{\text{nuc}}_k$ 且 `0` 新增端口）配节点级 `W_film (4×3)`、纯非负 $w \in [0, 1]$ 与胞体单乘 $s_W$、独立 2 套 `H=4` 双线性 GLU（`2×105D`）配直出 `u_rew` 环形游标换边、$D_b \equiv 1$ 纯真拍同步闭环、连续 2D 池塘 `PondWorld-V5` $T = 7,200$ 真拍）  
> **架构迁入注记**：**代码已全量迁入三层正交平台 [`experiments/evo/`](../../../experiments/evo/README.md)**（`brains/` × `worlds/` × `ops/`；本专题对应预设 `--preset v5`，即 `--brain celltype_v5 --world pond_v5 --op meta4i_v3`）。  
> **当前状态**：**已于 AutoDL 内蒙 B 区（`5` 台按量 RTX 4090 容器、`10+2` 波次、实耗 `¥51.65`）完成全部 `12 臂 × 2,560 代`、`@1280/@2560` 留出盲测、`13` 项配对因果消融、Top-4 扩展加试及 `V0–V5 (82 臂)` 统一看板归档**（`data/celltype-graph/v5_g4_runs/` 共 `119` 份文件、冻结汇总见 [celltype-graph-v5 证据包](../../evidence/celltype-graph-v5/README.md) 与 [V0–V5 82 臂通用看板](../../evidence/celltype-graph-v5/celltype_dashboard.html)）。源码与测试模块：[pond_v5.py](../../../experiments/evo/worlds/pond_v5.py)（共用 [pond_base.py](../../../experiments/evo/worlds/pond_base.py)）、[celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py)（统一 412D 大脑）、[celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py)（动态拼接 `worlds/pond_v5.py` 或 `worlds/pond_homeostat.py` Warp-25 CUDA 片段）、[runner.py](../../../experiments/evo/runner.py) / [presets.py](../../../experiments/evo/presets.py) 与 [test_brain_v5.py](../../../experiments/evo/tests/test_brain_v5.py)；演化外环、参考基线与统一看板框架分别复用既有 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py)（封装 [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)）、[pond_v3.py](../../../experiments/evo/worlds/pond_v3.py)、[celltype_v4.py](../../../experiments/evo/brains/celltype_v4.py)、[celltype_v4_kernel.py](../../../experiments/evo/brains/celltype_v4_kernel.py)、[interface.py](../../../experiments/evo/dashboard/interface.py) 与 [builder.py](../../../experiments/evo/dashboard/builder.py)（含模块化页 [pages_brain.py](../../../experiments/evo/dashboard/pages_brain.py) · [pages_ops.py](../../../experiments/evo/dashboard/pages_ops.py) · [pages_world.py](../../../experiments/evo/dashboard/pages_world.py)）。

> [!IMPORTANT]
> **V5 六项核心架构裁决（锁版 `412D` 方案甲规格）**：
> 1. **彻底固定具身解剖端口 + 鱼嘴前移物理摄食（$r_{\text{mouth}} = 0.14$）**：终结 V3/V4 每世随机洗牌传感器与肌肉导致的“鱼类买彩票双峰崩盘”，常态推理与演化固定感官、肌肉解剖布局（`dual_perm == 0.0` 仅留于 Stage 0 算法等变性门禁）；同步将鱼摄食点前移至鱼嘴前端 $\mathbf{p}_{\text{eat}} = \mathbf{p} + 0.14\,\hat{\mathbf{f}}(\theta_t)$，在不引入任何人工奖励塑形的前提下令“转向对准食物”产生一阶即时物理拉近梯度；
> 2. **把“奖励检测” 100% 还给模型（外部 `r_env` 彻底退出大脑与突触，原味双通道内感受直入）**：不再向全脑突触硬灌外部算好的标量奖赏，而是将左壁扩为 `20` 口（`5 × 4` 网格，新增 `Zone 4 (16..19)` 四口零人工缩放系数的原生有界非负物理内感受：`[G_food(t-1), G_food(t-1), G_poison(t-1), G_poison(t-1)]`；`t=0` 置 `0.0`，无墙体撞击力与肌肉功耗输入）。外部净奖赏 $r_{\text{env}}(t) = G_{\text{food}}(t) - G_{\text{poison}}(t) - E_{\text{eff}}(t)$ **仅用于外环评估 `J_life`，绝不入脑**；
> 3. **100% 纯中层组织 + `G = 4` 高斯核团 $\pi$-加权半局部均值（0 新增端口）+ 右壁固定 `2 × 4` 普通输出端口（`N_out = 8`）**：通过 `G = 4` 个按 $\mu_x$ 规范排序的高斯核团恢复脑区逻辑分化；中层 `j = 0..N_mid-1` 为 100% 纯组织，直接对中层按 $\pi_{j,k+1}$ 统计 4 核团群体突触前迹均值 $\bar{p}^{\text{nuc}}_k(t)$ 并分派加权半局部广播 $m_{\text{semi}, j}(t)$（零新增端口）；右壁 $x=1$ 固定布置 `2 × 4` 普通组织神经元（`N_out = 8`，`N_tis = 776`，`N_src = 796`，全部于 `cand32_pk` 排除 `i < 20` 感官口）：第 1 排 `z=0.25` 固定 `4` 肌肉 `[fwd, back, left, right]`，第 2 排 `z=0.75` 为 `4` 颗全局广播神经元，每 2 颗的突触前迹均值构成 2 路全局调质 $g_0, g_1$；双尺度广播仅馈入局部可塑性输入，绝不进入前向驱动 `z_drv`；
> 4. **相平面 `(h_t, Δh_t)` + 4 维节点动态 + 节点 `FiLM` + 双型独立 `H=4` GLU 双线性解耦门（`2 × 105D`）配直出 `u_rew` 换边头**：同时输入 $(h_{t,j}, \Delta h_{t,j})$、双尺度广播 $(m_{\text{semi},j}, g_0, g_1)$、资格迹 $e_{j,r}$ 与纯非负归一化权 $w_{j,r} \in [0, 1]$ 共 8D 局部向量；拆开持久 2D 状态 `[e, w]` 与临时计算隐层，在循环外预计算不依赖边的 `pre_inv` 再叠加每边 `pre_edge`，采用按接收细胞型 `Exc / Inhib` 各自独立的 **`H = 4` 双线性 GLU** 配 **节点级 `W_node (4×3)` / `W_film (4×3)` 调制**、**解耦遗忘/写入双门 $(f, i)$**（支持原生累加、清零与锁存）与 **直出标量换边头 $u_{\text{rew}}$**；
> 5. **全脑统一纯非负 $w \in [0, 1]$ + 胞体单乘 $s_W$ + `u_rew > 0` 静默试探环形游标换边**：彻底去掉 $w$ 的负半轴与标度截断，初权 $w_{j,r}(0) = \tanh(|\Delta\mu_{i_r\to j} + \sigma_{w0, c_j}\varepsilon_{j,r}|) \in [0, 1)$，前向仅在胞体乘 1 次 $s_{W,j}$（含左壁感官边统一严格 Dale 非负电导，堵死“感官负权绕过 `Inhib`”捷径）；当 `rewire_mode` 且 `u_rew > 0` 时，于本地 `32` 近邻 `cand32_pk` 沿环形游标换入首个未占邻居并重置 `(e = 0, w = 0)` 静默试探（`w = 0` 时前向零干扰工作记忆，同时逐拍跑满 `4-GLU` 攒因果资格迹待后续转正或换边）；
> 6. **统一 `412D` 全维细粒度杂交 + `12 臂 × 2,560 代`（`2 机身 × 3 激活 × {static, rewire}`）单因子受控对照**：`static` 与 `rewire` 拥有 100% 相同的 `412D` 基因组、端口与双尺度调质，仅通过是否触发 `u_rew > 0` 换边分支做纯单因子因果检验。

---

## 1. 研究动机：V4 实测病灶取证与跨代（`MAC-NS` / `thetrybe` / `06-celltype-graph` V0–V4）总复盘

把主仓 `MAC Navier-Stokes`（[V8](../05-mac-navier-stokes/mac-ns-v8-local-credit.md) · [V10-A](../05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md)）、隔离分支 `thetrybe-t1`（`T1–T4` 血管-路由双相流体）与 [06-celltype-graph V0–V4](celltype-graph-v4.md)（含 [V0](celltype-graph-v0.md) · [V1](celltype-graph-v1.md) · [V2](celltype-graph-v2.md) · [V3](celltype-graph-v3.md)）全部实验结果和 V4 留出世界逐一对照后，五项决定 V5 终稿架构的实测证据清晰浮现：

1. **V4“水母脑零样本反超亲训鱼”揭示的真相——游鱼不是学不会，而是在“赌电机彩票”**：
   - 将 [V4 6 支亲训鱼](celltype-graph-v4.md#71-12-臂-1280-vs-2560-vs-v3-mlp1280-完整排行榜eval-52015220) 在 `EVAL 5201..5220` 的逐世界分数与每世随机电机置换 `inv_mot_perm` 逐一核对后证实，**亲训鱼 20 个世界呈 100% 按电机洗牌切割的双峰分裂**：
     - `#6 v4_fish_postanh_diff_gru2d`（右壁物理口 3 号为死口，`mot_dead = 25%`）：只要 3 号死口被洗入 `{前进, 倒车}`（`12/20` 世），全部稳拿 **`+0.1006 ~ +0.1335`**（其中 11 世超 `+0.10`）；一旦 3 号死口落入 `{左转, 右转}`（`8/20` 世），则 8/8 全军崩溃至 **`-0.0215 ~ -0.0044`**；
     - `#7 v4_fish_bitanh_state_gru2d`（4 口全活）凭借坐标系把特定角落特化成推力/转向节点：中奖的 6 世飙至 **`+0.1216 ~ +0.1580`**（单世天花板竟高于水母冠军 `+0.1566`！），未中奖的 5 世直接跌破 `0`；
     - `#9 v4_fish_lif_state_gru2d`（纯脉冲 2 口活 2 口死，`mot_dead = 49.4%`）：当两颗活神经元恰好各分到 1 路推进与 1 路转向（`6/20` 世）时，纯脉冲鱼照样打到 **`+0.1236 ~ +0.1533`**，其余 `14/20` 世全部卡死在 `-0.0110 ~ +0.0063`。
   - 相比之下，水母 4 路推力在物理上完全同构对称，进化无法靠固定空间偏科赌电机，被迫演化出四口平等、靠成年可塑性重新接地的通用规则，因此 `jelly → fish` 零样本迁移在全部 20 世均稳健存活，均值 **`+0.0475 ± 0.0099`**（耗尽 `41.5` 斑块、均速 `0.0236`），反超半数亲训鱼；而 `fish → jelly` 则在 95% 时间内贴墙卡死，跌至 **`-0.0147 / -0.0058`**。
   - 同时，鱼在物理上比水母陡峭的原因在于：水母推向任意正交方向都能即时接近食物并拿一阶奖赏梯度，而鱼必须先克服“转动对准 $\times$ 推进吃食”的乘法联合门槛——**转动的那 10–18 拍身体中心未移动，既无摄食递增又持续扣转向肌耗能**。V5 彻底取消常态洗牌、固定全部感官与肌肉解剖口，并将鱼摄食点前移到鱼嘴前端（$r_{\text{mouth}} = 0.14$），从物理根源消弭赌博诱因与零梯度盲区。

2. **跨代（`MAC-NS` V8–V10A / `thetrybe` T3–T4 / `celltype` V0–V4）对照：笨重 3D PDE 并非真承重墙，真缺的是“轻量双尺度广播 + 核团逻辑分区”**：
   - 在主仓 [V8](../05-mac-navier-stokes/mac-ns-v8-local-credit.md) / [V10-A](../05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md) 与 `thetrybe-t1` 分支的 `T3 / T4` 中，3D Navier-Stokes 流体在 `ep3_a4` 上**屡次被进化通过高粘滞、低增益关至接近静止（`frozen_fluid` 零显著下跌、`curl ≈ 0.002`）**；
   - 然而 `T3 / T4` 关掉流体仍拿 `0.37 ~ 0.42` 且全部强显著通过 `omit_ctx (-6 ~ -10 pp)`，而 V3/V4 在去掉流体与 4 个高斯核团后，虽然单突触局部规则冲至 `+0.1566`，**却在 `12` 臂中只有 `3/12` 显著过 `omit_ctx`**：根因在于 V3/V4 以 `N_mid = 768, 32 选 12` 拉深成 `6–8` 跳严格近邻图，左壁 `Zone 3` 季节上下文穿过 6–8 跳极易被中间层 A/B 嗅觉与工作记忆流淹没，中后脑突触与右壁根本不知道当前季节，只能换季吃毒后再覆写重学；
   - 与此同时，砍掉高斯核团也同时砍掉了脑区自然的功能分化。V5 用零额外端口的**中层 4 核团 $\pi$-加权群体均值 $\bar{p}^{\text{nuc}}_k$**、**右壁第 2 排 `4` 颗普通全局广播神经元均值 $g_0, g_1$**，配合 **轻量 `G = 4` 高斯核团与节点级 `W_film (4×3)`**，同步补齐介观/宏观调质与跨脑区可塑性法则分化，极低开销且绝不插入 `S -> M` 长程电捷径。

3. **V4 Top-4 全脑单细胞型极化与共享原味门控自由度不足的双层瓶颈**：
   - V4 排行榜前四全员坍缩为单一细胞型（`#1` `94.9% Inhib`、`#2` `100% Inhib`、`#3/#4` `100% Exc`），直接原因有二：① `Exc` 与 `Inhib` 被强迫共用同一套规则，双方物理更新需求截然相反，进化索性灭掉一类简化拟合；② 左壁 `Sens` 边豁免了 Dale 非负约束允许学出负权重，使得 `PosTanh` 仅靠首层 `Exc` 携带负感官权即可完成“食正毒负”减法，无需保留 `Inhib` 神经元；
   - 与此同时，V4 单层线性投影将“持久 2D 状态”与“单拍计算宽度”绑死、门前没有原生双线性乘法（单拍算不清赫布乘积 $p^{\text{in}}\cdot h_j$ 与三因子乘积），且 $(1-z)s + z\tilde{s}$ 将遗忘与写入死锁在同一旋钮。
   - V5 将 **`Exc / Inhib` 各自配回独立的 `H = 4` 双线性 GLU + 解耦 `(f, i)` 门控单元 + `u_rew` 换边头（`2 × 105D`）**（配节点级 `W_film z_j` 偏置与胞体单乘 `s_W` 归一化纯非负权 $w \in [0, 1]$，持久边状态依然严格保持 2D `[e, w]`），并强制**左壁感官边同样遵守严格 Dale 非负电导 $w \in [0, 1]$**（真实感官传入纤维全为兴奋性），既突破单拍非线性与门控表达瓶颈，又从机制根源倒逼 `Exc + Inhib` 真协同分工。

4. **最后一项外部“上帝特权”：把“奖励检测”彻底还给模型（原味食物/毒物直入）**：
   - 从 V0 到 V4，我们已陆续归还了 `W_MI` 特权读出、微步 `D_b`、`argmax / d_M / mot5`、手写三因子律以及外置滑动基线 `r_bar`；全脑唯一残余的外部“上帝特权”是**环境把净奖赏 `r(t)` 算好直接硬灌进突触**。
   - V5 拔掉这根外部硬灌管子，改为只向左壁 `Zone 4` 直接原样输入四口原生有界非负营养/毒物感受（`[G_food(t-1), G_food(t-1), G_poison(t-1), G_poison(t-1)]`，零人工缩放常数），由大脑内部自己学会检测/预期奖惩并经右壁第 2 排 4 颗普通全局广播神经元生成慢广播 $(g_0, g_1)$——这意味着“鱼在远处刚把头转正面对食物时，靠内生预期升高自我调质”，与“全局规则广播”，在底层上本来就是**同一件事**。

5. **补齐“带资格迹的局部结构可塑性（`u_rew` 换边 + `(e=0, w=0)` 静默试探）”**：
   - 保留静态连接与动态重连的单因子对照，同时把换边决策直接交给 `4-GLU` 隐层直出的无界标量换边头 $u_{\text{rew}}$（`w` 纯非负 $w \in [0, 1]$）：一旦 `rewire_mode` 下触发 $u_{\text{rew}} > 0$，即在本地 `32` 近邻候选池内沿环形游标换入首个未占邻居并重置 `(e = 0, w = 0)` 进入静默试探。静默棘（$w = 0$）对前向工作记忆零噪声冲击，却每拍跑满 `4-GLU` 规则积累完整因果资格迹 $e$，既支持遇延迟调质转正成功能边，也避免了另开慢周期定时器丢掉资格迹的缺陷。

---

## 2. 模块复用边界与文件映射（已完成落盘与 Stage 0 预检）

- **严格冻结、绝不改动（保证 V0–V4 归档与纯真基准可复现）**：
  - [pond_v3.py](../../../experiments/evo/worlds/pond_v3.py)（及共用底座 [pond_base.py](../../../experiments/evo/worlds/pond_base.py)）、[celltype_v4.py](../../../experiments/evo/brains/celltype_v4.py)、[celltype_v4_kernel.py](../../../experiments/evo/brains/celltype_v4_kernel.py) 及 V0–V3 全部源码与已归档证据目录（含 [celltype_dashboard.html](../../evidence/celltype-graph-v4/celltype_dashboard.html)）。
  - [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py) 中的 `run_meta4i_v3`（经 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py) 统一黑盒封装，原位支持 V4 三路混合细粒度杂交、`d_idx=None`、`build_stream_fn` 与里程碑回调；V5 仅传入自定义归一化钩子或在杂交前对基因组调用 `canonicalize_v5_genome`）。
- **核心规范与前序文档引用**：[design.md](../../design.md)、[graph-parameter-terms.md](../../graph-parameter-terms.md)、[V4 实测报告](celltype-graph-v4.md)、[V3 实测报告](celltype-graph-v3.md)、[V1 实测报告](celltype-graph-v1.md)、[experiments/evo/](../../../experiments/evo/README.md)。
- **已全量迁入 `experiments/evo/` 并通过 Stage 0 校验的 V5 模块**：
  - [pond_v5.py](../../../experiments/evo/worlds/pond_v5.py)：实现 `PondWorldV5`（兼容别名 `PondWorld`）与 `PondV5Batch`（默认固定解剖端口 `sens_perm = id_20, inv_mot_perm = id_4`、同旋 `jelly` 与 `fish` 初始基、鱼嘴前移 $r_{\text{mouth}} = 0.14$、$r_m \in [0.64, 0.74]$、`20` 口左壁网格含 `Zone 4 = [G_food(t-1), G_food(t-1), G_poison(t-1), G_poison(t-1)]`、外环计分 `r_env = (g_food - g_poison) - e_eff` 与 `J_life`、保留 `permute_pond_v5_batch_ports` 测 `dual_perm` 及 `omit_intero / shuf_intero` 接口，并导出 Warp-25 CUDA 世界代码片段）。
  - [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py)：统一 412D 大脑（同时服务 `pond_v5` 与 `pond_homeostat`），实现 `V5_DIM = 412` 六块编解码、`canonicalize_v5_genome`（仅对 `Block 1` 4 核团按 $\mu_x$ 升序排序并同步置换 `W1_cell[:, 3:7]`）、`G = 4` 高斯核团 + `N_tis = N_mid + 8`（中层纯组织 + 右壁 `2 × 4` 普通输出神经元，全 8 颗右壁口于 `cand32_pk` 排除 `i < 20`）、`type5` + `W_node (4×3)` (`n_dyn4`) + `W_film (4×3)` (`n_film4`)、纯非负 `w in [0, 1]` 胞体单乘 `s_W`、核团 $\pi$-加权半局部均值 $\bar{p}^{\text{nuc}}_k$（`0` 新增端口）、右壁双路均值全局调质 $(g_0, g_1)$、双型独立 `105D 4-GLU + u_rew`（含 `pre_inv + pre_edge` 提升树括号序）、`12` 臂配置、`13` 项配对因果消融及 V5 广播/双门/换边机理审计；
  - [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py)：纯 FP32（`--fmad=false`）统一拼接内核，动态拼接 [pond_v5.py](../../../experiments/evo/worlds/pond_v5.py) 或 [pond_homeostat.py](../../../experiments/evo/worlds/pond_homeostat.py) Warp-25 CUDA 世界片段（`N_mid = 768 => N_tis = 776, N_src = 796` 适配 **`BLOCK_THREADS = 832`**、**2 次 `__syncthreads()`**、`s_warp_semi[24][4]` 确定性归约、`840 B` 双套 `s_plast[2][105]` SMEM、`16-bit pk6[6]`、`n_dyn4` 唯一热节点常驻、全变体 `local_spill_bytes == 0` 门禁）；
  - [runner.py](../../../experiments/evo/runner.py) · [presets.py](../../../experiments/evo/presets.py)：统一 CLI（`python -m experiments.evo <subcmd> --preset v5`）提供 Stage 0 五门禁预检、AutoDL 打包与 `12 臂 × 2,560 代`（`640 / 1280 / 1920 / 2560` 四档里程碑）调度及榜单汇总；
  - [test_brain_v5.py](../../../experiments/evo/tests/test_brain_v5.py)：`11` 项纯 CPU 离线回归单测（`412D` 6 块/零退化、`canonicalize_v5_genome` 幂等与非破坏性、固定解剖端口、`fish` 鱼嘴前移+初距安全证明、原味 `[G_food, G_food, G_poison, G_poison]`、核团 $\pi$-均值半局部+右壁 `2×4` 全局口、`s_to_m_shortcuts == 0`、`w in [0, 1]` 胞体 `s_W`、提升树 `4-GLU` 与 `u_rew` 环形无冲突重连、`13` 项消融回归及 `dual_perm == 0.0`，统一覆盖 V5/V5.1 双世界）；
  - 已向 [interface.py](../../../experiments/evo/dashboard/interface.py) 与 [builder.py](../../../experiments/evo/dashboard/builder.py)（含模块化页 [pages_brain.py](../../../experiments/evo/dashboard/pages_brain.py) · [pages_ops.py](../../../experiments/evo/dashboard/pages_ops.py) · [pages_world.py](../../../experiments/evo/dashboard/pages_world.py)）完成 `"v5"` 全量实测数据注册与 V5 专属审计接入（全系列 `V0–V5` 共 `82` 臂纳入统一 CLI 与 [V0–V5 离线看板](../../evidence/celltype-graph-v5/celltype_dashboard.html)；[test_brain_v5.py](../../../experiments/evo/tests/test_brain_v5.py) `11` 项单测与 RTX 4060 Ti Stage 0 五门禁全过）。

---

## 3. 完整数学公式体系（全统一、零特权、三尺度闭环）

### 3.1 `PondWorld-V5`：固定具身解剖、鱼嘴前移物理与 `20` 口外/内感受

`PondWorld-V5` 完整继承 [V3 PondWorld](celltype-graph-v3.md#34-连续-2d-池塘小世界-pondworld-完整物理与双机身受控对照jelly-vs-fish) 的双机身质量阻尼动力学（$M = 1.0,\; F_{\max} = 0.0080,\; \gamma_\parallel = 0.12,\; \gamma_\perp = 0.48,\; \tau_{\max} = 0.055,\; \gamma_\omega = 0.25,\; c_{\text{effort}} = 0.010$）、软弹性缓冲壁（$w_{\text{margin}} = 0.85,\; k_{\text{wall}} = 0.25$ + $|p| > 1.0$ 硬反射）、无标签 3 宏观季节（$T = 7,200 = 3 \times 2,400$，季 2 乱序 `{240, 280, 320, 360}` 半余弦平滑切换）与 120 拍周期浓雾包络 $v_{\text{fog}}(t)$，仅作如下四项精准升级：

1. **解剖端口固定与双机身初态角度对齐**：
   - 在全部正常训练、验证与盲测中，固定左壁 20 口感官解剖布局（$\pi_S \equiv \text{id}_{20}$）与右壁第 1 排 4 口肌肉解剖功能（$\pi_M \equiv \text{id}_4$，即逻辑槽 $a \in \{0:\text{前进}, 1:\text{倒车}, 2:\text{左转(CCW)}, 3:\text{右转(CW)}\}$ 恒定对应物理右壁神经元 $j = N_{\text{mid}} + a$）；
   - `PondV5Batch` 仍保留 `sens_perm[B, 20]` 与 `inv_mot_perm[B, 4]` 张量及独立纯函数 `permute_pond_v5_batch_ports`，**专供 Stage 0 校验算法层 `dual_perm == 0.0` 双端置换等变性**（严禁任何核内/脑内逻辑按物理下标偷看特例）；
   - 对 `jelly`，每世初始感官角与推进角保持体轴一致性 $\theta_w = \psi_w = \theta_0 \sim U[-\pi, \pi)$（仅不再做 4 端口内部盲乱序），与 `fish` 的初始朝向 $\theta_0 \sim U[-\pi, \pi)$ 对称对齐。

2. **鱼嘴前移物理摄食点（$r_{\text{mouth}} = 0.14$，零奖励塑形）**：
   每拍施力推进机身中心至 $\mathbf{p}_{t+1}$ 与新朝向 $\theta_{t+1}$ 后，定义真实摄食接触点 $\mathbf{p}_{\text{eat}}(t+1)$：

$$
\mathbf{p}_{\text{eat}}(t+1) = \begin{cases} \mathbf{p}_{t+1}, & \text{body} = \text{jelly}\;(0) \\ \mathbf{p}_{t+1} + r_{\text{mouth}}\,\bigl(\cos\theta_{t+1},\; \sin\theta_{t+1}\bigr)^\top, & \text{body} = \text{fish}\;(1),\;\; r_{\text{mouth}} = 0.14 \end{cases}
$$

   斑块摄食核 $\tilde{\phi}_{\text{eat}, m}(\mathbf{p}_{\text{eat}}) = \bigl[\max(0,\; 1 - \|\mathbf{p}_{\text{eat}} - \mathbf{c}_m\|^2 / R_{\text{eat}}^2)\bigr]^2$（$R_{\text{eat}} = 0.48,\; R_{\text{eat}}^2 = 0.2304$）与守恒消耗 $\Delta E_m = -\kappa_{\text{eat}}\, E_m\,\tilde{\phi}_{\text{eat}, m}(\mathbf{p}_{\text{eat}})$（$\kappa_{\text{eat}} = 0.030$）100% 统一在 $\mathbf{p}_{\text{eat}}(t+1)$ 处结算；远端 SplitMix32 再生优先级约束同步改用 $\|\mathbf{c}^{\text{new}} - \mathbf{p}_{\text{eat}}(t+1)\| \ge 0.75$（斑块间 $\ge 0.36$）。
   - **出生初半径 $r_m \sim U[0.64,\; 0.74]$ 与原点安全硬证明**：由于 $t = 0$ 时 $\mathbf{p}_0 = (0, 0)$，即便鱼嘴沿任意朝向伸出 $0.14$，由三角不等式恒有 $\|\mathbf{p}_{\text{eat}}(0) - \mathbf{c}_m(0)\|_2 \ge r_m - r_{\text{mouth}} \ge 0.64 - 0.14 = 0.50 > 0.48 = R_{\text{eat}}$，故初态下所有 6 斑块均严格处于摄食半径之外，$\tilde{\phi}_{\text{eat}, m}(\mathbf{p}_{\text{eat}}(0)) \equiv 0.0$ 与 `omit_sens == 0.0` 在双机身上同时精确成立。

3. **左壁 `20` 口（`5 × 4` 网格）全量感官 + 原味双通道生理内感受 `Zone 4`（完全退出外部 `r_env`）**：
   感官左壁 $x = 0$ 共 $P = 20$ 个固定入口，排布为 `5 行 × 4 列` 网格：$\mathbf{p}_s = \bigl(0,\; ((s \bmod 4) + 0.5)/4,\; (\lfloor s/4\rfloor + 0.5)/5\bigr)$（$s = 0..19$）。在时刻 $t$：
   - **行 `0`（口 `0..3`，A 化学场）与行 `1`（口 `4..7`，B 化学场）**：沿 4 根正交触角 $\mathbf{q}_q(t) = \mathbf{p}_t + 0.18\,\hat{\mathbf{s}}_q(t)$（$q \in \{0:\text{前}, 1:\text{后}, 2:\text{左}, 3:\text{右}\}$）读取受浓雾衰减的嗅羽浓度 $v_{\text{fog}}(t)\tanh(0.60\, O_{A/B}(\mathbf{q}_q, t))$；
   - **行 `2`（口 `8..11`，近墙触须）**：$\exp(-d_{\text{wall}, q}(\mathbf{p}_t)^2 / 0.125)$，不受浓雾衰减；
   - **行 `3`（口 `12..15`，平滑季节环境通道）**：$[p_\alpha(t), p_\alpha(t), p_\beta(t), p_\beta(t)]$，$p_\alpha(t) = \frac{1 + u_{\text{season}}(t)}{2}$，$p_\beta(t) = 1 - p_\alpha(t)$；`omit_ctx` 时置 `0.0`；
   - **行 `4`（口 `16..19`，新增 `Zone 4` 原味非负营养/毒物内感受器官）**：$t = 0$ 首拍全置 `0.0`；$t \ge 1$ **零人工缩放**直接输入上一物理步 $t-1$ 原生计算出的食物摄入与毒物摄入（记 $r_A(\tau) = (R_0(\tau) + R_1(\tau)) + R_2(\tau)$，$r_B(\tau) = (R_3(\tau) + R_4(\tau)) + R_5(\tau)$，$G_{\text{food}}$ 为食入甜食能量总和，$G_{\text{poison}}$ 为误食毒物能量总和，二者**严禁互相加减拼盘为净标量**，亦不向大脑喂入撞墙力或肌肉功耗）：

$$
r_A(\tau) = \bigl(R_0(\tau) + R_1(\tau)\bigr) + R_2(\tau), \qquad r_B(\tau) = \bigl(R_3(\tau) + R_4(\tau)\bigr) + R_5(\tau)
$$

$$
G_{\text{food}}(\tau) = \max\bigl(0,\; s_{\text{val}}(\tau)\bigr)\, r_A(\tau) + \max\bigl(0,\; -s_{\text{val}}(\tau)\bigr)\, r_B(\tau)
$$

$$
G_{\text{poison}}(\tau) = \max\bigl(0,\; -s_{\text{val}}(\tau)\bigr)\, r_A(\tau) + \max\bigl(0,\; s_{\text{val}}(\tau)\bigr)\, r_B(\tau)
$$

$$
x^{\text{raw}}_{16}(t) = G_{\text{food}}(t-1), \qquad x^{\text{raw}}_{17}(t) = G_{\text{food}}(t-1), \qquad x^{\text{raw}}_{18}(t) = G_{\text{poison}}(t-1), \qquad x^{\text{raw}}_{19}(t) = G_{\text{poison}}(t-1)
$$

   若启用消融 `omit_intero`，则强行置 $x^{\text{raw}}_{16..19}(t) \equiv 0.0$；若启用 `shuf_intero`，则将同世界基准轨迹记录的 $\{x^{\text{base}}_{16..19}(t)\}_{t=0}^{7199}$ 按确定性时间置换序列重排喂入。外环进化评估指标仍严格保持物理净收益 $r_{\text{env}}(t) = (G_{\text{food}}(t) - G_{\text{poison}}(t)) - E_{\text{eff}}(t)$ 与全寿命均值 $J_{\text{life}} = \frac{1}{7200}\sum_{t=0}^{7199} r_{\text{env}}(t)$——**外部标量 $r_{\text{env}}(t)$ 绝不进入任何神经元或突触**。

4. **双反作弊定理重构（`omit_intero` 替代原 `no_plast` 成为独立反馈必要律，与 `no_plast` 分工配合）**：
   > **定理 1（`omit_intero` 严格零自由午餐定理）**：只要切断 `Zone 4` 内感受输入（`omit_intero = True`，即 $x_{16..19} \equiv 0.0$），即使全端口解剖固定、全脑可塑性 `4-GLU` 解耦门与环形换边全开，在任意世界 $w$ 与其反演孪生世界 $w^*$（$s_0^* = -s_0$，其余初始斑块、再生序列、初始朝向、浓雾相位全同）上，大脑输入序列 $\mathbf{x}_{0..15}(t)$ 与整套发育/突触状态推进方程均严格独立于 $s_0$。于是全部轨迹 $(\mathbf{p}_t, \theta_t, m_k(t), w_{j,r}(t))$ 在 $w$ 与 $w^*$ 上逐比特恒等，$r_{\text{field}}^{(w^*)}(t) \equiv -r_{\text{field}}^{(w)}(t)$，因此在对称先验 $s_0 \in \{+1, -1\}$ 下恒有：
   >
   > $$
   > \mathbb{E}_w\!\bigl[\,J_{\text{life}}(\texttt{omit\_intero})\,\bigr] = -\,\mathbb{E}_w\!\bigl[\,E_{\text{eff}}(t)\,\bigr] \le 0
   > $$
   >
   > **与 `no_plast`、`zero_h_fog` 的实验分工**：当端口固定且允许 `Zone 4` 内感受进入前向感官网络后，哪怕关闭可塑性（`no_plast`，冻结出生权重 $W(t) \equiv W^{(0)}$），固定权重的循环网络 $h_t$ 仍可能靠“尝到甜放慢、尝到苦转弯”的纯瞬时工作记忆反射拿到正分。V5 诚实使用三把互补标尺拆解机制：**① `omit_intero <= 0`** 证明得分 100% 源自实时趋利避害反馈而非先天背图；**② $\Delta_{\text{plast}} = J_{\text{life}}(\texttt{full}) - J_{\text{life}}(\texttt{no\_plast}) > 0$ 与 `shuf_intero` 崩塌** 量化在线突触改写与结构重连相对于纯先天反射的净增量；**③ `zero_h_fog` 与 `revisit_240`** 在浓雾抹除非肌肉神经元激活后和跨越 2,400 拍反季回访时检验不可伪造的长期结构记忆 $w(t)$。

---

### 3.2 轻量 `G = 4` 个 3D 高斯核团、右壁固定 `2 × 4` 普通输出端口（$N_{\text{out}} = 8$）与规范发育

1. **全图节点布局与绝对无特权空间分区（总节点 $N_{\text{src}} = 20 + N_{\text{tis}}$，默认 $N_{\text{mid}} = 768 \implies N_{\text{tis}} = 776,\; N_{\text{src}} = 796$）**：
   - **感官源（$i \in \{0, \dots, 19\}$）**：固定于左壁 $x = 0$ 的 `5 × 4` 网格。
   - **组织神经元（$j = i - 20 \in \{0, \dots, N_{\text{tis}} - 1\}$，全员同等遵守一套局部动力学与可塑性）**：
     - **中层纯组织（$j \in \{0, \dots, N_{\text{mid}} - 1\}$，零新增盒内端口）**：构造 $N_{\text{bg}} = n_{\text{ax}}^3$（$n_{\text{ax}} = \operatorname{round}((0.28 N_{\text{mid}})^{1/3}) = 6 \implies 216$ @ `768`）个等距背景立方格点，其余 $N_{\text{fg}} = N_{\text{mid}} - N_{\text{bg}}$（`552` @ `768`）个前景神经元按归一化 $\operatorname{softmax}$ 最大余数配比分配至 $G = 4$ 个 3D 反射高斯核团 $(\boldsymbol{\mu}_k, \sigma_k)$（坐标反射限入 $(0.02, 0.98)^3$）；
     - **右壁 `2 × 4` 固定普通输出神经元（$j = N_{\text{mid}} + 0 \dots N_{\text{mid}} + 7$，共 $N_{\text{out}} = 8$ 颗位于 $x = 1.0$ 网格）**：
       - **第 1 排 $z = 0.25$（$j = N_{\text{mid}} + a,\; a \in \{0..3\},\; y = (a + 0.5)/4 \in \{0.125, 0.375, 0.625, 0.875\}$）**：固定为 `4` 肌肉 `[fwd, back, left, right]`，激活 $h_{t,j}$ 直接驱动物理推力/转向；
       - **第 2 排 $z = 0.75$（$j = N_{\text{mid}} + 4 + q,\; q \in \{0..3\},\; y = (q + 0.5)/4 \in \{0.125, 0.375, 0.625, 0.875\}$）**：为 `4` 颗普通全局广播神经元（照常参与局部 `32选12` 与前向/可塑整合），两两前迹均值构成 `2` 路全局调质 $g_0, g_1$；
     - **半局部广播（`0` 新增端口节点）**：直接对中层 $j < N_{\text{mid}}$ 按核团归属度 $\pi_{j, k+1}$ 统计 4 个高斯核团的群体突触前迹均值 $\bar{p}^{\text{nuc}}_k(t)$ 并分发回各组织节点。

2. **规范重排算子 `canonicalize_v5_genome`（仅排 4 核团与 `W1_cell[:, 3:7]`）**：
   - 支持 `(412,)` 或 `(B, 412)` 输入：仅将 `Block 1 [12:32]` 中的 $G = 4$ 个高斯核团（每核 `5D`）按横坐标 $\mu_{k,x}$（等价于原基因 `g_nuc[:, 0]`）升序排列，并**同步对 $W^{(1)}_{\text{cell}} \in \mathbb{R}^{6 \times 8}$ 的第 `3..6` 列（对应 $\pi_{n,1..4}$）施加完全相同的 4 元置换**（不碰其余块，不存在也无需排序任何盒内端口）。
   - **关于出生噪声与幂等性的诚实说明**：由于出生期前景高斯白噪 `eps_fg` 按核团配额段顺序绑定神经元数组下标，交换尚未规范化的不同顺序核团会改变对应神经元抽取的 `eps_fg` 切片，因此 `canonicalize_v5_genome` 在固定 `birth_seed` 下严格保证的是**规范化幂等性**（`canonicalize(canonicalize(g)) == canonicalize(g)`）与交叉变异前双亲 4 个核团的 $x$ 轴语义对齐。

3. **高斯归属度 $\boldsymbol{\pi}_n$、8 维 `g_cell`、`type5` 与全组织统一 4 参节点动态 + `FiLM`**：
   对全图全部 $N_{\text{src}}$ 个节点，计算相对于 4 个核团的无背景核权重（高斯距离核 + 尺度下限防除零）：

$$
\tilde{w}_{n,k} = \exp(g_{\text{mix},k})\,\exp\!\left(-\frac{\|\mathbf{pos}_n - \boldsymbol{\mu}_k\|_2^2}{2\max(\sigma_k^2,\, 10^{-24})}\right), \qquad \pi_{n, k+1} = \frac{\tilde{w}_{n,k}}{1 + \sum_{k'=0}^{3}\tilde{w}_{n,k'}}, \qquad k \in \{0,1,2,3\}
$$

   将空间坐标、4 核团归属 $\pi_{n,1..4}$ 与对称破缺噪声 $\xi_n \sim \mathcal{N}(0, 1)$ 拼接为 **8 维分化输入**送入 `g_cell (8 -> 6 -> 3)`：

$$
\mathbf{c}_n = \bigl[\,2x_n - 1,\; 2y_n - 1,\; 2z_n - 1,\; \pi_{n,1},\; \pi_{n,2},\; \pi_{n,3},\; \pi_{n,4},\; \xi_n\,\bigr]^\top \in \mathbb{R}^8
$$

$$
\mathbf{z}_n = \tanh\!\Bigl(W^{(2)}_{\text{cell}}\tanh\!\bigl(W^{(1)}_{\text{cell}}\mathbf{c}_n + \mathbf{b}^{(1)}_{\text{cell}}\bigr) + \mathbf{b}^{(2)}_{\text{cell}}\Bigr) \in (-1, 1)^3
$$

   全部 $N_{\text{tis}}$ 个组织节点（含右壁 `4` 肌肉 + `4` 全局口）统一经 2 类 Dale 头、**类型级初权噪声尺度 $\sigma_{w0, c_j}$**、**4 参节点动态调制**与**4 维局部规则 FiLM 偏置**解码（`type5` 含 `[log_sw0, logit_lam_u, log_sW, b_fe, b_fW]`，其中 `type5[0]` 留作类型级，`type5[1:5]` 参与节点调制；`W_node` 为 `4×3`，彻底去掉逐节点 `b_ie, b_iW`）：

$$
c_j = \mathbb{I}\!\bigl[\mathbf{w}_{\text{type}}\cdot \mathbf{z}_j + b_{\text{type}} > 0\bigr] \in \{0:\text{Exc},\; 1:\text{Inhib}\}, \qquad \sigma_{w0, c_j} = \exp\!\bigl(\operatorname{clip}(\text{type5}_{c_j, 0}, -12, 12)\bigr)
$$

$$
\text{raw4}_j = \text{type5}_{c_j}[1:5] + W_{\text{node}}\,\mathbf{z}_j \in \mathbb{R}^4, \qquad \boldsymbol{\beta}^{\text{node}}_j = W_{\text{film}}\,\mathbf{z}_j \in \mathbb{R}^4
$$

$$
\lambda_{u,j} = \sigma\!\bigl(\operatorname{clip}(\text{raw4}_{j,0}, -15, 15)\bigr), \quad s_{W,j} = \exp\!\bigl(\operatorname{clip}(\text{raw4}_{j,1}, -12, 12)\bigr), \quad b^{\text{node}}_{fe,j} = \operatorname{clip}(\text{raw4}_{j,2}, -15, 15), \quad b^{\text{node}}_{fW,j} = \operatorname{clip}(\text{raw4}_{j,3}, -15, 15)
$$

   热节点参数打成唯一 `16 B` 对齐 `float4`：`n_dyn4[b, j] = [lam_u, s_W, b_fe, b_fW]`；核团 `FiLM` 与核归属打成 `n_film4[b, j] = [beta_0, beta_1, beta_2, beta_3]`、`pi_nuc4[b, j] = [pi_1, pi_2, pi_3, pi_4]`（仅在阶段 ③ 可塑性块内按需 `__ldg` 只读加载，绝不占用常驻寄存器或构造额外动态数组）。

4. **全图统一 `32` 近邻候选池、初始 `f_wire (10 -> 5 -> 2)` 选 `12` 与纯非负初权 $w(0) \in [0, 1)$**：
   对每个组织节点 $j$，在剔除自环（$i == 20 + j$）并在**全部 8 颗右壁输出端口 $j \ge N_{\text{mid}}$（含 4 肌肉 + 4 全局口）**处永久剔除左壁感官口 $i < 20$ 后，固定选取欧氏最近的 $K_{\text{cand}} = 32$ 个合法源节点，缓存静态候选表 **`cand32_pk[b, j, c]`**（统一编码 `(edge_kind << 12) | src_idx`；此处**`Sens` 口同样赋 `edge_kind = 0 (Exc)`**, 与组织 `Exc` 细胞一致，仅组织 `Inhib` 细胞赋 `edge_kind = 1`）。
   由单条 `f_wire (10 -> 5 -> 2)` 对 32 候选计算选边分 $s_{i \to j} = -\gamma_d\,\tilde{d}_{i \to j} + \Delta a_{i \to j}$ 并选取初始 Top-$K_{\text{in}} = 12$ 槽位（打包入 `nb_pk[b, j, r]`，`int32` 全局 20-bit 格式 `(edge_kind << 18) | (cand_slot << 12) | src_idx`，核内 `REG_MODE == 1` 无损压紧为 `16-bit pk6`），**全脑全部入边（含感官入边）统一投影至纯非负区间 $[0, 1)$**：

$$
w_{j,r}(0) = \tanh\!\Bigl(\bigl|\Delta\mu_{i_r \to j} + \sigma_{w0, c_j}\,\varepsilon_{j,r}\bigr|\Bigr) \in [0, 1), \qquad \forall j \in \{0,\dots, N_{\text{tis}}-1\},\; r \in \{0,\dots, 11\}
$$

   保留确定性断链重抽（`s_out_min >= 1`）并同步保持 `cand32_pk` 与 `nb_pk` 索引一致；因 `cand32_pk` 对全部 `j >= N_mid` 永久排除 $i < 20$，即使成年无限次换边仍恒守 `s_to_m_shortcuts == 0`。

---

### 3.3 纯真拍（$D_b \equiv 1$）同步闭环、胞体单乘 `s_W` 前向与双尺度调质

出生前全脑清零（$u_{-1,j} = h_{-1,j} = p_{-1,i} = e_{j,r}(0) = 0$），每真拍 $t \in \{0, \dots, 7199\}$ 执行无外部 `r_env` 的极简 **3 阶段因果闭环**：

> **V5 单真拍因果执行序**：`① PondWorld-V5 读出 20 口感官 x_t（含上一拍原味 Zone 4 双通道营养/毒物内感受）→ ② 全脑 N_tis 组织神经元无差别前向推 1 步（纯非负 w in [0,1] 求和后仅在胞体乘 1 次 s_W），读出右壁第 1 排 4 肌肉 m_k(t) 推进 PondWorld-V5 物理步 → ③ 并行汇总中层 4 核团 π-加权群体均值 m_semi,j(t) 与右壁第 2 排 2 路全局广播 g_0(t), g_1(t)，结合节点 FiLM 偏置，对全脑按 Exc / Inhib 独立调用 105D H=4 双线性 GLU 解耦双门规则并执行（static 或 rewire u_rew>0）更新与 zero_h_fog 边界清零`。

前向积分统一按如下公式推进（全 $N_{\text{tis}}$ 节点零分支，无截断无负权）：

$$
z^{\text{drv}}_{t,j} = s_{W,j}\!\left(\sum_{\text{kind} = 0} w_{j,r}(t)\, h^{\text{in}}_{t, i_r} - \sum_{\text{kind} = 1} w_{j,r}(t)\, h^{\text{in}}_{t, i_r}\right), \qquad u^{\text{pre}}_{t,j} = (1 - \lambda_{u,j})\, u_{t-1,j} + z^{\text{drv}}_{t,j}
$$

（若开启 `ablate_inhib`，则不减去 `kind = 1` 项，即 $z^{\text{drv}}_{t,j} = s_{W,j}\sum_{\text{kind}=0} w_{j,r}(t)\, h^{\text{in}}_{t,i_r}$）。
- **三路激活与相平面增量 $\Delta h_{t,j}$**：
  - `BiTanh (0)`: $u_{t,j} = u^{\text{pre}}_{t,j},\; h_{t,j} = \tanh(u_{t,j}),\; p_{t,j} = h_{t,j}$；
  - `PosTanh (1)`: $u_{t,j} = u^{\text{pre}}_{t,j},\; h_{t,j} = \max(0, \tanh(u_{t,j})),\; p_{t,j} = h_{t,j}$；
  - `LIF (2)`: $h_{t,j} = \mathbb{I}[u^{\text{pre}}_{t,j} > 1.0] \in \{0, 1\},\; u_{t,j} = (1 - h_{t,j})\, u^{\text{pre}}_{t,j},\; p_{t,j} = (1 - \lambda_{\text{pre}})\, p_{t-1,j} + \lambda_{\text{pre}}\, h_{t,j}$（`LIF` 下左壁 20 感官口同步取 $p_{t,s} = (1-\lambda_{\text{pre}}) p_{t-1,s} + \lambda_{\text{pre}} x_{t,s}$）。
  - 所有激活统一定义瞬时变化率 $\Delta h_{t,j} = h_{t,j} - h_{t-1,j}$。
- **双尺度调质与肌肉输出计算**：
  - 肌肉张力（右壁第 1 排 `z=0.25`）：$m_k(t) = h_{t,\, N_{\text{mid}}+k}$（$k = 0..3$）；
  - 全局广播（右壁第 2 排 `z=0.75`，每 2 颗均值；`zero_glob` 消融时置 `0.0`）：

$$
g_0(t) = 0.5\bigl(p_{t,\, N_{\text{mid}}+4} + p_{t,\, N_{\text{mid}}+5}\bigr), \qquad g_1(t) = 0.5\bigl(p_{t,\, N_{\text{mid}}+6} + p_{t,\, N_{\text{mid}}+7}\bigr)
$$

  - 核团半局部广播（`0` 新增端口；仅对中层 $j < N_{\text{mid}}$ 按核团归属度 $\pi_{j,1..4}$ 统计群体均值；为保证纯 FP32 逐位对齐，与 CUDA `s_warp_semi` 两级无 `atomicAdd` 二叉归约树顺序一致：级 1 对每 32 个中层神经元做 `off = 16,8,4,2,1` 折半归约，级 2 对 `num_w` 个 warp 槽位先折半 `[32..num_w-1]` 至 `[0..num_w-33]` 再对 32 槽补 0 做 `off = 16,8,4,2,1` 折半后乘 `inv_pi_sum`；`zero_semi` 消融时置 `0.0`）：

$$
\bar{p}^{\text{nuc}}_k(t) = \frac{\sum_{j < N_{\text{mid}}} \pi_{j, k+1}\, p_{t,j}}{\max\!\left(\sum_{j < N_{\text{mid}}} \pi_{j, k+1},\; 10^{-6}\right)} \quad (k = 0..3), \qquad m_{\text{semi}, j}(t) = \bigl(\pi_{j,1}\bar{p}^{\text{nuc}}_0(t) + \pi_{j,2}\bar{p}^{\text{nuc}}_1(t)\bigr) + \bigl(\pi_{j,3}\bar{p}^{\text{nuc}}_2(t) + \pi_{j,4}\bar{p}^{\text{nuc}}_3(t)\bigr)
$$

---

### 3.4 双型独立 `105D 4-GLU` 解耦门（`f / i`）配直出 `u_rew` 环形换边

当 `plastic == True` 且（`not freeze_mid_plast` 或 $N_{\text{mid}} \le j < N_{\text{mid}} + 4$；注意：**`freeze_mid_plast` 同步冻结中层 `j < N_mid` 与右壁第 2 排全局广播口 `j >= N_mid + 4`，只留 4 肌肉口保持可塑**）时，每个组织节点 $j$ 按**接收节点自身类型** $c_j \in \{0:\text{Exc},\; 1:\text{Inhib}\}$ 选择其专属的 `105D` 可塑性参数套 $\Theta_{c_j} = (W_a, \mathbf{b}_a, W_b, \mathbf{b}_b, W_f, W_i, \mathbf{b}_i, W_h, \mathbf{b}_h, \mathbf{w}_{\text{rew}}, b_{\text{rew}})_{c_j}$。

1. **8D 局部输入、`pre_inv + pre_edge` 提升树与 `H = 4` GLU 双门状态演化**：
   将微-介-宏观信号与纯非负权 $w_{j,r}(t) \in [0, 1]$ 拼为 8D 输入向量 $\mathbf{v}_{j,r}(t) \in \mathbb{R}^8$：

$$
\text{sgn}_{j,r} = \begin{cases} -1.0, & \text{edge\_kind}_{j,r} = 1\;(\text{组织 Inhib}) \\ +1.0, & \text{edge\_kind}_{j,r} = 0\;(\text{左壁感官或组织 Exc}) \end{cases}
$$

$$
\mathbf{v}_{j,r}(t) = \Bigl[\,\text{sgn}_{j,r}\, p^{\text{in}}_{t, i_r},\;\; h_{t,j},\;\; \Delta h_{t,j},\;\; m_{\text{semi}, j}(t),\;\; g_0(t),\;\; g_1(t),\;\; e_{j,r}(t),\;\; w_{j,r}(t)\,\Bigr]^\top \in \mathbb{R}^8
$$

   注意到 8D 输入中有 `5` 维（$v_1..v_5 = [h_{t,j}, \Delta h_{t,j}, m_{\text{semi}, j}, g_0, g_1]$）在同一个节点 $j$ 的 `r = 0..11` 槽位间完全不变！因此在 `r` 循环外先只算 1 次节点不变项 `pre_inv`（立省 `57%` GLU 乘加），再在每条边累加 3 维边变项 `pre_edge`（PyTorch 与 CUDA `--fmad=false` 严格共用同一提升树括号序）：

$$
t_{12} = W_{k, m, 1} v_{j, 1} + W_{k, m, 2} v_{j, 2}, \quad t_{45} = W_{k, m, 4} v_{j, 4} + W_{k, m, 5} v_{j, 5}, \quad t_{345} = W_{k, m, 3} v_{j, 3} + t_{45}, \qquad k \in \{a, b\},\; m \in \{0..3\}
$$

$$
\text{pre\_inv}_{k, j, m} = (t_{12} + t_{345}) + b^{\text{eff}}_{k, j, m}
$$

   其中分支 $a$ 取 $b^{\text{eff}}_{a, j, m} = b_{a, c_j, m} + \beta^{\text{node}}_{j, m}$（注入节点级 `W_film z_j` 偏置），分支 $b$ 取 $b^{\text{eff}}_{b, j, m} = b_{b, c_j, m}$；对每条边 $r \in \{0..11\}$：

$$
\text{pre\_edge}_{k, j, r, m} = \bigl(W_{k, m, 0} v_{j, r, 0} + W_{k, m, 6} v_{j, r, 6}\bigr) + W_{k, m, 7} v_{j, r, 7}
$$

$$
a_{j,r,m}(t) = \tanh\!\bigl(\text{pre\_inv}_{a, j, m} + \text{pre\_edge}_{a, j, r, m}\bigr), \qquad b_{j,r,m}(t) = \tanh\!\bigl(\text{pre\_inv}_{b, j, m} + \text{pre\_edge}_{b, j, r, m}\bigr), \qquad \mathbf{q}_{j,r}(t) = \mathbf{a}_{j,r}(t) \odot \mathbf{b}_{j,r}(t) \in (-1, 1)^4
$$

   4 维读出全部统一采用平衡二叉树括号序 $\text{dot4}(\mathbf{u}, \mathbf{q}) = (u_0 q_0 + u_1 q_1) + (u_2 q_2 + u_3 q_3)$ 计算遗忘门 $\mathbf{f} \in (0, 1)^2$、写入门 $\mathbf{i} \in (0, 1)^2$、候选更新 $\tilde{\mathbf{s}} \in (-1, 1)^2$ 与换边控制标量 $u^{\text{rew}}_{j,r} \in \mathbb{R}$：

$$
\mathbf{f}_{j,r}(t) = \sigma\!\bigl(W_{f, c_j}\,\mathbf{q}_{j,r}(t) + \mathbf{b}^{\text{node}}_{f, j}\bigr), \qquad \mathbf{i}_{j,r}(t) = \sigma\!\bigl(W_{i, c_j}\,\mathbf{q}_{j,r}(t) + \mathbf{b}_{i, c_j}\bigr)
$$

$$
\tilde{\mathbf{s}}_{j,r}(t) = \tanh\!\bigl(W_{h, c_j}\,\mathbf{q}_{j,r}(t) + \mathbf{b}_{h, c_j}\bigr), \qquad u^{\text{rew}}_{j,r}(t) = \mathbf{w}_{\text{rew}, c_j}\cdot \mathbf{q}_{j,r}(t) + b_{\text{rew}, c_j}
$$

2. **直出 `u_rew` 环形游标换边 vs 纯非负 `[0, 1]` 突触更新状态机**：
   在每拍末尾按规范槽位顺序 $r = 0 \to 11$ 依次处理：
   - **触发重连（仅当 `rewire_mode == True` 且 `not no_rewire` 且 $u^{\text{rew}}_{j,r}(t) > 0.0$）**：
     1. 设当前该槽位在 `cand32_pk[b, j]` 中的候选下标为 $c_{\text{old}} \in \{0..31\}$；
     2. 沿环形游标 $k = 1, 2, \dots, 31$ 搜索首个**当前未占据在 $\{c_{j,r'} : r' \in 0..11\}$ 中**的新候选索引 $c_{\text{new}} = (c_{\text{old}} + k) \bmod 32$；
     3. 当场将该槽位重接至 `cand32_pk[b, j, c_new]`（刷新 `src_idx, edge_kind, cand_slot` 与占据掩码），并重置为空白静默试探突触：
        $$e_{j,r}(t+1) \leftarrow 0.0, \qquad w_{j,r}(t+1) \leftarrow 0.0$$
   - **常规更新（`static` 臂、`no_rewire` 消融或 $u^{\text{rew}}_{j,r}(t) \le 0.0$）**：
     $$e_{j,r}(t+1) = \operatorname{clip}\!\bigl(f_{j,r,0}(t)\, e_{j,r}(t) + i_{j,r,0}(t)\, \tilde{s}_{j,r,0}(t),\; -1.0,\; 1.0\bigr)$$
     $$w_{j,r}(t+1) = \operatorname{clip}\!\bigl(f_{j,r,1}(t)\, w_{j,r}(t) + i_{j,r,1}(t)\, \tilde{s}_{j,r,1}(t),\; 0.0,\; 1.0\bigr)$$
   - 若开启 `zero_h_fog`（且 `not no_fog`），在即将进入完全浓雾边界（$(t + 1 + \phi_{\text{fog}}) \bmod 120 == 80$）时，清零中层与右壁全局广播神经元的激活状态（$j < N_{\text{mid}}$ 及 $j \ge N_{\text{mid}} + 4$，仅豁免右壁第 1 排 4 个肌肉口），彻底封堵借助全局广播口偷渡工作记忆的防空洞。

3. **三大核心数学不变量**：
   - **定理 2（严格有界、永不爆炸）**：对全部 $t \ge 0$ 与全部 $(j,r)$，恒守 $|e_{j,r}(t)| \le 1.0,\; w_{j,r}(t) \in [0.0, 1.0]$，从而有效电导 $s_{W,j}\, w_{j,r}(t) \in [0.0, s_{W,j}]$ 在出生与成年全生命周期内绝对有界，彻底杜绝发散权爆。
   - **定理 3（`omit_sens == 0.0` 暗室严格零自激）**：当左壁 20 口均置 `0.0` 时，$h_{-1}=u_{-1}=p_{-1}=0$ 诱导每拍 $h^{\text{in}}_{t,i_r} \equiv 0.0$；即便偏置项在暗室内令 `(e, w)` 演化或触发静默换边，只要 $s_{W,j}, w_{j,r}(t)$ 有限，仍有 $s_{W,j} w_{j,r}(t) \cdot 0.0 \equiv 0.0 \implies z^{\text{drv}}_{t,j} \equiv 0.0 \implies m_k(t) \equiv 0.0$，暗室能耗与得分严格比特 `0.0`。
   - **定理 4（纯 FP32 `dual_perm == 0.0` 在动态换边下依然逐拍成立）**：每个节点内部的 12 条入边槽顺序与 32 近邻候选顺序均在发育期按固定空间距离序建立；当对左壁 20 个感官口与右壁第 1 排 4 个肌肉口施以任意置换 $\tau_S \in S_{20},\; \tau_M \in S_4$ 时，同步映射感官引用、回流源下标、`cand32_pk` 与对应肌肉行后，全部槽位 $r=0..11$、环形游标重连序列以及中层 `s_warp_semi` 确定性归约均逐拍执行比特级完全相同的 IEEE-754 指令流。

---

## 4. `412D` 统一基因组逐维完整解码表（全臂共享、全维细粒度杂交）

全部 `12` 臂（`jelly / fish × BiTanh / PosTanh / LIF × static / rewire`）严格采用完全相同的 `V5_DIM = 412` 实数基因组，划分为 `6` 个功能块：
- `V5_BLOCKS = (slice(0, 12), slice(12, 32), slice(32, 135), slice(135, 202), slice(202, 307), slice(307, 412))`
- `V5_CORE_BLOCKS = (0, 1, 2, 3, 4, 5)`、**`V5_WHOLE_BLOCKS = ()`**（延续 V4 验证通过的档 1 全维 `DE` + 三路细粒度混合杂交：`40%` 单基因均匀交叉 / `40%` `BLX-0.30` / `20%` 整块互换，外环 `d_idx = None`、`gen > 0` 全维零硬截断）。每次交叉前必对双亲先执行 `canonicalize_v5_genome` 对齐 `Block 1` 4 个高斯核团顺序与 `W1_cell[:, 3:7]`。

| 块编号 | 基因下标 | 维数 | 名称与符号 | 解码映射 | `gen = 0` 广域 LHS 初始散播区间（`gen > 0` 零硬截断） |
|---|---|---:|---|---|---|
| **Block 0** (`12D`) | `0` | `1` | 接线距离惩罚 $\gamma_d$ (`log_gamma_d`) | $\exp(\operatorname{clip}(g_0, -12, 12))$ | `[-1.0, 1.5]` |
| **Block 0** | `1` | `1` | LIF EMA 前迹衰减率 $\lambda_{\text{pre}}$ | $\sigma(g_1)$（`Bi/Pos` 占位同维） | `[-2.5, 2.5]` |
| **Block 0** | `2..6` | `5` | **`Exc` 基础 5D** `type5[0]`（$\sigma_{w0}, \lambda_u, s_W, b_{fe}, b_{fW}$） | `exp, sig, exp, clip±15, clip±15` | `Bi/Pos`: `[-2.2, 0.2], [-3, 3], [-2.0, 1.5], [-2, 5], [0, 7]`；<br>`LIF`: `[-1.2, 0.8], [-2.5, 1.5], [-1.0, 2.0], [-2, 5], [0, 7]` |
| **Block 0** | `7..11` | `5` | **`Inhib` 基础 5D** `type5[1]`（同上 5 项） | `exp, sig, exp, clip±15, clip±15` | 与 `type5[0]` 100% 相同（零偏置先验） |
| **Block 1** (`20D`) | `12..31` | `20` | **`4` 个 3D 高斯核团**（每个 `5D`：$\mu_{x,y,z}, \log\sigma_k, g_{\text{mix},k}$；解码及杂交前按 $\mu_x$ 规范升序） | $\boldsymbol{\mu}_k = 0.02 + 0.96\,\sigma(g_{0..2}),\; \sigma_k=\exp(\operatorname{clip}(g_3,-12,12)),\; w_{\text{mix},k}=\exp(\operatorname{clip}(g_4,-12,12))$ | 4 核 `mu_x` 均错散于 `logit([0.15, 0.38, 0.62, 0.85]) ± 0.6`、`mu_y,z: [-1.5, 1.5]`、`log_sigma: [-2.4, -0.6]`、`g_mix: [-2.0, 1.5]` |
| **Block 2** (`103D`) | `32..79` | `48` | 细胞分化第一层权 $W^{(1)}_{\text{cell}} \in \mathbb{R}^{6 \times 8}$（第 `3..6` 列随核团同步排序） | 恒等权重 | `[-1.2, 1.2]` |
| **Block 2** | `80..85` | `6` | 细胞分化第一层偏置 $\mathbf{b}^{(1)}_{\text{cell}} \in \mathbb{R}^6$ | 恒等偏置 | `[-0.75, 0.75]` |
| **Block 2** | `86..103` | `18` | 细胞分化第二层权 $W^{(2)}_{\text{cell}} \in \mathbb{R}^{3 \times 6}$ | 恒等权重（拓扑零退化点） | `[-1.5, 1.5]` |
| **Block 2** | `104..106` | `3` | 细胞分化第二层偏置 $\mathbf{b}^{(2)}_{\text{cell}} \in \mathbb{R}^3$ | 恒等偏置（拓扑零退化点） | `[-0.75, 0.75]` |
| **Block 2** | `107..118` | `12` | 节点 4 参动态调制矩阵 $W_{\text{node}} \in \mathbb{R}^{4 \times 3}$ | 恒等叠加至 `raw4`（$\lambda_u, s_W, b_{fe}, b_{fW}$） | `[-0.6, 0.6]` |
| **Block 2** | `119..130` | `12` | 节点级局部规则 FiLM 偏置投影 $W_{\text{film}} \in \mathbb{R}^{4 \times 3}$ | 恒等产出 $\boldsymbol{\beta}^{\text{node}}_j = W_{\text{film}}\mathbf{z}_j$ 注入分支 $\mathbf{a}$ | `[-0.6, 0.6]` |
| **Block 2** | `131..133` | `3` | 2 类 Dale 分化头权 $\mathbf{w}_{\text{type}} \in \mathbb{R}^3$ | $\mathbf{w}_{\text{type}}\cdot \mathbf{z}_j + b_{\text{type}} > 0$ 判 `Inhib` | `[-1.5, 1.5]` |
| **Block 2** | `134` | `1` | 2 类 Dale 分化头偏置 $b_{\text{type}} \in \mathbb{R}$ | 判 `Inhib` 标量门槛 | `[-1.5, 0.5]` |
| **Block 3** (`67D`) | `135..201` | `67` | 单条接线小网 `f_wire (10 -> 5 -> 2)`：$W^{(1)}_{\text{wire}}(50) + \mathbf{b}^{(1)}_{\text{wire}}(5) + \mathbf{w}^{(2)}_a(5) + \mathbf{w}^{(2)}_\mu(5) + \mathbf{b}^{(2)}_{\text{wire}}(2)$ | 与 V4 `Block 2` 精确同形同映射 | `W1:[-1.2,1.2], b1/w2_a:[-0.6,0.6], w2_mu:[-0.3,0.3], b2:[-0.15,0.15]` |
| **Block 4** (`105D`) | `202..306` | `105` | **`Exc` 专属 `8D -> 4-GLU -> (f_2, i_2, \tilde{s}_2, u_rew)`**：$W_a(32), \mathbf{b}_a(4), W_b(32), \mathbf{b}_b(4), W_f(8), W_i(8), \mathbf{b}_i(2), W_h(8), \mathbf{b}_h(2), \mathbf{w}_{\text{rew}}(4), b_{\text{rew}}(1)$ | 行主序直接映射 8D 局部向量、4-GLU 双门读出与换边头 | `W_*, w_rew: [-1.2, 1.2], b_a/b_b/b_h: [-1.0, 1.0], b_i: [[-5, 2], [-7, 0]], b_rew: [-5.0, -1.0]` |
| **Block 5** (`105D`) | `307..411` | `105` | **`Inhib` 专属 `8D -> 4-GLU -> (f_2, i_2, \tilde{s}_2, u_rew)`**：同上 105 维 | 与 `Block 4` 100% 同形同初值区间（零先验差异） | 与 `Block 4` 100% 相同 |

- **维数加总核验**：$12 + 20 + 103 + 67 + 105 + 105 = \mathbf{412\text{D}}$（索引 `0..411`）；对标成年 `776 × 12 = 9,312` 条突触槽位（`18,624` 个 `(e, w)` 状态 + 动态候选索引）仍保持 **`22.6× / 45.2×`** 结构压缩率。
- **精确零退化点（`make_v5_zero_degenerate_genome`）**：令 `W2_cell, b2_cell, W_node, W_film, w_type, W2_a, W2_mu, b2_wire = 0` 与 `b_type = -1.0` 退化为纯欧氏 `12-NN` 无核团分化纯 `Exc` 网络；进一步令双类 `type5.b_fe = b_fW = +15.0`、`b_i = [-15.0, -15.0]`、`b_rew = -15.0` 且 `W_f = W_i = W_h = b_h = w_rew = 0`（对两套 `4-GLU` 同时成立）时，写入门与换边头关闭（$f \approx 1, i \approx 0, \tilde{s} = 0, u_{\text{rew}} = -15 < 0$），严格退化至静默 `no_plast` 基线。

---

## 5. `12` 臂对照矩阵、`13` 项因果消融、机理审计与 `NVRTC` 硬件设计

### 5.1 全对称 `12` 臂受控实验矩阵（`2,560` 代 × 四档里程碑）

全部 `12` 臂统一 `412D`、纯 2 类 `Exc/Inhib`、固定 `20` 口左壁物理感官 + 右壁固定 `2 × 4` 普通输出神经元（`4` 肌肉 + `4` 全局广播口）、$N_{\text{mid}} = 768$（$N_{\text{tis}} = 776,\; N_{\text{src}} = 796$）、$D_b \equiv 1$、`PondWorld-V5` $T = 7,200$ 真拍、外环 `meta4i_v3`（`n_pop = 192, n_dev = 4, n_islands = 4, migrate_every = 10, evo_gens = 2560, seed = 0, d_idx = None`，在 **`gen = 640 / 1280 / 1920 / 2560`** 落盘里程碑并运行 `@1280 / @2560` 留出盲测 `EVAL 5201..5220`）：

| 序号 | 臂名 (`ALL_V5_ARMS`) | 机身 (`body`) | 激活 (`act`) | 拓扑连接 (`wire`) | 基因维 | 核心对照问题 |
|---:|---|---|---|---|---:|---|
| 1 | `v5_jelly_bitanh_static` | `jelly` | `bitanh` | `static` | `412D` | 全向底盘 + 双极连续 + 固定端口 + 原味内感受 + 胞体 `s_W` + 双型 `4-GLU`（V5 基准） |
| 2 | `v5_jelly_bitanh_rewire` | `jelly` | `bitanh` | **`rewire`** | `412D` | 单因子测“直出 `u_rew > 0` 静默试探环形换边”对水母的净收益 |
| 3 | `v5_jelly_postanh_static` | `jelly` | `postanh` | `static` | `412D` | 堵死感官负权捷径后，单边 0 平台能否借双型 `4-GLU` 解耦门保持双群协同 |
| 4 | `v5_jelly_postanh_rewire` | `jelly` | `postanh` | **`rewire`** | `412D` | 检验动态换边能否救活 `PosTanh` 中陷入零权沉默的局部通道 |
| 5 | `v5_jelly_lif_static` | `jelly` | `lif` | `static` | `412D` | `(h_t, Δh_t)` 相平面 + 解耦 `(f, i)` 门能否压下 V4 `LIF` 的 `31.5%` 常亮癫痫 |
| 6 | `v5_jelly_lif_rewire` | `jelly` | `lif` | **`rewire`** | `412D` | 真脉冲 + 双型 `4-GLU` 解耦门 + 静默试探换边对脉冲信用闭合的极限 |
| 7 | `v5_fish_bitanh_static` | `fish` | `bitanh` | `static` | `412D` | 固定解剖 + 鱼嘴前移 + 自产预期调质 + `4-GLU`，能否根治 V4 游鱼双峰崩盘 |
| 8 | `v5_fish_bitanh_rewire` | `fish` | `bitanh` | **`rewire`** | `412D` | 检验动态结构换边在差速游鱼局部神经回路上的净因果贡献 |
| 9 | `v5_fish_postanh_static` | `fish` | `postanh` | `static` | `412D` | 差速游鱼 + 固定肌肉下单向拮抗肌 `PosTanh` 静态基线 |
| 10 | `v5_fish_postanh_rewire` | `fish` | `postanh` | **`rewire`** | `412D` | 差速游鱼 + `PosTanh` + `u_rew` 环形换边对比 |
| 11 | `v5_fish_lif_static` | `fish` | `lif` | `static` | `412D` | 固定肌肉下纯脉冲游鱼（告别 V4 `14/20` 世随机落榜）上限检验 |
| 12 | `v5_fish_lif_rewire` | `fish` | `lif` | **`rewire`** | `412D` | 差速游鱼 + 真脉冲 + 双尺度自产调质 + 双型 `4-GLU` + 动态换边终极试验臂 |

### 5.2 `13` 项配对因果消融、Top-4 扩展加试与 V5 专属机理审计

1. **13 项配对因果消融（`EVAL 5201..5220 × 2 reps`, $2^{20}$ 精确置换检验 $p_{\text{exact}}$）**：
   - **内感受、自产调质与动态换边因果验证（V5 新增 `5` 项）**：
     - `omit_intero`（屏蔽 `Zone 4` 4 口原味内感受：`0.0` — 定理 1 期望 $\le 0.0$）；
     - `shuf_intero`（同边缘分布时间置换 `Zone 4` 内感受序列）；
     - `zero_glob`（将右壁第 2 排构成的两路全局调质 $g_0, g_1$ 强制置 `0.0`，验证脑内自产全局广播真实因果增益）；
     - `zero_semi`（将 4 个核团半局部广播信号 $m_{\text{semi}, j}$ 强制置 `0.0`，验证核团局部广播独立作用）；
     - `no_rewire`（盲测期保留一切基因和演化结构，仅屏蔽 `u_rew > 0` 运行时换边动作，精确度量成年期结构重连的独立贡献）。
   - **沿用 V3/V4 全部因果控制（`8` 项）**：
     - `no_plast`（衡量先天反射与固定权重工作记忆贡献，`full - no_plast` 度量突触改写净增量）；
     - `omit_sens`（暗室严格 `0.0000`）；
     - `omit_ctx`（`Zone 3` 置零，检验全局调质是否真正把季节门控传到全脑突触）；
     - `no_fog`（恒设 $v_{\text{fog}} \equiv 1$ 测浓雾压制影响）；
     - `zero_h_fog`（入浓雾边界清零 `j < N_mid` 与 `j >= N_mid + 4` 的 `u, h, p`，仅豁免 4 肌肉口，封堵全局广播口防空洞）；
     - `freeze_mid_plast`（冻结 `j < N_mid` 及 `j >= N_mid + 4` 的突触可塑性，仅保留 4 肌肉口可塑）；
     - `euclid_topo`（退回欧氏 12 近邻与零均值初权）；
     - `ablate_inhib`（前向屏蔽 `kind == 1` 抑制支路，检测真实 E/I 分工）。
   - **Top-4 扩展加试**（`jelly` Top-2 + `fish` Top-2）：沿用 $N_{\text{mid}} \in \{384, 768, 1152\}$ 零样本扩脑、**`jelly ↔ fish` 零样本跨机身迁移**、$T = 14,400$ `2×` 长寿验证与 `25%` 中层随机损伤测试。

2. **V5 专属机理与防崩盘审计（计划同步接入统一看板）**：
   - **内生广播解码审计**：统计全局调质 $g_0, g_1$ 与核团前迹均值 $\bar{p}^{\text{nuc}}_0..\bar{p}^{\text{nuc}}_3$ 同物理真实净奖赏 $r_{\text{env}}(t)$、食物摄入 $G_{\text{food}}(t)$、毒物 $G_{\text{poison}}(t)$ 及平滑季节信号 $u_{\text{season}}(t)$ 的时滞互相关（验证模型是否真在远处转正对准食物瞬间提前抬升正向预期调质，及是否承担季节状态广播）；
   - **纯非负 `w in [0, 1]` 静默棘与动态换边动力学审计**：统计全寿命 `active_pos`（$w > 0$ 功能边占比）、`silent_zero`（$w == 0$ 静默试探边占比）、全生命期累计换边次数 `rewire_cnt` / 人均换边率、以及重连槽位在随后 `<= 200` 拍内转为 $w > 0$ 的转正数 `rewire_to_active` 与转正率 `rewire_to_active_rate`；
   - **`Exc / Inhib` 双群共生、`4-GLU` 与 `(f, i)` 双门 + `FiLM` 核团分化审计**：对比 V4 单极化崩塌，核实 V5 `Exc / Inhib` 在岗平衡比例、`ablate_inhib` 显著性、两套规则（`Block 4 / Block 5`）各自演化出的遗忘门 `f_0, f_1`、写入门 `i_0, i_1` 与换边逻辑 `u_rew` 分位数，以及不同高斯核团间 `W_film z_j` 导致的局部学习律异质性；同时监测“进化 `degrading` vs 真实爬坡”参数趋势与 12 段成体 `(e, w)` 生命周期。

### 5.3 纯 FP32 `NVRTC` 片上内核架构与 Stage 0 实测资源/吞吐

- **线程块、2 屏障同步与寄存器零溢出设计（基于 `--fmad=false` 纯 FP32）**：
  - 默认中层 $N_{\text{mid}} = 768$ 下总组织节点 $N_{\text{tis}} = 776$、总节点 $N_{\text{src}} = 796$，**精确配置 `BLOCK_THREADS = 832`**（`26` 个 warp：`warps 0..23` 对应中层 $768$ 颗神经元，`warp 24` 覆盖右壁 `8` 颗输出神经元，`warp 25` 即 `tid >= POND_TID` 专职跑 `PondWorld-V5`）；
  - **每拍仅 `2` 次 `__syncthreads()`（比 V4 少 1/3 同步屏障）**：
    - *Phase A（神经 warps `0..24`）*：执行胞体单乘 `z_drv = s_W * (z_pos - z_inh)`（`w in [0, 1]`）、三路激活与 `dh_reg = h_next - h_prev`；同时仅对 $j < N_{\text{mid}}$ 做 warp-32 `__shfl_down_sync` 树状归约 `pi_nuc4 * p_next` 写入 SMEM `s_warp_semi[24][4]`（`384 B`）；
    - *Sync #1*：提交 `s_h[nxt]`、`s_p[nxt]`、`s_warp_semi` 与右壁全局神经元；
    - *全并发 Phase C + PondWorld-V5*：**Warp 25** 连续跑完 `PondWorld-V5` Stage 1（含 `r_mouth = 0.14`、保存 `last_food / last_poison`）与 Stage 2（将 `Zone 4` 写入 `t+1` 感官，全程仅用 `__syncwarp`）；**与此同时 Warps `0..24`** 执行无 `atomicAdd` 的 24-lane 确定性归约读 `s_warp_semi` × `s_inv_pi_sum` 得 $\bar{p}^{\text{nuc}}_{0..3}$、从 `s_h[nxt]` / `s_p[nxt]` 算 $g_0, g_1$、加载共享内存 `s_plast[2][105]`（`840 B`）、在 `r = 0..11` 循环外预计算 `pre_inv_a[4], pre_inv_b[4]`（省去 `57%` GLU 乘加）、运行 `4-GLU`（并在 `#if REWIRE_MODE` 下于 $u_{\text{rew}} > 0$ 时以 3 指令 `__ffs` O(1) 环形换边）、执行 `zero_h_fog`（只清 `j < N_mid || j >= N_mid + 4`）；
    - *Sync #2*：轮转双缓冲至下一真拍。
  - **共享内存与寄存器（`16-bit pk6[6]` + 多尺度自动模式回退）**：
    - `n_mid = 768` 下理论 SMEM 组成：`s_h[2][796]`（`6,368 B`）+ `LIF s_p[2][796]`（`6,368 B`）+ `s_plast[2][105]`（`840 B`）+ `s_warp_semi[24][4]`（`384 B`）+ `s_inv_pi_sum[4]`（`16 B`）+ `s_pond`（`~360 B`）；
    - `REG_MODE == 1`（$N_{\text{src}} \le 1024$）使用 **`16-bit pk6[6]`**（`kind:1 | cand_slot:5 | src_idx:10`）打包 12 边；`REWIRE_MODE == 1` 另持 1 个 `uint32_t occ_mask`（`static` 臂通过 `#define REWIRE_MODE 0` 与 `#define NO_ABL` 完全不编译换边/消融分支）；对少数寄存器逼近上限的 `no_abl=0` 消融内核自动回退 `REG_MODE == 2`（`__ldg` 读 `nb_pk`），对扩脑 `n_mid = 1152` 采用 `REG_MODE == 0`（`20-bit int32` 跨步路径）；热节点常驻仅保留唯一 1 个 `float4 n_dyn4[b, j]`（`lam_u, s_W, b_fe, b_fW`），`n_film4` 与 `pi_nuc4` 仅在 Phase C 内按需 `__ldg` 只读加载。
- **RTX 4060 Ti（`sm_89`）Stage 0 五门禁实测结果与 `RTX 4090` 算力预算**：
  - **Gate 1 全 `196/196` 核严格零溢出（`192` 滚动变体 `-> 144` 独立 `.cubin` + `4` 融合发育核 `v5_develop_wire_fused`，全员 `local_spill_bytes == 0`）**：
    - `n_mid = 768`（`48` 变体，含全部 `12` 臂训练主路径 `pl1_na1`）：主路径全部守在 **`REG_MODE = 1, BLOCK_THREADS = 832, regs = 71..72, SMEM = 8,112..14,496 B, 1 blk/SM`**（全 48 变体 `rm=[1,2], regs=71..72, smem=6,856..14,544 B, 1 blk/SM`）；
    - 其余尺度：`n_mid = 192`（`rm=[1], bt=256, regs=99..128, 2 blk/SM, smem=2,248..5,040 B`）、`n_mid = 384`（`rm=[1,2], bt=448, regs=71..72, 2 blk/SM, smem=3,784..8,208 B`）、`n_mid = 1152`（`rm=[0], bt=768, regs=79..80, 1 blk/SM, smem=9,928..20,880 B`）；
    - 融合发育核 `v5_develop_wire_fused`（`4` 尺度）：**`bt = 256, regs = 56, 3..4 blk/SM, smem = 5,548..28,588 B, 0 B spill`**。
  - **Gate 2 12 臂 + 52 组消融 CUDA/PyTorch 等价 & Gate 3–5**：`verify_v5_cuda_parity` 实测 12 臂 + 52 组消融 **`max_ablation_diff = 2.21e-6 < 1e-5`**（`pos = 2.38e-7, rew = 5.66e-7, W = 2.98e-7, e = 1.19e-7, nb = 0`）且 **`chunk_state_diff = 0.0`**；`412D` 不变量与 `PondWorld-V5` 6 组基线全过；`gen = 0 LIF` 存活门禁 **`PASS`**（**`mid_alive = 0.875, mid_gold = 0.693, mot_alive = 0.453, gold_mob = 0.156`**）。
  - **吞吐基准与 `RTX 4090` 推算**（`B = 768, N_mid = 768, T = 240`, `v5_jelly_bitanh_rewire`, `no_abl = True`）：
    - **GPU 空闲期实测**：`wall_s = 0.1036..0.1219 s`（`4060 Ti` 折算 **`6.96..8.19 s/gen`**，按 SM 数推算 `RTX 4090` 为 **`1.85..2.18 s/gen`**，`12 臂 × 2,560 代` 核心演化约 **`15.8..18.6 GPU-h`**）；
    - **本机后台并发训练占用下终验实测**：`wall_s = 0.2038 s`（`4060 Ti` 实测 `13.69 s/gen`，`4090` 保守推算 `3.64 s/gen`）。

---

## 6. AutoDL `RTX 4090` 全量实跑算力账单与归档校验

- **云端并发波次与耗时实测**：在 AutoDL 内蒙 B 区租用 `5` 台按量计费 `RTX 4090`（`sm_89, 128 SMs`）实例，按 `10 + 2` 两波次并行跑完全部 `12 臂 × 2,560 代`、`@1280/@2560` 检查点留出盲测（`EVAL 5201..5220`）、`13` 项配对因果消融、`4-GLU`/广播审计、12 段成体 `(e, w)` 采样与 Top-4 扩展加试：
  - 单臂纯演化墙钟耗时为 **`95.5–134.5 min`**（`5,727.7 s – 8,068.0 s`，均值 **`2.20–2.95 s/gen`**）；全 `12` 臂演化合计 **`81,531.2 s ≈ 22.65 GPU-h`**，全量 `@2560` 盲测与消融评价合计 **`279.5 s ≈ 4.66 min`**。
- **实耗账单与本地 `119` 文件零损校验**：
  - AutoDL 账户余额由 `¥103.91` 扣除至 `¥52.26`（总计消费 **`¥51.65`**）；全部 `5` 台容器已执行关机并销毁，`总数量 = 0, 运行中 = 0, 冻结 = ¥0.00`；
  - 全部 `119` 份实跑产物（`12` 臂 × {`checkpoint`, `m640/m1280/m1920/m2560`, `log`, `results`, `traj`} + `4` 份 `extra_exams` + `celltype_v5_g4_summary.json`）已拉回并校验归档于 `data/celltype-graph/v5_g4_runs/`，同步纳入 [`docs/evidence/celltype-graph-v5/`](../../evidence/celltype-graph-v5/README.md) 汇总与统一看板。

---

## 7. `12` 臂 × `2,560` 代全量盲测总榜、因子主效应与跨代对照

> 本节全部数据由 [`interface.py`](../../../experiments/evo/dashboard/interface.py) 与 `data/celltype-graph/v5_g4_runs/` 真实产物直接汇总；交互式演化曲线、12 段 `(e, w, rewire, g0, g1)` 轨迹、`4-GLU` 四门审计及 `82` 臂跨代看板见 [**`docs/evidence/celltype-graph-v5/celltype_dashboard.html`**](../../evidence/celltype-graph-v5/celltype_dashboard.html)。

### 7.1 `12` 臂 `@1280` vs `@2560` 完整盲测排行榜（`EVAL 5201..5220`, 零外部 `r_env`）

| 排名 | 实验臂 (`arm`) | 因子 (`机身/激活/连接`) | **`J_life@2560 ± std`** (`失败率`) | `@1280` (`Δ1280→2560`) | `S0 / S1 / S2` | **`Rev240`** | `Fog / Clr` (`Sel`) | `Patches / Spd` | `E% / I%` (`mot / glob`) | `Fire / Alw1 / MDead` | `Rew1280 → 2560` (`ActPos`) | `Ortho / cosF` | 演化趋势 / 成体体制 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **1** | **`v5_fish_lif_rewire`** | `fish / lif / rewire` | **`+0.0545 ± 0.0090`** (**`0%`**) | `+0.0487` (`+0.0058`) | `+.0715/+.0543/+.0378` | **`+.0229`** | `+.0501/+.0580` (`+.485`) | `27.45 / .0117` | `100.0 / 0.0` (`[0]*4 / [0]*4`) | `3.29% /` **`0.0%`** `/ 0%` | `123k → 0` (`21.6%`) | **`2.47× / +.174`** | **仍在爬坡 (`ρ=+.68`)** / **健康稳态 (`wM=1.00, dw=.213`)** |
| 2 | `v5_jelly_postanh_rewire` | `jel / pos / rewire` | `+0.0001 ± 0.0025` (`45%`) | `+0.0001` (`-.0000`) | `+.0003/+.0000/-.0000` | `+.0000` | `+.0006/-.0002` (`+.049`) | `0.75 / .0002` | `86.6 / 13.4` (`[1,1,0,0] / [1,0,0,0]`) | `2.76% / 0.0% / 29.4%` | `2.22M → 0` (`37.1%`) | `0.00× / -.391` | 停滞基线 / 后期冻结 (`wM=.95, dw=.000`) |
| 3 | `v5_jelly_postanh_static` | `jel / pos / static` | `-0.0001 ± 0.0031` (`50%`) | `-0.0010` (`+.0009`) | `-.0004/+.0001/-.0000` | `-.0001` | `-.0001/-.0001` (`-.013`) | `1.07 / .0001` | `52.3 / 47.7` (`[0]*4 / [1,0,0,0]`) | `3.13% / 0.0% / 6.9%` | `0 → 0` (`71.7%`) | `0.00× / -.316` | 停滞基线 / 后期冻结 (`wM=.32, dw=.000`) |
| 4 | `v5_fish_bitanh_rewire` | `fish / bi / rewire` | `-0.0002 ± 0.0086` (`55%`) | `-0.0010` (`+.0008`) | `-.0011/-.0020/+.0024` | `+.0086` | `+.0002/-.0004` (`+.007`) | `23.55 / .0040` | `24.8 / 75.2` (`[1]*4 / [1]*4`) | `36.88% / 21.4% / 0%` | `0 → 187k` (`97.0%`) | `1.07× / +.460` | 停滞基线 / 健康稳态 (`wM=1.00, dw=.037`) |
| 5 | `v5_fish_lif_static` | `fish / lif / static` | `-0.0003 ± 0.0051` (`45%`) | `-0.0001` (`-.0002`) | `+.0003/-.0004/-.0008` | `+.0027` | `-.0003/-.0003` (`+.114`) | `4.20 / .0024` | `81.6 / 18.4` (`[0,0,1,1] / [0,0,1,1]`) | `5.74% / 0.0% / 28.1%` | `0 → 0` (`79.1%`) | `0.00× / +.036` | 停滞基线 / 健康稳态 (`wM=1.00, dw=.035`) |
| 6 | `v5_fish_postanh_static` | `fish / pos / static` | `-0.0003 ± 0.0051` (`45%`) | `+0.0010` (`-.0013`) | `+.0019/+.0009/-.0037` | `-.0011` | `-.0008/-.0000` (`+.045`) | `8.53 / .0030` | `40.5 / 59.5` (`[1]*4 / [1,0,1,1]`) | `46.30% / 0.0% / 3.1%` | `0 → 0` (`0.4%`) | `1.01× / +.058` | 停滞基线 / 后期冻结 (`wM=.004, dw=.000`) |
| 7 | `v5_jelly_lif_static` | `jel / lif / static` | `-0.0003 ± 0.0027` (`65%`) | `-0.0011` (`+.0007`) | `-.0011/+.0000/-.0000` | `-.0000` | `-.0002/-.0004` (`-.069`) | `1.06 / .0001` | `62.9 / 37.1` (`[0,0,0,1] / [0]*4`) | `0.22% / 0.0% / 21.9%` | `0 → 0` (`5.3%`) | `0.00× / +.421` | 停滞基线 / 后期冻结 (`wM=.0004, dw=.000`) |
| 8 | `v5_fish_postanh_rewire` | `fish / pos / rewire` | `-0.0004 ± 0.0137` (`65%`) | `+0.0014` (`-.0018`) | `-.0004/+.0023/-.0033` | `-.0056` | `+.0009/-.0012` (`-.004`) | `16.07 / .0028` | `75.9 / 24.1` (`[0]*4 / [1,0,0,0]`) | `15.74% / 0.0% / 11.6%` | `583 → 3.75M` (`87.2%`) | `0.98× / +.074` | 停滞基线 / 健康稳态 (`wM=1.00, dw=.038`) |
| 9 | `v5_jelly_lif_rewire` | `jel / lif / rewire` | `-0.0005 ± 0.0029` (`65%`) | `-0.0010` (`+.0006`) | `-.0015/+.0001/-.0000` | `-.0000` | `-.0002/-.0006` (`-.116`) | `1.00 / .0003` | `75.1 / 24.9` (`[1,1,0,0] / [1]*4`) | `2.02% / 0.0% / 3.4%` | `673 → 4.90M` (`20.9%`) | `0.00× / -.091` | 停滞基线 / 后期冻结 (`wM=1.00, dw=.000`) |
| 10 | `v5_jelly_bitanh_rewire` | `jel / bi / rewire` | `-0.0007 ± 0.0065` (`60%`) | `-0.0036` (`+.0029`) | `-.0035/+.0022/-.0007` | `+.0040` | `-.0008/-.0003` (`+.000`) | `19.30 / .0099` | `14.9 / 85.1` (`[1]*4 / [1]*4`) | `82.35% / 0.0% / 0%` | `577k → 380k` (`82.7%`) | `0.88× / +.094` | 停滞基线 / 健康稳态 (`wM=1.00, dw=.465`) |
| 11 | `v5_jelly_bitanh_static` | `jel / bi / static` | `-0.0015 ± 0.0070` (`45%`) | `-0.0030` (`+.0015`) | `-.0019/-.0034/+.0008` | `+.0024` | `-.0012/-.0016` (`-.018`) | `17.25 / .0086` | `8.4 / 91.6` (`[1]*4 / [1]*4`) | `89.89% / 0.0% / 0%` | `0 → 0` (`89.6%`) | `1.05× / +.144` | 停滞基线 / 健康稳态 (`wM=1.00, dw=.571`) |
| 12 | `v5_fish_bitanh_static` | `fish / bi / static` | `-0.0021 ± 0.0074` (`75%`) | `+0.0022` (`-.0043`) | `+.0000/-.0017/-.0047` | `+.0047` | `-.0026/-.0019` (`-.062`) | `19.32 / .0031` | `32.1 / 67.9` (`[1]*4 / [1]*4`) | `25.97% / 9.9% / 0%` | `0 → 0` (`75.8%`) | `1.00× / +.212` | 停滞基线 / 后期冻结 (`wM=1.00, dw=.029`) |

### 7.2 因子主效应与对比结论

| 聚合维度 / 因子水平 | 臂数 | V5 均值 (`中位数 / 最高 / 最低`) | 实测解剖与行为特征 |
|---|---:|---:|---|
| **全 `12` 臂汇总** | `12` | `+0.0040` (`-0.0003 / +0.0545 / -0.0021`) | 仅 **`#1 v5_fish_lif_rewire` (`+0.0545`)** 真正破局涌现（`20/20` 世全落在 `[+0.0434, +0.0765]`）；其余 `11` 臂滞留 `0` 线附近 |
| **`body`: `fish` vs `jelly`** | `6 / 6` | **`fish +0.0085`** (`max +0.0545`) vs `jelly -0.0005` (`max +0.0001`) | V5 取消随机肌肉洗牌并加鱼嘴前移 $r_{\text{mouth}}=0.14$ 后，`#1` 将游鱼失败率从 V4 的 `25%–60%` 压至 **`0%`** 且反超 V4 全部 `Fish LIF` 臂（`+0.0401 / +0.0290`）；但 `Jelly 6/6` 在 V5 全军未破局 |
| **`act`: `lif / postanh / bitanh`** | `4 / 4 / 4` | **`lif +0.0134`** vs `postanh -0.0002` vs `bitanh -0.0011` | `4-GLU` 相平面配 LIF 既突破重连信用闭合，又将常亮癫痫 `always_1_frac` 从 V4 `#5` 的 `31.5%` 彻底压至 **`0.0%`** |
| **`wire`: `rewire` vs `static`** | `6 / 6` | **`rewire +0.0088`** vs `static -0.0008` | `rewire` 为 `#1` 中期（`m1280`）演化出 `+0.00314` 结构重连脚手架并突破高维冷启动屏障 |

---

## 8. `13` 项配对因果消融、跨检查点探针与 Top-4 扩展加试

### 8.1 `#1 v5_fish_lif_rewire` 全 `13` 项配对因果消融（`EVAL 5201..5220 × 2 reps`, $2^{20}$ 精确置换）

| 消融干预项 (`ablation`) | 干预后 `J_life` | **因果差值 `Δ vs 基准`** (`+0.05708`) | `p_exact` | **`p_holm`** | `Fog` (`Δfog`) | `Rev240` (`Δrev`) | `S2` | 物理与因果结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`no_plast`** | `-0.03990` | **`-0.09698`** | `2.0e-6` | **`2.5e-5`** | `-0.03991` (`-.0917`) | `-0.04009` (`-.0613`) | `-0.04000` | 关可塑性退为持续误食毒物/能耗（净塑性贡献 **`+0.0970`**） |
| **`freeze_mid_plast`** | `-0.01002` | **`-0.06710`** | `2.0e-6` | **`2.5e-5`** | `-0.00985` (`-.0616`) | `-0.01000` (`-.0312`) | `-0.01000` | 冻结中层与广播口突触后全盘崩溃，证伪“仅表层肌肉学” |
| **`shuf_intero`** | `-0.00801` | **`-0.06509`** | `2.0e-6` | **`2.5e-5`** | `-0.00993` (`-.0617`) | `-0.01821` (`-.0394`) | `-0.00870` | 时间置换 `Zone 4` 内感受信号即溃，实证实时生理反馈链 |
| **`omit_intero`** | **`-0.00362`** | **`-0.06070`** | `2.0e-6` | **`2.5e-5`** | `-0.00237` (`-.0541`) | `-0.00797` (`-.0292`) | `-0.01063` | 严格满足 **定理 1 $\mathbb{E}[J_{\text{life}}] \le 0$**（无外部内感受零免费午餐） |
| **`zero_glob`** | **`-0.00081`** | **`-0.05789`** | `2.0e-6` | **`2.5e-5`** | `-0.00018` (`-.0519`) | `-0.00053` (`-.0217`) | `-0.00063` | **全专题首次实锤脑内自产右壁全局广播 $(g_0, g_1)$ 严格因果闭环** |
| **`omit_sens`** | **`+0.00000`** | **`-0.05708`** | `2.0e-6` | **`2.5e-5`** | `+0.00000` (`-.0517`) | `+0.00000` (`-.0212`) | `+0.00000` | 暗室全零归零，严守定理 3 零自激不变量 |
| **`no_fog`** | **`+0.01264`** | **`-0.04443`** | `2.0e-6` | **`2.5e-5`** | `+0.01227` (`-.0395`) | `-0.00032` (`-.0215`) | `+0.02775` | **去浓雾反跌悖论**（见 §8.2 感官起搏器实时对比探针） |
| **`euclid_topo`** | `+0.03582` | **`-0.02126`** | `8.0e-6` | **`4.6e-5`** | `+0.03483` (`-.0169`) | `+0.02132` (`+.0001`) | `+0.02641` | 退回欧氏 12 近邻显著丢失 **`+0.0213`** 空间发育拓扑净增益 |
| `zero_h_fog` | `+0.05430` | `-0.00277` | `0.371` | `1.0` | `+0.05096` (`-.0008`) | `+0.02096` (`-.0002`) | `+0.03448` | 入雾清零激活无损，证实记忆真实存进持久突触 `(e, w)`（无防空洞偷渡） |
| `omit_ctx` | `+0.05688` | `-0.00020` | `0.950` | `1.0` | `+0.05135` (`-.0004`) | `+0.04401` (`+.0228`) | `+0.03937` | 仍未利用 `Zone 3` 外部季节线索，全靠内感受在线塑性过季 |
| `zero_semi` | `+0.05708` | `+0.00000` | `1.0` | `1.0` | `+0.05174` (`0.0`) | `+0.02120` (`0.0`) | `+0.03847` | 至 `gen=2560` 因单核塌缩归零（`m1280` 曾真实承重 `-0.0051`，见 §8.2） |
| `no_rewire` | `+0.05708` | `+0.00000` | `1.0` | `1.0` | `+0.05174` (`0.0`) | `+0.02120` (`0.0`) | `+0.03847` | 至 `gen=2560` 换边主动关停（`m1280` 曾执行 `122,985` 次且承重 `-0.0031`） |
| `ablate_inhib` | `+0.05708` | `+0.00000` | `1.0` | `1.0` | `+0.05174` (`0.0`) | `+0.02120` (`0.0`) | `+0.03847` | 因 `#1` 分化为 `100% Exc`（`Inhib=0%`）而无失分 |

- **其余 `11` 支滞留臂消融特征**：全部 `11` 臂 `omit_intero / shuf_intero / zero_glob / euclid_topo` 均无显著正因果（$|\Delta| \le 0.0051,\; p \ge 0.10$）；仅 `8/11` 臂出现 `no_plast < 0`（`-0.0191` 至 `-0.0367`, $p = 2\times 10^{-6}$），实因随机出生初始权向盲动扣能（`gen=0 mean = -0.0375`），演化把 `4-GLU` 训练成了“**开局把突触改静默/锁停以保 `0.0000` 躺平免罚**”（关掉可塑性即打回 `-0.02..-0.04` 盲动罚分）。

### 8.2 跨检查点演化脚手架探针（`m640 → m2560`）与 `no_fog` 悖论实测拆解

对 `#1 v5_fish_lif_rewire` 的 `4` 档里程碑检查点（`m640 / m1280 / m1920 / m2560`）在隔离 `EVAL 5201..5220 (eval_reps=2)` 上补测同一基准口径的配对探针：

| 检查点 & 干预 | `J_life` (`S0 / S1 / S2`) | `Selectivity` / `Patches` | `Mean Speed` / `Fire%` | `ActPos%` / `RewireCnt` | 基因演变关键读数（`b_rew, gamma_d`）与机理含义 |
|---|---|---:|---:|---:|---|
| **`m640` normal** | `+0.03675` (`+.0396/+.0394/+.0312`) | `+0.360` / `25.95` | `.0139` / `25.67%` | `36.4%` / `443` | `b_rew=-0.47, gamma_d=0.874`；此时 `zero_glob` 已跌回 `+0.00021`（早期全局广播已先行立功） |
| `m640` `no_rewire` | `+0.03989` (`+.0428/+.0452/+.0316`) | `+0.373` / `27.00` | `.0138` / `25.55%` | `36.4%` / `0` | 仅 `443` 次重连尚属早期探索扰动 |
| **`m1280` normal** | `+0.04873` (`+.0711/+.0418/+.0332`) | `+0.515` / `22.88` | `.0125` / `3.59%` | `28.2%` / **`122,985`** | **`b_rew=-0.61`**：中期演化放出超 12 万次换边（转正率 **`77.7%`**），`S0` 猛跳至 `+0.0711` |
| `m1280` `no_rewire` | **`+0.04559`** (`Δ = -0.00314`) | `+0.523` / `21.43` | `.0120` / `3.55%` | `28.5%` / `0` | **中期实证重连正收益**（切掉换边后 `Patches` 与 `S0/S2` 同步下滑） |
| `m1280` `zero_semi` | **`+0.04365`** (`Δ = -0.00508`) | `+0.488` / `21.80` | `.0128` / `3.67%` | `28.5%` / `122,632` | **中期实证核团半局部广播 $m_{\text{semi}}$ 正收益**（随后后期被基因逐步吸收固化） |
| `m1280` `zero_glob` | `-0.00017` (`+.0003/+.0002/-.0009`) | `+0.120` / `1.65` | `.0001` / `1.76%` | `12.9%` / `499` | 切全局广播即冻结归零，跨全部阶段 `zero_glob` 均不可或缺 |
| **`m1920` normal** (`≡ no_rewire`) | `+0.04897` (`+.0683/+.0464/+.0322`) | `+0.466` / `26.05` | `.0155` / `21.28%` | `33.9%` / **`0`** | `b_rew=-0.65, gamma_d=0.160`：演化主动下调 `b_rew` 关停换边，把好连接固化进 `f_wire`（`euclid_topo -0.0213`） |
| **`m2560` normal** | **`+0.05712`** (`+.0741/+.0587/+.0386`) | `+0.499` / `27.77` | `.0116` / `3.26%` | `21.5%` / **`0`** | `b_rew=-0.78, gamma_d=0.0011`：换边完成鲍德温式演化脚手架使命后收手（`u_rew med=-0.755, p90=-0.716`） |
| **`m2560` `no_fog`** | **`+0.01264`** (`+.0057/+.0044/+.0278`) | `+0.451` / `4.83` | **`.0017`** / **`0.52%`** | **`10.5%`** / `0` | **揭破 `no_fog` 悖论**：无雾取消周期性 `120` 拍嗅觉熄灭/复燃瞬变 `Δh_t`，`actPos` 腰斩（`21.5%→10.5%`）、发放跌 `6.3×`、`S0/S1` 几近停游；唯 `S2` 凭频繁换季瞬变重启游回 `+0.0278`！（`m1280 no_fog` 同理跌至 `+0.01321`、`S2=+0.0292`） |

### 8.3 Top-4 扩展加试（`jelly` Top-2 + `fish` Top-2）

| 排名 | 实验臂 (`arm`) | `N = 384 / 768 / 1152` 扩脑 | 跨机身迁移 (`source → target`) | `2×` 延寿 (`T = 14,400`, 前半 → 后半) | `25%` 中层损伤 (`J_life / 保持率`) |
|---:|---|---:|---|---:|---:|
| **1** | **`v5_fish_lif_rewire`** | `+0.0416 /` **`+0.0545`** `/ +0.0369` | `fish → jelly`: `-0.0032` | **`+0.0510`** (`+0.0571 → +0.0450`, `patches=56.02`) | **`+0.0569`** (**`104.3%`**, $p = 0.276$) |
| 2 | `v5_jelly_postanh_rewire` | `+0.0003 / +0.0001 / -0.0003` | `jelly → fish`: `+0.0000` | `-0.0003` (`-0.0006 → +0.0000`) | `+0.0010` (`p=0.013`) |
| 3 | `v5_jelly_postanh_static` | `+0.0009 / -0.0001 / +0.0001` | `jelly → fish`: `-0.0000` | `-0.0000` (`-0.0000 → -0.0000`) | `+0.0001` (`p=0.407`) |
| 4 | `v5_fish_bitanh_rewire` | `-0.0008 / -0.0002 / -0.0016` | `fish → jelly`: `+0.0004` | `-0.0010` (`+0.0001 → -0.0022`, `patches=50.15`) | `-0.0010` (`p=0.751`) |

---

## 9. 内生广播解码、`4-GLU` 与成体生命期机理、11/12 失败归因与诚实边界

1. **内生全局广播精准解码：`g0 / g1` 自发演化为“负价毒物警报 + 奖赏预测调制器”**
   - 对 `#1 v5_fish_lif_rewire` 执行 `compute_v5_broadcast_audit` 时滞互相关（`_lagged_xcorr` 计算 $\text{corr}(x[t], y[t + \text{lag}])$，负 `lag` 代表广播信号滞后于环境信号 `|lag|` 拍）：
     - **`g0`（`mean = +0.1000, std = 0.1946`，慢报警通道）**：与物理净收益 **`g0_vs_r_env`** 呈强负相关（`lag0 = -0.3163`，峰值 **`-0.4017 @ lag = -5`**）；直接追踪上一拍中毒事件 **`g0_vs_poison_prev`** 达 **`+0.3938`**（峰值 **`+0.4078 @ lag = -5`**），遇食则抑制（`g0_vs_food_prev`: `lag0 = -0.1604`, 峰值 `-0.2451 @ lag = -5`）；
     - **`g1`（`mean = +0.0947, std = 0.2344`，2 拍快报警通道）**：**`g1_vs_r_env`** `lag0 = -0.3033`，峰值提前收窄至 **`-0.3174 @ lag = -2`**；`g1_vs_poison_prev` `lag0 = +0.3334`（峰值 `+0.3406 @ lag = +10`）；
     - **`g0/g1_vs_u_season = 0.0000`**：彻底证实模型未通过全局广播转发 `Zone 3` 外部季节信号（与 `omit_ctx` 零下跌 `Δ=-0.0002` 一致）。
   - 反观其余 `11` 臂，诸如 `fish_postanh_rewire` 广播标准差彻底塌为零（`g_std = (0.000, 0.000)`）、`fish_bitanh_rewire` 接近归零（`g_std = (0.001, 0.001)`），全局信用链直接断路。
2. **`4-GLU` 门控分化、成体 `12` 段 `(e, w)` 持续再适配与严格有界健康度**：
   - **全寿命零权爆且保持 ~78% 沉默棘**：`#1` 在 `7,200` 拍全寿命内严格守住定理 2（$|e_{\text{mid}}|_{\max} \le 1.00,\; w_{\text{mid, max}} \equiv 1.000$），活跃非零功能边 `active_pos` 稳定维持在 **`18.4%–23.9%`**（~`78%` 槽位以 $w=0$ 沉默备用棘存在）；
   - **跨季真实重启改权（非后期冻结）**：`#1` 在 `seg 0` 建图（`dw = 0.8180, score = +0.0832`）并在 `seg 1`（`dw = 0.0015, score = +0.1168`）短暂稳定；**每次换季立刻重启重塑**——`seg 4 [2400..3000]` `S0→S1` 翻季时 `dw = 0.2147, de = 1.1208`（`score = +0.0901`），`seg 8 [4800..5400]` `S1→S2` 再翻季时 `dw = 0.2068, de = 0.8803`，末段 `dw_ratio = 0.213`；
   - **演化收敛分流（对称去中性化验证）**：`#1` 活跃的 **`Exc 105D` (`Block 4`)** 稳健收敛至 `||4-GLU_Exc|| = 7.63`（种群标准差 `B4_std = 0.124`），`f_e = f_W = 1.00`（靠强保持基座 `b_fe = b_fW = +15.0`）、`i_e med = 0.87`、`i_W med = 0.35`（双门真正解耦工作！），进化仍在压低 `gamma_d`（`1.19 → 0.0011, ρ=-0.84`）并推高 `film_norm`（`ρ=+0.78`），种群均值从 `gen 640 (+0.0295) → gen 1280 (+0.0353) → gen 2560 (+0.0512)` 持续爬坡（`elite dEl=+0.0162, ρ=+0.68`），远未封顶；而因灭绝未表达的 `Inhib 105D` (`Block 5`) 漂移至 `101.2`（`B5_std = 2.060`），经接口对称过滤中性维后不误报为伪平台；
   - **其余 `11` 臂**：除 `#1` 外所有 `11` 臂均因 `B4_std = 1.48–3.07`、`B5_std = 1.73–3.20` 伴随连续检查点负余弦震荡（`cos = -0.19 .. -0.71`）而深陷 `412D` 高维无效游荡。
3. **为什么 `11/12` 臂滞留零线（含 `Jelly 0/6` 全失灵）——两类失败形态剖析**：
   - **形态 A（早衰冻结躺平免罚，`6` 臂）**：包括全部 `Jelly postanh/lif`（`#2/#3/#7/#9`，`speed = 0.0001..0.0003, patches = 0.75..1.07`）与 `fish_{postanh,bitanh}_static`。在 V5 撤除 `r_env` 与感官负权后，`gen = 0` 随机出生个体几乎都在盲游误食毒物/扣肌肉耗能（`gen0 center = -0.0375`），而完全不动恰好拿 **`0.0000`**；配合高维度（`412D`）与保守正偏置初态，演化优先收敛到“关死肌肉/冻结改权拿 `0` 分”，形成极深的零能耗躺平局部陷阱；
   - **形态 B（盲目高活跃乱吃 + 全局广播失效，`5` 臂 `healthy` 但 `selectivity ≈ 0`）**：包括 `jelly_bitanh_{rewire,static}`（`fire = 82.4%–89.9%`, `patches = 17.3–19.3`, `ortho = 0.88–1.05×`, `sel ≈ 0`）、`fish_bitanh_rewire`（`patches = 23.6, actPos = 97.0%, rewire = 186.8k`, 但 `g_std = (0.001, 0.001)`）、`fish_postanh_rewire`（`rewire = 3.75M, g_std = (0, 0)`）与 `fish_lif_static`。游鱼之所以独出 `#1`，正是因为**`r_mouth = 0.14` 物理梯度 + `LIF` 极低功耗慢起搏 + `m1280 rewire` 结构探索** 协同跨过了初始零分布陷阱，让游鱼比水母率先发现“遇毒逃离 + 遇食刹车”的正回报斜坡；而 `Jelly` 无正初探先验且 `BiTanh` 高耗能噪声过大、`PosTanh` 无负输入且停摆，全员未在 `192` 种群下撞穿冷启动门槛。
4. **V5 四项诚实局限与 V6 破局启示**：
   - **高维冷启动门槛过陡（`1/12` 破局）**：`412D` 同时寻找 2 套 `105D 4-GLU` + 4 核团 + `f_wire` + `g_0, g_1` 信用链路，导致绝大多数 `init_best_dyn_dev` 在 `+0.0029..+0.0180` 间即跌回 `0.0000` 静止局部最优；
   - **`#1` 再次发生 `Exc 100% / Inhib 0%` 单型退化**：虽然感官边严格非负并拆出独立 `4-GLU`，但一旦早期某个偶发纯 `Exc` 方案先破零线，整群 `Inhib` 基因随即退出表达（`node_frac=[1.0, 0.0]`）；
   - **`G=4` 核团配额塌缩至单核（`nuc 2 = 551/552`, `film_inter_nuc_std = 0.00083`）**：`nuc_sigma` 无约束收缩、`softmax` 胜者通吃导致单核吞并全脑、`m_semi` 在末代被 `f_wire` 吸收归零（需在未来考察配额保底或互斥排斥以保住跨区真实分工）；
   - **`omit_ctx` 零依赖与 `no_fog` 节律过拟合**：未用上 `Zone 3` 提示（`Rev240 = +0.0229` 仍低于 V4 `+0.0769`），且过度依赖浓雾 `120` 拍周期闪烁作神经唤醒起搏器。

---

## 10. 完整复现与 `V0–V5` 看板重建命令

```powershell
# 1. 运行 V5 全部离线 CPU 单元测试（含 412D / 固定解剖 / 鱼嘴前移 / 原味内感受 / w in [0,1] 胞体 s_W / 4-GLU + u_rew / 13 项消融与看板）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo/tests/test_brain_v5.py experiments/evo/tests/test_evo_dashboard.py

# 2. 本地 RTX 4060 Ti Stage 0 五门禁预检与 AutoDL 打包
.\.venv\Scripts\python.exe -uB -m experiments.evo preflight --preset v5
.\.venv\Scripts\python.exe -uB -m experiments.evo pack --preset v5

# 3. AutoDL RTX 4090 全量运行（云端 Bash）与本地重建榜单
# python3 -uB -m experiments.evo run --preset v5 --gpus auto --runs-dir data/celltype-graph/v5_g4_runs
.\.venv\Scripts\python.exe -uB -m experiments.evo summary --preset v5 --runs-dir data/celltype-graph/v5_g4_runs
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v5
.\.venv\Scripts\python.exe -B -m experiments.evo.dashboard.interface inspect --version v5

# 4. 重建 V0-V5 (82 臂) 通用离线交互曲线看板与统一冻结摘要 JSON
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3,v4,v5 --out docs/evidence/celltype-graph-v5/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v5/celltype_v0_v5_unified_summary.json
```
