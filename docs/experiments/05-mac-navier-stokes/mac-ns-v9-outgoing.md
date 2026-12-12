# 实验 `mac-ns-v9-outgoing`：51D 纯出端局部规则、三情节入口脉冲 (`ep3_a4`)、实数遗传算法与 `gpu-g4` 高速内核

> **实验代号**：`mac-ns-v9-outgoing`（V9，`arm=a/b`，`world=ep3_a4 / mirror_a4 / mirror_s_long`，`optimizer=ga / shade`）  
> **状态**：**已完成代码、CPU 单测（16/16）、RTX 4060 Ti（`sm_89`）与 Colab `gpu-g4`（`sm_120`）全套预检，以及两轮统一 `360` 代 `ep3_a4` 脉冲双臂正式盲测（`meta4i_v2` 与零退火零先验 `meta4i_v3`，`pop=192`、`era=2400`、`T=7200`）并归档至 `data/mac-ns-fluid/v9_{meta,v3}_runs/`（`2026-12-12`）**。

## 1. 研究动机与从 V8 到 V9 的减法设计

在 [V8 三臂局部信用实验](mac-ns-v8-local-credit.md) 中，撤除前向流场点乘并叠加运动壁对比信号打破了 V7 停学僵局，但也暴露出三项结构性冗余与观测缺口：
1. **运动端隐性特权读出**：V8 在 4 个运动口之上叠加 `Softmax + Gumbel + sorted_sum4` 与策略残差梯度，使 `Arm C s3` 能绕开中层神经-流场局部塑形直接靠高维储备池拿高分；
2. **权值方向与三维流速的错配**：V7/V8 将权重按**接收端入边**存储（$W_{j \leftarrow i}$），而 Navier-Stokes 格点采样的是节点自身的本地流速 $\mathbf{v}_i$。发送者节点 $i$ 按局部几何发射 $K=8$ 条有向出边时，以发送者出端 $W_{i \to k_r}$ 挂接权重并匹配该发送节点自身流速 $\mathbf{v}_i$ 与出边单位向量 $\mathbf{u}_{i \to k_r}$，才构成严格的纯本地出端偶联；
3. **无护栏退简对照**：撤除 V8 引入的 `Softmax/Gumbel/RMS/Oja`、`D <= 64` 截断与盒式基因组护栏，回到与 [V7-Leaky 多核团](mac-ns-v7-leaky-multinuclei.md) 同构的 **51D 无界纯 FP32 基底**，仅做**双口双符号直读**与 **A/B 运动壁流体单因子对照**。

对应的实现分散于五份受控模块，并受一套 CPU/源码不变量单测回归保护：
- 主控与 PyTorch 参考闭环/消融评测：[mac_ns_v9_outgoing.py](../../../experiments/genomic_agent/mac_ns_v9_outgoing.py)
- `ep3_a4` 三情节脉冲世界与标准实数编码遗传算法：[mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)
- 纯 FP32 无冲突共享内存 NVRTC CUDA 内核引擎：[mac_ns_v9_kernel.py](../../../experiments/genomic_agent/mac_ns_v9_kernel.py)
- Colab `gpu-g4`（RTX PRO 6000 Blackwell `sm_120`, 188 SMs, 95 GB VRAM）专用加速配置：[mac_ns_v9_kernel_g4.py](../../../experiments/genomic_agent/mac_ns_v9_kernel_g4.py)
- Colab `gpu-g4` 打包、并发调度与断点自动备份器：[mac_ns_v9_g4.py](../../../experiments/genomic_agent/mac_ns_v9_g4.py)
- 回归测试套件（Test #12 `test_v9_outgoing_ep3_ga_and_g4_kernel_cpu_invariants`）：[test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py)

---

## 2. 拓扑、纯净前向与双口双符号直读方程

V9 采用纯局域欧氏 $8$-近邻有向**出边图**（`box784_k8_outgoing_2port`），节点划分与三维固定 IO 坐标为：
- 总源节点 $N_{\text{src}} = 786$：前 $P = 16$ 为感官端口（固定于 `x = 0` 入口壁），中间 $N_{\text{mid}} = 768$ 为可演化多核团组织神经元（坐标位于 $(0, 1)^3$ 盒内），末端 $A_{\text{ports}} = 2$ 为对称运动输出端口（固定于 `x = 1` 出口壁，避免传统 `4` 端口在 $16^3$ P2G 网格上的单元碰撞）：

$$
\mathbf{p}_{\text{mot}, 0} = (1.0,\, 0.25,\, 0.50), \qquad \mathbf{p}_{\text{mot}, 1} = (1.0,\, 0.75,\, 0.50)
$$

- 发送节点集合为 $\mathcal{S} = \{0, \dots, N_{\text{send}} - 1\}$（$N_{\text{send}} = P + N_{\text{mid}} = 784$），接收组织集合为 $\mathcal{T} = \{P, \dots, N_{\text{src}} - 1\}$（共 $N_{\text{tis}} = N_{\text{mid}} + A_{\text{ports}} = 770$ 个接收节点）。每个发送者 $i \in \mathcal{S}$ 向空间欧氏最近邻搜索得 $K = 8$ 条有向出边 $i \to k_r(i)$（目标索引 $k_r(i) \in \{0, \dots, 769\}$ 对应全局节点 $P + k_r(i)$，严格屏蔽自环与感官直连运动的 `S->M` 捷径），单位方向向量记为 $\mathbf{u}_{i \to k_r} \in \mathbb{R}^3$。

在每个发育时间步的 $D$ 个微步循环内，神经前向传播**彻底零流场干涉**（无前向点乘阻尼、无偏置、精确 IEEE FP32 $\tanh$）：

$$
\mathbf{h}_{\text{send}} = \begin{bmatrix} \mathbf{x}_\tau \\ \mathbf{h}_{0:N_{\text{mid}}} \end{bmatrix} \in \mathbb{R}^{784}, \qquad z_j = \sum_{i=0}^{783} \sum_{r=0}^{7} \mathbb{I}[k_r(i) = j]\, W_{i \to k_r}\, h_{\text{send}, i}, \quad j \in \{0, \dots, 769\}
$$

$$
u_j^+ = (1 - \lambda_{u,j})\, u_j + z_j, \qquad h_j^+ = \tanh(a_{\text{act}, j}\, u_j^+)
$$

在每个试次末尾微步（$\tau = D - 1$），直接读取两运动输出端口末态激活 $(h_{\text{mot},0}, h_{\text{mot},1}) = (h^+_{768}, h^+_{769})$ 进行无包装双符号象限解码（任一口为 `0.0` 或非有限值即判作无效哑火 `act = -1`）：

$$
\text{valid} = \text{isfinite}(h_{\text{mot},0}) \land \text{isfinite}(h_{\text{mot},1}) \land (h_{\text{mot},0} \ne 0) \land (h_{\text{mot},1} \ne 0)
$$

$$
a = \begin{cases} 2\,\mathbb{I}[h_{\text{mot},0} > 0] + \mathbb{I}[h_{\text{mot},1} > 0] \in \{0, 1, 2, 3\}, & \text{if } \text{valid} = \text{True} \\ -1 \text{ (dead misfire)}, & \text{if } \text{valid} = \text{False} \end{cases}
$$

---

## 3. 三维可压缩/不可压投影流场、出端顺流可塑性与 A/B 单因子对照

16×16×16 周期/封闭盒 Chorin 投影 Navier-Stokes 求解器与 [V6/V7 规范](mac-ns-v6-grid16-mirror-a-audit.md) 完全一致（纯 FP32 `allow_tf32 = False`）。中层神经元（$i \in [P, N_{\text{send}})$）沿其 $8$ 条出边向周围格点施加归一化局部神经力：

$$
\mathbf{J}_i = \sum_{r=0}^{7} \bigl(W_{i \to k_r}\, h_i\bigr)\, \mathbf{u}_{i \to k_r}, \qquad \mathbf{f}_i = \begin{cases} c_{f, i}\, |h_i| \, \dfrac{\mathbf{J}_i}{\|\mathbf{J}_i\|_2 + 10^{-8}}, & h_i \ne 0 \land c_{f,i} \ne 0 \land \|\mathbf{J}_i\|_2 > 0 \\ \mathbf{0}, & \text{otherwise} \end{cases}
$$

感官入口墙（`ix=0`）固定按正/负活动加权通量（使用 $c_{\text{io},s^+}, c_{\text{io},s^-}$）；**运动输出出口墙（`ix=15`）构成 V9 唯一变量对照（Arms A vs B）**：

$$
q_{\text{io}, m} = \begin{cases} c_{\text{io}, m}\, h_{\text{mot}, m} \quad (\text{每微步实时注入}), & \textbf{Arm A } (\texttt{out\_flow=act}) \\ c_{\text{io}, m}\, \delta\, h_{\text{mot}, m} \quad (\text{仅试次提交且 } \delta \ne 0 \text{ 时注入}), & \textbf{Arm B } (\texttt{out\_flow=rpe}) \end{cases}
$$

每个微步同步积累发送-接收出边资格迹；在试次提交时刻根据环境奖惩 $r$ 更新滑动基线 $\bar{r}^+ = (1-\lambda_r)\bar{r} + \lambda_r r$ 并计算 $\delta = r - \bar{r}$。当且仅当 $\delta \ne 0$ 时，先通过节点本地速度矢量 $\mathbf{v}_i$ 与出边向量 $\mathbf{u}_{i \to k_r}$ 计算**顺流局部解冻门控** $g_{\text{flow}}$，再同步决定该出边的学习与遗忘：

$$
e^+_{i \to k_r} = (1 - \lambda_{e,i})\, e_{i \to k_r} + \lambda_{e,i}\, h^+_{P+k_r}\, h_{\text{send}, i}
$$

$$
\hat{\mathbf{v}}_i = \frac{\mathbf{v}_i}{\sqrt{\|\mathbf{v}_i\|_2^2 + 1}}, \qquad g_{\text{flow}, i \to k_r} = \max\bigl(0,\, \hat{\mathbf{v}}_i \cdot \mathbf{u}_{i \to k_r}\bigr)
$$

$$
W^+_{i \to k_r} = \bigl(1 - \lambda_{w,i}\, g_{\text{flow}, i \to k_r}\bigr)\, W_{i \to k_r} + \bigl(\eta_{w,i}\, \delta \, g_{\text{flow}, i \to k_r}\bigr)\, e_{i \to k_r}
$$

静止或逆流突触（$g_{\text{flow}} = 0$）的衰减因子与学习项同时为零，从而保持长时记忆原地冻结，而三维流场仅负责冲刷、打开或改道特定的局部出边学习通道。

---

## 4. 51D 无护栏多核团基因解码表

V9 严格复刻 V7-Leaky 多核团 `51D` 基因编码（`V9_BLOCKS = ((0,5), (5,11), (11,15), (15,27), (27,39), (39,51))`），**取消一切 `D <= 64` 人工封顶与盒式边界钳位**（仅防止 `exp(raw)` 溢出至 `inf` 对 `d_ticks` 做 `1e6` 的 FP32 安全防崩溃限制）。空间场插值系数由背景节点与 3 个 3D 高斯核团归一化混合给出，中层 `bg7` 由索引 `V7_MN_BG7_IDX = (1, 2, 3, 4, 11, 12, 14)` 提供：

$$
\pi_{n, g} = \frac{w_{n,g}}{1 + \sum_{k=1}^{3} w_{n,k}}, \qquad w_{n,k} = w_{\text{mix},k} \exp\!\left(-\frac{\|\mathbf{p}_n - \boldsymbol{\mu}_k\|_2^2}{2\,\max(\sigma_k^2, 10^{-24})}\right), \qquad \text{raw7}_n = \text{bg7} + \sum_{k=1}^3 \pi_{n,k}\, (\text{nuc7}_k - \text{bg7})
$$

| 维度索引 | 遗传块 | 解码公式（纯自然无界域） | 物理意义 | 初始化均值 $x_0$ | 初始标准差 $s_0$ |
|---|---|---|---|---|---|
| `0` | 块0 `[0:5]` | $D = \max(1, \text{round}(\exp(g_0)))$ | 单试次微步展开深（`pre-eval` 仅要求 $\le \text{max\_d\_ticks}$） | `2.99573` ($D \approx 20$) | `0.45` |
| `1` | 块0 / `bg7[0]` | $\sigma_{w0} = \exp(\text{raw7}_0)$ | 初始出边权重高斯标准差（基底均值） | `-1.38629` (`0.25`) | `0.45` |
| `2` | 块0 / `bg7[1]` | $a_{\text{act}} = \exp(\text{raw7}_1)$ | 双极 $\tanh$ 激活增益系数 | `0.0` (`1.0`) | `0.45` |
| `3` | 块0 / `bg7[2]` | $c_f = \text{raw7}_2$ | 中层神经反作用流力强度 | `8.0` | `4.0` |
| `4` | 块0 / `bg7[3]` | $\lambda_u = \text{sigmoid}(\text{raw7}_3)$ | 膜电位逐微步泄露系数 | `-1.09861` (`0.25`) | `0.45` |
| `5` | 块1 `[5:11]` | $\Delta t_{\text{ns}} = \exp(g_5)$ | Navier-Stokes 平流/黏性积分步长 | `-2.99573` (`0.05`) | `0.45` |
| `6` | 块1 | $\mu_{\text{visc}} = \exp(g_6)$ | 流体分子运动黏度系数 | `-5.29832` (`0.005`) | `0.45` |
| `7` | 块1 | $\nu = \exp(g_7)$ | 速度阻尼耗散项 | `0.40547` (`1.5`) | `0.45` |
| `8` | 块1 | $c_{\text{io},s^+} = g_8$ | 感官入口壁正通量权重 | `25.0` | `12.0` |
| `9` | 块1 | $c_{\text{io},s^-} = g_9$ | 感官入口壁负通量权重 | `-12.0` | `8.0` |
| `10` | 块1 | $c_{\text{io},m} = g_{10}$ | 运动出口壁（Arm A 激活 / Arm B RPE）通量权重 | `-6.0` | `4.0` |
| `11` | 块2 `[11:15]` / `bg7[4]` | $\eta_w = \exp(\text{raw7}_4)$ | 出边三因子可塑性学习率 | `-2.99573` (`0.05`) | `0.45` |
| `12` | 块2 / `bg7[5]` | $\lambda_{e,\text{tick}} = \text{sigmoid}(\text{raw7}_5),\ \lambda_e = \lambda_{e,\text{tick}}/D$ | 按展开深 $D$ 缩放的资格迹逐微步更新率 | `-1.38629` (`0.25`) | `0.45` |
| `13` | 块2 | $\lambda_r = \text{sigmoid}(g_{13})$ | 奖惩滑动基线 $\bar{r}$ 追踪率 | `-2.75154` (`0.06`) | `0.45` |
| `14` | 块2 / `bg7[6]` | $\lambda_w = \text{sigmoid}(\text{raw7}_6)$ | 顺流出边权重衰减率 | `-5.29330` (`0.005`) | `0.45` |
| `15..17` | 块3 `nuc0` `[15:27]` | $\boldsymbol{\mu}_0 = \text{sigmoid}(g_{15:18})$ | 核团 0 中心 3D 坐标（初始方差由 GA/CMA 置为 `1.1`） | `[0.0, 0.0, 0.0]` | `0.0` (GA=`1.1`) |
| `18` | 块3 | $\sigma_0 = \exp(g_{18})$ | 核团 0 空间高斯半径 | `-1.71480` (`0.18`) | `0.45` |
| `19` | 块3 | $w_{\text{mix},0} = \exp(g_{19})$ | 核团 0 混合比重 | `0.0` (`1.0`) | `0.45` |
| `20..26` | 块3 | $\text{nuc7}_0 = g_{20:27}$ | 核团 0 对 `bg7` 7 个神经/可塑参数的局部目标值 | `[-1.386, 0, 8, -1.099, -2.996, -1.386, -5.293]` | `[0.45, 0.45, 4.0, 0.45, 0.45, 0.45, 0.45]` |
| `27..38` | 块4 `nuc1` `[27:39]` | 同核团 0 (`12D`) | 核团 1 位置、半径、混合权重与 `nuc7_1` | 同上 | 同上 |
| `39..50` | 块5 `nuc2` `[39:51]` | 同核团 0 (`12D`) | 核团 2 位置、半径、混合权重与 `nuc7_2` | 同上 | 同上 |

---

## 5. 三情节入口脉冲世界 (`ep3_a4`) 与真实实数遗传算法 (`--optimizer ga`)

### 5.1 `ep3_a4` 任务协议

为取代“无提示三时代骤变导致人工也无法零试错辨别规则”的旧设计，V9 主推荐环境为 [`ThreeEpisodePulseJoint4World`](../../../experiments/genomic_agent/mac_ns_v9_ga.py)：
1. **严格零冲突三规则**：每个世界从偶置换池抽取基础 4 类置换 $r_0$，再以 $S_4$ 中的 Klein 四元群无不动点非恒等元 `KLEIN4_NONID = ((1,0,3,2), (2,3,0,1), (3,2,1,0))` 随机无放回抽取两元生成 $r_1, r_2$，保证同一输入类别 $c \in \{0..3\}$ 在三情节下的目标动作两两互异；
2. **1-tick 入口上下文脉冲（`PHASE_CTX = 4`）**：每个试次以 **1 拍** `PHASE_CTX` 开场，仅在该拍于逻辑端口 `(6,7)`, `(8,9)`, `(10,11)` 上注入 $\pm 1.0$ 差分上下文信号指示 $e \in \{0,1,2\}$（随后在 `PHASE_CUE1 / DIST / CUE2 / READY` 全部清零并叠加 `port_perm` 随机置换和 `0.02` 高斯底噪）；
3. **60% 短块练习 + 40% 混合考场**：前 60%（默认 `split_tick = 2160`）以 `20..40` 试次短块在 3 情节间无相邻重复轮换，**不计入适应度总分**（`build_v9_score_mask("ep3_a4")` 为 `0`）；后 40%（`2160..3600`）转为**逐试次独立均匀随机抽取情节**，考核跨情节切换工作记忆保留与上下文瞬时检索能力，新增 6 项诊断指标 `EP3_METRICS`（`mix_exam_acc`, `ep0/1/2_mix_acc`, `mix_exam_min_ep_acc`, `ep_switch_acc`）。

### 5.2 标准实数编码遗传算法 (`train_v9_ga`)

针对 G4 上发现的 `SHADE` 差分发散与旧淘汰制锁死问题（详见 §7），V9 默认优化器改为标准实数遗传算法：
1. **无单代幸运锁死的同场重测机制**：群规模 $P = 96$，每代繁育 $96$ 名子代并与全部 $96$ 名在世父代（含精英）共同在当轮动态 `dev` 种子流重测（总计 $192$ 并发评估，与 `SHADE` 预算 1:1 等价）；父代按指数移动平均更新排名分 $\text{ema}^+ = 0.65\,\text{ema} + 0.35\,S,\ \text{rank\_sc} = 0.5\,\text{ema}^+ + 0.5\,S$；
2. **功能块 + 有界 `BLX-0.25` 杂交（`ga_crossover`, `p_cross = 0.85`）**：概率 `k=3` 锦标赛（排名概率 `0.85 / 0.10 / 0.05`）抽取两亲后，遍历 `6` 个功能遗传块，以 `50%` 概率整块继承保留块内协适应参数、以 `50%` 概率在块内逐基因执行有界插值-外拓采样：

$$
c_i = \min(p_{1,i}, p_{2,i}) + u_i \, |p_{1,i} - p_{2,i}|, \qquad u_i \sim \mathcal{U}(-0.25,\ 1.25)
$$

   完全消除了 DE/SHADE 无界差分放大 $(x_{r1} - x_{r2})$ 造成的坐标指数漂移，同时保持纯无盒界基因自由演化；
3. **无钳位多尺度高斯变异（`ga_mutate`, `p_mut_gene = 0.15`）**：退火步长因子 $\kappa(g) = \max(0.25,\, 1 - 0.65\,g/G)$，被选中基因（至少 1 个）以 `80%` 概率施加 `0.35 κ(g) s₀` 精细扰动、以 `20%` 概率施加 `1.0 κ(g) s₀` 跨盆地跳跃；
4. **三层生存筛选（`ga_select_survivors`）**：去重（$L_2 > 10^{-4}$）并剔除死核个体（$S \le -10^5$）后，保留前 **12.5% 硬精英保护**（`12` 席）+ 约 **75% 概率 `k=3` 锦标赛筛选**（`72` 席，持续清除底层 `D=1` 僵尸）+ 约 **12.5% 玻尔兹曼退火接受部分劣解**（`12` 席）：

$$
T(g) = 0.05 + 0.15 \left(1 - \frac{g}{G}\right), \qquad p_{\text{acc}}(j) = \exp\!\left(\frac{\min(0,\, \text{rank\_sc}_j - S_{\text{ref}})}{T(g)}\right)
$$

   允许轻微次优个体的跨块探索结构穿越局部适应度谷地，同时使彻底丧失学习能力的极端劣解在低温后期以指数概率近零被筛除。

5. **向零退火、零分数先验四岛 GA（`meta4i_v3`）与纯教科书 GA（`run_textbook_ga`）收口（`2026-12-11`–`12`）**：  
   在后续审计 `meta4i_v2` 360 代轨迹时，定位出“玻尔兹曼模拟退火强塞劣解 + 绝对分数阈值开关破坏仿射不变性”两项杂质，因此在 [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py) 中同步落地纯 5 步教科书 GA（`run_textbook_ga`）与彻底干净的四岛升级版 **`run_meta4i_v3`**（`ga_select_island_survivors_v3` / `ga_de_step_v3`）：
   - **彻底移除模拟退火温度 $T(g)$ 与任何绝对分数先验阈值**：全部排序、迁徙与选代对任意正仿射变换 $f \mapsto a f + b\ (a>0)$ 严格不变（离线单测以 $1000 f + 500$ 验证最大轨迹偏差 $< 10^{-5}$）；
   - **四层纯净生存选择**：① `12.5%` 验证精英（`age >= 1` 按 `ema` 排序）；② `8.3%` 准入新人（`age == 0` 且当轮得分 $\ge$ 池中位数）；③ `~66.7%` 概率 `k=3` 锦标赛（`75%/20%/5%`）；④ **`12.5%` 上半区最远点多样性（Top-Half Farthest-Point Diversity）**——仅在剩余候选的上半区中按尺度归一化 $L_2$ 距离贪心选出基因型最远个体，以零温度、零劣解污染方式维系多峰探索。

---

## 6. `gpu-g4` 硬件高速内核优化与算力对比

[mac_ns_v9_kernel.py](../../../experiments/genomic_agent/mac_ns_v9_kernel.py) 与 [mac_ns_v9_kernel_g4.py](../../../experiments/genomic_agent/mac_ns_v9_kernel_g4.py) 面向 Colab `gpu-g4`（RTX PRO 6000 Blackwell `sm_120`, 188 SMs, 95 GB VRAM, 128 MB L2）实施五项数值严格等价优化（全部保 `0B` spill）：
1. **`REG_MID_OUT` 全中层寄存器常驻（`bt=384`）**：`768` 名中层发送者（每线程负责 2 神经元 × 8 出边）的所有权重 `W_out`、资格迹 `e_out`、目标索引、方向向量与膜电位完全常驻线程寄存器，感官 16 节点出边驻留 SMEM，彻底消除微步循环内对全局 `W_out` / `e_out` 的重复读写；
2. **`d_inv_lap_4096[4096]` 全局 L1 逆拉普拉斯查表 + 蝶形 16 点 DCT/DST**：在 SMEM 内原地执行无分支 16 点基-2 蝶形正交变换并只传输 `ix = 0, 15` 双边切片；
3. **`__match_any_sync` Warp 聚合 P2G + `float4` 清零**： advection 后复用失效速度 SMEM 空间执行片上粒子网格归并（重复阈值 `4`），完全消除全局 `g_fc` 与 CSR 辅助数组；
4. **`PAD_Y = 17` / XOR 错位零 Bank 冲突 SMEM** 与 **惰性 G2P 采样**（非诊断模式下中间微步完全跳过 G2P 速度插值，仅在提交且 $\delta \ne 0$ 与退出核函数时计算一次）；
5. **无头整段单次持续发射与自适应大评估批**：`suggest_g4_chunk_trials == total_ticks`（Linux 无 WDDM TDR 截断，全 `3600` 拍单次发射保持寄存器全周期常驻），`suggest_g4_max_eval_b == 1536`（契合 188 SMs / 95 GB 显存），并由 [mac_ns_v9_g4.py](../../../experiments/genomic_agent/mac_ns_v9_g4.py) 提供 `--backup-dir auto` 自动增量备份。

| 平台与版本配置 | 编译格型 (`bt / reg_mid / spill / blks/SM`) | 1 代 benchmark 耗时 | 实测训练每代耗时 | 来源说明 |
|---|---|---|---|---|
| **G4 首轮未深度优化基线** (`sm_120`) | `bt=384` | — | `29.39 s/gen` | 历史实测纪录 |
| **G4 `fast_tanh` PTX/寄存器膨胀次轮回退** | — | — | `36.65 s/gen` | 保留纯 IEEE `tanhf(x)` 后废弃 |
| **G4 当前高速内核 (`V9_A & V9_B`, Round-3)** | `bt=384, reg_mid=1, regs=86..168, spill=0B, blks/SM=1` | **`10.39–10.46 s/gen`** (`D=16: 29.28 us/step`) | **`22.03 s/gen`**（实跑第 8 代） | 较首轮 **`-25.0%`**，较次轮 **`-39.9%`** |
| **本机 RTX 4060 Ti (`sm_89`, WDDM 分块)** | `bt=512, reg_mid=0, regs=56..120, spill=0B, blks/SM=1` | — | **`26.01–28.26 s/gen`**（`n_pop=48`, 96 并发） | 本次 `ep3_a4 + GA` 6 代冒烟实测 |

---

## 7. 诚实实验审计、优化器更迭记录与本机验证结果

### 7.1 历史 G4 `mirror_a4 + SHADE` 失败教训与优化器演化
1. **旧版 `SHADE`（22 代实跑观测与故障定因）**：V9 初版在 `gpu-g4` 上于无情节提示 `mirror_a4` 运行 `SHADE` 至第 16–22/160 代时发生两项严重退化：一方面群体坐标最大绝对值发散至 **`pmax = 4423`**，另一方面 `D=1, lu=0, let=0` 僵死僵尸靠动态 `dev` 单代随机波动夺取 `-0.19` 精英席位。根因定位为三条：① 无重测的 `1v1` 单代替代筛选使单代运气高分永久滞留；② `SHADE` 差分步 $(x_{r1} - x_{r2})$ 配合无钳位空间出现指数级坐标放大；③ 基于表型 sigmoid 距离的分种兼容门在坐标绝对值饱和至极限后失效；且该次 Colab VM 在 WebSocket 断开约 40 分钟后被回收（未挂载持久化备份）。
2. **`CMA-ES` 过渡方案的剔除**：随后短时实现了全协方差 `CMA-ES`（`mac_ns_v9_ep3_cmaes.py`）并引入 `ep3_a4`；但因单峰高斯均值叠加缺少真实双亲基因块杂交、多模态探索与劣解保留能力，按审阅意见**彻底移除 `mac_ns_v9_ep3_cmaes.py`**，正式确立本文档 §5.2 的**标准实数编码遗传算法（`mac_ns_v9_ga.py`）**。

### 7.2 本次全流程本机实测验收（CPU 单测 + RTX 4060 Ti GPU 预检 + 6 代 GA 冒烟与 20 世界评测）

1. **CPU 离线单元测试**：`pytest` 执行 [test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py) 全套 **12 项测试全部通过（12 passed in 23.53s）**；其中新增的第 12 项验证 `mac_ns_v9_kernel_g4` 配置与关键内核优化标记、`ep3_a4` Klein-4 互斥与 `PHASE_CTX` 脉冲突出隔离、`compute_outgoing_graph_stats` 零不可达边与 2-port 双符号解码、`BLX-0.25` 有界杂交、无钳位高斯变异以及三层选择+玻尔兹曼温度单调退火。
2. **RTX 4060 Ti (`sm_89`) 三组完整预检全过**：
   - `V9_A (ep3_a4)`: 6 内核 `bt=512, regs=64..120, 0B spill`，`ep3_a4` 不变量 PASS，`long40` NVRTC vs PyTorch 逐拍最大误差 `h = 5.54e-6, u = 6.65e-6, w = 8.94e-8, vel = 9.16e-7`，`dual_perm PASS`，`zero_dark_self_ignition = 0.0e+00`，`zero_all_forcing_null max|v|=0, dW=0`，`live 16^3 box curl = 2.6465`；
   - `V9_B (ep3_a4)`: 6 内核 `bt=512, regs=56..120, 0B spill`，`long40` 逐拍最大误差 `h = 4.54e-6, w = 1.19e-7`，全部拓扑、对称置换与因果零点 PASS，`live 16^3 box curl = 2.6504`；
   - `V9_A (mirror_a4)`: 6 内核 `0B spill`，`long40 h = 2.34e-5`，全部拓扑、`dual_perm` 与控制检查 PASS。
3. **6 代 `ep3_a4 + GA` 冒烟、断点续跑与 20 世界盲测**：
   - **收敛与有界稳定性**：`pop=48+48=96` 实跑 6 代（`26.01–28.26 s/gen`）中，**`96/96` 全个体每代均保持 100% 有限存活**；排名 1 精英分自 `-0.4552` 持续抬升至 **`-0.4156`**，存活种群均值自 `-0.4934` 稳步升至 **`-0.4859`**；关键突破在于整个过程未加任何基因框钳位却将 **`pmax` 稳定在 `45.2..57.7`**（彻底根治 `pmax = 4423`），且 **`unique_d` 维持在 `14..21` 种有效时间步深**（第 6 代代表精英 `D = 21`, `lu = 0.241`, `let = 0.204`），无一例掉入 `D = 1` 假死陷阱；温度按预期从 `T = 0.175` 退火至 `0.050`，每代稳定通过玻尔兹曼机制接受 `bAcc = 6` 名跨盆探索者；
   - **断点续跑与打包验证**：将 `gen=6` 状态回退至 `last_gen=4` 后重启精准打印 `Resumed [v9_a | ga | ep3_a4 s0] from gen 4/6` 并接续跑通第 5–6 代；`mac_ns_v9_g4.py --mode pack` 打包生成 `86` 份 `.py` 文件（`1,019,764 B`，含全部 5 份 `mac_ns_v9_*.py`，零失效 `cmaes` 残留）；
   - **6 代超短冒烟 20 世界 `EVAL` 链路验通**（仅验证推理-消融链路打通，**非收敛性宣称**）：`MIX-1200 = 0.2599`（`ep = 0.247 / 0.267 / 0.265`, `minEp = 0.221`, `sw = 0.260`），`MIX-2400 = 0.2535`，`omitSens = 0.0000`，`curl_rms = 2.685`，结果 JSON 已正确输出全量 `EP3_METRICS` 键与配对消融统计。

### 7.3 Colab `gpu-g4` (`sm_120`) 360 代四岛启发式 GA（`meta4i_v2`）正式全量盲测结果（`2026-12-11`）

在升级为 `meta4i_v2` 四岛全局+局部启发式遗传算法（`n_pop=192 + off=192 = 384`、`era_len=2400` 总 `7,200` 拍、`evo_gens=360`、`seed=0`、纯 FP32、`chunk_trials=7200` 单次发射）后，于 Colab `gpu-g4`（`RTX PRO 6000 Blackwell sm_120`）完整跑通 **`V9_A (out_flow=act)`** 与 **`V9_B (out_flow=rpe)`** 全套预检（6 核全 `bt=384, reg_mid=1, 0B spill`）与 360 代演化 + 20 世界盲测（单臂耗时约 `2.0 h`，均值 `~20 s/gen`）：

| 分支 | 演化 $D$ | `MIX-1200` (`ep0/1/2`) | `MIX-2400` (`sw`) | `no_plast` / `shuf_rew` (`1200`) | `omit_sens` | `frozen` / `omit_ctx` / `omit_cue1` | 诊断结论 |
|---|---:|---|---|---:|---:|---|---|
| **V9_A** (`out_flow=act`, `51D`) | `7` | `0.2409` (`0.238/0.245/0.246`) | **`0.2415`** (`0.2403`) | `0.2375 / 0.2370` | `0.0000` | `+0.0018 / +0.0006 / +0.0001` | 360 代未脱离 `25%` 随机荒漠 |
| **V9_B** (`out_flow=rpe`, `51D`) | `7` | `0.2618` (`0.279/0.252/0.259`) | **`0.2586`** (`0.2614`) | `0.2655 / 0.2655` | `0.0000` | `0.0000 / 0.0000 / 0.0000` | 无真实在线学习（关塑性反而更高） |

- **诚实阴性结论与跨代因果定位**：即便配合 4 岛全局启发式 GA、扩增至 `192` 种群与 `7,200` 拍长寿命跑满 `360` 代，裸 51D 欧氏 8 近邻出端基座（无论出口通量由 `act` 还是 `rpe` 驱动）均无法在 `ep3_a4` 脉冲任务上建立有效在线学习（`V9_A/B` 训练末代 `elite_ema` 仅停在 `-0.408 / -0.416`，流场几乎静止 `curl_rms <= 0.0124`）。
- **与 V10-A 的决定性对照**：在同一 V9_A 物理内核与同一 360 代四岛 GA 条件下，仅引入 `416D` 拼图发育网络（见 [mac-ns-v10a-puzzle-dev.md](mac-ns-v10a-puzzle-dev.md) §7.2），`v10a_ga` 立刻把 `MIX-2400` 从 V9_A 的 `0.2415` 抬升至 **`0.3017`**（`no_plast -5.28%, p=1.3e-5`），而将其发育拓扑退回 V9_A 欧氏连线（`euclid_topo`）又精准跌回 `0.2479`（`-5.38%, p=1.3e-5`），证实 V9 停滞的核心结构瓶颈在于 `51D` 基因信息量匮乏与纯欧氏固定拓扑。

### 7.4 Colab `gpu-g4` (`sm_120`) 360 代零退火零先验四岛 GA（`meta4i_v3`）双臂复验（`2026-12-12`）

切换至彻底无退火、无分数先验的 `meta4i_v3` 四岛 GA 后，在 Colab 双 `gpu-g4` 上以完全相同口径（`n_pop=192`, `era_len=2400`, `evo_gens=360`, `seed=0`, 纯 FP32）重新跑满 `V9_A` 与 `V9_B` 并归档至 `data/mac-ns-fluid/v9_v3_runs/`：

| 分支（`meta4i_v3`） | 演化 $D$ | `MIX-1200` (`ep0/1/2`) | `MIX-2400` (`sw`) | 对比 `v2` (`MIX-2400`) | `no_plast` / `shuf_rew` (`1200`) | `omit_sens` | `frozen` / `omit_ctx` / `omit_cue1` | 诊断结论 |
|---|---:|---|---|---:|---:|---:|---|---|
| **V9_A** (`out_flow=act`, `51D`) | `5` | `0.2560` (`0.269/0.246/0.249`) | **`0.2526`** (`0.2518`) | `+0.0111` | `0.2627 / 0.2667` | `0.0000` | `-0.0008 / -0.0001 / -0.0004` | 仍卡死 `25%` 随机基线，关塑性不降反升 |
| **V9_B** (`out_flow=rpe`, `51D`) | `6` | `0.2584` (`0.267/0.263/0.245`) | **`0.2576`** (`0.2576`) | `-0.0010` | `0.2545 / 0.2545` | `0.0000` | `+0.0000 / +0.0000 / +0.0000` | 全部机制消融严格归零，彻底证伪 |

- **终审定论**：在排除模拟退火与先验阈值干扰后，V9 双臂依旧稳定停留在 `25.3%–25.8%` 且全部因果消融接近 `0`，彻底排除了“优化器写坏导致 V9 停滞”的可能，实锤 `51D` 纯欧氏出端裸核本身缺少有效信用通道。

---

## 8. 精确复现与运行命令

```powershell
# 1. 运行全套 CPU/源码不变量单测（12 项）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py

# 2. 本机 RTX 4060 Ti 预检（Arm A / Arm B @ ep3_a4 与 Arm A @ mirror_a4）
.\.venv\Scripts\python.exe -uB -m experiments.genomic_agent.mac_ns_v9_outgoing --mode preflight --arm a --world ep3_a4 --gpu-profile sm89 --no-bench
.\.venv\Scripts\python.exe -uB -m experiments.genomic_agent.mac_ns_v9_outgoing --mode preflight --arm b --world ep3_a4 --gpu-profile sm89 --no-bench

# 3. 本机 RTX 4060 Ti 6 代 GA 冒烟与 20 世界链路评测
.\.venv\Scripts\python.exe -uB -m experiments.genomic_agent.mac_ns_v9_outgoing --mode train --arm a --world ep3_a4 --optimizer ga --input-mode pulse --gpu-profile sm89 --train-seed 0 --evo-gens 6 --n-pop 48 --max-d-ticks 128 --log-every 2 --runs-dir data\mac-ns-fluid\v9_runs\smoke_ga_ep3
.\.venv\Scripts\python.exe -uB -m experiments.genomic_agent.mac_ns_v9_outgoing --mode eval --arm a --world ep3_a4 --optimizer ga --input-mode pulse --gpu-profile sm89 --eval-reps 2 --eval-seeds 0 --runs-dir data\mac-ns-fluid\v9_runs\smoke_ga_ep3

# 4. 打包并上传 Colab gpu-g4（sm_120）正式并发运行全量 160 代 A/B 对照（默认 --optimizer ga --world ep3_a4 --backup-dir auto）
.\.venv\Scripts\python.exe -uB -m experiments.genomic_agent.mac_ns_v9_g4 --mode pack
# （在 Colab gpu-g4 Linux 环境解包运行）
python3 -uB -m experiments.genomic_agent.mac_ns_v9_g4 --mode run --arms a,b --seeds 0,1,2 --world ep3_a4 --optimizer ga --evo-gens 160 --workers 6
```
