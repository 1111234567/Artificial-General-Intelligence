# Metropolis 核流体无网格前导原型（Stage-1 / 2026-12-04–05）

## 1. 实验定位、研究问题与源码/证据映射

本阶段文档记录位于 [minimal-flow-toy.md](minimal-flow-toy.md) 之后、正式高分辨率无界流场实验 [highres-fluid-3d.md](highres-fluid-3d.md) 之前的 **Stage-1 无网格对称 Metropolis 核流体前导原型**（[kernel_fluid_kernel.py](../../../experiments/genomic_agent/kernel_fluid_kernel.py) 与 [kernel_fluid_probe.py](../../../experiments/genomic_agent/kernel_fluid_probe.py)）。

> **原型定位与证据口径说明**：本原型在 `mirror_b4` 上运行至第 7 颗进化种子（断点保存在本机工作缓存 `data/kernel-fluid-probe/kernel_fluid_7arm_ckpt.pt`）后主动中止，**并未生成冻结 20-world 盲测汇总 JSON 文件**；其停研复盘记录与 7 种子 `dev` 断点分数已正式归档于 [highres-fluid-v1/README.md 附录](../../evidence/highres-fluid-v1/README.md#附录stage-1-前导固定深度原型kernel_fluid_kernelpy--kernel_fluid_probepy)。同时，[kernel_fluid_kernel.py](../../../experiments/genomic_agent/kernel_fluid_kernel.py) 定义的无坐标边界流形原语（`default_sensory_coords`、`default_motor_coords`、`_wrap_diff`、试次相干 PCG Rademacher 噪声 `rademacher_trial_pytorch`）被后续 `highres_fluid_kernel.py` 与 `laminar_fluid_kernel.py` 直接导入复用。

本研究重点探索两个前导问题：
1. **无网格 Metropolis 核流体与多分支因果门控**：在不切分三维欧氏背景网格的条件下，直接在二维/三维流形节点间以对称 Metropolis 高斯权建立守恒流体，并通过散度/涡度/压力梯度 $\nabla_p\rho_i$ 驱动动态膜积分率 $\alpha_i$、边对齐度流动门控 $g_{ij}$（流场归因）以及运动端“阀门回流”漏斗 $(w_M, w_S)$，能否支持自进化跨时代学习？
2. **固定浅步深（$D=8$）与中等分辨率（$N_{\text{mid}}=64$）的演化极限**：对比 `LocalHebb` 与试次相干节点微扰 `CoherentNP`、含流场与关闭流场、以及移除流动归因门控 `NoFlowCredit` 等 7 臂，诊断阻碍纯稀疏无直连空间流场破局的结构瓶颈。

| 资产类型 | 仓库路径 / 校验摘要 | 作用说明 |
|---|---|---|
| **流场内核与参考实现** | [kernel_fluid_kernel.py](../../../experiments/genomic_agent/kernel_fluid_kernel.py) | `2706` 行：含几何原语、Metropolis 核与 `S->M` 禁连采样、`W_CNT` 32-bit 位图稀疏邻域、6 步物理步进 PyTorch/CUDA 等价、`--verify` 门禁，同时是后续内核共享底座 |
| **7 臂探测驱动程序** | [kernel_fluid_probe.py](../../../experiments/genomic_agent/kernel_fluid_probe.py) | `1188` 行：定义 7 个 `KernelFluidArmSpec` 实验臂、18D/17D/8D 基因组编解码、`SCALE_MIDS=(32,48,64,96,128)` 扩容探针、NES+Adam 与 `--preflight`/`--run` 流水线 |
| **禁忌词与几何底座说明** | [highres-fluid-v1/README.md](../../evidence/highres-fluid-v1/README.md) · [graph-parameter-terms.md](../../graph-parameter-terms.md) | 文末附录记录 Stage-1 中断数据（`kernel_fluid_7arm_ckpt.pt` 前 7 种子 `dev` 均值）及向 `highres-fluid-v1` 的架构重构动机 |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 高噪声旋转子空间四分类连续世界（`mirror_b4` 等无提示多 Era 世界）

[kernel_fluid_probe.py](../../../experiments/genomic_agent/kernel_fluid_probe.py) 直接面向标准四分类高噪声旋转子空间世界 `RotatingSubspace4ClassWorld`（`mirror_b4`；以及对比世界 `StructuredRevisitWorld` `mirror_s_long`），完全遵循 [world.py](../../../experiments/genomic_agent/world.py) 与 [benchmark-standard-v1.md](../../benchmark-standard-v1.md) 的严格隔离口径：

1. **端口与奖励几何**：感官输入维数 $P = 16$，动作数 $A = 4$；每个世界种子随机独立生成感官置换 $\pi_S \in S_{16}$ 与动作置换 $\pi_A \in S_4$。命中奖励 `hit_reward = +1.0`，错失惩罚 `miss_penalty = -1.0`，叠加高斯感官白噪声 `noise_std = 0.05`，基线随机猜测命中率为 $0.2500$（期望净回报 `-0.5000`）。
2. **`mirror_b4` 任务难度特征**：全部 16 个端口呈等幅 i.i.d. Rademacher $\pm 1 + \mathcal{N}(0, 0.05^2)$ 分布；每个试次在当前活跃三元组 $(p_a, p_b, p_c)$ 上计算双隐式异或组合分类标签 $\text{cls} = 2\cdot\mathbf{1}_{p_a p_b > 0} + \mathbf{1}_{p_b p_c > 0}$，其余 `13` 个端口均为完全等幅的纯随机干扰项。Era 0 与 Era 2 共用活跃子空间 `S0 = perm[:3]` 与规则 `r0`，Era 1 切换至互不相交的新活跃子空间 `S1 = perm[3:6]` 与错排规则 `r1`，总计 `3` 个连续不断电 Era `r0 -> r1 -> r0`（默认 `1200 + 1200 + 1200 = 3600` 试次）。
3. **固定微步深与无内部重设**：每个外部试次固定展开 `DEFAULT_D_TICKS = 8` 个物理微拍 $\tau \in \{0, \dots, 7\}$；膜电位 $u_i$、流体状态 $(\rho_i, \mathbf{v}_i)$、慢基线 $(v_0, h_{\text{ema},j})$ 与突触权矩阵 $(W_{ij}, b_i)$ 跨试次与跨 Era 连续保持，仅试次局部资格迹 $(e_{w}, e_b)$ 在每试次首拍 $\tau = 0$ 清零重积。

### 2.2 7 组对比臂结构与 Stage-1 演化边界

| 实验臂名称 | 空间维度 | 流场物理 | 可塑性类型 | 流动归因门控 `flow_gate_mix` | 基因维度 |
|---|---|---|---|---|---|
| `3D_Fluid_LocalHebb` | `3D` | 开启 | `LocalHebb`（邻域去均值） | 可演化 | `18` |
| `3D_NoFluid_LocalHebb` | `3D` | 关闭 | `LocalHebb` | 锁定为 `0` | `8` |
| `3D_Fluid_CoherentNP` | `3D` | 开启 | `CoherentNP`（试次相干节点微扰） | 可演化 | `18` |
| `3D_NoFluid_CoherentNP` | `3D` | 关闭 | `CoherentNP` | 锁定为 `0` | `8` |
| `3D_Fluid_NoFlowCredit` | `3D` | 开启（前向物理保留） | `CoherentNP` / 控制对比 | 锁定为 `0`（剥离流场归因） | `17` |
| `2D_Fluid_LocalHebb` | `2D` | 开启 | `LocalHebb` | 可演化 | `18` |
| `2D_Fluid_CoherentNP` | `2D` | 开启 | `CoherentNP` | 可演化 | `18` |

- **严格零直连捷径与禁忌词门禁**：源码强制断言 `valid_edge[n_mid:, :p_dim] = False`（从源感官 `S` 到输出动作层 `M` 的 1 跳直连数为 `0`），并通过 `assert_zero_banned_tokens` 在静态源码与构建期排查历史硬编码/回传作弊词条。
- **扩展尺度探针**：[kernel_fluid_probe.py](../../../experiments/genomic_agent/kernel_fluid_probe.py) 同时内置 `SCALE_MIDS = (32, 48, 64, 96, 128)` 多尺度容量扫描列表（对应 32-bit 位图数组通道 `W_CNT` 在 `3..5` 之间动态切换），但仅止于 Stage-1 原型验证，实际正式跑分在默认 `N_mid = 64` 完成前 7 颗种子后即告暂停并重构升级。

---

## 3. 完整数学公式体系（严格对照源码核验）

按 [kernel_fluid_kernel.py](../../../experiments/genomic_agent/kernel_fluid_kernel.py) 中 `init_kernel_fluid_batch`、`step_kernel_fluid_trial_pytorch` 与 `_make_kernel_fluid_rollout_src` 的逐行实现核验全部 6 步动力学与图构造公式。

### 3.1 对称 Metropolis 流体图、无 `S->M` 突触采样与镜像端漏斗

全部组织节点（`N_tis = N_mid + A`，默认 `68`）与感官端口（`P=16`）嵌入 $[0,1]_x \times S^1$（2D）或 $[0,1]_x \times T^2$（3D），$x_S = 0$、$x_M = 1$ 保持各端口在环面方向均衡排布。设特征连通半径为 $r_{\text{conn}} = 0.145 + 0.035\,u_r$（2D）或 $0.210 + 0.035\,u_r$（3D），定义高斯亲和核 $K_{ij} = \exp(-d_{ij}^2 / (2 r_{\text{conn}}^2))$，对称 Metropolis 流体转移权 $w_{ij}$ 与“禁用 `S->M` 捷径”的概率化稀疏突触采样为：

$$
d_{\text{fl},i} = \sum_{k \neq i} K_{ik}, \qquad w_{ij} = \begin{cases} \dfrac{K_{ij}}{\max(d_{\text{fl},i},\; d_{\text{fl},j})} & (i \neq j) \\ 0 & (i = j) \end{cases}
$$

$$
p_{\text{edge}}[i, j] = \mathbf{1}_{\neg(i \ge N_{\text{mid}} \land j < P)}\cdot \mathbf{1}_{j \neq P+i}\cdot \min\!\left(1,\; \frac{K_{\text{TARGET}}\,K_{ij}}{d_{\text{src},i}}\right), \qquad W_{ij}^{(0)} = g_w \cdot \text{adj}_{ij} \cdot \frac{\text{is}_w}{\sqrt{\deg_i}}, \qquad \text{inv\_d}_i = \frac{1}{\deg_i}
$$

其中孤立行与死感官端口均经保持 `S/M` 端口对称性的兜底重连（rescue）补齐；邻接位图打包进 `W_CNT` 个 `uint32` 字（$N_{\text{src}} \le 96 \Rightarrow 3,\; \le 128 \Rightarrow 4,\; \le 160 \Rightarrow 5$）。在上下游两端构建镜像对称感官回流漏斗 $w_S$ 与运动抽吸漏斗 $w_M$：

$$
w_{S,i} = \frac{\sum_{p=0}^{P-1} K_{ip}}{\sum_{k=0}^{N_{\text{tis}}-1}\sum_{p=0}^{P-1} K_{kp}}, \qquad w_M[m, i] = \frac{K_{i,\, n_{\text{mid}}+m}}{\sum_{k=0}^{N_{\text{tis}}-1} K_{k,\, n_{\text{mid}}+m}} \qquad (i \in \{0,\dots,N_{\text{tis}}-1\},\; m \in \{0,\dots,A-1\})
$$

### 3.2 Step A：离散向量流场不变量与流体调制膜整合率

在每个微拍 $\tau \in \{0, \dots, D-1\}$ 起始处，基于旧流场状态 $(\rho_i, \mathbf{v}_i)$ 计算密度偏差 $\Delta\rho_i = \rho_i - 1$、速度拉普拉斯差分 $\Delta\mathbf{v}_i$、对流压力梯度 $\nabla_p\rho_i$、本地散度 $\operatorname{div}_i$ 与正则化涡度模长 $\omega_i$（2D 取标量 $z$ 旋度分量 `d_curl=1`，3D 取全三维叉乘 `d_curl=3`），进而计算无截断下限 `ALPHA_MIN = 0.05` 保护的动态时间步长 $\alpha_i$：

$$
\nabla_p\rho_i = \sum_{j=0}^{N_{\text{tis}}-1} w_{ij}(\rho_j - \rho_i)\hat{\mathbf{u}}_{i\to j}, \qquad \vec{\zeta}_i = \sum_{j=0}^{N_{\text{tis}}-1} w_{ij}\big(\hat{\mathbf{u}}_{i\to j} \times (\mathbf{v}_j - \mathbf{v}_i)\big), \qquad \omega_i = \frac{\|\vec{\zeta}_i\|_2}{\sqrt{d_{\text{curl}}}}
$$

$$
\alpha_i = \alpha_{\min} + (1 - \alpha_{\min})\,\sigma\!\big(a_0 + a_\rho\,\Delta\rho_i + a_\omega\,\omega_i\big) \qquad (\alpha_{\min} = 0.05)
$$

### 3.3 Step B–C：试次相干噪声膜整合、邻域均值抑制与连续 TD 基线

以无条件分支的试次相干 PCG Rademacher 噪声 $\varepsilon_{b, k, i} \in \{-1, +1\}$（在试次 $k$ 的全部 $D$ 个微拍保持符号不变，仅当 $\sigma_0 \neq 0$ 时注入）与密度驱动项 $\gamma_\rho\Delta\rho_i$ 推动膜电位 $u_i$（跨微拍/试次**不重置**），再减去中层或运动层局部活动均值侧抑制 $\text{lat}_i$ 并经 `PosTanh` 非线性输出 $h_{\text{new},i}$：

$$
\text{drive}_i = \sum_{j=0}^{N_{\text{src}}-1} W_{ij}\,\text{src}_{\text{old},j} + b_i + \gamma_\rho\,\Delta\rho_i + \sigma_0\,\varepsilon_{b,k,i}, \qquad u_i \leftarrow (1 - \alpha_i)u_i + \alpha_i\,\text{drive}_i, \qquad f_{\text{lat},i} = \max(0, \tanh(u_i))
$$

$$
\text{lat}_i = \begin{cases} \dfrac{\sum_{j \in \text{mid}} K_{ij}\,f_{\text{lat},j}}{\sum_{j \in \text{mid}} K_{ij}} & (i < N_{\text{mid}}) \\[8pt] \dfrac{1}{A - 1}\sum_{m' \neq m} f_{\text{lat},\,N_{\text{mid}}+m'} & (i = N_{\text{mid}}+m) \end{cases}, \qquad u_{\text{net},i} = u_i - \gamma_{\text{inh}}\,\text{lat}_i, \qquad h_{\text{new},i} = \max(0, \tanh(u_{\text{net},i}))
$$

仅当 $\tau = D - 1$ 到达提交拍时，以贪心输出 $\hat{a} = \arg\max_m u_{\text{net}, N_{\text{mid}}+m}$ 触发世界回报 $r_{\text{mod}}$，并通过截断价值基线追踪（$\text{TAU\_SLOW} = 0.05$）形成奖赏预测误差 $\delta$：

$$
\delta = \operatorname{clip}(r_{\text{mod}} - v_0,\; -3.0,\; 3.0), \qquad v_0 \leftarrow \operatorname{clip}(v_0 + 0.05\,\delta,\; -4.0,\; 4.0)
$$

### 3.4 Step D：双曲有界速度场压缩与质量守恒泵浦-平流-阀门回流

在 `use_fluid = True` 分支，神经突触前向加权流推动速度矢量 $\mathbf{v}_i^*$，再由平滑双曲正切范数压缩防止速度无穷发散（严格保持 $\|\mathbf{v}_{\text{new},i}\|_2 < 1$）；平流步通过对称边权 $w_{ij}$ 与方向对齐 $\tanh(\mathbf{v}\cdot\hat{\mathbf{u}})$ 构造反对称成对通量 $\text{in}_{ij}, \text{out}_{ij}$，再将运动层抽吸总量 $Q_{\text{tot}}$ 经感官漏斗 $w_S$ 100% 等量回注组织，严格守恒 $\sum_i \rho_{\text{new},i} \equiv \sum_i \rho_i$：

$$
\mathbf{f}_{\text{push},i} = h_{\text{new},i}\,\text{inv\_d}_i\sum_{j=0}^{N_{\text{src}}-1} W_{ij}\,\text{src}_{\text{old},j}\,\hat{\mathbf{u}}_{j\to i}, \qquad \mathbf{v}_i^* = (1-\nu)\!\left(\mathbf{v}_i + \mu_v\sum_j w_{ij}(\mathbf{v}_j - \mathbf{v}_i)\right) - c_s\nabla_p\rho_i + \eta_f\,\mathbf{f}_{\text{push},i}
$$

$$
\mathbf{v}_{\text{new},i} = \frac{\tanh(\|\mathbf{v}_i^*\|_2)}{\|\mathbf{v}_i^*\|_2 + 10^{-6}}\,\mathbf{v}_i^*, \qquad \text{out}_{ij} = \frac{1}{4}\rho_i w_{ij}\big(1 + \tanh(\mathbf{v}_{\text{new},i}\cdot\hat{\mathbf{u}}_{i\to j})\big), \qquad \text{in}_{ij} = \frac{1}{4}\rho_j w_{ij}\big(1 + \tanh(\mathbf{v}_{\text{new},j}\cdot\hat{\mathbf{u}}_{j\to i})\big)
$$

$$
s_{M,i} = \sum_{m=0}^{A-1} m_{\text{prob},m}\,w_M[m, i], \qquad \text{sink}_i = \min(0.45,\; g_{\text{valve}}\,N_{\text{tis}}\,s_{M,i})\,\rho_i, \qquad \rho_{\text{new},i} = \rho_i + \sum_j (\text{in}_{ij} - \text{out}_{ij}) - \text{sink}_i + \left(\sum_k \text{sink}_k\right) w_{S,i}
$$

其中抽吸权重 $m_{\text{prob}}$ 在非提交拍为 $\operatorname{softmax}(u_{\text{net}, M})$，在提交拍取实际当选动作的 one-hot 脉冲。

### 3.5 Step E–F：双模式局部突触后信号与流场对齐门控可塑性

前突触中心化特征采用微拍慢滤波 $\text{pre}_j = \text{src}_{\text{old},j} - h_{\text{ema},j}$（更新率为 `0.05 / D`）；突触后归因号在 `CoherentNP` 与 `LocalHebb` 间分叉：前者采用试次相干噪声 $\varepsilon_i$ 与导数包络，后者直接由净膜电位相对局部高斯的偏置 $\tanh(u_{\text{net},i} - \bar{u}_i)$ 给出。每拍以 `inv_dt = 1/D` 累加经过流体流速对齐调制 $g_{ij}$ 的资格迹 $e_{ij}$，在提交拍乘以受本地密度 $\Delta\rho_i$ 调节的学习率 $\text{lr}_i$ 并连带流动性遗忘因子 $\text{keep}_w$ 更新截断权重 $[-w_{\text{cap}}, w_{\text{cap}}]$：

$$
\text{post}_i = \begin{cases} \varepsilon_{b,k,i}\cdot\big((1 - h_{\text{new},i}^2)\mathbf{1}_{u_{\text{net},i}>0}\cdot\mathbf{1}_{i<N_{\text{mid}}} + \mathbf{1}_{i\ge N_{\text{mid}}}\big) & (\text{CoherentNP}) \\ \tanh(u_{\text{net},i} - \bar{u}_i) & (\text{LocalHebb}) \end{cases}
$$

$$
\text{align}_{ij} = \max\!\left(0,\; \frac{\mathbf{v}_{\text{new},i}\cdot\hat{\mathbf{u}}_{j\to i}}{\|\mathbf{v}_{\text{new},i}\|_2 + 0.01}\right), \qquad g_{ij} = (1 - m_{\text{fl}}) + m_{\text{fl}}\,\text{align}_{ij}, \qquad e_{ij} \leftarrow e_{ij} + \frac{1}{D}\,g_{ij}\,\text{post}_i\,\text{pre}_j
$$

$$
\text{lr}_i = \text{lr}_0\,\operatorname{clip}(1 + l_\rho\Delta\rho_i,\; 0.1,\; 3.0), \qquad \text{keep}_w = \max(0.05,\; 1 - \rho_0\,g_{ij}), \qquad W_{ij} \leftarrow \operatorname{clip}\!\left(\text{keep}_w W_{ij} + \frac{\text{lr}_i\,\delta}{D}\,e_{ij},\; -w_{\text{cap}},\; w_{\text{cap}}\right)
$$

（偏置 $b_i$ 同步采用门控 $g_{b,i} = (1 - m_{\text{fl}}) + m_{\text{fl}}\frac{\|\mathbf{v}_{\text{new},i}\|_2}{\|\mathbf{v}_{\text{new},i}\|_2 + 0.01}$ 以完全对称形式积累偏置迹 $e_{b,i}$ 并更新。）

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 不可遗传固定物理与结构常数

| 常数标识符 | 源码设定值 | 物理与协议含义 |
|---|---|---|
| `MAX_P` / `MAX_A` | `16` / `4` | 感官输入与动作输出最大端口上界 |
| `DEFAULT_N_MID` | `64` | Stage-1 标准内部节点数（`N_tis = 68`, `N_src = 84`；`SCALE_MIDS = (32, 48, 64, 96, 128)` 用于容量探针） |
| `DEFAULT_D_TICKS` | `8` | 每试次固定展开内部物理微拍数（`inv_dt_f = 1/8 = 0.125`） |
| `DEFAULT_W_CAP` | `4.0` | 突触权重与偏置的硬饱和截断界 $[-4.0, +4.0]$ |
| `K_TARGET` | `15.0` | 期望入度规模参数（控制每行稀疏连接采样期望度） |
| `TAU_SLOW` | `0.05` | 试次奖赏基线 $v_0$ 与 $h_{\text{ema}}$ 慢迹的宏观平滑时间常数 |
| `V_LR` / `V_EPS` | `0.05` / `0.01` | 流速模长正则偏移 `V_EPS = 0.01` 防止低速分母奇异 |
| `ALPHA_MIN` | `0.05` | 动态膜积分步长下界 $\alpha_i \in [0.05, 1.0]$ |
| `G_VALVE_MAX` / `SINK_CAP` | `0.025` / `0.45` | 运动层抽吸阀门系数上界与单步最多抽空质量比率上限 `0.45` |

### 4.2 完整 18D / 17D / 8D 基因组逐维编码解码表

在 [kernel_fluid_probe.py](../../../experiments/genomic_agent/kernel_fluid_probe.py) 中，全基因组处于**有界（`sigmoid` / `tanh` / 对数幂次）** 编码空间（直接推动后续 `highres-fluid-v1` 转向纯无界 `exp` 自然域）：

1. **基础共享 8 维（索引 `0..7`，全 7 臂共有；`NoFluid` 臂仅含这 `8` 维）**：

| 维度索引 | 参数变量名 | 精确解码数学公式 | 数学范围 | 初始中心解（解码值） |
|---|---|---|---|---|
| `0` | `r_conn_u` | $\sigma(g[0])$（映射至 $r_{\text{conn}} = 0.145+0.035\,u_r$ [2D] 或 $0.210+0.035\,u_r$ [3D]） | $(0, 1)$ | `0.50` |
| `1` | `is_w` | $0.10 + 2.90\,\sigma(g[1])$ | $(0.10, 3.00)$ | `1.20` |
| `2` | `is_b` | $0.80\,\sigma(g[2])$ | $(0, 0.80)$ | `0.20` |
| `3` | `sigma_0` | $0.01 + 0.99\,\sigma(g[3])$ | $(0.01, 1.00)$ | `0.25` |
| `4` | `a_0` | $2.0\,\tanh(g[4])$ | $(-2.0, +2.0)$ | `0.0` |
| `5` | `lr_0` | $0.02 \times 175^{\sigma(g[5])}$ | $(0.02, 3.50)$ | `0.35` |
| `6` | `gamma_inh` | $3.0\,\sigma(g[6])$ | $(0, 3.00)$ | `0.80` |
| `7` | `rho_0` | $0.08\,\sigma(g[7])$ | $(0, 0.08)$ | `0.015` |

2. **流体物理 9 维与流场归因 1 维（索引 `8..17`；关闭流场组全部锁定为固定静态常值）**：

| 维度索引 | 参数变量名 | 精确解码公式（`use_fluid=True`） | `NoFluid` 默认锁定值 | 初始中心解（`Fluid`） |
|---|---|---|---|---|
| `8` | `nu` | $0.05 + 0.45\,\sigma(g[8])$ | `0.20` | `0.20` |
| `9` | `mu_v` | $0.50\,\sigma(g[9])$ | `0.25` | `0.25` |
| `10` | `c_s` | $0.05 + 0.75\,\sigma(g[10])$ | `0.30` | `0.30` |
| `11` | `eta_f` | $1.50\,\sigma(g[11])$ | `0.0` | `0.30` |
| `12` | `g_valve` | $0.002 + 0.023\,\sigma(g[12])$ | `0.012` | `0.012` |
| `13` | `a_rho` | $3.0\,\tanh(g[13])$ | `0.0` | `0.0` |
| `14` | `a_omega` | $3.0\,\tanh(g[14])$ | `0.0` | `0.0` |
| `15` | `l_rho` | $2.5\,\tanh(g[15])$ | `0.0` | `0.0` |
| `16` | `gamma_rho` | $1.5\,\tanh(g[16])$ | `0.0` | `0.0` |
| `17`（仅 18D 臂） | `flow_gate_mix` | $\sigma(g[17])$ | `0.0`（`NoFlowCredit` 亦锁 `0.0`） | `0.60` |

（注：运行初始化器 `init_kernel_fluid_batch` 内部对 `eta_f`、`is_w` 等另有与 `W_CAP=4.0` 配套的安全裁剪保护。）

---

## 5. 核心实测结果、消融控制与诚实边界

**诚实数据声明**：本 Stage-1 原型**未生成独立的 20-world 盲测汇总 JSON 文件**，以下全部实测数据严格引自冻结文档 [highres-fluid-v1/README.md 附录](../../evidence/highres-fluid-v1/README.md#附录stage-1-前导固定深度原型kernel_fluid_kernelpy--kernel_fluid_probepy) 所记录的断点检查文件 `data/kernel-fluid-probe/kernel_fluid_7arm_ckpt.pt`。

### 5.1 Stage-1 前 7 颗种子 `dev` 断点实测分数（`mirror_b4`）

| 实验臂（基因维度） | 完成种子 | 开发集得分 (`mirror_b4 DEV`, 随机线 `-0.5000`) | 状态诊断 |
|---|---|---|---|
| `3D_Fluid_LocalHebb` (`18D`) | `s0 / s1` | `-0.4959 / -0.4950` | 贴近四选一随机线，未形成明显破局 |
| `3D_NoFluid_LocalHebb` (`8D`) | `s0 / s1` | `-0.4968 / -0.4983` | 与有流场臂无显著区分 |
| `3D_Fluid_CoherentNP` (`18D`) | `s0 / s1` | `-0.5038 / -0.4974` | 无净提升，出现随机基线附近振荡 |
| `3D_NoFluid_CoherentNP` (`8D`) | `s0` | `-0.5006` | 跑完第 7 颗种子后实验中止并启动重构 |

### 5.2 NVRTC 内核与工程界限实测总结

- **寄存器驻留与等价保证**：`kernel_fluid_kernel.py` 编译路径通过 `W3 / W4 / W5`、`2D / 3D`、`Fluid / NoFluid` 与 `LocalHebb / CoherentNP` 全矩阵零局部内存溢出（`0B spill`）与逐拍 PyTorch 等价预检。
- **定位中止的两大本质瓶颈（直接催生 `highres-fluid-v1`）**：
  1. **固定浅步深 $D = 8$ 瓶颈**：无 `S -> M` 捷径的纯空间多跳组织（从感官 $x=0$ 到动作 $x=1$ 至少需要经过多层局部邻域接力），仅 `8` 个微拍不足以完成感官信号穿越中间层、空间流场扩散平衡与双稳态竞争推演；固定死 `DEFAULT_D_TICKS = 8` 压制了内部计算深度随任务复杂度自动扩张的空间。
  2. **网格/节点分辨率偏低与过早有界裁剪**：`N_mid = 64` 在 `3D` 环柱 $[0, 1]_x \times T^2$ 中的平均邻域稀疏且分辨粗糙，同时 `sigmoid / tanh` 有界区间（如 `lr_0 <= 3.5`、`DEFAULT_W_CAP = 4.0`、`ALPHA_MIN = 0.05`）与 `gamma_inh / rho_0` 等人为补丁束缚了真实动力学尺度。基于这两条硬边界，课题组保留 `kernel_fluid_kernel.py` 的无坐标边界几何原语，彻底废弃固定深度与有界基因设计，进入 [highres-fluid-3d.md](highres-fluid-3d.md) 所记录的高分辨率无界演化阶段。

---

## 6. 完整可复现命令与验证门禁

1. **硬件内核与逐拍等价预检（`--verify`）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.kernel_fluid_kernel --verify --device cuda
   ```
   核验无禁忌词（`assert_zero_banned_tokens`）、0 溢出及多种规模 (`SCALE_MIDS`) / 变体 PyTorch 等价。

2. **前导 7 臂预检与断点续跑（如仅审计 Stage-1 原型）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.kernel_fluid_probe --preflight --run --device cuda
   ```
   > 若需获取已有正式冻结 20-world 盲测结论的正式高分辨率演化模型，请直接参阅后续文档 [highres-fluid-3d.md](highres-fluid-3d.md) 与 [laminar-fluid-18d.md](laminar-fluid-18d.md)。
