# 768 节点纯局部 $K=8$ 封闭盒流体神经扩展基线（V5 `box768` / 2026-12）

## 1. 实验定位、研究问题与源码/证据映射

V5（代号 `mac_v5_box768`）承接 V4 六壁封闭盒基线（`N_mid = 192, K = 32, MAC = 8^3`），在**完全保留 V4 的 25 维基因组编码、神经-流体耦合方程与仅中层体力（mid-only P2G）边界结构**的前提下，将组织规模扩大至 $N_{\text{mid}} = 768$、单神经元入度压缩至 $K_{\text{syn}} = 8$ 的纯欧氏空间 $k$-NN 局部连接图。本实验旨在回答两个前置问题：
1. **硬件扩展问题**：在 $N_{\text{mid}} = 768, K = 8$ 规模下，无原子操作（zero-atomic）CSR / SELL-32 聚集式 P2G 与预打包 `float4` G2P、寄存器化 NVRTC 内核能否在不溢出本地内存（`local_spill_bytes == 0`）的条件下实现多 GPU 架构的高吞吐演化？
2. **纯粹中层体力冷启动问题**：在封闭盒内（无感知壁泵压、无虚空源汇）将平均跨网跳数从 $\sim 3.6$ 跳拉长至 $\sim 9.7$ 跳、邻域几何距离收缩后，纯靠 25 维 SHADE 随机冷启动与内部神经体力自激，能否自发突破零流场停滞并在连续多纪元任务上起跳？

**源码与证据精确映射**：
- 核心实现源码：[mac_ns_v5_box768.py](../../../experiments/genomic_agent/mac_ns_v5_box768.py)（5,444 行；复用 V4 25D 编解码与光谱常数的 [mac_ns_v4_box.py](../../../experiments/genomic_agent/mac_ns_v4_box.py)、[mac_ns_v2_abc.py](../../../experiments/genomic_agent/mac_ns_v2_abc.py)，以及 SHADE 种群演化与世界基建 [highres_fluid_genetics.py](../../../experiments/genomic_agent/highres_fluid_genetics.py)、[spatial_local_probe.py](../../../experiments/genomic_agent/spatial_local_probe.py)）
- 冻结证据说明：[docs/evidence/mac-ns-fluid-v1/README.md](../../evidence/mac-ns-fluid-v1/README.md)（登记 V5 三粒子冷启动失败基线）
- 设计与术语辞典：[docs/design.md](../../design.md)、[docs/graph-parameter-terms.md](../../graph-parameter-terms.md)、[docs/experiments.md](../../experiments.md)
- 本地原始运行产物（未纳入 Git 版本库的运行态记录）：`data/mac-ns-fluid/box768_v5_runs/box768_s{1,2,3}.pt`、`box768_s{1,2,3}_gen160_state.pt`、`data/mac-ns-fluid/box768_v5_runs/logs/train_s12_pro6000.log` 与 `train_s3_4060ti.log`

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `mirror_s_long` 连续生命周期任务流

V5 演化训练与候选筛选采用 `StructuredRevisitWorld`（长纪元版 `mirror_s_long`，定义于 [spatial_local_probe.py](../../../experiments/genomic_agent/spatial_local_probe.py) 与 [highres_fluid_genetics.py](../../../experiments/genomic_agent/highres_fluid_genetics.py)）：
- **端口与动作空间**：观测维度 $P = 16$（`PORT_DIM`），动作维度 $A = 4$（`ACTION_DIM`）。第 $t$ 步的规范特征由 3 组 4 端口相关信号 $(c_1, c_2, c_3 \in \{-1,+1\}^3)$ 与 4 维干扰随机向量 $\mathbf{d}_t \in \{-1,+1\}^4$ 组成（第 $0..11$ 端口以 $(+c_j, -c_j, +c_j, -c_j)$ 编码，第 $12..15$ 端口为干扰通道），叠加以世界种子生成的标准差 $\sigma_{\text{noise}} = 0.05$ 的高斯观测噪声，再经每个世界种子独立的固定随机置换 $\pi_P \in S_{16}$、$\pi_A \in S_4$ 打乱端口与动作下标：
  - 真实类别标签（双 XOR 四分类，任何线性读出理论上限均为 $25.0\%$）：
    $$
    y_t = 2 \cdot \mathbb{I}(c_{1,t} c_{2,t} > 0) + \mathbb{I}(c_{2,t} c_{3,t} > 0) \in \{0, 1, 2, 3\}
    $$
- **无提示 3 纪元非平稳与零重置回访**：训练期默认每纪元 `era_len = 1200` 试次，整条连续流总长度 $T_{\text{life}} = 3 \times 1200 = 3600$ 试次，中间**不重置神经元状态、权重、资格迹或流体网格**，且不暴露纪元边界信号：
  - 纪元规则序列固定为 $r_0 \to r_1 \to r_0$：其中 $r_0 \in \mathcal{P}_{\text{even}}(S_4)$（`DEV_PERMS_4` 中的 12 个偶置换）；开发集（`split="dev"`）从偶置换中抽取全错排（derangement，即 $\forall c,\, r_1(c) \neq r_0(c)$），评估集（`split="eval"`）从奇置换 $\mathcal{P}_{\text{odd}}(S_4)$（`EVAL_PERMS_4` 中的 12 个奇置换）中抽取全错排，最后 Era 2 惊喜回访 Era 0 规则 $r_0$。
- **奖励与延迟记分掩码**：命中 $r_{\text{hit}} = +1.0$、错答 $r_{\text{miss}} = -1.0$（`reward_offset = 0.0`）。适应度统计使用 `v2.build_late_score_mask(era_len, late_frac=0.25)`，仅对每个纪元最后 $25\%$（即每纪元末 $300$ 试次，合计 $900$ 试次）的得分求均值（`late_dyn`）。

### 2.2 种群演化（Speciated SHADE）与严格数据隔离

- **物种化差分演化参数**：`evo_gens = 160`，种群规模 `n_pop = 96`，块级重组使用 3 个功能连锁块 `V5_BLOCKS = (slice(0,7), slice(7,13), slice(13,25))`、`p_best` 精英比例自适应档案、历史记忆 `(M_F, M_CR)`、`d_ticks` 硬件上限保护 `max_d_ticks = 96`（不限制基因演化）。
- **每代动态训练与静态筛选隔离**：
  - 训练期每一代在动态生成的 `n_dev = 4` 个开发世界（`dynamic_dev_seeds`，种子源自 $20000$ 起跳序列）上进行整条 3600 试次并行 rollout（`chunk_trials = 1200`）。
  - 最终冠军仅从 16 个名人堂候选与终代种群代表中，在独立的 20 个静态验证开发世界 `VAL_DEV_SEEDS = (10000, ..., 10019)` 上按 `final_val_dev_score` 择优产出，绝不接触盲测集 `EVAL_WORLD_SEEDS = (5201, ..., 5220)`。

---

## 3. 完整数学公式体系（严格对照源码核验）

所有公式严格对应 [mac_ns_v5_box768.py](../../../experiments/genomic_agent/mac_ns_v5_box768.py)、[mac_ns_v4_box.py](../../../experiments/genomic_agent/mac_ns_v4_box.py) 与 [mac_ns_v2_abc.py](../../../experiments/genomic_agent/mac_ns_v2_abc.py) 中的单精度浮点（FP32，`allow_tf32 = False`）计算图。

### 3.1 空间突触几何与距离核初始化

总源节点数 $N_{\text{src}} = P + N_{\text{mid}} + A = 16 + 768 + 4 = 788$，其中感知端口固定分布于左壁 $x=0$ 面、动作端口固定分布于右壁 $x=1$ 面，中间神经元在 $[0,1]^3$ 立方盒内由 `birth_seed` 均匀随机采样。对每个可演化组织节点 $i \in \{0,\dots,771\}$，在排除自环（$d^2_{i,P+i}=\infty$）后按纯欧氏平方距离选取最近的 $K_{\text{syn}} = 8$ 个前驱 $j = \text{nb}(i, r)$（无随机长程跳边）：

$$
\mathbf{d}_{j \to i} = \mathbf{x}_i - \mathbf{x}_j, \qquad d^2_{ij} = \|\mathbf{d}_{j \to i}\|_2^2, \qquad \mathbf{u}_{j \to i} = \begin{cases} \dfrac{\mathbf{d}_{j \to i}}{\sqrt{d^2_{ij}}}, & d^2_{ij} > 10^{-12} \\ \mathbf{0}, & \text{otherwise} \end{cases}
$$

静态高斯核权与 $L_2$ 归一化后的定向核权 $\hat{k}_{ir}$ 以及基于双曲正切吸引子的初始权值（`zw` $\sim \mathcal{N}(0, 1)$）分别为：

$$
k^{\text{raw}}_{ir} = \exp\!\left(-\frac{d^2_{ir}}{2 l_{\text{syn}}^2}\right), \qquad \hat{k}_{ir} = \frac{k^{\text{raw}}_{ir}}{\sqrt{\sum_{q=0}^{K-1} (k^{\text{raw}}_{iq})^2 + 10^{-8}}}, \qquad W_{ir}(0) = w_{\text{scale}} \tanh\!\left(z_{\text{init\_std}} \cdot zw_{ir}\right)
$$

### 3.2 六壁封闭盒交错网格（MAC $8 \times 8 \times 8$）半拉格朗日平流与拖曳/体力步进

在 $N=8$（总单元数 $N_{\text{cell}}=512$）六壁封闭盒内，刚性无穿透法向壁面条件强制 $v_x(0, j, k) = 0,\, v_y(i, 0, k) = 0,\, v_z(i, j, 0) = 0$，仅内部面（各 $7 \times 8 \times 8 = 448$ 个）参与演化。对内部 $x$ 面 $(i, j, k)$（$i \in \{1,\dots,7\}$），以相邻两体心体力均值 `fc_avg` 与阻尼率均值 `fd_avg` 执行半拉格朗日回溯采样（`sample_box_face` 裁剪于 $[0,1]^3$）：

$$
\mathbf{x}_{\text{back}} = \operatorname{clip}\!\left(\mathbf{x}_{\text{face}} - \mu_{\text{adv}} \mathbf{v}_{\text{interp}},\, 0,\, 1\right), \qquad v_x^{\text{adv}} = (1 - \nu) \exp\!\left(-\tfrac{1}{2}\left(f^{\text{drag}}_{i-1,j,k} + f^{\text{drag}}_{i,j,k}\right)\right) \mathcal{I}_x(\mathbf{x}_{\text{back}}) + \tfrac{1}{2}\left(f^{\text{push}}_{x,i-1,j,k} + f^{\text{push}}_{x,i,j,k}\right)
$$

（$v_y^{\text{adv}}, v_z^{\text{adv}}$ 同理对内部 $y$ 与 $z$ 面计算）。

### 3.3 正交谱粘性隐式求解与人工可压缩性散度-压力投影

V5 采用 $8 \times 8 \times 8$ 三维 Neumann（DCT-II，用于压力 $p$ 及切向模态）与 Dirichlet（DST-I，用于法向零通量速度模态）正交谱基。离散特征值与一阶散度/梯度特征值（$m \in \{0..7\}$ 对 $\lambda_N$，$m \in \{1..7\}$ 对 $\lambda_D, \kappa_m$）精确为：

$$
\lambda_N(m) = 4 N^2 \sin^2\!\left(\frac{\pi m}{2N}\right), \qquad \lambda_D(m) = 4 N^2 \sin^2\!\left(\frac{\pi m}{2N}\right), \qquad \kappa_m = 2 N \sin\!\left(\frac{\pi m}{2N}\right) \quad (N=8)
$$

粘性步骤在谱域逐模态按 $\hat{v}_\alpha^{\text{int}} = \hat{v}_\alpha^{\text{adv}} / (1 + \mu_{\text{visc}} \Lambda_\alpha)$ 隐式衰减后，计算散度模态 $\hat{d} = \kappa_m \hat{v}_x^{\text{int}} + \kappa_n \hat{v}_y^{\text{int}} + \kappa_p \hat{v}_z^{\text{int}}$ 并与保留压力 $\hat{p}^* = \mathcal{F}_{\text{DCT}}[(1-\gamma_p)p]$ 联合投影（V5 无虚空源汇项 $q_{\text{io}}$）：

$$
\hat{q}_{mnp} = \begin{cases}
\dfrac{\hat{p}_{mnp} - c_s \hat{d}_{mnp}}{1 + c_s^2 \Lambda_{mnp}}, & c_s \le 1 \\
\dfrac{\hat{p}_{mnp} / c_s - \hat{d}_{mnp}}{c_s^{-2} + \Lambda_{mnp}}, & c_s > 1
\end{cases}
\quad (\text{DC 模态 } m=n=p=0 \text{ 取 } \hat{p}_{000}\text{ 或 } 0)
$$

其中 $\Lambda_{mnp} = \lambda_N(m)+\lambda_N(n)+\lambda_N(p)$，速度与压力同步修正为：

$$
\hat{v}_\alpha^{\text{new}} = \hat{v}_\alpha^{\text{int}} + \min(c_s, 1)\, \kappa_\alpha \hat{q}_{mnp}, \qquad \hat{p}^{\text{new}} = \begin{cases} \hat{q}_{mnp}, & c_s \le 1 \\ \hat{p}_{000}\text{ (DC) 或 } \hat{q}_{mnp}/c_s, & c_s > 1 \end{cases}
$$

### 3.4 速度场感知突触注意力（G2P）、膜电位稳态与仅中层体力（Mid-Only P2G）

G2P 三线性插值读取组织节点位置速度 $\mathbf{v}_i$，计算归一化流速衰减并加权前驱方向点积，经 softmax 加权得到有效核贡献 $e_{ir}$ 与总突触加权流 $\text{syn\_raw}_i$：

$$
e_{ir} = \exp\!\left(s_i - \max_q s_{iq}\right) \cdot h_{\text{nb}(i,r)}, \quad s_{ir} = c_\alpha \frac{\mathbf{v}_i \cdot \mathbf{u}_{j \to i}}{\sqrt{\|\mathbf{v}_i\|_2^2 + v_{\text{sat}}^2}}, \quad A_i = \sqrt{\sum_{r=0}^{K-1} (\hat{k}_{ir} e^{\Delta s_{ir}})^2 + 10^{-12}}
$$

膜电位 $u_i$、自适应阈值 $\theta_i$、正负半波活动度 $(h_i^+, h_i^-)$ 与滑动平均活动 $\bar{h}_i$ 如下更新：

$$
u_i \leftarrow (1 - \lambda_u) u_i + \lambda_u \frac{\sum_r \hat{k}_{ir} W_{ir} e_{ir}}{A_i}, \qquad \tilde{u}_i = u_i + \theta_i, \qquad h_i^+ = \max(\tanh \tilde{u}_i, 0), \qquad h_i^- = \max(-\tanh \tilde{u}_i, 0)
$$

$$
\theta_i \leftarrow (1 - \lambda_\theta)\theta_i + \eta_\theta (h_{\text{target}} - h_i^+), \qquad \bar{h}_i \leftarrow (1 - \lambda_{\bar{h}})\bar{h}_i + \lambda_{\bar{h}} h_i^+
$$

仅中间层节点 $i < N_{\text{mid}}$ 产生动量体心体力与线性拖曳（通过 CSR / SELL-32 聚集至 512 个体心网格单元；动作节点不产生体力，且 V5 无虚空源汇）：

$$
\mathbf{j}_i = \frac{\sum_r \hat{k}_{ir} e_{ir} \mathbf{u}_{j \to i}}{A_i}, \quad f^{\text{push}}_{\text{node}, i} = \max(c_f^+,0) h_i^+ + \max(c_f^-,0) h_i^-, \quad \mathbf{f}_i = \frac{f^{\text{push}}_{\text{node}, i}}{\sqrt{\|\mathbf{j}_i\|_2^2 + j_{\text{sat}}^2}} \mathbf{j}_i, \quad f^{\text{drag}}_{\text{node}, i} = \max(-c_f^+,0) h_i^+ + \max(-c_f^-,0) h_i^-
$$

### 3.5 双阶可塑性资格迹与双曲饱和权重演化

二阶过滤资格迹 $(c_{ir}, e_{ir}^{\text{el}})$、RPE 奖赏误差 $\delta = r_{\text{eff}} - \bar{r}$ 与受局部流速门控调节的权重更新（注意：权重被吸引至 $\pm w_{\text{scale}}$ 的指数衰减饱和形式）：

$$
c_{ir} \leftarrow (1 - \lambda_c) c_{ir} + \lambda_c (h_i^+ - \bar{h}_i)\frac{e_{ir}}{A_i}, \qquad e_{ir}^{\text{el}} \leftarrow (1 - \lambda_e) e_{ir}^{\text{el}} + \lambda_e c_{ir}
$$

$$
\eta_{w,\text{eff}}(i) = \eta_w \left[(1 - \beta_{\text{flow\_pl}}) + \beta_{\text{flow\_pl}} \frac{\|\mathbf{v}_i\|_2}{\sqrt{\|\mathbf{v}_i\|_2^2 + v_{\text{sat\_pl}}^2}}\right], \qquad \Delta = \delta \cdot e_{ir}^{\text{el}}, \qquad \gamma_{ir} = \eta_{w,\text{eff}}(i) |\Delta|
$$

$$
W_{ir} \leftarrow W_{ir} e^{-\gamma_{ir}} + w_{\text{scale}} \operatorname{sgn}(\Delta)\left(1 - e^{-\gamma_{ir}}\right)
$$

---

## 4. 完整基因 / 超参数编码解码全表

V5 复用 V4 的 **25 维全无界实数向量** $\mathbf{g} \in \mathbb{R}^{25}$（`V5_DIM = 25`），初始种群按 $\mathbf{g}(0) = \mathbf{c}_{\text{V5}} + 0.45\,\boldsymbol{\epsilon},\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I_{25})$ 采样，仅将 `g[0]` 中心设为 $\ln(24.0)$、`g[6]` 中心设为 $\ln(0.18)$以匹配 `768/K=8` 图尺度。辅助函数 $\operatorname{logit}(p) = \ln\!\left(\frac{\operatorname{clip}(p, 10^{-4}, 1-10^{-4})}{1 - \operatorname{clip}(p, 10^{-4}, 1-10^{-4})}\right)$、$\sigma(x) = (1 + e^{-x})^{-1}$。

### 4.1 25D 基因逐维编码与精确解码表

| 维 | 块 | 基因标识符 | 物理/代数语义 | V5 初始中心 $c_{\text{V5}}$（物理值） | 代码精确解码公式（`decode_v4_genome`） |
|---:|:---:|---|---|---|---|
| 0 | B0 | `d_ticks` | 每试次内部微步数 $D$ | $\ln(24.0) \approx 3.178054$ ($24$) | $d_{\text{raw}}=\max(1,\operatorname{round}(e^{g_0})),\, D=\operatorname{int32}(\min(d_{\text{raw}}, 10^6)),\, d_f=\operatorname{float32}(D)$ |
| 1 | B0 | `sigma_w0` | 出生基础权重尺度 | $\ln(1.10) \approx 0.095310$ ($1.10$) | $\sigma_{w0} = e^{g_1}$ |
| 2 | B0 | `lam_u` | 膜电位泄漏积分率 $\lambda_u$ | $\operatorname{logit}(0.60) \approx 0.405465$ ($0.60$) | $\lambda_u = \sigma(g_2)$ |
| 3 | B0 | `h_target` | 稳态目标发放率 $h_{\text{target}}$ | $\ln(0.05) \approx -2.995732$ ($0.05$) | $h_{\text{target}} = e^{g_3}$ |
| 4 | B0 | `eta_th_trial` | 试次级阈值适应率 | $\ln(0.035) \approx -3.352407$ ($0.035$) | $\eta_{\theta,\text{trial}} = e^{g_4},\quad \eta_\theta = \eta_{\theta,\text{trial}} / d_f$ |
| 5 | B0 | `lam_th_trial` | 试次级阈值衰减率 | $\operatorname{logit}(0.01) \approx -4.595120$ ($0.01$) | $p=\operatorname{clip}(\sigma(g_5),10^{-6},1-10^{-6}),\, \lambda_\theta = -\operatorname{expm1}(\ln(1-p)/d_f)$ |
| 6 | B0 | `l_syn` | 突触高斯空间特征尺度 | $\ln(0.18) \approx -1.714798$ ($0.18$) | $l_{\text{syn}} = \max(e^{g_6}, 10^{-6})$ |
| 7 | B1 | `headroom` | 权饱和裕度系数 | $\ln(3.00) \approx 1.098612$ ($3.00$) | $H = \max(e^{g_7}, 10^{-12}),\, w_{\text{scale}} = \sigma_{w0}(1+H),\, z_{\text{init\_std}} = 0.5\ln(1 + 2/H)$ |
| 8 | B1 | `lr_abs` | 绝对塑性步长基准 | $\ln(0.50) \approx -0.693147$ ($0.50$) | $\text{lr}_{\text{abs}} = e^{g_8},\quad \eta_w = \text{lr}_{\text{abs}} / \max(w_{\text{scale}}, 10^{-20})$ |
| 9 | B1 | `lam_c_trial` | 试次级一阶迹衰减率 | $\operatorname{logit}(0.75) \approx 1.098612$ ($0.75$) | $p=\operatorname{clip}(\sigma(g_9),10^{-6},1-10^{-6}),\, \lambda_c = -\operatorname{expm1}(\ln(1-p)/d_f)$ |
| 10 | B1 | `lam_e_trial` | 试次级二阶迹衰减率 | $\operatorname{logit}(0.55) \approx 0.200671$ ($0.55$) | $p=\operatorname{clip}(\sigma(g_{10}),10^{-6},1-10^{-6}),\, \lambda_e = -\operatorname{expm1}(\ln(1-p)/d_f)$ |
| 11 | B1 | `lam_hbar_trial` | 试次级基线活动率衰减 | $\operatorname{logit}(0.08) \approx -2.442347$ ($0.08$) | $p=\operatorname{clip}(\sigma(g_{11}),10^{-6},1-10^{-6}),\, \lambda_{\bar{h}} = -\operatorname{expm1}(\ln(1-p)/d_f)$ |
| 12 | B1 | `lam_r` | 奖赏基线 $\bar{r}$ EMA 率 | $\operatorname{logit}(0.06) \approx -2.751535$ ($0.06$) | $\lambda_r = \sigma(g_{12})$ |
| 13 | B2 | `nu` | 流体速度全局阻尼率 $\nu$ | $\operatorname{logit}(0.18) \approx -1.516348$ ($0.18$) | $\nu = \sigma(g_{13})$ |
| 14 | B2 | `gamma_p` | 压力衰减率 $\gamma_p$ | $\operatorname{logit}(0.10) \approx -2.197225$ ($0.10$) | $\gamma_p = \sigma(g_{14})$ |
| 15 | B2 | `c_s` | 人工可压缩性声速系数 | $\ln(0.15) \approx -1.897120$ ($0.15$) | $c_s = e^{g_{15}}$ |
| 16 | B2 | `mu_visc` | 谱隐式粘性系数 $\mu_{\text{visc}}$ | $\ln(0.005) \approx -5.298317$ ($0.005$) | $\mu_{\text{visc}} = e^{g_{16}}$ |
| 17 | B2 | `mu_adv` | 平流回溯时间步尺度 $\mu_{\text{adv}}$ | $\ln(0.10) \approx -2.302585$ ($0.10$) | $\mu_{\text{adv}} = e^{g_{17}}$ |
| 18 | B2 | `c_f_pos` | 正半波神经元推力/拖曳 | $1.50$ ($+1.50$) | $c_f^+ = g_{18}$（正为推力，负为拖曳） |
| 19 | B2 | `c_f_neg` | 负半波神经元推力/拖曳 | $0.00$ ($0.00$) | $c_f^- = g_{19}$（正为推力，负为拖曳） |
| 20 | B2 | `j_sat` | 神经流体力分母饱和常数 | $\ln(1.00) = 0.0$ ($1.00$) | $j_{\text{sat}} = e^{g_{20}}$ |
| 21 | B2 | `c_alpha` | 速度对齐注意力增益 | $2.00$ ($+2.00$) | $c_\alpha = g_{21}$ |
| 22 | B2 | `v_sat` | 注意力速度饱和阈值 | $\ln(1.00) = 0.0$ ($1.00$) | $v_{\text{sat}} = e^{g_{22}}$ |
| 23 | B2 | `v_sat_pl` | 可塑性流速门控饱和阈值 | $\ln(1.00) = 0.0$ ($1.00$) | $v_{\text{sat\_pl}} = e^{g_{23}}$ |
| 24 | B2 | `beta_flow_pl` | 流速对学习率的门控混合权重 | $\operatorname{logit}(0.80) \approx 1.386294$ ($0.80$) | $\beta_{\text{flow\_pl}} = \sigma(g_{24})$ |

### 4.2 不可遗传固定结构常数与架构布局表

- **网络与网格固定结构**：$N_{\text{mid}} = 768$，$K_{\text{syn}} = 8$，$P_{\max} = 16$，$A_{\max} = 4$，$N_{\text{tis}} = 772$，$N_{\text{src}} = 788$；MAC 网格 $N = 8$（$512$ 单元）；感知端口固定于 $x=0$ 面、动作端口固定于 $x=1$ 面；全部 $N_{\text{mid}}$ 体心推力通过零原子 CSR 或 SELL-32 聚集表（544 项 `int16` 元数据 + 对齐 32 通道切片）生成体心体力缓冲。
- **架构自动锁定布局（`_DEFAULT_ARCH_LAYOUT`）**：`sm_89`（RTX 4060 Ti）锁定 `t256_regce_sell32`（`bt=256, min_blks=2, reg_ce=True, sh_vel=True, use_sell32=True, use_zb_g2p=True, stepb_2pass=True, sell_unroll=4`）；`sm_120`（RTX PRO 6000）锁定 `t256_l2_sell32_3blk`（`bt=256, min_blks=3, use_sell32=True, use_zb_g2p=True`）；`sm_75`（T4）锁定 `t256_regw_sell32`（`bt=256, min_blks=2, reg_w=True`）。

---

## 5. 核心实测结果、消融控制与诚实边界

### 5.1 三粒子 160 代冷启动完全失败记录

从冻结报告 [docs/evidence/mac-ns-fluid-v1/README.md](../../evidence/mac-ns-fluid-v1/README.md) 以及本地训练日志与断点（`box768_s1.pt`, `box768_s2.pt`, `box768_s3.pt`）提取的精确 CPU 核验结果如下（世界 `mirror_s_long` 随机基准约 `0.25` 准确率对应回报约 `-0.50`）：

| 种子 | 运行硬件与 NVRTC 布局 | 初始种群最优 `init_best_dyn_dev` | 第 160 代终值（`late_dyn` trace 末值） | 静态验证分 `final_val_dev_score` | 选定微步 $D$ | 训练耗费（总秒 / 均代秒） | 物种数范围 |
|---|---|---:|---:|---:|---:|---:|---|
| Seed 1 | RTX PRO 6000 (`t256_l2_sell32_3blk`) | `-0.45056` | `-0.4894` | **`-0.49178`** | **`1`** | `802.33s` / `4.97s/gen` | `[1, 19]` |
| Seed 2 | RTX PRO 6000 (`t256_l2_sell32_3blk`) | `-0.47889` | `-0.5033` | **`-0.49006`** | `16` | `621.83s` / `3.83s/gen` | `[1, 17]` |
| Seed 3 | RTX 4060 Ti (`t256_regce_sell32`) | `-0.46333` | `-0.5117` | **`-0.49733`** | **`1`** | `637.89s` / `3.88s/gen` | `[1, 18]` |

### 5.2 失败物理根因与数值坍缩解剖

通过 CPU 解码三粒子的最终冠军基因组及 `train_s12_pro6000.log` / `train_s3_4060ti.log` 演化轨迹，可清晰定位三项协同导致的物理僵死与数值飘移：
1. **无全局外源驱动下的冷启动能量壁垒**：V5 延用了 V4 的全封闭结构（感知端 $x=0$ 与动作端 $x=1$ 不向流体场注入任何质量源/汇或边界动量），整张网络的流场完全依赖内部神经元活动产生推力 $\mathbf{f}_i$。但在纯欧氏 $K=8$ 局部图中，感知信号从 $x=0$ 扩散到全中层需经历更多局部跳步，而中层流场在出生零速度下呈高阻尼静默状态，演化无法在 160 代内同时协调出“感官激活 $\to$ 神经产推 $\to$ 全局宏观环流”的正反馈闭合。
2. **微步 $D$ 迅速坍缩为 $1$（跳过局部多跳演化）**：在仅靠 1 步前向仍等价于极浅随机猜（`late_dyn ≈ -0.49`）且更低 $D$ 在有限算力和随机波动中更易产生偶然微弱正偏移的格局下，Seed 1 与 Seed 3 在第 20–30 代即退化到 `d_ticks = 1`。即便是保留了 `D = 16` 的 Seed 2，`final_val_dev_score` 仍止步于 `-0.49006`（等效准确率 $\approx 25.5\%$）。
3. **无界基因飘移与数值退化（拐杖维度的无效空转）**：由于信号全程未在流场中形成有效闭环，所有与流场/空间相关的对数/logit 基因（如 `l_syn`, `mu_visc`, `w_scale`, `c_f_pos/neg`）完全失去选择压，发生无约束随机游走：
   - **Seed 1**：`sigma_w0 = 5.62e18`、`w_scale = 9.80e24`、`l_syn = 4.74e19`（彻底抹平欧氏距离选择性，退化为均权平均）、`mu_visc = 0.0`、`nu = 1.0`（流场速度每步瞬间清零）。
   - **Seed 3**：`sigma_w0 = 0.0`、`w_scale = 0.0`、`l_syn = 1e-6`、`c_s = 2.77e11`、`c_f_pos = -210.76`、`c_f_neg = +266.29`、`v_sat = 1.16e34`（完全丧失突触权重与流体推力）。
   - **Seed 2** 虽保留了合理量级参数（`sigma_w0 = 1.32, l_syn = 0.243, mu_visc = 0.0053, nu = 0.215, eta_w = 0.129`），但在无 I/O 流驱动的 $768/K=8$ 封闭盒内依然完全无法学习（`val = -0.49006`）。

**诚实边界结论**：V5 成功验证了 $N_{\text{mid}}=768, K=8$ 下零原子 CSR/SELL-32 P2G 与多架构寄存器化 NVRTC 内核的高效性（RTX 4060 Ti 达 `3.88s/gen`，`box768_s1..3.pt` 全流程可复现）；但在机制上**确认为彻底的阴性基线**——封闭盒中仅靠内部神经体力无法克服 $768/K=8$ 局部图的冷启动衰减，这直接催生了 V6 引入基于 S/M 虚空源汇与投影散度的流驱动机制。

---

## 6. 完整可复现命令与验证门禁

以下命令全部对应 [mac_ns_v5_box768.py](../../../experiments/genomic_agent/mac_ns_v5_box768.py) 的原生 CLI 参数（工作目录 `f:\agi`）：

### 6.1 GPU 预检与多种群内核布局对比基准
```powershell
# 单精度一致性、零溢出、多布局校验（需 CUDA GPU，禁止 RTX 5070 Ti 检查依配置而定）
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v5_box768.py --mode preflight --layout auto

# 全部 5 种 V5 CUDA 内核布局 A/B 吞吐基准测试
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v5_box768.py --mode bench-ab --out-json data/mac-ns-fluid/box768_v5_runs/v5_bench_ab.json
```

### 6.2 三粒子完整训练与 20 世界盲测评估（对应原始冻结基线）
```powershell
# 3 粒子（seed = 1, 2, 3）160 代演化训练，保存至 data/mac-ns-fluid/box768_v5_runs/
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v5_box768.py --mode train --train-seed 1 --evo-gens 160 --n-pop 96 --era-len 1200 --runs-dir data/mac-ns-fluid/box768_v5_runs
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v5_box768.py --mode train --train-seed 2 --evo-gens 160 --n-pop 96 --era-len 1200 --runs-dir data/mac-ns-fluid/box768_v5_runs
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v5_box768.py --mode train --train-seed 3 --evo-gens 160 --n-pop 96 --era-len 1200 --runs-dir data/mac-ns-fluid/box768_v5_runs

# 20 个冻结 EVAL_WORLD_SEEDS (5201..5220) 盲测及因果控制评估
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v5_box768.py --mode eval --eval-reps 4 --runs-dir data/mac-ns-fluid/box768_v5_runs --out-json data/mac-ns-fluid/box768_v5_runs/v5_eval_results.json
```

### 6.3 只读文档与 CPU 状态校验（无 GPU 开销）
```powershell
# 验证检查点解码参数与文档链接完整性
.\.venv\Scripts\python.exe -B scripts/check_docs.py
```
