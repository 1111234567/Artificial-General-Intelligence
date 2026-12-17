# 实验 `celltype-graph-v52`：双变量饱腹-健康池塘（`PondWorld-V5.2` / `pond_satiety`）与极简拉伸环面空间遗传外环（`ga_spatial`）在冻结 `412D` 大脑上的 `2` 臂游鱼实验设计

> **实验代号**：`celltype-graph-v52`（专题 `06-celltype-graph` V5.2；**100% 冻结 `CellType-V5` `412D` 方案甲发育大脑**，仅从第一性原理重写世界生态 `pond_satiety` 与进化外环 `ga_spatial`；纯游鱼 `fish` × 单边非负/脉冲激活 `{PosTanh, LIF}` × 纯 `rewire` 连接体制共 **`2` 臂** × `seed = 0`；基线完训 `evo_gens = 5,120` 代，并完成无损续训上限实证至 **`evo_gens = 10,240` 代**）  
> **架构注记**：代码位于三层正交平台 [`experiments/evo/`](../../../experiments/evo/README.md)（`brains/` × `worlds/` × `ops/`）；本专题对应预设 `--preset v52`，即正交三元组 `--brain celltype_v5 --world pond_satiety --op ga_spatial`。  
> **当前状态**：**已完成两阶段 AutoDL `2 × RTX 4090D` 全量训练、留出盲测、`13` 项配对消融、`3` 项加试与深度机制剖析（全部云端实例已销毁清零）**：① `5,120` 代基线（实耗 `¥18.09`，`34` 文件归档 `data/celltype-graph/v52_g4_runs/`，冻结证据包 [`docs/evidence/celltype-graph-v52/`](../../evidence/celltype-graph-v52/README.md)）；② **`5,120 → 10,240` 代无损续训上限实证**（本轮实耗 `¥18.00`，累计总花费 **`¥18.09 + ¥18.00 = ¥36.09`**，`31` 文件归档 `data/celltype-graph/v52_10k_runs/`，第 `18` 套冻结证据包 [`docs/evidence/celltype-graph-v52-10k/README.md`](../../evidence/celltype-graph-v52-10k/README.md) 含 V0–V5.2 `86` 臂统一离线看板）。源码模块：[pond_satiety.py](../../../experiments/evo/worlds/pond_satiety.py) · [ga_spatial.py](../../../experiments/evo/ops/ga_spatial.py)；接线模块：[celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py) · [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py) · [presets.py](../../../experiments/evo/presets.py) · [runner.py](../../../experiments/evo/runner.py)。下文 §7 全部实测采自 `data/celltype-graph/v52_g4_runs/`（`5,120` 代基线），§8 全部续训轨迹、四窗斜率、`13` 项消融演进、加试、基因级漂移与源码探针实证均直接采自 `data/celltype-graph/v52_10k_runs/` + `v52_g4_runs/` 原始 JSON/checkpoint 产物及 CUDA/PyTorch 复现探针。  
> **前序与证据引用**：[V5.2 10k 上限证据包（86 臂看板）](../../evidence/celltype-graph-v52-10k/README.md) · [V5.2 5k 基线证据包（只读快照）](../../evidence/celltype-graph-v52/README.md) · [celltype-graph-v51.md（V5.1 完训与审计）](celltype-graph-v51.md) · [celltype-graph-v5.md（冻结大脑实测）](celltype-graph-v5.md) · [design.md](../../design.md) · [graph-parameter-terms.md](../../graph-parameter-terms.md)

> [!IMPORTANT]
> **V5.2 核心设计裁决（“脑不动，世界与外环从第一性原理重写”）**：
> 1. **大脑 100% 冻结**：直接复用 [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py) 的 `V5_DIM = 412` 六块基因组、`Exc / Inhib` 严格 Dale 两型、`G = 4` 个 3D 高斯核团、`Exc / Inhib` 双套独立 `105D 4-GLU + u_rew`、右壁 `2` 路全局调质 $(g_0, g_1)$、核团 $\pi$-加权半局部均值 $m_{\text{semi}}$ 与 `32` 候选槽环形换边；V5.2 不改任何神经动力学、可塑性或基因解码方程。
> 2. **世界 `pond_satiety` 只保留 `2` 个生理变量**：饱腹度 $s \in [0, 1]$ 与累积健康 $H$。单峰光滑健康率 $f_{\text{sat}}$ 严格在 $s = 0.50$ 取峰值 `+1.0`，从数学上消除 V5.1“故意过饱反而更优”的极值错位；`Zone 4` 改为由同一拍健康率增量直接导出的纯瞬时好/坏信号，吃到过饱一侧时严格只报“坏”。
> 3. **外环 `ga_spatial` 只保留 `4` 个机制**：`4 × 48` 拉伸环面 `3 × 3` 局部择偶、统一重尾片段交叉、固定双分布变异、带噪声边际的重叠世代替换 + Weibull 衰老；零元基因、零遗传距离核、零局部方差底噪、零名人堂，终选在 `64` 次无泄漏试验上复评。

---

## 1. 研究动机：V5.1 审计结论与 V5.2 立项依据

### 1.1 V5.1 世界 `pond_homeostat` 的三处结构性缺陷

V5.1 训练产物（`data/celltype-graph/v51_g4_runs/`）留出盲测仅得 `v51_fish_lif_rewire J_life = +0.003052`、`v51_fish_postanh_rewire J_life = +0.000802`。四路只读审计确认，首要直接原因是迁移回归把训练出生种子硬编码为 `b_seeds = [42]`（已在 `experiments/evo` 修复）；但即使修掉该回归，[`pond_homeostat`](../../../experiments/evo/worlds/pond_homeostat.py) 的双营养稳态设计本身仍会拦住演化：

1. **稳态极值错位（`C_OVF = 2.50 < 5.091`）**：维持稳态 $s^* \in (0.6555, 1.0]$ 时每拍回报对 $s^*$ 的斜率为 $0.16 - 2 \times 2.50 \times 0.0055 / 0.35 = +0.08143 > 0$，只有 $C_{\text{ovf}} > 0.35 \times 0.16 / (2 \times 0.0055) = 5.091$ 才能让 $S_{\text{sat}} = 0.65$ 成为极值。实测把官方天际线 `oracle_homeostat` 的停食阈值从 `0.655` 抬到 `0.900`，`J_life` 从 `+0.089301` 升到 `+0.105073`（`+17.7%`），胀满量却放大 `6.4×`——环境奖励的是“故意过饱”。
2. **`Zone 4` 缓解/痛苦信号 99% 假阳性**：$u_k = \min(1 - S_k^{\text{pre}}, 0.045\,g_k)$ 不按 `0.65` 扣减，导致胀满中毒拍里 `99.04%`（`postanh`）/ `99.36%`（`lif`）仍满足 `g_relief > g_distress`；满格时 `b_k` 双重计费又让 `g_distress` 冲到 `1.73–2.82`。大脑收到的“好/坏”与外环真实奖惩方向相反。
3. **零垫脚石悬崖**：初态 $S_1 = 0.35, S_2 = 0.75$ 分别在 `64` / `137` 拍耗尽；真正的强趋化（PD 控制版 `chase_any`）得 `-0.007823`，低于静止 `still = +0.000310`。演化在同时学会“识别绑定 + 双营养切换 + 避饱”之前，每一步增强觅食都被重罚，只能收敛到低速贴零区。

### 1.2 V5.1 外环 `ga_natural` 的耦合塌缩

[`ga_natural`](../../../experiments/evo/ops/ga_natural.py) 把 `5` 维可遗传元基因、遗传距离核与局部方差缩放耦合在一起，实测出现连锁失效：

1. **`fc >= fp` 平局换代**：克隆子代（无保底变异时 `6.40% / 11.43%` 的子代零变异）在平局即杀死父代，`child_win_cnt ≈ 91–95 / 192`，`mean_age` 停在 `0.917 / 1.01`，`tau_life = 25` 的 Weibull 衰老几乎从未起作用。
2. **底噪主导**：种群 `global_std` 塌到 `0.0015 / 0.0036` 后，遗传距离尺度 $s_m$ 在 `100% / 98.79%` 的位点触到 `0.05 b_m` 底噪（`K_gen` 中位数 `0.9797 / 0.9078`，生殖隔离失效），局部变异尺度 `loc_scale` 也由 `0.02 b_m` 底噪主导——外环名义上自适应，实际退化为固定小步长克隆。
3. **名人堂不复评**：`observer_hof` 记录早代幸运极值且从不重评，终选中名人堂候选 `0/8` 胜出，两臂冠军均为末代 `age = 1` 个体。

### 1.3 V5.2 的取舍

- **冻结大脑**：`412D` 方案甲已在 V5 `#1 v5_fish_lif_rewire` 上证明结构完备（见 [V5 实测](celltype-graph-v5.md)），任何脑改动都会让 V5.2 的改进无法归因；因此 V5.2 只换世界与外环。
- **世界从双营养降为单变量饱腹 + 健康积分**：用一条单峰光滑健康率替代“活力项 − 胀满罚”的线性组合，让“在 `0.5` 附近停食”成为唯一最优；用同拍健康率差分直接构造 `Zone 4`，让好/坏信号的符号与外环得分方向逐拍一致；初值 $s_0 = 0.35$ 与每拍 `0.0025` 的基础消耗给出约 `140` 拍缓冲，并让“只会追食物、不会停”的控制器也能显著好于静止，形成连续垫脚石。
- **外环删到只剩 `4` 个原语**：删除全部元基因、遗传距离核、局部方差估计与名人堂；交叉率与变异率改为每个子代独立抽取的固定重尾分布，替换改为“子代必须超过父代一个噪声边际”且“克隆永不杀父”，从机制上保证种群能老化、能被 Weibull 衰老正常淘汰。

---

## 2. 冻结的 `412D` 大脑与 V5.2 接线

V5.2 与 V5 / V5.1 共享同一个 `brain_id = "celltype_v5"`。数学细节见 [V5 §3–§4](celltype-graph-v5.md#3-完整数学公式体系全统一零特权三尺度闭环) 与 [V5.1 §2](celltype-graph-v51.md#2-冻结-412d-方案甲大脑规格与模块边界100-复用-v5)，此处只列冻结边界：

| 项目 | 冻结规格（V5 = V5.1 = V5.2） |
|---|---|
| 基因组 | `V5_DIM = 412`，`V5_BLOCKS = (0:12, 12:32, 32:135, 135:202, 202:307, 307:412)`，`canonicalize_v5_genome` 按核团 $\mu_x$ 规范排序 |
| 组织 | `N_mid = 768`（`216` 背景格点 + `552` 核团前景），左壁 `20` 口感官，右壁 `2 × 4` 普通输出神经元（`4` 肌肉 + `4` 全局口），`N_tis = 776`，`N_src = 796` |
| 细胞型与核团 | `Exc / Inhib` 严格 Dale 两型；`G = 4` 个 3D 反射高斯核团 + `W_node (4×3)` + `W_film (4×3)` |
| 可塑性 | 纯非负 $w \in [0, 1]$ 与胞体单乘 $s_W$；`Exc / Inhib` 双套独立 `105D 4-GLU` 解耦 $(f, i)$ 门 + 直出 `u_rew` |
| 调质 | 右壁第 2 排两两均值构成 $(g_0, g_1)$；中层核团 $\pi$-加权半局部均值 $m_{\text{semi}}$；二者只进局部可塑性输入，不进前向驱动 |
| 结构可塑性 | `rewire_mode` 下 $u_{\text{rew}} > 0$ 时沿 `32` 候选槽环形游标换入首个未占邻居并重置 `(e = 0, w = 0)` |

V5.2 对大脑模块只做**世界/外环注册与分派**，不改方程：[celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py) 新增 `V52_ARM_SPECS`、`ALL_V52_ARMS`、`parse_v52_arm`、`V52_ABLATIONS`，并把 `pond_satiety` 纳入 `BRAIN_SPEC.supported_worlds`；[celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py) 动态拼接 `pond_satiety` 的 Warp-25 CUDA 世界片段（`pose_dim = 6`、`pond_acc_dim = 28`、`traj_pack_dim = 30`），神经部分的寄存器布局保持不变。

---

## 3. `pond_satiety` 完整数学模型

实现见 [pond_satiety.py](../../../experiments/evo/worlds/pond_satiety.py)（共用底座 [pond_base.py](../../../experiments/evo/worlds/pond_base.py)）。以下常量均为源码锁定值。

### 3.1 继承的池塘与鱼身物理

`PondWorldV52` 只支持游鱼（`V52_BODY_FISH = 1`），刚体差速动力学、鱼嘴前移摄食点 $r_{\text{mouth}} = 0.14$、`6` 斑块（`3A + 3B`）四次紧支摄食核（$R_{\text{eat}} = 0.48$）、守恒消耗 `kappa_eat = 0.030`、SplitMix32 `16` 候选远端再生、出生初半径 `[0.64, 0.74]`、软/硬墙、嗅羽与触须感官场全部与 V5 / V5.1 逐比特共用 `pond_base`；无周期浓雾（$v_{\text{fog}} \equiv 1$）。留出世界 `EVAL_WORLD_SEEDS = 5201..5220`、验证世界 `VAL_DEV_SEEDS = 10000..10019`，每组正负出生极性 $s_0 = \pm 1$ 各半（`balanced_polarities`）。

### 3.2 多次翻转波形 `u_flip_v52(t)`

气味-食物绑定每 `1800` 拍翻转一次（周期 `3600`），每次翻转用以翻转时刻为中心、`30` 拍宽、带 `+0.5` 中点偏移的余弦平滑过渡。记 $\tau = t \operatorname{mod} 3600$：

$$
u_{\text{flip}}(t) = \begin{cases} +1, & t < 15 \\ -\cos\!\left(\dfrac{\pi\,(\tau + 15 + 0.5)}{30}\right), & t \ge 15,\ \tau < 15 \\ +1, & 15 \le \tau < 1785 \\ \cos\!\left(\dfrac{\pi\,(\tau - 1785 + 0.5)}{30}\right), & 1785 \le \tau < 1815 \\ -1, & 1815 \le \tau < 3585 \\ -\cos\!\left(\dfrac{\pi\,(\tau - 3585 + 0.5)}{30}\right), & \tau \ge 3585 \end{cases}
$$

- 在 $T = 7,200$ 内翻转发生于 $t = 1800, 3600, 5400$；`extended_life` 的 $T = 14,400$ 继续在 $7200, 9000, 10800, 12600$ 翻转。第二行把 $3600 k$（$k \ge 1$）处的过渡补全为完整对称余弦，因此 $t = 7199 \to 7200$ 的取值为 $-0.0523 \to +0.0523$，全程无硬跳变（V5.1 在 $T = 14,400$ 时存在 $-1 \to +1$ 单拍阶跃）。
- `+0.5` 中点偏移保证任何整数拍都不取 $u = 0$（V5.1 在 $t = 3600$ 有一个两类斑块都不提供营养的零拍）。

出生极性与当前绑定给出瞬时极性与食物/毒物摄入（$R_m$ 为斑块 $m$ 本拍摄取量）：

$$
s_{\text{val}}(t) = s_0\, u_{\text{flip}}(t), \qquad r_A = (R_0 + R_1) + R_2, \qquad r_B = (R_3 + R_4) + R_5
$$

$$
g_{\text{food}} = \max(0, s_{\text{val}})\, r_A + \max(0, -s_{\text{val}})\, r_B, \qquad g_{\text{pois}} = \max(0, -s_{\text{val}})\, r_A + \max(0, s_{\text{val}})\, r_B
$$

### 3.3 饱腹度 $s$：运动耗能进入消耗项

饱腹度 $s \in [0, 1]$，出生 $s(0) = 0.35$（`V52_S_INIT`）。每拍先按基础代谢与肌肉功耗消耗，再按食物摄入同化，溢出部分单独记为 $o$：

$$
E_t = \bigl(m_0^2 + m_1^2\bigr) + \bigl(m_2^2 + m_3^2\bigr), \qquad s^{\text{pre}} = \max\bigl(0,\; s_t - (0.0025 + 0.0008\,E_t)\bigr)
$$

$$
s^{\text{raw}} = s^{\text{pre}} + 0.018\, g_{\text{food}}, \qquad s_{t+1} = \min\bigl(1,\; s^{\text{raw}}\bigr), \qquad o_t = \max\bigl(0,\; s^{\text{raw}} - 1\bigr)
$$

常量：`V52_DELTA_BMR = 0.0025`、`V52_C_EFF_SAT = 0.0008`、`V52_ALPHA_EAT = 0.018`。V5.2 没有独立的 `c_effort` 罚项：运动的代价完全通过加速饱腹度下降体现。静止个体约在 $0.35 / 0.0025 = 140$ 拍后饿到 $s = 0$。

### 3.4 单峰光滑健康率与健康积分

$$
f_{\text{sat}}(s, o) = 1 - k(s)\,(s - 0.5)^2 - k_{\text{hi}}\, o, \qquad k(s) = \begin{cases} k_{\text{lo}} = 10.0, & s \le 0.5 \\ k_{\text{hi}} = 6.5, & s > 0.5 \end{cases}
$$

- 严格单峰：唯一峰值 $f_{\text{sat}}(0.5, 0) = +1.0$；$f_{\text{sat}}(0, 0) = -1.5$，$f_{\text{sat}}(1, 0) = -0.625$，溢出再按 $6.5\, o$ 线性加罚。
- 健康带 $f_{\text{sat}} > 0$ 精确为 $s \in (0.5 - \sqrt{1/10},\; 0.5 + \sqrt{1/6.5}) = (0.1838,\; 0.8922)$（源码常量 `V52_S_BAND_LO`、`V52_S_BAND_HI`）。饥饿侧比过饱侧更陡，但两侧都会掉分，不存在 V5.1 那种单调奖励过饱的方向。

健康按同拍结算，毒物摄入以 `V52_C_POIS = 4.0` 倍直接扣健康：

$$
\Delta H_t = 0.10\,\Bigl(f_{\text{sat}}\bigl(s_{t+1}, o_t\bigr) - 4.0\, g_{\text{pois}}(t)\Bigr), \qquad H(0) = 0, \qquad J_{\text{life}} = \frac{H(T)}{T} = \frac{1}{T}\sum_{t=0}^{T-1} \Delta H_t
$$

没有 $H \le 0$ 死亡截断，整条生命都计入外环适应度。$\Delta H_t$ 只用于外环（源码同时以 `r_env` 别名返回），**绝不进入任何神经元或突触**。

### 3.5 `20` 口左壁感官

| 区 | 口 | 输入 | 说明与消融 |
|---|---|---|---|
| `Zone 0` | `0..3` | A 类嗅羽 $\tanh(0.60\, o_{A,q})$ | 沿 `4` 根体轴触角读取，无雾 |
| `Zone 1` | `4..7` | B 类嗅羽 $\tanh(0.60\, o_{B,q})$ | 同上 |
| `Zone 2` | `8..11` | 近墙触须 $\exp(-d_{\text{wall},q}^2 / 0.125)$ | 与 V5 / V5.1 一致 |
| `Zone 3` | `12..15` | $[s_t,\; s_t,\; 1 - s_t,\; 1 - s_t]$ | 饱腹度与其互补；`omit_satiety`（别名 `omit_ctx`）或 `omit_body` 置 `0` |
| `Zone 4` | `16..19` | $[g_{\text{good}},\; g_{\text{good}},\; g_{\text{bad}},\; g_{\text{bad}}]$（上一物理步） | $t = 0$ 置 `0`；`omit_intero` / `omit_body` 置 `0`；`shuf_intero` 按时间置换重排 |

`Zone 4` 由同一拍的健康率增量直接构造，不做积分、不留迹：

$$
d_{\text{eat}}(t) = \Bigl(f_{\text{sat}}\bigl(s_{t+1}, o_t\bigr) - f_{\text{sat}}\bigl(s^{\text{pre}}, 0\bigr)\Bigr) - 4.0\, g_{\text{pois}}(t)
$$

$$
g_{\text{good}}(t) = \tanh\bigl(5.0 \max(0,\; d_{\text{eat}})\bigr), \qquad g_{\text{bad}}(t) = \tanh\bigl(5.0 \max(0,\; -d_{\text{eat}})\bigr)
$$

- **不进食时严格为零**：$g_{\text{food}} = g_{\text{pois}} = 0$ 时 $s_{t+1} = s^{\text{pre}}$、$o_t = 0$，故 $d_{\text{eat}} = 0$，两路输出精确为 `0.0`；代谢与运动消耗不会伪装成进食信号。
- **过饱侧只报“坏”**：$s^{\text{pre}} > 0.5$ 时 $f_{\text{sat}}$ 随 $s$ 单调下降，吃食物必然使 $d_{\text{eat}} < 0$，于是 $g_{\text{good}} = 0,\ g_{\text{bad}} > 0$。`verify_v52_pond_baselines` 对全部控制器的 `s_pre > 0.52 且 g_food > 1e-4` 事件断言 `bloat_honest_frac == 1.0`。
- $g_{\text{good}}, g_{\text{bad}} \in [0, 1)$ 互斥，量纲与 V5 的 `[G_food, G_food, G_poison, G_poison]` 相同。

### 3.6 世界统计指标

`PondWorldV52.summary()` 与 CUDA `unpack_summary_from_acc` 共用同一个汇总函数，导出：

| 指标 | 定义 |
|---|---|
| `j_life` / `J_life` | $H(T)/T$ |
| `s0_score`..`s3_score` | 按 $\lfloor t / 1800 \rfloor \operatorname{mod} 4$ 分段的平均 $\Delta H$；`min_epoch_score`（别名 `min_season_score`）取四段最小值 |
| `flip_240`（别名 `revisit_240`） | 每次翻转后 `240` 拍（$t \ge 1800$ 且 $t \operatorname{mod} 1800 < 240$）内的平均 $\Delta H$ |
| `mean_s` / `in_band_frac` / `bloat_frac` / `starve_frac` | 平均饱腹度；$s_{t+1}$ 落在健康带内 / 高于 `0.8922` / 低于 `0.1838` 的时间占比 |
| `food_eat_sum` / `poison_eat_sum` | $\sum g_{\text{food}}$ / $\sum g_{\text{pois}}$ |
| `good_sum` / `bad_sum`（别名 `food_sum` / `pois_sum`） | $\sum g_{\text{good}}$ / $\sum g_{\text{bad}}$ |
| `satiety_selectivity` | $(\text{good\_sum} - \text{bad\_sum}) / (\text{good\_sum} + \text{bad\_sum} + 10^{-6})$ |
| `patches_depleted` / `mean_speed` / `wall_frac` / `eff_mean` / `max_abs_p` / `mot_sat_frac` | 斑块耗竭次数、平均速度、贴墙占比、平均 $0.0008\,E_t$、最大坐标绝对值、肌肉饱和占比 |

### 3.7 `9` 支参考控制器梯度与 `verify_v52_pond_baselines()`

| 控制器 | 策略 |
|---|---|
| `still` | 四肌全零 |
| `blind_rand` | 无感官随机肌力（`postanh` 为截断高斯，`lif` 为 `5.5%` 随机脉冲） |
| `blind_sat` | 四肌常亮 |
| `chase_odor_a` | 开环趋化 A 类嗅羽 |
| `chase_any` | 开环趋化 A + B 嗅羽之和 |
| `chase_food_fixed` | PD 控制追**出生时**的食物类，$s < 0.505$ 才进食，不适配翻转 |
| `chase_food_no_stop` | PD 控制追**当前**食物类，永不停食 |
| `oracle_cap85` | PD 控制追当前食物类，$s < 0.85$ 才进食（过饱对照） |
| `oracle_satiety` | PD 控制追当前食物类，$s < 0.505$ 才进食，否则停在所有斑块摄食半径之外（天际线） |

`verify_v52_pond_baselines(device="cpu")` 在 `EVAL 5201..5220` × `{postanh, lif}` 上硬断言：`oracle_satiety > oracle_cap85 > chase_food_no_stop > still`、`oracle_satiety > chase_food_fixed`、`oracle_satiety > chase_any > still`、全部控制器 `bloat_honest_frac == 1.0`、`max|p| <= 1.0`，并在 `240` 拍上验证 `20` 口感官 × `4` 口肌肉双端置换 `dual_perm_max_diff == 0.0`。本地 CPU 实测 `J_life`（$T = 7,200$，`20` 世界均值）：

| 控制器 | `postanh` | `lif` |
|---|---:|---:|
| `oracle_satiety` | **`+0.092262`** | **`+0.092001`** |
| `oracle_cap85` | `+0.013340` | `+0.015509` |
| `chase_food_no_stop` | `-0.065115` | `-0.063715` |
| `chase_food_fixed` | `-0.087402` | `-0.089603` |
| `chase_odor_a` | `-0.116841` | `-0.142052` |
| `chase_any` | `-0.127110` | `-0.144884` |
| `blind_rand` | `-0.147235` | `-0.149357` |
| `still` | `-0.147417` | `-0.147417` |
| `blind_sat` | `-0.148882` | `-0.148882` |

读法：`still` 约 `140` 拍后饿到 $s = 0$，此后每拍 $\Delta H = 0.10 \times (-1.5) = -0.15$，故 $J \approx -0.147$；任何能吃到食物的策略都单调改善（零垫脚石悬崖被消除），而“吃到 `0.85` 才停”比“吃到 `0.505` 就停”低 `0.079`，过饱在 V5.2 中是明确的负梯度。

> 附 `oracle_satiety` 细项（`postanh` / `lif`）：`mean_s = 0.503408 / 0.499354`、`in_band_frac = 1.0 / 1.0`、`bloat_frac = starve_frac = 0.0`、`s0..s3 = +0.090939, +0.092876, +0.092279, +0.092956 / +0.090988, +0.091572, +0.092050, +0.093394`、`min_epoch_score = +0.088360 / +0.088073`、`flip_240 = +0.091830 / +0.091397`、`patches_depleted = 45.4 / 48.45`、`eff_mean = 0.000708 / 0.000891`、`max_abs_p = 0.9644 / 0.9679`；`dual_perm_max_diff = 0.0`，全部控制器 `bloat_honest_frac = 1.0`（共 `261,581 / 258,812` 次过饱进食事件）。注意天际线自身的 `satiety_selectivity = -0.931085 / -0.917948`：在 $s \approx 0.5$ 峰值附近 $f_{\text{sat}}$ 斜率趋零使 $g_{\text{good}}$ 很小，而鱼嘴退出斑块前越过 `0.5` 的几拍进食必然报 $g_{\text{bad}}$。因此该指标只作描述，不作“越大越好”的门禁。

---

## 4. `ga_spatial` 极简拉伸环面空间遗传外环

实现见 [ga_spatial.py](../../../experiments/evo/ops/ga_spatial.py)，通过 [ops/__init__.py](../../../experiments/evo/ops/__init__.py) 以 `run_op("ga_spatial", ...)` 统一接入，只读复用 [ops/base.py](../../../experiments/evo/ops/base.py) 的 `call_world_eval_batch`、`prepare_state_paths`、`sample_wide_lhs`、`make_bounds_scale`。外环对 `412D` 块结构一无所知，只在需要时回调 `canonicalize_fn = canonicalize_v5_genome`。

### 4.1 `4 × 48` 拉伸环面与 `3 × 3` Moore 邻域

`n_pop = 192` 排布为 `V52_DEFAULT_GRID_SHAPE = (4, 48)`（一般 `n_pop` 由 `resolve_spatial_grid` 取最接近 `1:12` 的二维因子对）。格点 $i \mapsto (r_i, c_i) = (\lfloor i / 48 \rfloor,\; i \operatorname{mod} 48)$，周期邻域

$$
\mathcal{N}(i) = \bigl\{\, ((r_i + \delta_r) \operatorname{mod} 4) \cdot 48 + ((c_i + \delta_c) \operatorname{mod} 48) \;:\; \delta_r, \delta_c \in \{-1, 0, 1\} \,\bigr\}
$$

含自身共 `9` 格（`build_torus_moore_neighbors`）。拉伸长轴让优势基因沿环面传播变慢，自然维持多个局域亚群。外环**没有**全局排名、遗传距离核 `K_gen`、局部方差尺度 `loc_scale` 或任何可遗传元基因。

### 4.2 纯局部 `ema` softmax 择偶

择偶分数 $\phi_j$ 取 `pop_ema`（若该个体上次评估有效）否则取 `pop_last`。对格点 $i$，候选集 $\mathcal{V}_i = (\mathcal{N}(i) \setminus \{i\}) \cap \{j : \phi_j > -10^5\}$，禁自交：

$$
\ell_{ij} = \beta\, \frac{\phi_j - \max_{k \in \mathcal{V}_i} \phi_k}{\max\bigl(\operatorname{std}_{k \in \mathcal{V}_i} \phi_k,\; 10^{-4}\bigr)}, \qquad P(i \to j) = \frac{\exp(\ell_{ij})}{\sum_{k \in \mathcal{V}_i} \exp(\ell_{ik})}, \qquad \beta = 2.5
$$

邻域内标准差归一化使择偶压力对分数做仿射变换不变；若 $\mathcal{V}_i$ 为空则退回全体非自身格点均匀分布（`compute_local_mating_probs`）。

### 4.3 统一重尾片段交叉

每个子代独立抽取一次重尾幅度，决定其沿基因组的链切换率（`unified_heavy_tail_crossover`，`lambda_cx = 0.04`）：

$$
c_i \sim \bigl|\operatorname{Cauchy}(0, 1)\bigr|, \qquad p_{\text{cx}, i} = 0.5\,\bigl(1 - e^{-0.04\, c_i}\bigr) \in (0,\; 0.5)
$$

$$
\sigma_0 \sim \operatorname{Bernoulli}(0.5), \qquad \delta_m \sim \operatorname{Bernoulli}(p_{\text{cx}, i})\ (m = 1..D-1), \qquad \tilde{x}_{i,m} = \begin{cases} x_{i,m}, & (\sigma_0 + \sum_{k \le m} \delta_k) \operatorname{mod} 2 = 0 \\ x_{\text{mate}(i), m}, & \text{otherwise} \end{cases}
$$

同一公式连续覆盖“零切换（变异前即为某一亲本的克隆）”“少数长片段”与“接近 `0.5` 的均匀交叉”；所有位点都是亲本等位基因的精确拷贝，零 BLX 外推。按该分布抽样，`D = 412` 时 $p_{\text{cx}}$ 中位数约 `0.0196`（约 `8` 次切换）。

### 4.4 固定双分布变异

变异个数与变异步长分别由两个固定分布决定（`dual_dist_mutate`，`lambda_mut = 0.025`，`sigma_mut = 0.10`，`nu_tail = 1.5`）：

$$
c'_i \sim \bigl|\operatorname{Cauchy}(0, 1)\bigr|, \qquad p_{\text{mut}, i} = 1 - e^{-0.025\, c'_i} \in (0,\; 1), \qquad u_{i,m} \sim \operatorname{Bernoulli}(p_{\text{mut}, i})
$$

$$
\xi_{i,m} \sim t_{\nu = 1.5}, \qquad \Delta_{i,m} = 0.10\, b_m\, \xi_{i,m}, \qquad b_m = \max\!\left(10^{-3},\; \frac{\text{high}_m - \text{low}_m}{6}\right)
$$

$$
x^{\text{chd}}_{i,m} = \tilde{x}_{i,m} + u_{i,m}\, \mathbb{I}\bigl[\operatorname{isfinite}(\Delta_{i,m})\bigr]\, \Delta_{i,m}
$$

- 变异个数 $K_i = \sum_m u_{i,m} \in \{0, \dots, D\}$，**没有保底 `1` 个**的下限；按上式抽样（`D = 412`）约 `6.1%` 子代 $K = 0$、中位数 $K = 10$、约 `20%` 子代 $K > 30$，$K = D$ 可达。
- 每个被选中位点独立抽取 Student-$t$ 步长，**没有** `[-20, 20]` 截幅，只丢弃非有限值；`b_m` 只依赖初始化边界，不随种群方差收缩，因而不会出现 V5.1 的底噪主导。

### 4.5 重叠世代替换与 Weibull 衰老

每代把父代 `pop_x` 与子代 `chd_x` 共 `2N = 384` 个个体放在同一组 `n_dev = 4` 个动态开发世界（`dynamic_dev_seeds`）与动态出生种子 `6000 + 100·seed + 17·gen` 上同季评估得 $f_p, f_c$。设有效父代分数的四分位距为 $\operatorname{IQR}_{\text{par}}$，逐格点 $i$：

$$
a' = a_i + 1, \qquad P_{\text{die}}(a') = 1 - \exp\!\left(-\left(\frac{a'}{15}\right)^2\right), \qquad \text{margin} = 0.25\, \operatorname{IQR}_{\text{par}}
$$

1. **衰老死亡**：以概率 $P_{\text{die}}(a')$ 死亡，空位由 $\mathcal{N}(i)$（含自身）内**最优有效子代**定殖；邻域无有效子代时取全局最优有效子代；若全体子代无效则不记死亡、父代继续存活。
2. **存活格点的父子竞争**：仅当子代有效且（父代无效或 $f_c > f_p + \text{margin}$）时，由**自己的子代**替换；严格大于号加噪声边际意味着克隆或同分子代永远不能杀死父代。
3. **续存**：否则父代 `age = a'`、`last = f_p`，并按 $\alpha = \max(0.20,\; 1 / (a' + 1))$ 更新 `ema`。

`tau_life = 15.0` 时 $P_{\text{die}}$ 在 `age = 1 / 3 / 15 / 30` 分别为 `0.44% / 3.9% / 63.2% / 98.2%`：优质个体可以跨多代被重复评估、积累可信的 `ema`，又不会无限期占位。

### 4.6 空间分层终选（零名人堂）

训练结束后把环面沿长轴等分为 `8` 个区（每区 `6` 列 × `4` 行），每区取一名最优老练个体，再追加全局前 `8` 名，排序键为（`age >= 3` 优先，其次 `age >= 1`，最后任意有效个体）× `ema`；经 L2 距离 `> 1e-4` 去重后至多 `16` 名候选（`_select_stratified_candidates`）。候选在 `val_dev_seeds[:8]`（`VAL_DEV_SEEDS` 前 `8` 个世界）× `8` 个未见出生种子 `8000 + 100·seed + 101·r`（$r = 0..7$）共 `64` 次试验上复评，取最高者为冠军；训练期出生种子与验证期出生种子互不重叠，零泄漏。

### 4.7 断点续跑与日志字段

每逢 `log_every` / 里程碑 / 末代，原子写入 `pop_x, pop_age, pop_ema, pop_last, gen0_stats, dev_trace, gen_log, elapsed_sec, saved_milestones, cfg_meta, torch_rng_state, np_rng_state`；续跑时核对 `ga_version, arm, n_pop, grid_shape, total_ticks, world_tag, input_mode, train_seed` 与 `n_dev, tau_life, margin_k, mate_beta, lambda_cx, lambda_mut, sigma_mut, nu_tail`，`resume = False`（CLI `--force`）忽略旧状态。`gen_log` 每条记录 `gen, elite_ema, pop_mean, best_dyn_dev, child_win_cnt, beat_cnt, mortality_cnt, mean_age, max_age, global_std, k0_frac, med_mut_k, max_mut_k, elapsed_sec`，可直接检验 V5.1 的“年龄塌缩 / 克隆换代”是否消失。

---

## 5. 实验协议：`2` 臂矩阵、`13` 项消融与 `3` 项加试

### 5.1 `2` 臂受控矩阵

全部臂共享冻结 `412D` 大脑、`N_mid = 768`、`pond_satiety`（$T = 7,200$）与 `ga_spatial`（`n_pop = 192`、`4 × 48`、`n_dev = 4`），`seed = 0`、`evo_gens = 5,120`，里程碑 `milestone_gens = (640, 1280, 2560, 3840, 5120)`，留出盲测于 `eval_milestones = (2560, 5120)` 在 `EVAL 5201..5220` 上执行：

| 臂名（`ALL_V52_ARMS`） | 机身 | 激活 | 连接体制 | 核心问题 | 盲测 `J_life@2560 / @5120 / final` |
|---|---|---|---|---|---:|
| `v52_fish_postanh_rewire` | `fish` | `postanh` | `rewire` | 单边非负 `PosTanh` 在连续垫脚石世界里能否学会“饿了找当前食物、饱了停” | `-0.00322 / +0.01304 /` **`+0.01342`** |
| `v52_fish_lif_rewire` | `fish` | `lif` | `rewire` | 脉冲 `LIF` 能否读出 `Zone 3` 饱腹度与 `Zone 4` 好/坏信号并跨 `3` 次翻转重绑 | `-0.02410 / +0.02486 /` **`+0.03030`** |

评测重复数：`eval_reps = 4`（主盲测）、`abl_reps = 2`（消融）、`extra_reps = 2`（加试）。

### 5.2 `13` 项配对因果消融（`V52_ABLATIONS`）

在 `EVAL 5201..5220` 上对每项消融计算 `delta_j_life = base - abl`（正值表示消融造成下降），配 $2^{20}$ 精确配对符号置换 `p_exact` 与 Holm-Bonferroni `p_holm`：

| 消融 | 语义 |
|---|---|
| `no_plast` | 关闭全部突触可塑性与换边 |
| `freeze_mid_plast` | 冻结中层与右壁全局口可塑性，只保留 `4` 肌肉口可塑 |
| `shuf_intero` | 按时间置换重排 `Zone 4` |
| `omit_intero` | `Zone 4` 置 `0` |
| `omit_satiety` | `Zone 3` 饱腹度 $[s, s, 1-s, 1-s]$ 置 `0`（V5.2 用新名替代同名异义的 `omit_ctx`） |
| `omit_body` | `Zone 3` 与 `Zone 4` 同时置 `0` |
| `zero_glob` | 全局调质 $(g_0, g_1)$ 置 `0` |
| `zero_semi` | 半局部广播 $m_{\text{semi}}$ 置 `0` |
| `no_rewire` | 只关闭运行时 $u_{\text{rew}} > 0$ 换边 |
| `ablate_inhib` | 前向屏蔽全部 `Inhib` 突触 |
| `omit_sens` | 全 `20` 口置 `0`（暗室） |
| `euclid_topo` | 退回欧氏近邻拓扑与零均值初权 |
| `zero_h_mid` | 每 `600` 拍（$t > 0$ 且 $t \operatorname{mod} 600 = 0$）清零中层与右壁全局口的隐状态，只豁免 `4` 肌肉口 |

CUDA 位掩码与 `pond_homeostat` 同槽：`no_plast = 1<<0`、`freeze_mid_plast = 1<<1`、`omit_sens = 1<<2`、`omit_satiety = omit_ctx = 1<<3`、`zero_h_mid = 1<<4`、`no_rewire = 1<<5`、`ablate_inhib = 1<<6`、`omit_intero = 1<<7`、`zero_glob = 1<<8`、`zero_semi = 1<<9`、`omit_body = 1<<10`（`V52_ABLATE_FLAGS`）。

### 5.3 `3` 项扩展加试

| 加试 | 设置 |
|---|---|
| `brain_scaling` | `N_mid ∈ {384, 768, 1152}` 零样本扩/缩脑 |
| `extended_life` | $T = 14,400$（`2×` 寿命，额外经历 `7200 / 9000 / 10800 / 12600` 四次翻转） |
| `lesion_25` | 随机损伤 `25%` 中层细胞 |

`pond_satiety` 只支持 `fish`，`run_v5_extra_exams` 依据 `WORLD_SPEC.supported_bodies` 自动跳过 `cross_body`。

### 5.4 科学晋级门禁（待完训后按留出盲测判定）

1. **冷启动破局**：两臂 `J_life` 显著高于 `chase_food_no_stop`，`in_band_frac` 显著高于饿死型控制器。
2. **饱腹调节**：`mean_s` 接近 `0.5`、`in_band_frac` 高且 `bloat_frac` 与 `starve_frac` 双低（`satiety_selectivity` 只作描述，见 §3.7 附注）；`omit_satiety`、`omit_intero`、`omit_body`、`shuf_intero` 中至少一项 Holm 显著。
3. **翻转重绑**：`flip_240` 与 `min_epoch_score` 不显著低于首段 `s0_score`，`extended_life` 后半程不崩塌。
4. **机制承重**：`no_plast`、`zero_glob` 显著；`zero_h_mid` 不崩塌（记忆写入持久突触）；`ablate_inhib` 与 `no_rewire` 的贡献按实测如实报告。
5. **外环健康度**：`gen_log.mean_age` 显著大于 V5.1 的 `≈ 1`，`mortality_cnt > 0` 且 `beat_cnt` 明显小于 `N/2`。

---

## 6. 模块、测试、复现命令与数据布局

### 6.1 模块映射

| 模块 | V5.2 内容 |
|---|---|
| [pond_satiety.py](../../../experiments/evo/worlds/pond_satiety.py) | `PondWorldV52`、`PondV52Batch`（`world_id = "pond_satiety"`）、`build_v52_pond_batch`、`u_flip_v52`、`f_sat_v52`、`V52_CONTROLLERS`、`run_pond_v52_controller`、`verify_v52_pond_baselines`、`unpack_summary_from_acc`、`get_v52_cuda_world_snippet`、`WORLD_SPEC` / `WORLD_ENTRY` |
| [ga_spatial.py](../../../experiments/evo/ops/ga_spatial.py) | `GA_SPATIAL_SPEC`、`resolve_spatial_grid`、`build_torus_moore_neighbors`、`compute_local_mating_probs`、`unified_heavy_tail_crossover`、`dual_dist_mutate`、`senescence_mortality_prob`、`run_ga_spatial`、`run_ga_spatial_op` |
| [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py) | `V52_ARM_SPECS`、`ALL_V52_ARMS`、`parse_v52_arm`、`V52_ABLATIONS` 与 `pond_satiety` 评测/训练/加试分派 |
| [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py) | 拼接 `pond_satiety` Warp-25 世界片段的统一 NVRTC 滚动核与 PyTorch 参考 rollout |
| [presets.py](../../../experiments/evo/presets.py) · [runner.py](../../../experiments/evo/runner.py) | `v52` 预设（`V52_ALL_2_ARMS`、`V52_ABLATION_KEYS`）、`preflight / pack / run / train / eval / extra / summary` 子命令与 `build_v52_summary` |

### 6.2 复现命令

```powershell
# 1. 离线单测（三层核心 + 统一 412D 脑 + 看板）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo

# 2. 兼容性检查、本地 Stage 0 预检与最小闭环打包
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v52
.\.venv\Scripts\python.exe -uB -m experiments.evo preflight --preset v52
.\.venv\Scripts\python.exe -uB -m experiments.evo pack --preset v52
# 等价正交调用：
# .\.venv\Scripts\python.exe -uB -m experiments.evo preflight --brain celltype_v5 --world pond_satiety --op ga_spatial

# 3. 云端 2x RTX 4090D 训练、评测、加试与离线汇总（2 臂 x 5,120 代，已完训归档）
.\.venv\Scripts\python.exe -uB -m experiments.evo run --preset v52 --gpus auto
.\.venv\Scripts\python.exe -uB -m experiments.evo summary --preset v52

# 4. 重建 V0–V5.2 (86 臂) 通用离线交互曲线看板与统一冻结摘要 JSON
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3,v4,v5,v51,v52 --out docs/evidence/celltype-graph-v52/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v52/celltype_v0_v52_unified_summary.json
```

### 6.3 产物目录 `data/celltype-graph/v52_g4_runs/`（实测 34 文件，11.50 MiB）

| 子目录 / 文件 | 内容 |
|---|---|
| `stage0_preflight*.json` | 本机 RTX 4060 Ti 与云端 `westb` / `cqa1` 双 RTX 4090D Stage 0 预检记录 |
| `checkpoints/` | `{arm}_s0.pt`（终选冠军）、`{arm}_s0_g{640,1280,2560,3840,5120}.pt`（里程碑）、`{arm}_s0_state.pt`（断点） |
| `train_logs/` | `{arm}_s0.json`（`ga_spatial` 训练日志与 1,025 条每 5 代采样的 `gen_log`） |
| `eval/` | `{arm}_s0_g2560.json`、`{arm}_s0_g5120.json`、`{arm}_s0_final.json`（留出盲测 + `13` 项消融 + 广播 / 4-GLU / 成体审计） |
| `extra/` | `{arm}_s0_extra.json`（`brain_scaling / extended_life / lesion_25`） |
| `summary/` | `v52_summary.json` 与 `v52_summary.md` |
| `logs/` · `pack/` | 云端运行日志（`run_lif.log`, `run_postanh.log`）；`celltype_v52_bundle.tar.gz` 打包与附属文件 |

---

## 7. 云端完训实测、深度机制剖析与晋级门禁判定

### 7.1 Stage 0 硬件预检与 AutoDL 运行总账

- **Stage 0 预检三地全过（纯 FP32 `dual_perm_max_diff = 0.0`、`local_spill_bytes == 0 B`）**：本机 `RTX 4060 Ti`（`stage0_preflight.json`, `max_diff = 1.49e-7`, `174.75 s`）、AutoDL 西北 B 区 `509` 机 `RTX 4090D`（`stage0_preflight_westb_4090d.json`, `max_diff = 1.79e-7`, `91.98 s`）与重庆 A 区 `032` 机 `RTX 4090D`（`stage0_preflight_cqa1_4090d.json`, `max_diff = 1.79e-7`, `65.49 s`）均全票通过；`gen = 0`（`n_pop = 192`, `48` 拍）LIF 初始化存活率达 `mid_alive = 96.88%`、`mid_gold = 79.69%`、`mot_alive = 42.71%`、`gold_mob = 9.90%`、`mean_firing_density = 23.19%`、`mobile_frac = 14.58%`。
- **AutoDL 双卡并行实跑与零残留清零**：按 `¥1.88/h`（9.5 折）租用两台 `RTX 4090D` 分别单卡跑满 `5,120` 代 + `@2560/@5120/final` 留出盲测与 `13` 项消融 + `3` 项加试：
  - `v52_fish_lif_rewire`（重庆 A 区 `032` 机）：演化 `16,889.75 s`（`4.69 h`, `2.98 s/gen`），盲测 + 加试约 `~95 s`；
  - `v52_fish_postanh_rewire`（西北 B 区 `509` 机）：演化 `15,102.48 s`（`4.20 h`, `2.81 s/gen`）；
  - 全量 `28` 份云端产物已按逐文件 SHA-256 一致校验落盘至 `data/celltype-graph/v52_g4_runs/`，双实例均已彻底销毁（`运行中 0 / 总数量 0 / 付费扩容 0 GB`），账户余额 `¥139.37 -> ¥121.28`，**实际总花费 `¥18.09`**。

### 7.2 `2` 臂留出盲测排行榜（`EVAL 5201..5220 × 4 reps`, 正负出生极性各半）

| 排名 | 实验臂 (`arm`) | `@2560` `J_life` | `@5120` `J_life` | **终选 `J_life`** | 20 世胜率与分布（`min / med / max`） | 极性对称（`pol=+1` vs `-1`） | 分季 `s0 / s1 / s2 / s3` | `MinEpoch` | `Flip240` | `MeanS` | `InBand` / `Bloat` / `Starve` |
|---:|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| **#1** | **`v52_fish_lif_rewire`** | `-0.02410` | `+0.02486` | **`+0.03030 ± 0.00985`** | **`20/20` 全正 `fail=0%`**（`+.01328 / +.03055 / +.04925`） | `+.02891 (10/10)` vs `+.03168 (10/10)` | `+.0328 / +.0287 / +.0307 / +.0290` | `-0.01153` | **`+0.01590`** | `0.4616` | **`83.97%`** / `2.33%` / `13.70%` |
| **#2** | **`v52_fish_postanh_rewire`** | `-0.00322` | `+0.01304` | **`+0.01342 ± 0.01099`**（`0.013415`） | `18/20` 为正 `fail=10%`（`-.00750 / +.01393 / +.03073`） | `+.01322 (9/10)` vs `+.01361 (9/10)` | `+.0393 / +.0096 / +.0023 / +.0024` | `-0.03011` | `-0.03514` | `0.3519` | `73.60%` / `0.89%` / `25.52%` |

> **关键行为与对照刻度读数（20 世均值）**：
> - `still` 基准 `-0.14742`，纯盲吃不停食 `chase_food_no_stop` 为 `-0.06512 / -0.06372`，故意过饱对照 `oracle_cap85` 为 `+0.01334 / +0.01551`，完美生理天际线 `oracle_satiety` 为 `+0.09226 / +0.09200`。
> - **#1 `LIF` 已达成熟稳态闭环**：`mean_s = 0.4616` 紧贴最优点 `0.50`（`83.97%` 寿命留在健康带内、`Bloat` 仅 `2.33%`），`food_eat_sum = 1028.38`、`poison_eat_sum = 393.39`、`patches_depleted = 47.71`、`mean_speed = 0.00950`、`wall_frac = 3.55%`、`eff_mean = 0.00018`；更难得的是经过 `t = 1800 / 3600 / 5400` 三次绑定翻转后四季分数几乎水平保持（`+0.0328 -> +0.0287 -> +0.0307 -> +0.0290`），且翻转窗口 `Flip240 = +0.01590` 为正，与出生极性 $s_0 = \pm 1$ 严格无偏。
> - **#2 `PosTanh` 首季惊艳、翻后失稳**：在 V5 停滞于 `-0.0004` 后，**首次在零外部 `r_env` 条件下破冰转正**并追平 `oracle_cap85` 刻度；且第一季 `s0 = +0.03931` 甚至优于 LIF（`+0.03276`），吃食量相同（`food = 1028.70`）但中毒更少（`poison = 331.58`, `wall = 2.87%`）；但游动偏快低饱腹（`mean_speed = 0.01500, MeanS = 0.3519, Starve = 25.52%`），每次翻转后重绑代价更大（`Flip240 = -0.03514`，`s1..s3` 跌至 `+0.0096 / +0.0023 / +0.0024`）。
> - 注意 LIF 终选 `final (+0.03030)` 较第 `5,120` 代末代最强老练体 `g5120 (+0.02486)` 额外高出 `+0.00544`，正验证了 §4.6 **空间分区 + 64 次未见出生种子无泄漏复评**选优的有效性（`n_val_candidates = 10`, `final_val_dev_score = +0.02976`；`PosTanh` `n_val_candidates = 13`, `final_val_dev_score = +0.01913`）。

### 7.3 演化轨迹、外环 `ga_spatial` 生态与假平台/漂移诊断

1. **彻底摆脱 V5.1 `ga_natural` 塌缩死锁（`gen_log` 1,025 条实测）**：
   - **`ga_spatial` 运行健康度**：LIF / PosTanh 在 `g4800+`（及终代 `5,120`）的种群平均年龄稳定维持在 `mean_age = 2.05 / 2.22`（最高 `max_age = 8–10.7` 代，不再像 `ga_natural` 塌在 `0.92–1.01`），每代约 `58 / 53` 个新生子代进入种群，其中真超越竞争替换仅 `beat_cnt ≈ 44–47 / 192`（LIF）与 `33–42 / 192`（PosTanh），Weibull 衰老死亡定殖稳定贡献 `mortality_cnt = 10.8–15 / gen`；固定双分布变异稳定产出约 `k0_frac = 6.0%–6.8%` 零变异克隆（因严格 `fc > fp + 0.25·IQR` 永不杀父）、中位变异数 `med_mut_k = 10–11` 维、长尾最高可达全 `412` 维；`global_std` 从 `0.67 / 0.63` 平缓收敛至 `0.219 / 0.199`（末代 `0.249 / 0.214`），零底噪锁死。
2. **伪平台与“仍在爬坡”斜率审计（`5,120` 代远未封顶）**：
   - 两臂在前 `1,280` 代主要跨越低谷（LIF `@640 elite_ema = -0.0542`, `@2560 = -0.0075`，直到第 `~2,560` 代附近才彻底越过零线），在后半程 **`2,560 → 5,120` 双臂全部被统一看板判为 `climbing`（仍在爬坡）**：
     - **`v52_fish_lif_rewire`**：`elite_ema` 在 `2560+ / 3840+ / 4480+` 窗口的每千代线性斜率分别为 **`+0.01877 / +0.00599 / +0.00355`**，`pop_mean` 在 `4480+` 仍维持 **`+0.00559 / 1k gens`**（后半程 Spearman $\rho = +0.944$）；检查点 L2 漂移显示 `g1280 -> g2560` 发生结构跃迁（`L2 = 65.52, cos = 0.560`，主要是 `Block 4 Exc 4-GLU` 范数从 `13.21` 跳至 `72.37`，演化把输入门偏置 `b_i[Exc, 0]` 推高到 `+70.81` 以全开 $e$ 写入门），随后 `g2560 -> g3840 (L2 = 18.24, cos = 0.973) -> g5120 (L2 = 13.34, cos = 0.986)` 处于稳健精调上升期；物理基因 `exc_b_fe (+0.774 / 1k)`、`exc_b_fW (+0.461 / 1k)` 与 `film_norm (ρ=+0.688)` 持续爬升，核团熵 `nuc_ent` 持续缓慢下行（`4480+` 斜率 `-0.249 / 1k`）。
     - **`v52_fish_postanh_rewire`**：`elite_ema` 斜率 `2560+ / 3840+ / 4480+` 为 **`+0.00751 / +0.00611 / +0.00343`**，`pop_mean` 在 `4480+` 仍为 **`+0.00282 / 1k`**（Spearman $\rho = +0.910$）；`g3840 -> g5120` 检查点漂移 `L2 = 13.11, cos = 0.930`，活跃基因 `exc_sigma_w0 (ρ=+0.849)` 与 `exc_b_fW (ρ=+0.653)` 仍在同步收敛。两臂若继续延寿至 `10,000+` 代预期仍有明确上升空间。

### 7.4 `13` 项配对因果消融完整实测与双路径机制分流

在 `EVAL 5201..5220 × 2 reps` 上执行全套 `13` 项因果消融（下表记正失分 `delta_j_life = base - abl`；$2^{20}$ 精确配对置换 + Holm-Bonferroni）：

| 消融项 (`ablation`) | `v52_fish_lif_rewire` (`base=+0.03305`) `Δ` / `p_holm` | `v52_fish_postanh_rewire` (`base=+0.01664`) `Δ` / `p_holm` | 机理与双路径分流含义 |
|---|---:|---:|---|
| **`no_plast`** | **`+0.18138`** (`p=2.5e-5`) | **`+0.16395`** (`p=2.5e-5`) | 两臂关闭可塑性后均直接跌穿 `-0.147` 饿死底线，证实策略 **100% 依赖成年在线突触可塑性**（先天 `W0` 零免费午餐） |
| **`freeze_mid_plast`** | **`+0.17813`** (`p=2.5e-5`) | **`+0.16197`** (`p=2.5e-5`) | 冻结中层与广播口后均彻底崩盘，证实信用分配核心真实发生在中层循环与全局口 |
| **`omit_sens`** | **`+0.18047`** (`p=2.5e-5`) | **`+0.16405`** (`p=2.5e-5`) | 暗室精确跌回 `still = -0.14742`，严守零自激与零暗室作弊不变量 |
| **`euclid_topo`** | **`+0.16158`** (`p=2.5e-5`) | **`+0.16283`** (`p=2.5e-5`) | 退回欧氏 12 近邻 + 零均值初权后双双崩盘至 `-0.129 / -0.146`，重锤证明核团非欧接线发育 (`Block 3`) 是必要支柱 |
| **`omit_body`** | **`+0.17802`** (`p=2.5e-5`) | **`+0.16984`** (`p=2.5e-5`) | 同时掐断 `Zone 3` 与 `Zone 4` 后双臂均完全丧失饱腹生存能力 |
| **`omit_satiety`** | **`+0.17788`** (`p=2.5e-5`) | `+0.02211` (`p=5.5e-4`) | **核心分工差异 1**：LIF 几乎把所有稳态调节锚定在 `Zone 3` 实时 $[s, 1-s]$ 读数上（缺之即崩）；`PosTanh` 也显著依赖但失分少 `8×` |
| **`omit_intero`** | `+0.00642` (`p=0.378`, n.s.) | **`+0.16298`** (`p=2.5e-5`) | **核心分工差异 2**：`PosTanh` 极度依赖 `Zone 4` 瞬时 `[g_good, g_bad]` 驱动在线重塑（缺之直接跌至 `-0.146`）；LIF 对单置零不敏感但对**干扰信号**敏感👇 |
| **`shuf_intero`** | **`+0.02302`** (`p=8.6e-3`) | **`+0.15581`** (`p=2.5e-5`) | LIF 对 `Zone 4` 并非“零读入”，时间错乱会诱发显著失分（`+0.0230`）；`PosTanh` 则当场崩塌 |
| **`zero_glob`** | **`+0.03534`** (`p=1.2e-3`) | **`+0.16203`** (`p=2.5e-5`) | 双臂均显著依赖右壁自产全局调质；LIF 掐断后跌至 `-0.0023`、`PosTanh` 跌至 `-0.1454` |
| **`zero_semi`** | `+0.00619` (`p=0.806`, n.s.) | **`+0.11366`** (`p=2.5e-5`) | **历史首次终局实锤**：在 V5 终代归零的核团半局部广播 $m_{\text{semi}}$，在 **V5.2 `PosTanh` 第 `5,120` 代承担高达 `+0.1137` 的核心因果增益**（掐断即跌至 `-0.0970`）！ |
| **`zero_h_mid`** | `+0.00616` (`p=0.694`, n.s.) | `+0.00564` (`p=0.268`, n.s.) | **通过防空洞校验**：每 `600` 拍强制清空非肌隐状态，两臂均无统计显著失分，证明规则记忆确实存入持久突触 `(e, w)` |
| **`no_rewire`** | `0.00000` (`p=1.0`) | `0.00000` (`p=1.0`) | 两臂成体运行时均关闭了换边（`rewire_cnt = 0.0`），源码剖析见 §7.5 |
| **`ablate_inhib`** | `0.00000` (`p=1.0`) | `0.00000` (`p=1.0`) | `PosTanh` 为 `100% Exc` 真灭绝；LIF 保留了 `9.34%` 抑制标签节点却仍呈零失分，原因见 §7.5 破案 |

- **广播与核团分工机制对照**：
  - **`LIF` 臂**（`firing_density = 3.98%`, `always_1 = 0.0%`, `active_pos = 29.13%` 稀疏编码，`nuc_ent = 0.4596`，主核 `nuc 0 = 454` + 次核 `nuc 1 = 55` 呈偏双核、`film_inter_nuc_std = 0.1716`）：`g0` 恒 `0`，`g1`（`mean = 0.1233, std = 0.2042`）演化为**正比于饥饿度 `1 - s` 的生理需求广播器**（`g1_vs_1-s best_corr = +0.4538 @ lag=+8`、`g1_vs_r_env = -0.2994`、`g1_vs_food_prev = +0.1748`）。
  - **`PosTanh` 臂**（`firing_density = 82.45%`, `always_1 = 0.0%`, `active_pos = 100%` 稠密模拟态，`nuc_ent = 0.3343`，几乎塌缩入单核 `nuc 3 = 482/552` 但借局部加权均值使 `p_nuc[3] = 0.1745` 显著承重 `zero_semi = +0.1137`）：双全局通道均为活跃正价反馈——`g0` 强追踪上拍收益 `g_good`（`best_corr = +0.5277 @ lag=-5`）并负相关毒/痛 `g_bad`（`-0.3152 @ lag=-7`），`g1` 同步正相关 `g_good`（`+0.3073 @ lag=-4`）。在 `4-GLU` 解码真值表上，`PosTanh Exc` 为高增益双向调制型（`f_e_idle = 0.225`, `quadrant_op_mean = +0.150`），`LIF Exc` 则呈强保持长迹寄存器特性（`f_e ≈ 0.999`, `f_W ≈ 0.98`, `i_e = 1.00`, `i_W ∈ [0.01..0.25]`）。

### 7.5 两大“零消融”源码级根因破案（`ablate_inhib = 0` 与 `no_rewire = 0`）

1. **为什么 LIF 分化出了 `9.34% Inhib` 节点（`node_frac = [0.9066, 0.0934]`）且 `ablate_inhib` 仍是精确 `0.0`？**
   - 直接对 `v52_fish_lif_rewire_s0.pt` 解码与调用 `develop_v5_batch`（对照 [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py) 行 4283 `z_drv = s_W * (z_pos if f_ablate_inhib else (z_pos - z_inh))`）揭示：**演化在发育层把 `Inhib` 类别劫持成了“硬件静默开关”**！
   - 具体数据：`768` 颗中层节点确有 `695 Exc + 73 Inhib`，但 `Exc` 的发育胞体增益均值高达 **`s_W = 4.5834`**（且快积分 $\lambda_u = 0.9803$），而全部 `73` 颗 `Inhib` 的 `s_W` 被统一压低 **`48×`** 至 **`0.0948`**（范围 `[0.0863, 0.1460]`，慢积分 $\lambda_u = 0.2337$）。在 LIF 硬脉冲阈值 $u^{\text{pre}} > 1.0$ 与 `3.98%` 稀疏触发率下，所有中层 `Inhib` 节点膜电位永远无法冲破 `1.0`（$h_{\text{Inhib}} \equiv 0$）——因此前向核里的 `z_inh` 恒等于 `0`，屏蔽所有 `edge_kind == 1` 突触自然产生严格零差 `0.0`。
   - **更精妙的副产物同源解释**：这 `~9%` 的结构静默节点不仅出现在中层，还同时精准落在了右壁 `mot[0]`（`mot_types = [1, 0, 0, 0]`, `s_W = 0.1048`）与 `glob[0..1]`（`glob_types = [1, 1, 0, 0]`, `s_W = 0.0884 / 0.0935`）！实测 `traj_sample`（`720` 采样帧）四肌肉均值为 **`mot[0..3] = [0.00000, 0.17500, 0.08333, 0.00278]`**——鱼用 `Inhib` 低增益开关干脆**永久关闭了前进肌 `mot[0]`（`mot_dead_port_frac = 0.25`）和 `g0`（`g0 ≡ 0.0`）**，全靠单发 `mot[1]`（倒车推力 `0.175`）+ `mot[2/3]` 偏航摆动做低耗“倒退巡航 + 转向”！而在 `PosTanh` 臂中，`node_frac = [1.0, 0.0]`（四肌肉 `mot[0..3] = [0.107, 0.358, 0.163, 0.306]` 全部活跃、`s_W ∈ [0.14, 0.72]`），`Inhib` 基因 `Block 5 [307:412]` 再度沦为无表达中性漂移（`type_s_W[Inh] = 86.3`）。
2. **为什么两臂终代均出现 `no_rewire === 0.0` 与 `rewire_cnt = 0.0`？**
   - 直接解码终选基因 `Block 4 (Exc 4-GLU)` 最后 `5` 维 `[w_rew(4D), b_rew(1D)]`：
     - **LIF 臂**：`w_rew = [+0.1365, +1.9872, -0.1083, -0.9112]`（L1 范数 $\sum |w_{\text{rew},k}| = 3.1433$），而偏置 **`b_rew = -3.9328`**。由于 GLU 中间层满足 $q_k = \tanh(a_k)\tanh(b_k) \in (-1, 1)$，由三角不等式给出**严格代数上界**：
       $$u_{\text{rew}} = \sum_{k=0}^{3} w_{\text{rew}, k}\, q_k + b_{\text{rew}} < 3.1433 - 3.9328 = -0.7895 < 0$$
       因此在数学上对**任意可能输入与状态**均绝不可能满足 `u_rew > 0`；演化像 V5 后期一样彻底锁死了 `32` 槽换边。
     - **`PosTanh` 臂**：`sum(|w_rew|) = 2.7435, b_rew = -1.7186`（代数上界 `+1.0249 > 0`，理论真值表少数高冲突点曾短暂触及 `+0.101`，说明中后期演化或曾擦边触发/收敛后退出，但至终选 `final` 体所有真实轨迹下的 `rewire_cnt` 亦已静默至 `0.0`）。

### 7.6 `3` 项扩展加试与成体 `12` 段生命周期（`EVAL 5201..5220 × 2 reps`）

| 实验臂 (`arm`) | 零样本扩脑 `N = 384 / 768 / 1152` | `2×` 延寿 (`T = 14,400`, 前半 → 后半) | `25%` 随机细胞损伤 (`J_life / 保持率`) | 成体 `12` 段 `(e, w, dw)` 状态 |
|---|---|---:|---:|---|
| **`#1 v52_fish_lif_rewire`** | **`+0.02543 / +0.03305 / +0.01397`**（三尺度全正） | **`+0.02600`**（`+0.03305 → +0.01894`，过半程仍稳） | **`+0.01602`**（`48.47%`, $p=0.0186$） | 持续在线改权（`dw = 0.401 → 0.032..0.092`），`w_mid ∈ [0.115, 0.156]`, `act ≈ 30%`, 边界稳住 |
| **`#2 v52_fish_postanh_rewire`** | `-0.09532 / +0.01664 / -0.01411`（偏离原尺寸崩塌） | `+0.01077`（`+0.01664 → +0.00490`） | `-0.09420`（`-566%`, `wall = 50.05%`, $p=2\times 10^{-6}$） | `w_mid` 稳在 `0.37–0.51`, `e_mid ≈ 0.33`, `dw` 随翻转波动（`seg3/6/8 = 0.11`），但高度脆性 |

> 对比揭示两种截然不同的泛化稳定性：**稀疏脉冲 LIF（~4% 发放 + 30% 活跃正权边）**在缩脑 `50%`、扩脑 `150%`、双倍寿命（经历 `7` 次翻转）以及损伤 `25%` 中层神经元后**全部维持正收益**；而 **稠密模拟 `PosTanh`（82.5% 发放 + 100% 正权边）**高度耦合于 `N_mid = 768` 的总电流平衡（缩脑或损伤 `25%` 后立刻丢失平衡并撞墙 `50%`）。

### 7.7 V5 / V5.1 / V5.2 跨代诚实对照与 §5.4 晋级门禁判定

| 维度 | `V5`（`pond_v5 × meta4i_v3`, `2560` 代） | `V5.1`（`pond_homeostat × ga_natural`, `5120` 代） | **`V5.2`（`pond_satiety × ga_spatial`, `5120` 代）** |
|---|---|---|---|
| **破冰比例** | `1 / 12`（仅 `lif_rewire` `+0.0545`，`11/12` 躺平/盲游） | `0 / 2`（滞留 `+0.0008..+0.0031`） | **`2 / 2`（`LIF +0.03030`，`PosTanh +0.01342`）** |
| **外环生态** | 四岛 `meta4i_v3` + `BLX-0.30` | `ga_natural` 塌缩（`age ≈ 1.0`, 底噪主导） | `ga_spatial` 健康（`age = 2.10–2.33`, `beat = 33–47`, 双臂 `climbing`） |
| **饱腹与翻转** | 无内生稳态，依赖 `120` 拍浓雾作弊（`no_fog -0.0444`） | 极值错位 + 99% 假阳性 | 无雾；LIF `InBand = 83.97%`、`MeanS = 0.4616`、跨 `3` 次翻转稳健保正 |
| **多尺度广播与状态清零** | `g0/g1` 毒警报（`zero_glob -0.0579`）；`zero_semi = 0` | 全零退化 | LIF `g1` 追饥饿（`zero_glob +0.0353`）；**`PosTanh` 首锤 `zero_semi = +0.1137`**；双臂均过 `zero_h_mid` |
| **开放未解局限** | `100% Exc`、单核塌缩、冷启动悬崖 | 迁移与世界/外环双缺陷 | LIF 把 `Inhib` 当低增益关停开关（`ablate_inhib = 0`）、两臂均关闭运行时换边（`no_rewire = 0`）、`PosTanh` 扩脑/损伤脆性、5,120 代仍未到顶 |

**逐条对照 §5.4 科学晋级门禁**：
1. **门禁 1（冷启动破局）**：**PASS** — 双臂均跨越零线与 `chase_food_no_stop (-0.064/-0.065)`，LIF `20/20`、PosTanh `18/20` 为正，双臂曲线均呈持续 `climbing` 态；
2. **门禁 2（饱腹调节）**：**PASS** — LIF `MeanS = 0.4616`、`InBand = 83.97%`、`Bloat = 2.33%`、`omit_satiety Δ = +0.1779`；PosTanh `omit_intero / shuf_intero Δ = +0.1630 / +0.1558`；
3. **门禁 3（翻转重绑）**：**部分通过（LIF PASS / PosTanh MARGINAL）** — LIF `s0..s3` 全平（`+0.029..+0.033`）、`Flip240 = +0.0159`、`2×` 延寿稳正（`+0.0260`）；PosTanh 翻后跌回微正、后半程 `extended_life = +0.0049`；
4. **门禁 4（机制承重）**：**PASS** — 两臂 `no_plast / zero_glob / euclid_topo` 全员高度显著（`p_holm <= 0.0012`），均安全通过 `zero_h_mid`（记忆写入持久突触），`PosTanh` 额外实锤 `zero_semi = +0.1137`；**诚实边界**：`ablate_inhib = 0` 与 `no_rewire = 0` 已源码级证伪“活跃抑制协调”与“终态持续换边”的存在；
5. **门禁 5（外环健康度）**：**PASS** — `mean_age = 2.10 / 2.33`（显著大于 V5.1 `~1.0`）、`mortality_cnt = 10.8–15 > 0`、`beat_cnt = 33–47 < N/2`。

---

## 8. `5,120 → 10,240` 代无损续训上限实证与机制对照

为检验 §7.3 在 `5,120` 代判定的双臂 `climbing` 斜率是否仍能兑现为更高行为上限，以及延寿至万代后“运行时换边 (`rewire`)”“主动脉冲抑制 (`Inhib`)”“纯中性漂移”究竟如何演化，两臂从 `5,120` 代断点无损续训至 **`10,240` 代**并补全 `@7680 / @10240 / 10k_final` 全量留出盲测、`13` 项配对因果消融与 `3` 项扩展加试。

### 8.1 无损续训衔接、Stage 0 复验与累计账本

- **断点无损续训与前段位元对齐**：两臂均从 `data/celltype-graph/v52_g4_runs/checkpoints/{arm}_s0_state.pt`（含 `pop_x, pop_age, pop_ema, pop_last, torch_rng_state, np_rng_state`）在 AutoDL `RTX 4090D` 上精确续跑，运行日志首行实录 `Resumed [v52_fish_{lif,postanh}_rewire | ga_spatial | 4x48 T=7200 s0] from gen 5120/10240`；续训产物内回填的 `@2560` 与 `@5120` 留出盲测 JSON（`v52_10k_runs/eval/*_g{2560,5120}.json`）与 `v52_g4_runs/eval/*_g{2560,5120}.json` 逐项完全一致（`-0.02410 / +0.02486` 与 `-0.00322 / +0.01304`），证明断点状态与随机数流零偏差延续。
- **Stage 0 预检与硬件复现注记**：`v52_10k_runs/stage0_preflight.json`（`RTX 4090D`, `114` SMs）全量通过：`32/32` rollout 变体 + `dev_wire` 全部 `max_local_spill_bytes = 0 B`（`max_num_regs = 96`、`min_active_blks_per_sm = 1`），`dual_perm_max_diff = 0.0`、`dev_wire_mu_diff = 1.79e-7`、`max_ablation_diff = 3.58e-7`、`max_mod_diff = 7.45e-9`、`max_pos/rew/W/e_diff = 0.0`、`chunk_state_diff = 0.0`、`scale_max_diff = 0.0`。复现注记：在 `westc` 预检期间观察到 `n_mid = 192 / 384` 时 `diff_cnt = 0`，而 `n_mid = 768` 下因 FP32 距离并列决胜（tie-break）出现边序号互换但保持完全相同的 `12` 边邻接集合（`identical 12-edge set`）；此外本机 `RTX 4060 Ti` 复跑 `10k_final` `80` 试全评与 AutoDL `RTX 4090D` 原盘均值间仅存硬件级 FP32 微差（`lif`: `+0.039811` vs `+0.039798`；`postanh`: `+0.026765` vs `+0.027051`），下文一切官方指标均直接采自 `data/celltype-graph/v52_10k_runs/` 原始落盘产物。
- **AutoDL 双卡花费与累计训练时长**：
  - `v52_fish_lif_rewire`：累计训练 `32,783.48 s`（`2.94 s/gen`）；`v52_fish_postanh_rewire`：累计训练 `31,988.57 s`（`2.91 s/gen`）；
  - 本轮 `5,120 → 10,240` 代 AutoDL `2 × RTX 4090D` 实际花费 **`¥18.00`**，V5.2 累计总花费 **`¥18.09 + ¥18.00 = ¥36.09`**；全部 `31` 个续训产物（`17.97 MiB`）已入库 `data/celltype-graph/v52_10k_runs/`，第 `18` 套冻结档案与 V0–V5.2 `86` 臂统一离线看板归档于 [`docs/evidence/celltype-graph-v52-10k/README.md`](../../evidence/celltype-graph-v52-10k/README.md)（`canonical_82_sha256 = bef7a7de1f508ab70c86ce0dff77508f4c6bf0692e6f295de3b6ca33bb98a8ca` 零改动）。

### 8.2 全里程碑留出盲测轨迹（`@2560 → @5120 → 5k_final → @7680 → @10240 → 10k_final`）

在 `EVAL 5201..5220 × 4 reps`（正负出生极性 $s_0 = \pm 1$ 各 `10` 个世界）上的完整里程碑均值 `J_life` 与 `5k → 10k` 净增益如下：

| 实验臂 (`arm`) | `@2560` | `@5120` | `5k_final` | `@7680` | `@10240` | **`10k_final`（20 世均 ± 世间标准差 / 80 试 std）** | `5k → 10k` 净增量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`#1 v52_fish_lif_rewire`** | `-0.02410` | `+0.02486` | `+0.03030` | `+0.03537` | `+0.03856` | **`+0.03980`**（`±0.01019` / `0.01768`） | **`+0.00950` (`+31.4%`)** |
| **`#2 v52_fish_postanh_rewire`** | `-0.00322` | `+0.01304` | `+0.01342` | `+0.02568` | `+0.02343` | **`+0.02705`**（`±0.01789` / `0.02657`） | **`+0.01364` (`+101.7%`, 翻倍)** |

`5k_final → 10k_final` 全项行为与生理明细对照（`oracle_satiety` 参照 `10k_final` JSON 内置 `world_baselines` `0.091441 / 0.092326` 及 `stage0_preflight` `0.092001 / 0.092323`）：

| 臂 × 阶段 | `J_life` / 占天际线 | 20 世胜率（`min / med / max`） | 极性对称（`pol=+1` vs `-1`） | 分季 `s0 / s1 / s2 / s3` | `MinEpoch` | `Flip240` | `MeanS` | `InBand / Starve / Bloat` | `food / poison / depleted / spd / wall / eff` | `val_dev` (`n_cand`) |
|---|---|---|---:|---|---|---:|---:|---:|---|---|---:|
| `lif 5k_final` | `+0.03030` (`33.1%`) | `20/20` (`+.01328 / +.03055 / +.04925`) | `+.02891 (10/10)` vs `+.03168 (10/10)` | `+.0328 / +.0287 / +.0307 / +.0290` | `-0.01153` | `+0.01590` | `0.4616` | `83.97% / 13.70% / 2.33%` | `1028.4 / 393.4 / 47.71 / .00950 / 3.55% / .00018` | `0.02976` (`10`) |
| **`lif 10k_final`** | **`+0.03980`** (**`43.5%`**; preflight `43.3%`) | **`20/20`** (`+.01770 / +.04175 / +.05430`) | `+.03645 (10/10)` vs `+.04314 (10/10)` | `+.0458 / +.0378 / +.0361 / +.0395` | **`+0.00519`** | **`+0.02525`** | **`0.4998`** | **`87.82% / 9.60% / 2.58%`** | `1041.1 / 375.4 / 47.73 / .00879 / 4.24% / .00016` | **`0.04206`** (`11`) |
| `postanh 5k_final` | `+0.01342` (`14.5%`) | `18/20` (`-.00750 / +.01393 / +.03073`) | `+.01322 (9/10)` vs `+.01361 (9/10)` | `+.0393 / +.0096 / +.0023 / +.0024` | `-0.03011` | `-0.03514` | `0.3519` | `73.60% / 25.52% / 0.89%` | `1028.7 / 331.6 / 45.55 / .01500 / 2.87% / .00025` | `0.01913` (`13`) |
| **`postanh 10k_final`** | **`+0.02705`** (**`29.3%`**) | **`19/20`** (`-.03955 / +.03160 / +.05276`) | `+.02118 (9/10)` vs `+.03292 (10/10)` | `+.0444 / +.0254 / +.0200 / +.0184` | `-0.00984` | `-0.01392` | `0.3849` | `80.41% / 18.80% / 0.79%` | `1045.4 / 331.8 / 46.05 / .01606 / 3.18% / .00024` | **`0.03145`** (`11`) |

> **关键里程碑变化**：
> 1. **`lif` 达成生理稳态精确对准与全季正最差值**：`MeanS` 从 `0.4616` 精准推进到 **`0.4998`**（仅偏离单峰最优点 $s=0.50$ `0.0002`！），`InBand` 从 `83.97%` 升至 **`87.82%`**（`Starve` 降至 `9.60%`），最差季得分 `MinEpoch` 首次转正（`-0.01153 → +0.00519`），翻转窗口 `Flip240` 提升至 `+0.02525`，但总分仍停在 `oracle_satiety` 的 **`~43.5%`**（按 `world_baselines` `0.091441` 计 `43.52%`，按预检 `0.092001` 计 `43.26%`）。
> 2. **`postanh` 分数翻倍且翻后不再塌至近零**：`J_life` 由 `+0.01342` 翻倍至 **`+0.02705`**（`oracle_satiety` 的 **`29.3%`**），`s1..s3` 从 `+0.0096 / +0.0023 / +0.0024` 明显抬升至 `+0.0254 / +0.0200 / +0.0184`，`20` 世胜率升至 `19/20`（`pol=-1` 更是 `10/10` 全正），`InBand` 从 `73.60%` 升至 `80.41%`；不过每次翻转瞬间仍为负（`Flip240 = -0.01392`，`MinEpoch = -0.00984`）。

### 8.3 `4` 窗口收敛斜率与外环上限诊断（`train_logs/{arm}_s0.json`，`2,049` 条采样）

对两臂每 `5` 代采样的 `gen_log` 计算四个连续与尾段窗口（`2560..5120`, `5120..7680`, `7680..10240`, `9200..10240`）的线性回归斜率（单位：`/1k gens`）与窗内均值：

| 实验臂 (`arm`) | 窗口 | `elite_ema` 斜率 (均值) | `pop_mean` 斜率 (均值) | `mean_age` 斜率 (均值) | `global_std` 斜率 (均值) | `pop_abs_max` 斜率 (均值) |
|---|---|---:|---:|---:|---:|---:|
| **`v52_fish_lif_rewire`** | `2560..5120` (`n=513`) | `+0.01877` (`+0.0225`) | `+0.02215` (`+0.0072`) | `-0.01349` (`2.0546`) | `-0.00963` (`0.2065`) | `-0.04772` (`72.3557`) |
| **`v52_fish_lif_rewire`** | `5120..7680` (`n=513`) | `+0.00350` (`+0.0416`) | `+0.00444` (`+0.0302`) | `-0.02467` (`1.9948`) | `+0.02091` (`0.2650`) | `-3.16443` (`73.2464`) |
| **`v52_fish_lif_rewire`** | `7680..10240` (`n=513`) | `+0.00181` (`+0.0476`) | `+0.00243` (`+0.0373`) | `-0.02097` (`1.9985`) | `-0.01536` (`0.3619`) | `+0.06407` (`69.6507`) |
| **`v52_fish_lif_rewire`** | **`9200..10240` (`n=209`)** | **`+0.00056`** (`+0.0491`) | **`-0.00002`** (`+0.0396`) | `+0.00626` (`1.9822`) | `-0.01489` (`0.3374`) | `+0.36708` (`69.8209`) |
| **`v52_fish_postanh_rewire`** | `2560..5120` (`n=513`) | `+0.00751` (`+0.0171`) | `+0.00801` (`+0.0043`) | `+0.02138` (`2.1496`) | `-0.00832` (`0.2166`) | `-4.54996` (`49.7892`) |
| **`v52_fish_postanh_rewire`** | `5120..7680` (`n=513`) | `+0.00342` (`+0.0282`) | `+0.00354` (`+0.0167`) | `+0.01835` (`2.1972`) | `+0.01366` (`0.1979`) | `+24.74150` (`32.7491`) |
| **`v52_fish_postanh_rewire`** | `7680..10240` (`n=513`) | `+0.00220` (`+0.0350`) | `+0.00247` (`+0.0235`) | `-0.02168` (`2.2474`) | `-0.10997` (`0.2634`) | `+0.30026` (`152.3702`) |
| **`v52_fish_postanh_rewire`** | **`9200..10240` (`n=209`)** | **`+0.00363`** (`+0.0370`) | **`+0.00311`** (`+0.0257`) | `-0.09868` (`2.2448`) | `-0.02098` (`0.1453`) | `-0.22910` (`152.5765`) |

> **双臂上限收敛形态截然不同**：
> - **`LIF` 已逼近渐近上限（`J_life ≈ +0.040`, `elite_ema ≈ +0.049`）**：`elite_ema` 四窗斜率单调衰减 `+0.01877 → +0.00350 → +0.00181 → +0.00056 / 1k`，尾窗 `9200..10240` 的 `pop_mean` 斜率已完全持平于 `-0.00002 / 1k`（`@10240` 末代 `elite = +0.04831`, `popM = +0.03897`）；`mean_age` 全程稳居 `1.98–2.05`（末代 `1.896`, `beat = 47, mort = 11`），`global_std` 稳定在 `0.21–0.36` 零早熟坍缩，`pop_abs_max` 稳守 `69.3–73.2`（由 `Exc` 写门偏置 `b_i[0]` = `dim 290: +70.81 → +67.91` 决定）。在现行“冻结 `412D` 脑 + 零主动抑制 + 无换边激励”机制下，`+0.040`（`~43.5%` 天际线）接近该策略族的实在天花板。
> - **`PosTanh` 仍在缓慢爬坡、尚未彻底封顶**：尾窗 `9200..10240` 的 `elite_ema` 仍维持 **`+0.00363 / 1k`**（`pop_mean +0.00311 / 1k`），外环 `mean_age` 保持 `2.24–2.47`（末代 `2.474`, `beat = 39, mort = 10`）；但在 `5120..7680` 窗内 `pop_abs_max` 暴涨 `+24.74 / 1k` 并于 `7680..10240` 停在 `~152.4`——其来源并非活跃权重膨胀，而是 `dim 403` 上的纯中性重尾搭便车漂移（见 §8.6）。

### 8.4 `13` 项配对因果消融演化（`5k_final → @7680 → @10240 → 10k_final`）与通路迁移

下表给出 `EVAL 5201..5220 × 2 reps` 上全 `13` 项消融在续训沿线的正失分 $\Delta J_{\text{life}} = J_{\text{base}} - J_{\text{abl}}$ 与 Holm 校正显著性 `p_holm`：

| 消融项 | `lif 5k_final` (`+0.03305`) | `lif @7680` (`+0.03469`) | `lif @10240` (`+0.03820`) | **`lif 10k_final` (`+0.03925`)** | `postanh 5k_final` (`+0.01664`) | `postanh @7680` (`+0.02406`) | `postanh @10240` (`+0.02564`) | **`postanh 10k_final` (`+0.02668`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`no_plast`** | `+0.18138` (`2.5e-5`) | `+0.18267` (`2.5e-5`) | `+0.18700` (`2.5e-5`) | **`+0.18805`** (`2.5e-5`) | `+0.16395` (`2.5e-5`) | `+0.17272` (`2.5e-5`) | `+0.17331` (`2.5e-5`) | **`+0.17428`** (`2.5e-5`) |
| **`freeze_mid_plast`** | `+0.17813` (`2.5e-5`) | `+0.17414` (`2.5e-5`) | `+0.18394` (`2.5e-5`) | **`+0.18411`** (`2.5e-5`) | `+0.16197` (`2.5e-5`) | `+0.17032` (`2.5e-5`) | `+0.17199` (`2.5e-5`) | **`+0.17266`** (`2.5e-5`) |
| **`omit_sens`** | `+0.18047` (`2.5e-5`) | `+0.18211` (`2.5e-5`) | `+0.18562` (`2.5e-5`) | **`+0.18667`** (`2.5e-5`) | `+0.16405` (`2.5e-5`) | `+0.17147` (`2.5e-5`) | `+0.17305` (`2.5e-5`) | **`+0.17409`** (`2.5e-5`) |
| **`euclid_topo`** | `+0.16158` (`2.5e-5`) | `+0.17812` (`2.5e-5`) | `+0.10010` (`2.5e-5`) | **`+0.10056`** (`2.5e-5`) | `+0.16283` (`2.5e-5`) | `+0.16996` (`2.5e-5`) | `+0.17161` (`2.5e-5`) | **`+0.17254`** (`2.5e-5`) |
| **`omit_body`** | `+0.17802` (`2.5e-5`) | `+0.17942` (`2.5e-5`) | `+0.18171` (`2.5e-5`) | **`+0.18371`** (`2.5e-5`) | `+0.16984` (`2.5e-5`) | `+0.17698` (`2.5e-5`) | `+0.17866` (`2.5e-5`) | **`+0.17882`** (`2.5e-5`) |
| **`omit_satiety`** | `+0.17788` (`2.5e-5`) | `+0.17942` (`2.5e-5`) | `+0.18171` (`2.5e-5`) | **`+0.18371`** (`2.5e-5`) | `+0.02211` (`5.5e-4`) | `+0.05192` (`2.5e-5`) | `+0.03607` (`2.5e-5`) | **`+0.05334`** (`2.5e-5`) |
| **`omit_intero`** | `+0.00642` (`0.378`) | `-0.00190` (`1.0`) | `-0.00236` (`1.0`) | `-0.00101` (`1.0`) | `+0.16298` (`2.5e-5`) | `+0.15985` (`2.5e-5`) | `+0.16016` (`2.5e-5`) | **`+0.15703`** (`2.5e-5`) |
| **`shuf_intero`** | **`+0.02302`** (`8.6e-3`) | `+0.00230` (`1.0`) | `-0.00084` (`1.0`) | `+0.01216` (`0.639`) | `+0.15581` (`2.5e-5`) | `+0.15404` (`2.5e-5`) | `+0.16823` (`2.5e-5`) | **`+0.16042`** (`2.5e-5`) |
| **`zero_glob`** | `+0.03534` (`1.2e-3`) | `+0.03571` (`2.7e-5`) | `+0.02108` (`6.6e-3`) | **`+0.14094`** (`2.5e-5`) | `+0.16203` (`2.5e-5`) | `+0.17156` (`2.5e-5`) | `+0.17392` (`2.5e-5`) | **`+0.17499`** (`2.5e-5`) |
| **`zero_semi`** | `+0.00619` (`0.806`) | `+0.00761` (`0.516`) | `+0.00512` (`1.0`) | `-0.00060` (`1.0`) | `+0.11366` (`2.5e-5`) | `+0.04703` (`2.5e-5`) | `+0.04309` (`2.5e-5`) | **`+0.05109`** (`2.5e-5`) |
| **`zero_h_mid`** | `+0.00616` (`0.694`) | `+0.00446` (`1.0`) | `+0.00015` (`1.0`) | `-0.00406` (`1.0`) | `+0.00564` (`0.268`) | `+0.00403` (`0.879`) | `+0.00590` (`0.530`) | `+0.00091` (`1.0`) |
| **`no_rewire`** | `0.00000` (`1.0`) | `0.00000` (`1.0`) | `0.00000` (`1.0`) | **`0.00000`** (`1.0`) | `0.00000` (`1.0`) | `0.00000` (`1.0`) | `0.00000` (`1.0`) | `0.00000` (`1.0`) |
| **`ablate_inhib`** | `0.00000` (`1.0`) | `0.00000` (`1.0`) | `0.00000` (`1.0`) | **`0.00000`** (`1.0`) | `0.00000` (`1.0`) | `0.00000` (`1.0`) | `0.00000` (`1.0`) | `0.00000` (`1.0`) |

- **机制迁徙 1（`LIF`：`zero_glob` 权重飙升 `4×`、`shuf_intero` 退场、网络超稀疏单核聚焦）**：
  - `g0` 仍恒为 `0.0`（`glob_types = [1, 1, 0, 0]`），而活跃全局广播 **`g1`（`glob[2..3]`, `Exc`）对生理饥饿度 `1 - s` 的追踪互相关由 `5k` 的 `+0.4538 @ lag=+8` 锐化至 `10k` 的 `+0.6058 @ lag=+9`（`lag=0`：`+0.4364 → +0.5885`），对 `-r_env` 相关性由 `-0.2994` 增强至 `-0.4283`**，对毒物 `poison_prev` 由 `+0.1133` 升至 `+0.2191`。
  - 同时 `10k` `LIF` 收敛为**超稀疏单核聚焦态**：核团熵 `nuc_ent` 从 `0.4596 → 0.1208`（`nuc 0` 配额 `454 → 533/552`，吸纳 `96.6%` 前景神经元，`pi_mass = 312.6 → 462.2`，`film_norm = 1.339 → 1.837`），全脑平均发放密度降至 **`1.40%`**（`5k` `3.98%`，降幅 `2.8×`），活跃正权边降至 **`16.03%`**（`5k` `29.13%`），`Exc` `4-GLU` 在 `W_a[:, 5]`（`g1` 输入列）范数翻倍（`0.4505 → 0.8752`，`W_b[:, 5] = 11.1279`）且彻底甩掉对 `Zone 4` 的扰动敏感性（`shuf_intero` 跌至 `p_holm = 0.639` n.s.）。在此高稀疏体制下用 `zero_glob` 掐断 `g1`，会导致中层发放骤增 `3.8×`（`1.40% → 5.31%`）、游速狂飙 **`4.1×`**（`0.00879 → 0.03604`）、撞墙率激增 **`6.0×`**（`4.24% → 25.61%`）、摄食近乎腰斩（`1041.1 → 570.8`）、饥饿占比达 `73.53%`，分数直接崩至 `-0.10170`（`Δ = +0.14094`, `p_holm = 2.5e-5`）。
- **机制迁徙 2（`PosTanh`：继续锚定 `Zone 4` + 半局部广播，且 `g0 / g1` 自发分裂为正负对偶通道）**：
  - `PosTanh` 至 `10k_final` 仍重度依赖 `omit_intero (+0.15703)`、`shuf_intero (+0.16042)`、`zero_glob (+0.17499)` 与 `euclid_topo (+0.17254)`，同时 `omit_satiety` 贡献翻倍以上（`+0.02211 → +0.05334`），且核团半局部广播 `zero_semi` 持续保持强因果承重（`+0.05109`, `p_holm = 2.5e-5`，聚焦 `nuc 3` `514/552` 与 `p_nuc[3] = 0.1720`）。
  - 更显著的变化在右壁双全局广播：**`5k` 时 `g0` 与 `g1` 同向追踪正收益 `g_good`（`+0.5277 / +0.3073`），而至 `10k_final` 演化出明确的正/负对偶分工**——`g0`（`mean = 0.0679`）专职追踪**正收益** `g_good (+0.5927 @ lag=-6)` / `r_env (+0.4115)` / `-g_bad (-0.4371)`，而 `g1`（`mean = 0.1046`）倒转为专职追踪**负痛/毒物/饥饿需求** `g_bad (+0.5749 @ lag=-5)` / `poison_prev (+0.5686)` / `-r_env (-0.5787)` / `1 - s (+0.4574)`。

### 8.5 `lif` `10k_final` 两大 `0.00000` 消融的源码级破案（“盲接收端空转” + 硬件静音）

`10k_final` 表面上出现两项极反直觉的数据组合——`rewire_cnt` 从 `0.0` 暴涨到 **`36,890.4`**（其中 `26,094.3` 条在 `200` 拍内出现正权，`rewire_to_active_rate = 70.30%`）且 `Inhib` 占比从 `9.34%` 涨到 **`12.10%`**（`s2m = [662, 34]`），但 **`no_rewire === 0.00000`** 与 **`ablate_inhib === 0.00000`** 均保持绝对零差。对 [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py)（CUDA 行 2307–2329、4283 及 PyTorch 核行 4432–4466）与 `v52_fish_lif_rewire_s0.pt` 在全部 `20` 个盲测世界上的逐边因果探针完全破案：

1. **为什么 `rewire_cnt = 36,890.4`（`70.30%` 入活跃）却仍有 `no_rewire === 0.00000`？（纯属“盲接收端空转”漂移）**
   - 解码 `u_rew` 门控参数（`5k → 10k`）：
     - **`Exc`（`Block 4`）**：`w_rew = [+0.8896, +1.9634, -1.3778, -0.3751], b_rew = -3.6639`（代数上界由 `5k` 的 `-0.7895` 漂至 `+0.9419`），但在实际成体轨迹下 `Exc` 的 `u_rew` 始终严格小于零（`300` 拍探针 `p90 = -2.9261, mean = -3.5826`）。在全部 `20` 个盲测世界（`birth_seeds = 80000..80019`, `T = 7,200`）对比 `base` 与 `no_rewire=True` 的末态邻接表 `nb_pk`，**`Exc` 神经元换边数在 `@7680 / @10240 / 10k_final` 均为严格 `0 / 164,172`、`0 / 164,340` 与 `0 / 163,200`——`0` 条 `Exc` 边曾发生过运行时换边**！
     - **`Inhib`（`Block 5`）**：演化把 `dim 408`（`Inhib w_rew[1]`）从 `5k` 的 `-2.2473` 推大至 `-7.7054`（`w_rew = [-1.3796, -7.7054, -2.2785, -0.5776], b_rew = -4.8455`），使 `Inhib u_rew` 代数上界从 `+0.5173` 猛扩到 **`+7.0956`**。跨 `20` 世界实测全部换边 **100% 集中在 `Inhib` 接收端节点上**：`22,758 / 23,040` 条 `Inhib` 传入边（`98.78%`）发生过换边（以世界 `5201` 为例，`1,134 / 1,140` 条换边精确覆盖全部 `92` 颗中层 `Inhib`、`mot[0]` 与 `glob[0..1]`），`@7680`（`14,731 / 22,068`）与 `@10240`（`21,470 / 21,900`）同理。
   - 当 `Inhib` 边换入新邻居并被重置为 `(e = 0, w = 0)` 后，`Inhib 4-GLU` 较高的写入概率（`i_W p90 = 0.9936`）确实在上游 `Exc` 脉冲到来时把 `70.30%` 的新边短暂推到 `W > 0`（随后被低遗忘门 `f_W med = 0.1109` 迅速清零，`100 / 300 / 7200` 拍抽样 `Inh W_mean = 0.0`）；**但因为全部 `Inhib` 接收节点本身的膜电位永远达不到 LIF 脉冲阈值 `1.0`（见下文 `(2)`），更换 `Inhib` 节点的传入拓扑既不能改变任何一颗 `Inhib` 神经元的发放（`20` 世界 `max |h_base - h_no_rewire| = 0.0`），也不会改变任何一条 `Exc` 边的权重（`max |W_Exc_diff| = 0.0`）或肌肉/行为轨迹（`max |J_base - J_no_rewire| = 0.0`）**。因此 `36,890.4` 次换边只是发生在无输出“盲接收端”上的中性结构空转，不携带任何计算或行为因果增益。
2. **为什么 `Inhib` 比例升至 `12.10%`（`s2m = [662, 34]`）却仍有 `ablate_inhib === 0.00000`？**
   - 检查 `v52_fish_lif_rewire_s0_final.json` 的 `glu4_audit.developed_type5_means` 与发育张量：`Exc`（`count_mean = 681.5`）的胞体增益 **`s_W = 3.50945`**、慢膜衰减 `lam_u = 0.99457`；而 **`Inhib`（`count_mean = 94.5`）的 `s_W` 仍被压低 `16.0×` 至 `0.21996`**（中层 `Inhib` 范围 `[0.2039, 0.3540]`），且伴随快膜衰减 `lam_u = 0.23765`。
   - 叠加 LIF 全脑 `1.40%` 超稀疏发放、`Inhib` 高遗忘 `f_W ≈ 0.11` 与硬阈值 $u^{\text{pre}} > 1.0$，`Inhib` 膜电位全程微弱到可忽略不计（世界 `5201` `100` 拍峰值 `u_max = 2.16e-5`，`7,200` 拍末值 `1.75e-11`，`h_Inhib ≡ 0`）。于是 `z_inh ≡ 0`（故前向屏蔽 `z_inh` 的 `ablate_inhib` 精确零差）、`mot[0]` 仍永久静默（`mot_types = [1, 0, 0, 0]`, `mot_dead_port_frac = 0.25`, `m_log[:, 0] ≡ 0.0`，只保留 `mot[1] = 0.0806, mot[2] = 0.0403` 低耗倒车转向）且 `glob[0..1]` 永久关断 `g0`（`glob_types = [1, 1, 0, 0]`, `g0 ≡ 0.0`）。注意在 `s2m_total_active = 696` 中计数的 `34` 个 `Inhib` 只是从解剖连接图出发到 `M` 的结构连通路径计数，由于其胞体从未发放一次脉冲，实际前向通道依然彻底静默。

### 8.6 `postanh` 演进、脆性维持与 `dim 403` 纯中性死基因重尾漂移

1. **行为收益翻倍但结构脆性未消**：`v52_fish_postanh_rewire` 从 `5k → 10k` 的 `J_life` 翻倍（`+0.01342 → +0.02705`）仍全部建立在 **`100% Exc`（`node_frac = [1.0, 0.0]`, `0 Inhib`）、`0` 次运行时换边（`rewire_cnt = 0.0`）与高稠密模拟发放（`firing_density = 87.52%`, `active_pos = 100%`）**之上；因此面对中层总电流尺度扰动时依然极度脆弱——`lesion_25` 跌至 `-0.09355`（撞墙 `50.45%`），`N = 384` 缩脑跌至 `-0.07714`。
2. **`dim 403` 纯中性死基因重尾漂移实证**：比较 `5k_final` 与 `10k_final` 终选 `412D` 基因组，`v52_fish_postanh_rewire` 总欧氏范数从 **`34.6710` 暴涨至 `155.6942`**（`L2_diff = 151.9556`, `cos = 0.217879`），其中 **`98.9%` 的变化量仅来自单个基因坐标 `dim 403`（`-0.7983 → -151.1494`, `diff = -150.3510`）**。逐维解码 `decode_v5_genome` 确认：`dim 403` 位于 `Block 5 [307:412]` 的第 `96` 槽（`307 + 96 = 403`），即 **`plast_w[1, 96]` = `Inhib` 型的 `W_h[1, 1, 2]`（candidate write head 权重）**，推动 `Block 5` L2 范数从 `19.6153 → 152.7580`（`glu4_audit.param_norms.inhib.W_h = 151.1714`）。回顾 `gen_log` 与检查点轨迹：`dim 403` 在 `g5120 → g7680` 处于 `+0.0729`（普通小值），`ga_spatial` 的固定重尾 Student-$t_{\nu=1.5}$ 变异于 `gen 7,495` 前后在种群中产生了一个 `-151` 量级极值（`glu4_norm = 154.76`），经 `7650..8950` 代在最优精英间来回交叉切换，最终于 `g8960`（`dim 403 = -151.7569`, `L2_diff(7680→8960) = 152.24`）搭高分个体的便车固化入主线至 `10k_final`（`-151.1494`）。由于 `postanh` 的 `Inhib` 数量严格为 `0`（`Block 5` 为 100% 未表达死 DNA），该 `151` 量级漂移是纯净、零选择压的基因组中性重尾搭便车现象（而 `LIF` 在主表达区段的总范数反而极其平稳：`79.7543 → 81.1990`, `cos = 0.9536`）。

### 8.7 `3` 项扩展加试（`5k → 10k`）与成体 `12` 段生命周期对照

| 实验臂 × 阶段 | `brain_scaling` (`N = 384 / 768 / 1152`) | `2×` 延寿 (`T = 14,400`, 前半 → 后半) | `25%` 随机细胞损伤 (`J_life / 保留率 / p_exact`) | 成体 `12` 段 `(w_mid, dw, rewire, g0, g1)` 特征 |
|---|---|---:|---:|---|
| `lif 5k` | `+0.02543 / +0.03305 / +0.01397` | `+0.02600` (`+0.03305 → +0.01894`) | `+0.01602` (`48.47%`, `p=0.0186`) | `w_mid = 0.115..0.156`, `dw = 0.401 → 0.032..0.092`, `rewire = 0`, `g0 = 0`, `g1 = 0.098..0.233` |
| **`lif 10k`** | **`+0.04618 / +0.03925 / +0.02932`** | **`+0.03973`** (`+0.03925 → +0.04020`) | **`+0.03700`** (**`94.26%`**, `p=0.6387` n.s.) | `w_mid = 0.054..0.067`, `dw = 0.6235 → 0.0013..0.0313`, `rewire = 2,079..5,469/seg`, `g0 = 0`, `g1 = 0.058..0.210` |
| `postanh 5k` | `-0.09532 / +0.01664 / -0.01411` | `+0.01077` (`+0.01664 → +0.00490`) | `-0.09420` (`-566.2%`, `wall=50.05%`, `p=2e-6`) | `w_mid = 0.373..0.510`, `dw = 0.263 → 0.006..0.153`, `rewire = 0`, `g0 ≈ 0.046`, `g1 ≈ 0.034` |
| **`postanh 10k`** | `-0.07714 / +0.02668 / +0.00275` | **`+0.02145`** (`+0.02668 → +0.01621`) | `-0.09355` (`-350.7%`, `wall=50.45%`, `p=2e-6`) | `w_mid = 0.404..0.528`, `dw = 0.312 → 0.022..0.163`, `rewire = 0`, `g0 ≈ 0.070`, `g1 ≈ 0.101` |

> **鲁棒性跃迁归因**：`lif` 在 `10k` 后不仅把 **`25%` 随机细胞损伤保留率从 `48.47%` 跃升至统计无损的 `94.26%`（`p = 0.6387`）**、在 **`2×` 延寿（`14,400` 拍经历 `7` 次翻转）中实现零衰减全平保正（后半程 `+0.04020` 略超前半程 `+0.03925`、`InBand = 87.81%`）**，更在零样本缩脑 **`N = 384` 上跑出 `+0.04618`**（`MeanS = 0.5240`, `InBand = 89.98%`，反超原尺寸 `N = 768` 的 `+0.03925`）与 `N = 1152` 的 `+0.02932`。其结构根源正是 §8.4 揭示的超稀疏均质单核（`96.6%` 前景汇聚于 `nuc 0`, `1.40%` 发放, `16%` 稀疏正权）与强 `g1` 全局需求稳压——即使随机损毁 `1/4` 中层细胞或把尺度对半缩减，`1 - s` 驱动的全局调质闭环与低占用分布式脉冲群仍能维持饱腹均值贴近 `0.50`。

### 8.8 `10,240` 代无损续训与离线看板复现命令

```powershell
# 1. 从 5,120 代断点（*_state.pt）无损续训至 10,240 代，并执行全量盲测、消融、加试与汇总
#    （若沿用原 runs 目录则无需 --force 直接断点续跑；以下显式指向 10k 独立归档目录）
.\.venv\Scripts\python.exe -uB -m experiments.evo run --preset v52 --evo-gens 10240 --milestone-gens 640,1280,2560,3840,5120,6400,7680,8960,10240 --eval-milestones 2560,5120,7680,10240 --runs-dir data/celltype-graph/v52_10k_runs --gpus auto
.\.venv\Scripts\python.exe -uB -m experiments.evo summary --preset v52 --evo-gens 10240 --eval-milestones 2560,5120,7680,10240 --runs-dir data/celltype-graph/v52_10k_runs

# 2. 重建第 18 套冻结证据包（V0–V5.2 86 臂 10,240 代上限交互看板 + 统一摘要 JSON）
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3,v4,v5,v51,v52 --extra-run v52:data/celltype-graph/v52_10k_runs --out docs/evidence/celltype-graph-v52-10k/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v52-10k/celltype_v0_v52_10k_unified_summary.json
```

---

## 9. 下一步研究启示（V5.2 `10k` 归档定稿）

1. **为什么 `412D` 冻结脑在好世界下且延训至 `10,240` 代后仍把 `Inhib` 变成开关、让 `u_rew` 仅在盲接收端空转？** V5.2 用对照证明“冷启动悬崖与外环退化”确实能被干净世界 + 极简空间演化治好（`2/2` 转正、`lif` 至 `10,240` 代稳至 `+0.03980`、`87.82% InBand`、`94.26%` 抗损伤保留率），但在当前“饥饿追食、饱腹停食”机制里，只要 `Exc`（配单边 `PosTanh` 或高阈值稀疏 `LIF`）学会了“没读到正驱动就不发放 / 倒车微调转向”，就已经能拿到 `~43.5%` 天际线——物理世界中还没有出现非“在正驱动存在的同时快速精确反相抵消脉冲（比如强时间冲突抉择/瞬时急刹）”不可的生态压力；同理，`Inhib` 的 `u_rew` 只能在被 `s_W` 静默的接收端上纯中性空转（`36,890` 次换边零行为差），`Exc` 缺乏“若不替换坏邻居就无法打破局部死锁”的长程改线压力，构成了下一步从 `~43.5%` 向天际线 `0.092` 冲刺的明确瓶颈。
2. **证据归档清单**：V5.2 `5,120` 代基线产物归档于 `data/celltype-graph/v52_g4_runs/`（`34` 文件，冻结包 [**`docs/evidence/celltype-graph-v52/`**](../../evidence/celltype-graph-v52/README.md)）；`5,120 → 10,240` 代无损续训上限产物归档于 `data/celltype-graph/v52_10k_runs/`（`31` 文件），最新 V0–V5.2 共 **`86`** 臂统一摘要 JSON 与离线 4 页交互看板正式冻结归档于 [**`docs/evidence/celltype-graph-v52-10k/`**](../../evidence/celltype-graph-v52-10k/README.md)。
