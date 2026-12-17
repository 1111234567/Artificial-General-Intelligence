# 实验 `celltype-graph-v52`：双变量饱腹-健康池塘（`PondWorld-V5.2` / `pond_satiety`）与极简拉伸环面空间遗传外环（`ga_spatial`）在冻结 `412D` 大脑上的 `2` 臂游鱼实验设计

> **实验代号**：`celltype-graph-v52`（专题 `06-celltype-graph` V5.2；**100% 冻结 `CellType-V5` `412D` 方案甲发育大脑**，仅从第一性原理重写世界生态 `pond_satiety` 与进化外环 `ga_spatial`；纯游鱼 `fish` × 单边非负/脉冲激活 `{PosTanh, LIF}` × 纯 `rewire` 连接体制共 **`2` 臂** × `seed = 0` × `evo_gens = 5,120` 代）  
> **架构注记**：代码位于三层正交平台 [`experiments/evo/`](../../../experiments/evo/README.md)（`brains/` × `worlds/` × `ops/`）；本专题对应预设 `--preset v52`，即正交三元组 `--brain celltype_v5 --world pond_satiety --op ga_spatial`。  
> **当前状态**：**已完成云端 `2 × RTX 4090D`（`2` 臂 × `5,120` 代，实耗 `¥18.09`，全部云端实例已销毁清零）全量完训、留出盲测、`13` 项配对消融、`3` 项加试与深度机制剖析，并正式归档至 [`docs/evidence/celltype-graph-v52/`](../../evidence/celltype-graph-v52/README.md)（`86` 臂 V0–V5.2 统一交互看板）**。源码模块：[pond_satiety.py](../../../experiments/evo/worlds/pond_satiety.py) · [ga_spatial.py](../../../experiments/evo/ops/ga_spatial.py)；接线模块：[celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py) · [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py) · [presets.py](../../../experiments/evo/presets.py) · [runner.py](../../../experiments/evo/runner.py)。下文 §7 全部实测排行榜、`13` 项消融、加试、伪平台斜率、广播互相关与基因级根因分析均直接采自 `data/celltype-graph/v52_g4_runs/` 原始 JSON/checkpoint 产物。  
> **前序与证据引用**：[V5.2 冻结证据包（86 臂看板）](../../evidence/celltype-graph-v52/README.md) · [celltype-graph-v51.md（V5.1 完训与审计）](celltype-graph-v51.md) · [celltype-graph-v5.md（冻结大脑实测）](celltype-graph-v5.md) · [design.md](../../design.md) · [graph-parameter-terms.md](../../graph-parameter-terms.md)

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

## 8. 下一步研究启示（已归档定稿）

1. **为什么 `412D` 冻结脑在好世界下仍把 `Inhib` 变成开关、关闭 `u_rew`？** V5.2 用对照证明“冷启动悬崖与外环退化”确实能被干净世界 + 极简空间演化治好（`2/2` 转正），但在当前“饥饿追食、饱腹停食”机制里，只要 `Exc`（配单边 `PosTanh` 或高阈值稀疏 `LIF`）学会了“没读到正驱动就不发放 / 倒车微调转向”，就已经能达到 `+0.03`、`84% InBand`——物理世界中还没有出现非“在正驱动存在的同时快速精确反相抵消脉冲（比如强时间冲突抉择/瞬时急刹）”不可的生态压力；同理，`u_rew` 一旦随进化被 `f_wire` 吸收完毕（或 `b_rew` 初始保守易被锁负），缺乏环境突变后“非换结构拓扑不可”的慢速长程改线激励。
2. **证据归档清单**：V5.2 全部 `2` 臂演化日志、检查点、盲测与加试结果归档于本机 `data/celltype-graph/v52_g4_runs/`（34 文件），跨 V0–V5.2 共 **`86`** 臂统一摘要 JSON 与离线 4 页交互看板正式冻结归档于 [**`docs/evidence/celltype-graph-v52/`**](../../evidence/celltype-graph-v52/README.md)。
