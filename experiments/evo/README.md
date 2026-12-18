# `experiments/evo` — 三层正交进化与多细胞稀疏有向图平台

本包由原阶段 `06-celltype-graph`（`celltype_graph/`）全量重构升级而来，遵循**核心契约与三层完全正交解耦**：

$$\text{Experiment} \;=\; \underbrace{\texttt{brains/}}_{\text{发育大脑与神经动力学}} \;\times\; \underbrace{\texttt{worlds/}}_{\text{连续具身/脉冲物理世界}} \;\times\; \underbrace{\texttt{ops/}}_{\text{零脑先验纯黑盒优化器}}$$

- **零重复与真解耦**：大脑（`BrainSpec`）、世界（`WorldSpec`）与优化器（`OpSpec`）仅通过 [`spec.py`](spec.py) 定义的端口契约、外部奖赏通道（`expects_external_r_env == provides_external_r_env`）与机身交集耦合；支持任意合法组合的自由拼装与 [`presets.py`](presets.py) 一键复现。
- **纯 FP32 零溢出与无依赖 NVRTC**：全部 GPU 滚动核与拓扑发育核通过 [`nvrtc_utils.py`](nvrtc_utils.py) 直接调用本机 NVRTC / CUDA Driver（`--fmad=false`、`allow_tf32=False`、`local_spill_bytes == 0`、`dual_perm == 0.0`）。
- **设计理论与证据归档**：核心设计见 [`docs/design.md`](../../docs/design.md)，全量术语表见 [`docs/graph-parameter-terms.md`](../../docs/graph-parameter-terms.md)，各代专题实测与设计见 [`celltype-graph-v61.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v61.md)（V6.1 `8×64 / 512 / 20,480` AutoDL `2×RTX 4090` 实训中） · [`celltype-graph-v6.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v6.md)（V6-Clean `5,120` 代完训归档） · [`celltype-graph-v52.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v52.md) · [`celltype-graph-v51.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v51.md) · [`celltype-graph-v5.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v5.md) · [`celltype-graph-v4.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v4.md) · [`celltype-graph-v3.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v3.md) · [`celltype-graph-v2.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v2.md) · [`celltype-graph-v1.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v1.md) · [`celltype-graph-v0.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v0.md)，V0–V5.2 `86` 臂 `10,240` 代续训上限（`lif +0.03980`、`postanh +0.02705`）冻结交互看板见 [**`docs/evidence/celltype-graph-v52-10k/README.md`**](../../docs/evidence/celltype-graph-v52-10k/README.md)（[**`celltype_dashboard.html`**](../../docs/evidence/celltype-graph-v52-10k/celltype_dashboard.html)；`5,120` 代基线快照见 [`docs/evidence/celltype-graph-v52/README.md`](../../docs/evidence/celltype-graph-v52/README.md)，前序 V0–V5 `82` 臂看板见 [`docs/evidence/celltype-graph-v5/README.md`](../../docs/evidence/celltype-graph-v5/README.md)）。

---

## 一、核心框架、CLI 与基础设施（Package Root）

| 模块 | 职责与核心导出 |
|---|---|
| [`__init__.py`](__init__.py) | 惰性 `__getattr__` 包级统一导出注册表、`validate_compatibility`、`PRESETS_REGISTRY`、`runner` 与 `build_dashboard_html`（杜绝 `python -m experiments.evo.runner` 触发 `runpy` 双导入告警） |
| [`__main__.py`](__main__.py) | `python -m experiments.evo <subcommand>` 包级命令行入口，直接转发至 [`runner.py`](runner.py) 的 `main()` |
| [`spec.py`](spec.py) | 三层正交静态契约 `BrainSpec` / `WorldSpec` / `OpSpec`、统一优化输出 `OpResult`、执行配置 `RunConfig` 及兼容校验器 `validate_compatibility(brain, world, body=...)` |
| [`presets.py`](presets.py) | `PresetSpec` 与 `PRESETS_REGISTRY`（`v0` / `v1` / `v2` / `v3` / `v4` / `v5` / `v51` / `v52` / `v6` / `v61` 共 `10` 套预设），集中维护 V0–V6.1 全部 `88` 个实验臂表（`12+10+12+24+12+12+2+2+1+1`）、`parse_arms_spec` / `parse_arm_body` 与里程碑解析 |
| [`runner.py`](runner.py) | 统一多阶段 CLI 与运行管线（`list` / `inspect` / `preflight` / `pack` / `run` / `train` / `eval` / `extra` / `summary` / `dashboard`，向后兼容 `--mode <subcmd>`），包含最小 AST 闭包无密钥打包 `collect_minimal_evo_files` / `pack_bundle`（含 V6 / V6.1 `Stage 0` 六门 preflight 与打包隔离校验）与离线汇总重建 `build_unified_summary` / `build_v51_summary`（V5.1–V6.1 共用 `{checkpoints,train_logs,eval,extra,summary}` 子目录布局，分别写出 `summary/v52_summary.{json,md}`、`v6_summary.{json,md}` 与 `v61_summary.{json,md}`） |
| [`io_utils.py`](io_utils.py) | 原子文本/JSON/PyTorch 检查点写入（`_atomic_write_text` / `_atomic_write_json` / `_atomic_torch_save`）、张量清理 `_json_sanitize`、路径防逃逸解包 `_safe_extract_tar`、仓库根解析 `_resolve_repo_root` 与打包密钥扫描 `assert_no_secrets_in_files` |
| [`nvrtc_utils.py`](nvrtc_utils.py) | 零 `cupy/triton` 依赖的 `ctypes` NVRTC + CUDA Driver 编译器、纯 FP32 禁用 TF32 开关 `enforce_pure_fp32`、显卡配置识别 `detect_gpu_profile`（`sm89 / 4090 / l4 / sm120 / generic`）、SHA-256 磁盘缓存与内核溢出/占用率探测 `CudaModulePool` |

---

## 二、Layer 1 · `brains/`（13 个注册脑模型：8 代 Celltype + 5 历史流场适配器）

由 [`brains/__init__.py`](brains/__init__.py)（`BRAIN_REGISTRY` / `get_brain` / `list_brains` / `list_brain_ids` / `list_brain_specs`）与 [`brains/base.py`](brains/base.py)（`BrainEntry` 及统一脉冲/池塘批处理与黑盒包装工具）统一对外暴露：

| `brain_id` | 源码与内核模块 | 维数 / 世界类型 / 端口 / 机身 | 核心结构说明 |
|---|---|---|---|
| `celltype_v61`（V6.1 · `--preset v61`） | [`brains/celltype_v61.py`](brains/celltype_v61.py)<br>[`brains/celltype_v61_kernel.py`](brains/celltype_v61_kernel.py) | `1,633D` · `pond` · `17->2` · 零外部 `r_env`<br>支持 `fish`（`pond_v61` · `v61_fish_lif_4reg`） | **菱形无跳接 `4` 脑区纯 `LIF` + 可归零 `1-Gate GRU`**：删除 `R0↔R3` 短路，仅保留 `R0 ↔ {R1, R2} ↔ R3`（`174/166/166/174` 自由内部 + `z` 向对称 `proj/loc`，全脑 `772` 活跃节点、最短 `S→motor` `6` 跳 / `Δt=5` 拍）、`K_cand=64` 欧氏候选 + 确定性 `10` 行端口补边、单边可归零 $\max(0,\tanh(z_{h,1}))$，三项零点锁定 `(b_i-3.0, b_type-0.5, g_theta-0.7)` 与 `w0_mode=sigmoid` |
| `celltype_v6`（V6-Clean · `--preset v6`） | [`brains/celltype_v6.py`](brains/celltype_v6.py)<br>[`brains/celltype_v6_kernel.py`](brains/celltype_v6_kernel.py) | `1,633D` · `pond` · `17->2` · 零外部 `r_env`<br>支持 `fish`（`pond_v6` · `v6_fish_lif_4reg`） | `4` 脑区显式全连通（允许 `R0↔R3`，每区 `166` 自由内部 + `24 proj + 2 loc`、`772` 活跃节点）、纯 `2` 行 `LIF`、`8` 套独立 `f_wire + 9D 4-GLU + 1-Gate GRU` 与零点 `(b_i-3.0, b_type-0.5, g_theta-1.0)` |
| `celltype_v5`（V5 · V5.1 · V5.2 统一） | [`brains/celltype_v5.py`](brains/celltype_v5.py)<br>[`brains/celltype_v5_kernel.py`](brains/celltype_v5_kernel.py) | `412D` · `pond` · `20->4` · 零外部 `r_env`<br>支持 `fish`, `jelly`（兼容 `pond_v5`、`pond_homeostat` 与 `pond_satiety`） | **V5 / V5.1 / V5.2 共享的统一 `412D` 大脑**：`20/4` 固定解剖端口、左壁 `Zone 4` 内感受、中层轻量 4 核团 $\pi$-均值半局部 + 右壁 `2×4` 全局广播口 $(g_0, g_1)$、纯非负 $w \in [0, 1]$ + 胞体单乘 $s_W$、双型独立 `105D 4-GLU` 与 `u_rew` 环形游标换边；CUDA 核动态拼接 `pond_v5`、`pond_homeostat` 或 `pond_satiety` Warp-25 物理片段，实现单脑跨三世界零溢出复用 |
| `celltype_v4` | [`brains/celltype_v4.py`](brains/celltype_v4.py)<br>[`brains/celltype_v4_kernel.py`](brains/celltype_v4_kernel.py) | `183D` · `pond` · `16->4` · 外部 `r_env`<br>支持 `fish`, `jelly`（`pond_v3` · `12` 臂） | 减法收口、共享 `34D` 原味 2D GRU（裸 3D 局部输入、逐节点 `s_W` 凸包锁界）+ 全维 `DE` 与三路细粒度混合杂交 |
| `celltype_v3` | [`brains/celltype_v3.py`](brains/celltype_v3.py)<br>[`brains/celltype_v3_kernel.py`](brains/celltype_v3_kernel.py) | `150D / 210D` · `pond` · `16->4` · 外部 `r_env`<br>支持 `fish`, `jelly`（`pond_v3` · `24` 臂） | $D_b \equiv 1$ 连续二维池塘闭环、右壁肌肉神经元普通化、共享基底 + 残差 `f_plast` 与 `v2_warp_pipe` NVRTC 核 |
| `celltype_v2` | [`brains/celltype_v2.py`](brains/celltype_v2.py)<br>[`brains/celltype_v2_kernel.py`](brains/celltype_v2_kernel.py) | `156D / 216D` · `pulse` · `16->4` · 外部 `r_env`<br>`discrete`（`ep3_a4` 等 · `12` 臂） | 全员纯减法统一 RC 膜方程、LIF 6 修复、三类独立无偏置 `20D f_plast` 与零漂移 `240 B` SMEM 融合核 |
| `celltype_v1` | [`brains/celltype_v1.py`](brains/celltype_v1.py)<br>[`brains/celltype_v1_kernel.py`](brains/celltype_v1_kernel.py) | `455D` · `pulse` · `16->4` · 外部 `r_env`<br>`discrete`（`ep3_a4` 等 · `10` 臂） | 严格 Dale `Exc/Inhib` 分家、5 类与 `mot6` 独立基础参数、`BiTanh / PosTanh / LIF` 三路激活与融合发育核 |
| `celltype_v0` | [`brains/celltype_v0.py`](brains/celltype_v0.py)<br>[`brains/celltype_v0_kernel.py`](brains/celltype_v0_kernel.py) | `425D` · `pulse` · `16->4` · 外部 `r_env`<br>`discrete`（`ep3_a4` 等 · `12` 臂） | 5 类神经元（`Drive/Mul/Gate/Inhib/Mod`）、固定 `typed` 器官区与 `ro4_direct / ro2_sign / ro4_wta` 三读出对照 |
| `mac_ns_v10a`<br>`mac_ns_v8`<br>`laminar_fluid_18d`<br>`readout_free`<br>`minimal_compact` | [`brains/legacy_fluid.py`](brains/legacy_fluid.py) | `416D / 56D / 18D / 41D / 15D` · `pulse`<br>只读薄适配 [`experiments/genomic_agent`](../genomic_agent/README.md) | 只读适配器（不改动任何 `genomic_agent` 源码），把 V10-A 拼图发育、V8 局部信用三臂、18D 层流、无读出空间组织与极简图压缩基线统一纳入 `BrainSpec` / `BrainEntry` 契约 |

---

## 三、Layer 2 · `worlds/`（15 个注册世界：6 个池塘物理引擎 + 9 个脉冲/因果世界）

由 [`worlds/__init__.py`](worlds/__init__.py)（`WORLD_REGISTRY` / `get_world` / `list_worlds`）与 [`worlds/base.py`](worlds/base.py)（`WorldEntry` 统一接口，含 `build_batch`、`run_controller`、`verify_baselines` 与 `get_cuda_world_snippet`）管理：

| `world_id` | 源码模块 | 端口与时域 | 物理/任务体制与 CUDA 片段 |
|---|---|---|---|
| （共用池塘物理底座） | [`worlds/pond_base.py`](worlds/pond_base.py) | — | 共享纯 FP32 几何、SplitMix32 确定性哈希、刚体阻尼推进、嗅羽/触须感官场与 CUDA 数学原语 |
| `pond_v3` | [`worlds/pond_v3.py`](worlds/pond_v3.py) | `16->4`, `T=7200`, 外部 `r_env=True`<br>`fish`, `jelly` | V3/V4 连续二维池塘（`Zone 0..3`、`120` 拍周期浓雾 `v_fog`、单次季节极性反转与摄食/耗能净回报） |
| `pond_v5` | [`worlds/pond_v5.py`](worlds/pond_v5.py) | `20->4`, `T=7200`, 外部 `r_env=False`<br>`fish`, `jelly` · **Warp-25 CUDA** | V5 自治内感受池塘（固定解剖、鱼嘴前移 $r_{\text{mouth}}=0.14$、左壁 `Zone 4` 原味 `[G_food, G_food, G_poison, G_poison]`、零外部 `r_env` 入脑）；提供与 `celltype_v5_kernel.py` 动态拼接的 Warp-25 CUDA 片段 |
| `pond_homeostat` | [`worlds/pond_homeostat.py`](worlds/pond_homeostat.py) | `20->4`, `T=7200`, 外部 `r_env=False`<br>`fish` · **Warp-25 CUDA** | V5.1 双营养稳态池塘（撤除浓雾 $v_{\text{fog}}\equiv 1$、双储备 $(S_1, S_2)$ + 胀满毒害 + 中寿 `[3585, 3615)` 单次平滑反转、`Zone 3` 饥渴驱力、`Zone 4` 缓解/痛苦与 `8` 项参考控制器天际线）；提供 Warp-25 CUDA 片段 |
| `pond_satiety` | [`worlds/pond_satiety.py`](worlds/pond_satiety.py) | `20->4`, `T=7200`, 外部 `r_env=False`<br>`fish` · **Warp-25 CUDA** | V5.2 双变量饱腹-健康池塘（无雾、饱腹度 $s$ 与健康积分 $H$、单峰健康率 $f_{\text{sat}}$ 峰值 $s=0.5$、运动耗能并入饱腹消耗、每 `1800` 拍连续余弦翻转 `u_flip_v52`、`Zone 3=[s,s,1-s,1-s]`、`Zone 4` 瞬时好/坏 `[g_good,g_good,g_bad,g_bad]`、`omit_satiety` 消融与 `9` 项参考控制器 `verify_v52_pond_baselines`）；提供 Warp-25 CUDA 片段 `get_v52_cuda_world_snippet` |
| `pond_v6` | [`worlds/pond_v6.py`](worlds/pond_v6.py) | `17->2`, `T=3600`, 外部 `r_env=False`<br>`fish` · **CUDA 片段** | V6-Clean `17` 口原味感官 × 双鳍 `{0,1}^2` 池塘（`6` 斑块 `0.0%` 异类重叠、捕食者阴影独立 SplitMix32 流、`9` 控制器梯度基线与安全回退重生）；提供与 `celltype_v6_kernel.py` 拼接的零溢出 CUDA 世界片段 |
| `pond_v61` | [`worlds/pond_v61.py`](worlds/pond_v61.py) | `17->2`, `T=3600`, 外部 `r_env=False`<br>`fish` · **CUDA 片段** | V6.1 均匀出生与守恒腐臭嗅场池塘（`[-0.74, 0.74]^2` 拒判采样 `min_r>=0.46 / min_gr>=0.56 / min_any>=0.36`、腐臭嗅觉按 `0.5*(k4+k5)` 守恒并新增第 `10` 支 `blind_circle` 盲扫基线）；提供零溢出 CUDA 世界片段 `get_v61_cuda_world_snippet` |
| `ep3_a4`, `mirror_a`, `mirror_b`, `mirror_s`, `mirror_s_long`, `mirror_b4`, `temporal_xor`, `subspace_drift`, `compositional_causal` | [`worlds/pulse_worlds.py`](worlds/pulse_worlds.py) | `12/16/32 -> 3/4/5`, `T=400..3600`<br>外部 `r_env=True`, `discrete` | 对 [`experiments/genomic_agent`](../genomic_agent/README.md) 全部 `9` 个脉冲/因果世界实施只读 `WorldSpec` / `WorldEntry` 适配（`ep3_a4`、`mirror_{a,b,s,s_long,b4}`、`temporal_xor`、`subspace_drift`、`compositional_causal`） |

---

## 四、Layer 3 · `ops/`（8 个纯黑盒优化算子）

由 [`ops/__init__.py`](ops/__init__.py)（`OP_REGISTRY` / `get_op` / `list_ops` / `list_op_specs` / `run_op`）与 [`ops/base.py`](ops/base.py)（`OpEntry` 及边界归一化、LHS 宽采样、断点路径与黑盒批评估辅助）提供统一签名 `run_op(op_id, init_low=..., init_high=..., eval_batch_fn=..., ...) -> OpResult`：

| `op_id` | 源码模块 | 类别与核心算法机制 | 兼容特性 |
|---|---|---|---|
| `ga_spatial_v61` | [`ops/ga_spatial_v61.py`](ops/ga_spatial_v61.py) | **无量纲 CRN 多数票 `8×64` 空间 GA（V6.1）**：默认 `n_pop=512 (8×64)`、`evo_gens=20,480` 与 `7` 档里程碑 `640, 1280, 2560, 5120, 10240, 15360, 20480`（向下兼容 `resolve_v61_spatial_grid(384)=(6, 64)`）；统一无量纲域 `[-1, 1]^D`、`3×3` Moore 邻域当期 CRN `fit_par` softmax 择偶、尺度不变片段交叉 $p_{\text{cx}}=0.5\,D^{-u}$、二项变异计数 $K_i=\max(1,\mathrm{Binomial}(D,0.5\,D^{-u}))$ + $t_{2.5}$ 步长、CRN 严格世界多数票替换（`mean(fc) > mean(fp)` 且 `>= 3/4` 世界获胜）、无局部冠军豁免的 Weibull 衰老替换与分层 `8` 区 + Top-8 `32` 试次终选 | 纯黑盒零脑先验、支持规范化、多卡并发与断点精确续跑 |
| `ga_spatial_v6` | [`ops/ga_spatial_v6.py`](ops/ga_spatial_v6.py) | **无量纲 `6×64` 空间 GA（V6-Clean）**：`[-1, 1]^D`、`p_cx=0.5*D^(-u)` 片段交叉、零克隆幂律 $k^{-1.5}$ 变异计数 + $t_{2.5}$ 步长、严格单标量 $f_c > f_p$ 替换、含局部冠军衰老豁免与 `32` 试次终选 | 纯黑盒零脑先验、支持规范化与断点续跑 |
| `ga_spatial` | [`ops/ga_spatial.py`](ops/ga_spatial.py) | **极简拉伸环面空间 GA（`4×48` 环面，V5.2）**：`3×3` Moore 邻域内 `ema` 标准差归一化 softmax 择偶（零全局排名、禁自交）、每子代 $\lvert\text{Cauchy}\rvert$ 调制的统一重尾片段交叉 $p_{\text{cx}}=0.5(1-e^{-0.04\lvert c\rvert})$、固定双分布变异（个数 $p_{\text{mut}}=1-e^{-0.025\lvert c\rvert}$ 无保底、步长 $0.10\,b_m\,t_{1.5}$ 无截幅）、`0.25·IQR` 噪声边际父子替换 + Weibull $\tau_{\text{life}}=15.0$ 衰老邻域定殖、`8` 区 + 全局前 `8` 去重终选（零元基因、零 `K_gen`、零 `loc_scale`、零名人堂） | 纯黑盒零脑先验、支持规范化与断点精确续跑 |
| `ga_natural` | [`ops/ga_natural.py`](ops/ga_natural.py) | **空间环面自然进化（`8×24` 环面）**：`5` 维可遗传对数元基因 `(l_geo, l_gen, p_mut, sigma_mut, nu_tail)` + 三角波反射、有界稳健遗传距 $d_{\text{gen}}$、禁自交双光滑生殖隔离择偶、零外推同源片段交叉、环面局域 Student-$t$ 变异与 Weibull $\tau_{\text{life}}=25.0$ 衰老定殖 | 纯黑盒零脑先验、支持规范化与断点精确续跑 |
| `meta4i_v3` | [`ops/meta4i_v3.py`](ops/meta4i_v3.py) | **零模拟退火零分数先验四岛 GA**：`12.5%` 验证精英 + `8.3%` 中位数准入新人 + `k=3` 锦标赛 + `12.5%` 上半区最远点多样性，配 `BLX-0.30` / DE `current-to-pbest/1` / Cauchy 跳跃 / OBL（复用 `mac_ns_v9_ga.run_meta4i_v3`） | 严格正仿射不变、支持整块保护与规范化 |
| `textbook_ga` | [`ops/textbook_ga.py`](ops/textbook_ga.py) | **标准代际教科书 GA**：精英保留 + `k`-锦标赛选择 + SBX 模拟二进制交叉 + 定尺度高斯变异（复用 `mac_ns_v9_ga.run_textbook_ga`） | 简洁可控基线、支持规范化与断点续跑 |
| `shade_speciated` | [`ops/shade.py`](ops/shade.py) | **生态位分种 SHADE**：归一化表型空间动态领袖分种 + 外部历史档案 + 柯西 $F$ / 正态 $CR$ Lehmer 加权历史记忆池 + `current-to-pbest/1`（抽取自 `highres_fluid_genetics.py`） | 支持规范化、致死熔断与断点续跑 |
| `es_nes` | [`ops/es_nes.py`](ops/es_nes.py) | **对偶对角自然演化策略（NES）**：正反成对扰动采样 + 居中秩/Z-score 效用整形 + 对角 Adam 步进 + 线性 $\sigma$ 衰减（抽取自 `evolve.py` / `v2_evolve.py`） | 无梯度连续策略基线、支持规范化与断点续跑 |

---

## 五、模块化 4 页离线交互看板（`dashboard/`）

零外部 CDN 单文件 HTML 生成系统，彻底拆分为统一数据适配器与四页（`Overview` + 三域专页）独立渲染模块：

- [`dashboard/__init__.py`](dashboard/__init__.py)：统一导出注册表、加载器与 `build_dashboard_html` / `generate_dashboard_html` / `main`。
- [`dashboard/interface.py`](dashboard/interface.py)：跨代统一注册表（覆盖 V0–V5 `82` 臂 + V5.1 `2` 臂 + V5.2 `2` 臂 + V6 `1` 臂 + V6.1 `1` 臂共 `88` 臂及 `data/evo/*` 自定义运行）、双源磁盘与冻结摘要回退加载器（`V5.2` 默认优先加载 `data/celltype-graph/v52_10k_runs/` 并在缺失时回退 `v52_g4_runs/`，经 `_resolve_v52_runtime_spec` 按实载代数与里程碑动态返回运行时规格且支持 `--extra-run` 显式覆写；`V6 / V6.1` 对应扫描 `v6_runs / v61_runs`）、对称 `Exc/Inhib` 与 V5 灭绝 `4-GLU` 去中性化 Spearman $\rho$ 审计、V3–V5 12 段成体状态分型以及 `PondWorld` 运动学轨迹压缩提取。
- [`dashboard/builder.py`](dashboard/builder.py)：零 CDN HTML 单文件装配器与 **`Overview` 总览页**（顶部 `Brain / World / Op / Body` 正交筛选、V0–V5.2 版本切换、跨代总览对比与全臂排行榜）。
- [`dashboard/pages_brain.py`](dashboard/pages_brain.py)：**`🧠 Brain` 页**（脑模型规格、核团定额/解剖配比、右壁全局广播互相关、12 段成体 `(e, w, rewire, g0, g1)` 生命周期、`4-GLU / 2D GRU / f_plast` 审计与脑内消融）。
- [`dashboard/pages_ops.py`](dashboard/pages_ops.py)：**`🧬 Ops` 页**（`5` 算子黑盒对比卡片、适应度/基因物理参数双联动曲线、`ga_natural` 空间环面生态与后半程去中性化收敛审计）。
- [`dashboard/pages_world.py`](dashboard/pages_world.py)：**`🌍 World` 页**（环境契约与 `PondWorld-V5.1` 8 控制器基准天际线、2D 池塘交互回放含双营养储备进度条、分域指标、世界消融与跨机身对照）。

---

## 六、常用运行命令与单元测试

详细测试清单见 [`tests/README.md`](tests/README.md)（`experiments/evo/tests/` 共 `11` 套 `115` 项纯 CPU/CUDA 回归校验；连同 `scripts/tests/test_scheduler.py` 共 `12` 套 `121` 项）：

```powershell
# 运行 experiments/evo + scripts/tests 全套单元测试（12 套共 121 项）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo/tests scripts/tests

# 列出全部已注册的 brains (13) / worlds (15) / ops (8) / presets (10)
.\.venv\Scripts\python.exe -B -m experiments.evo list

# 校验预设或任意正交三元组合的兼容性
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v51
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v52
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v61
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --brain celltype_v61 --world pond_v61 --op ga_spatial_v61 --body fish

# 执行 Stage 0 预检（V6.1 含完整 6 门 CUDA/拓扑/10 控制器/gen0/world_sens_diff 预检）与无密钥最小闭环打包
.\.venv\Scripts\python.exe -B -m experiments.evo preflight --preset v51 --validate-only
.\.venv\Scripts\python.exe -B -m experiments.evo pack --preset v51
.\.venv\Scripts\python.exe -B -m experiments.evo preflight --preset v52 --validate-only
.\.venv\Scripts\python.exe -B -m experiments.evo pack --preset v52
.\.venv\Scripts\python.exe -B -m experiments.evo preflight --preset v61 --json
.\.venv\Scripts\python.exe -B -m experiments.evo pack --preset v61 --gpu-profile 4090 --json

# V6.1（8×64 / pop=512 / 20,480 代 / 7 档里程碑 640..20480）云端全流程与离线汇总
.\.venv\Scripts\python.exe -uB -m experiments.evo run --preset v61 --gpus auto
.\.venv\Scripts\python.exe -uB -m experiments.evo summary --preset v61

# 生成模块化 4 页零 CDN 离线交互看板（默认输出及 V5.2 10,240 代上限冻结归档重建）
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions all --out data/evo/evo_dashboard.html
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3,v4,v5,v51,v52 --extra-run v52:data/celltype-graph/v52_10k_runs --out docs/evidence/celltype-graph-v52-10k/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v52-10k/celltype_v0_v52_10k_unified_summary.json
```
