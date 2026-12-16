# `experiments/celltype_graph`（`06-celltype-graph`：无流体多细胞类型稀疏有向图）

脱离三维 Navier-Stokes 流场后的独立前沿实验包：死守严格局部三维拓扑（零长程捷径、零 `S->M` 直连、纯 FP32 `dual_perm == 0.0`），以**工作记忆 = 局部激活流动、长期记忆 = 突触参数结构**为物理底座，探索多细胞类型分工、静止零平台（`PosTanh` / `LIF`）与零反传在线信用分配。

## 模块结构

- **统一接口与跨代离线曲线看板（`V0 / V1 / V2 / V3 / V4 / V5` 共 `82` 臂统一收口）**：[__init__.py](__init__.py) · [__main__.py](__main__.py) · [celltype_interface.py](celltype_interface.py) · [celltype_dashboard.py](celltype_dashboard.py) · [tests/test_celltype_unified.py](tests/test_celltype_unified.py) — 提供唯一 `CELLTYPE_REGISTRY`、运行时适配器（`init_genome` / `decode_genome` / `develop_batch` / `load_checkpoint` / `dispatch_g4_cli`）、对称 `Exc/Inhib` 去中立后半段 Spearman $\rho$ 参数趋势审计（含 V5 `glu4_inhib_norm/glu4_exc_norm`）、2D GRU / `4-GLU` 主导型分位数、广播互相关解码与成体 12 段 `(e, w, rewire, g0, g1)` 分型、零 CDN 离线 HTML 看板生成器与 `python -m experiments.celltype_graph` CLI（最新 V0–V5 `82` 臂实测归档于 [`docs/evidence/celltype-graph-v5/celltype_dashboard.html`](../../docs/evidence/celltype-graph-v5/celltype_dashboard.html) 与 [`celltype_v0_v5_unified_summary.json`](../../docs/evidence/celltype-graph-v5/celltype_v0_v5_unified_summary.json)；前序 V0–V4 与 V0–V3 基线保留在 [`docs/evidence/celltype-graph-v4/`](../../docs/evidence/celltype-graph-v4/README.md) 与 [`docs/evidence/celltype-graph-v1/`](../../docs/evidence/celltype-graph-v1/README.md)）。
- **V5 `412D` 方案甲（最新已完训归档，`2026-12-16` AutoDL 5×RTX 4090 `10+2` 波次 `22.65 GPU-h` / `¥51.65` 全量收官，`119` 份文件入库 `data/celltype-graph/v5_g4_runs/`，参见 [V5 412D 实测终稿](../../docs/experiments/06-celltype-graph/celltype-graph-v5.md)）**：[celltype_v5_pond.py](celltype_v5_pond.py) · [celltype_v5_model.py](celltype_v5_model.py) · [celltype_v5_kernel.py](celltype_v5_kernel.py) · [celltype_v5_g4.py](celltype_v5_g4.py) · [tests/test_celltype_v5.py](tests/test_celltype_v5.py) — 固定 `20` 感官 / `4` 运动解剖端口并引入鱼嘴前移（$r_{\text{mouth}} = 0.14$），以左壁 `Zone 4` 输入 `[G_food(t-1), G_food(t-1), G_poison(t-1), G_poison(t-1)]` 原味双通道内感受彻底取代外部 `r_env`；中层 `N_mid = 768` 纯组织恢复轻量 `G = 4` 高斯核团（配 `W_film 4×3` 与 $\pi$-加权半局部均值 $\bar{p}^{\text{nuc}}_k$）及右壁固定 `2×4` 普通输出神经元（`4` 肌肉 + 构 $g_0, g_1$ 的 `4` 全局口）仅馈入局部可塑性；配 `Exc / Inhib` 独立双套 **`105D H=4` 双线性 GLU + 解耦 `(f,i)` 门 + 直出 `u_rew` 换边头**、全脑统一纯非负 $w \in [0, 1]$ 与胞体单乘 $s_W$。**实测结果**：**`#1 v5_fish_lif_rewire = +0.0545 ± 0.0090`（`20/20` 世全正 `fail=0%`、`alw1=0.0%`、`zero_glob Δ=-0.0579`、`omit_intero Δ=-0.0607`、`2×_life=+0.0510`、`lesion25 104.3%`）**；诚实边界：`11/12` 滞留 `412D` 冷启动悬崖、`#1` `100% Exc` 极化与单核塌缩、`no_fog` 节律起搏依赖（`-0.0444`）。
- **V4 减法收口与原味 2D GRU（最新已完训代码归档，`2026-12-15` AutoDL `10` 卡 `¥25.43` 12 臂 × `2,560` 代 + Top-4 加试全量收官，参见 [V4 实验文档](../../docs/experiments/06-celltype-graph/celltype-graph-v4.md)）**：[celltype_v4_model.py](celltype_v4_model.py) · [celltype_v4_kernel.py](celltype_v4_kernel.py) · [celltype_v4_g4.py](celltype_v4_g4.py) · [tests/test_celltype_v4.py](tests/test_celltype_v4.py) — 砍掉 `hand`、`lam_r / r_bar`、`lam_w` 与外包 `tanh`，`BiTanh / PosTanh / LIF` 统一 `183D` 喂裸 3D 输入的共享 `34D` 原味 2D GRU + 逐节点 `s_W` 与双更新偏置（`n_p4 = [lam_u, s_W, b_ze, b_zW]`），配档 1 三路混合细粒度杂交与全维 DE + `@1280` 里程碑对比；纯 FP32 `v2_warp_pipe` 内核通过 `196/196` 核 `0 B` spill 与 `<= 3.37e-6` 等价性；12 臂均值 `J_life = +0.0752`（较 V3-MLP `+35.5%`）、**#1 `v4_jelly_bitanh_state_gru2d = +0.1566 ± 0.0096`**（`Jelly` `+60.5%`）、成体 `8 healthy / 4 explosion / 0 early_freeze`，全量 `114` 文件 SHA-256 归档于 `data/celltype-graph/v4_g4_runs/`。
- **V3 连续二维 `PondWorld` 终版（`2026-12-15` AutoDL `2×RTX 4090` 24 臂 × `1,280` 代 + Top-4 加试 + 收敛审计全量收官，参见 [V3 实验文档](../../docs/experiments/06-celltype-graph/celltype-graph-v3.md)）**：[celltype_v3_pond.py](celltype_v3_pond.py) · [celltype_v3_model.py](celltype_v3_model.py) · [celltype_v3_kernel.py](celltype_v3_kernel.py) · [celltype_v3_g4.py](celltype_v3_g4.py) · [tests/test_celltype_v3.py](tests/test_celltype_v3.py) — 取消微拍进入连续二维 `PondWorld`（`jelly/fish × 3 激活 × 2 迹 × 2 可塑性 = 24` 臂，`150D hand / 210D mlp`），`v2_warp_pipe` 纯 FP32 内核在 `Stage 0` 通过 `388/388` 核 `0 B` spill 与 `<= 2.04e-6` 等价性校验；24 臂均值 `J_life = +0.04212`（`#1 v3_jelly_bitanh_diff_mlp = +0.12037 ± 0.0076`），成体呈现 `5 healthy / 13 explosion / 6 early_freeze` 分化。
- **V2 终版（`2026-12-14` Colab `gpu-g4` 12 臂 × 420 代 + Top-4 加试全量收官，`#1 v2_bitanh_diff_mlp = 0.3696`、`omit_ctx = -6.77 pp`、`sm_89 / sm_120` 全 `196/196` 核 `0 B` spill；完整公式、基因表、双卡实测与基因/成体双重收敛审计见 [`celltype-graph-v2.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v2.md)）**：
  - [celltype_v2_model.py](celltype_v2_model.py)：`V2_DIM_HAND = 156`（3 块，`Block 0: 0..18`, `Block 1: 19..88`, `Block 2: 89..155`，整块保护 `(1, 2)`）与 `V2_DIM_MLP = 216`（6 块，按 `0=Exc / 1=Inhib / 2=Motor` 追加 `Block 3..5` 共 3 套独立无偏置 `4->4(tanh)->1` `20D f_plast`，整块保护 `(1, 2, 3, 4, 5)`）；默认 `V2_DEFAULT_EVO_GENS = 420`；全三激活统一砍除 `a_act`（固定 `1.0`）与输入前 `* lam_u`（共享 `u_pre = (1 - lam_u)*u + z_drv`）；均匀三维盒 $U(0.02,0.98)^3$ 零核团发育（产出 `node_type`）、纯 2 类 Dale `Exc/Inhib`、LIF EMA 归一化前迹、Dale `Inhib` 负号资格迹 `sgn_r`、整拍均率 `rho_bar`、无偏线性 RPE `delta = r_eff - r_bar`、每外拍三类独立 `PLAST_MLP`（静默边零漂移跳过、`W2_pl==0` 退化 `no_plast`）、12 臂矩阵、9 项配对因果消融、`always_1_frac` 活体诊断、`gen=0` LIF 存活/Goldilocks 率检查，以及 `LPT` 降序 `D_b` 发射排序（`sort_lpt=True`）、零重建流适配 `_adapt_v9_stream_to_v2`（`25.7×–33.1×`）与 GPU 模板缓存/纯接线投机批重抽/批量回退重修（发育 `3.82×`）。
  - [celltype_v2_kernel.py](celltype_v2_kernel.py)：零外部依赖纯 FP32（`allow_tf32=False`, `--fmad=false`）NVRTC CUDA 内核（`v2_celltypes_k12_fp32_v2`），含单路融合发育核 `run_v2_develop_wire_cuda`（`get_v2_dev_wire_attrs`）与深度优化 2 类双缓冲滚动核 `run_v2_rollout_cuda`（单一 `float4` `n_p4` 加载、`edge_flags` 单 `uint32_t` 位掩码 + 纯 12-bit `pk6[6]` + 无乘号取反、线程 `0..59` 一次性协作加载 `240 B` SMEM 常驻 3 套 `f_plast` 权重并按 `pl_id = node_type[j]` 零分支直索引、无发散统一展开 `v2_eval_fplast`、`h_prev_j` 编译期裁剪晋升 `postanh_state_mlp` 至 `reg_mode=1`，及 `N=1152` `bt=(768,640,512,384)` 阶梯回退），强制全部 `192` 个滚动核变体（`120` 独立 `.cubin`，`N_mid∈{192,384,768,1152} × 3 act × 2 trace × 2 plast × pl0/1 × no_abl0/1`）+ `4` 尺度 `dev_wire_fused` 共 `196` 核在 `sm_89 / sm_120` 均严格 `local_spill_bytes == 0`，RTX 4060 Ti 实测 `MLP` 提速 `1.28×–1.58×`（相对 `HAND` 开销压缩至 `1.09×–1.38×`）。
  - [celltype_v2_g4.py](celltype_v2_g4.py)：支持 `--mode preflight`（`hand` & `mlp` 全核零溢出门禁 + `verify_v2_cuda_parity` + `preflight_verify_v2` + `gen=0` LIF 存活率硬门禁，G4 `sm_120` `10.8–11.2 s` 全过）、`--mode pack`（最小传递闭包 `celltype_v2_g4_pack.tar.gz` + `G4_LAUNCH_COMMANDS.md` + `manifest.json`）、`--mode run`（12 臂 420 代断点续跑队列 + Top-3/Top-4 扩展加试，G4 `2.02 h` 全量收官，#1 `v2_bitanh_diff_mlp = 0.3696`、#2 `v2_bitanh_diff_hand = 0.3634`、#3 `v2_bitanh_state_hand = 0.3569`）与 `--mode summary`（离线榜单重建）。
  - [tests/test_celltype_v2.py](tests/test_celltype_v2.py)：离线 CPU 回归单测，覆盖 `156D / 216D` 双维分块与 `(1, 2, 3, 4, 5)` 整块杂交、精确零退化与 `W2_pl == 0` 退化、`Exc / Inhib / Motor` 三套 `f_plast` 独立不串扰、全三激活统一无 `a_act` / 无 `* lam_u` RC 积分、每外拍 `f_plast` 非奖励拍活跃更新与静默边 `0.0`、Dale 负号迹与无偏线性 RPE、整拍均率衰减、3×2×2 暗室归零与 `dual_perm == 0.0`、`tax_neg005`、9 项消融、跨 $N_{\text{mid}}$ 扩脑及 12 臂 G4 辅助函数。
- **V1（`2026-12-14` Colab `gpu-g4` 10 臂全量收官，完整公式、455D 基因表与实测审计见 [`celltype-graph-v1.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v1.md)）**：
  - [celltype_v1_model.py](celltype_v1_model.py)：`455D` 七块拼图基因组（5 类细胞各自独立 6D 基础参数 `type6[0..4]` + 独立运动端 `mot6` + 4 核团空间调制 + `g_cell` + 4 路并行 `f_wire`）、严格 Dale 正负权分家（`Exc(+)` / `Inhib(-)` / `Mul` / `Gate` / 完整成年可塑局部 `Mod`，彻底移除全局 `W_mod_in` 捷径与冻结）、三路激活对照（`BiTanh` / `PosTanh` 0 左侧平线 / `LIF {0,1}` 硬复位 + STDP 前迹）、状态积 vs 差分赫布迹（`state` / `diff`）及 10 臂全矩阵与活体拓扑/混沌取证；配套接入融合发育核、快速出度统计与 GPU 种子缓存。
  - [celltype_v1_kernel.py](celltype_v1_kernel.py)：零外部依赖纯 FP32（`allow_tf32=False`, `--fmad=false`）NVRTC CUDA 内核，含零溢出融合发育核 `v1_develop_wire_fused`（`21.00×` 发育提速）与双缓冲 `v1_rollout_chunk`（`NO_ABL / TWO_TYPE` 特化，提速 `1.28×–2.09×`），全面支持 `BiTanh / PosTanh / LIF` 与 `state / diff` 迹、任意 $N_{\text{mid}} \in \{192, 384, 768, 1152\}$，`0 B` 寄存器溢出校验。
  - [celltype_v1_g4.py](celltype_v1_g4.py)：Stage 0 硬门禁预检、Colab `gpu-g4` 最小自包含打包器与 10 臂 360 代 + Top-3 扩展加试（`mirror_a4 / mirror_b4 SNR / N={384,768,1152}`）断点编排器；G4 `1.41 h` 全量实测 `#1 v1_bitanh_ei = 0.3281` 首次实锤抑制神经元真因果分工（`ablate_inhib -5.20 pp p=4.0e-6`、`omit_ctx -1.70 pp p=0.0271`）。
  - [tests/test_celltype_v1.py](tests/test_celltype_v1.py)：12 项离线 CPU 回归单测，覆盖 `455D` 编解码与零退化、严格 Dale 正负权分家、`BiTanh / PosTanh / LIF` 暗室归零与 `dual_perm == 0.0`、`tax_neg005`、差分赫布迹、动态扩脑与 `meta4i_v3`（`BLX-0.30`）仿射不变性。
- **V0（`2026-12-13` Colab `gpu-g4` 12 臂全量收官，报告见 [`celltype-graph-v0.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v0.md)）**：
  - [celltype_v0_model.py](celltype_v0_model.py) / [celltype_v0_kernel.py](celltype_v0_kernel.py) / [celltype_v0_g4.py](celltype_v0_g4.py) / [tests/test_celltype_v0.py](tests/test_celltype_v0.py)（12 项）：`425D` 5 类极简神经元（`Drive / Mul / Gate / Inhib / Mod`）、固定器官区（`typed` vs `full_perm`）与三读出（`ro4_direct / ro2_sign / ro4_wta`）12 臂对照；Top-5 全员 `0.3033–0.3109` 全面反超带 3D 流场的 V10-A，`ro4_direct` 完胜，并经图可达性与活体动力学取证锁定“双向 `tanh` 缺 0 平台致 96–98% 混沌全亮 + 30% 负负得正假关联”及“非 `Drive` 细胞死角隔离”两大根因，直接催生 V1。
- [单元测试说明](tests/README.md)（[test_celltype_unified.py](tests/test_celltype_unified.py) · [test_celltype_v5.py](tests/test_celltype_v5.py) · [test_celltype_v4.py](tests/test_celltype_v4.py) · [test_celltype_v3.py](tests/test_celltype_v3.py) · [test_celltype_v2.py](tests/test_celltype_v2.py) · [test_celltype_v1.py](tests/test_celltype_v1.py) · [test_celltype_v0.py](tests/test_celltype_v0.py)）。

## 常用运行命令

```powershell
# 运行 06-celltype-graph 全套 CPU 离线单测（统一接口 + V0 + V1 + V2 + V3 + V4 + V5）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/celltype_graph

# V5（412D 方案甲，12 臂 × 2,560 代已完训）本地 Stage 0 预检、打包与汇总
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v5_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v5_g4 --mode pack
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v5_g4 --mode summary
.\.venv\Scripts\python.exe -B -m experiments.celltype_graph inspect --version v5

# V4（183D 原味 2D GRU，12 臂 × 2,560 代）本地 Stage 0 预检、AutoDL 打包与双卡调度
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v4_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v4_g4 --mode pack
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v4_g4 --mode run --gpus auto
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v4_g4 --mode summary

# 统一接口 CLI 与零 CDN 跨代曲线看板（V0-V5 共 82 臂）
.\.venv\Scripts\python.exe -B -m experiments.celltype_graph list
.\.venv\Scripts\python.exe -B -m experiments.celltype_graph inspect --version v5 --arm v5_fish_lif_rewire
.\.venv\Scripts\python.exe -B -m experiments.celltype_graph dashboard --out docs\evidence\celltype-graph-v5\celltype_dashboard.html --summary-out docs\evidence\celltype-graph-v5\celltype_v0_v5_unified_summary.json

# 运行 V3（24 臂连续二维 PondWorld）预检 / G4 调度
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph g4 --version v3 --mode preflight

# V2 本地 RTX 4060 Ti Stage 0 预检、G4 打包与离线汇总
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v2_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v2_g4 --mode pack
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v2_g4 --mode summary

# V1 本地 RTX 4060 Ti Stage 0 预检与 G4 打包
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v1_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v1_g4 --mode pack

# V0 本地预检与打包
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v0_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v0_g4 --mode pack
```
