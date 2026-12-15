# `celltype_graph` 单元测试

验证无流体多细胞类型稀疏有向图（`06-celltype-graph` V0 / V1 / V2 / V3 与统一接口）的纯 CPU 离线回归测试：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/celltype_graph
```

| 套件 | 测什么 | 测试文件 |
|---|---|---|
| 统一接口与看板 | 验证 V0–V3 58 臂 `CELLTYPE_REGISTRY`、统一运行时初始化/解码/发育、4 类参数趋势分类与去中立检测、合成数据看板 HTML/JSON 导出及 `data/celltype-graph/` 真实归档校验（5 项） | [test_celltype_unified.py](test_celltype_unified.py) |
| V3 | 验证 `PondWorld` 连续时空物理解算、手势/鱼水母形态端口映射、`150D/210D` 基因组解码与纯 CPU 参考步对齐等核心不变量（9 项） | [test_celltype_v3.py](test_celltype_v3.py) |
| `06-celltype-graph` V2 12 臂（156D hand / 216D mlp）全员减法与 3 套独立 `f_plast` 测试（18 项） | 检验 `156D hand / 216D mlp` 双维分块基因（`V2_HAND_WHOLE_BLOCKS=(1,2)`、`V2_MLP_WHOLE_BLOCKS=(1,2,3,4,5)`、`Exc/Inhib/Motor` 3 套独立 `20D f_plast`）与 12 臂矩阵解析、双维零退化为纯欧氏 12-NN 零均值初权、零核团 3D 均匀发育 + 严格 Dale 2 类 5D 隔离、全三激活统一去 `a_act` 与去 `*lam_u` 缩水（`u_pre=(1-lam_u)*u+z_drv`）、Dale `Inhib` 负号资格迹（`sgn_r=-1`）、无偏线性 RPE（25%/75% 均值趋零）、LIF 有界 EMA `p_mid<=1.0` + 拍内均率 `rho_bar` 衰减、每外拍无偏置 `f_plast`（精确公式、非奖励拍更新、静默边 `0.0` 跳过与 `e==0/rho==0` 稀疏快捷路径、`W2_pl==0` 退化 `no_plast`、`lam_w` 无关性、Dale 与 `freeze_mid_plast`）、`Exc/Inhib/Motor` 3 套 `f_plast` 零串扰严格隔离、12 组合暗室归零与 `ro4_direct` 唯一最大平票拒判、`diff` 迹稳态归零、12 组合 `dual_perm==0.0` 与 `tax_neg005`、9 项配对消融（`hand/mlp`）、动态 $N_{\text{mid}}\in\{192,384,768,1152\}$ 扩脑、`meta4i_v3` `1000*f+500` 仿射不变性、活体诊断（含 `always_1_frac`）、12 臂 G4 编排器及 LPT 降序 $D_b$ 发射排序比特等价与默认 `420` 代契约 | [test_celltype_v2.py](test_celltype_v2.py) |
| `06-celltype-graph` V1 455D 真分家与三路激活平台测试（12 项） | 检验 `455D` 七块基因编解码/零退化与 `canonicalize_nuclei_by_x` `0.0` 等价、5 类独立基础参数 + 运动端 `mot6`、严格 Dale 正负权分离（`Exc>=0 / Inhib>=0` 减性抑制）、完整可塑局部 `Mod`（零 `W_mod_in` 捷径）、`BiTanh / PosTanh / LIF` 暗室归零与严格唯一最大读出（`tie_cnt == 1`）、`dual_perm == 0.0`、`tax_neg005`、差分赫布迹、动态 $N_{\text{mid}}$ 缩放、`meta4i_v3`（`BLX-0.30`）仿射不变性与 10 臂 G4 编排器 | [test_celltype_v1.py](test_celltype_v1.py) |
| `06-celltype-graph` V0 425D 5 类细胞稀疏有向图测试（12 项） | 检验 `425D` 七块基因编解码/零退化与 `canonicalize_nuclei_by_x` `0.0` 等价、`K_in=12` 拓扑零 `S->M` 直连、5 类细胞机制、三套读出（`ro4_direct / ro2_sign / ro4_wta`）暗室归零/`tax_neg005`/`dual_perm==0.0`、动态 $N_{\text{mid}}$ 缩放、`meta4i_v3` 仿射不变性与配对消融不变量 | [test_celltype_v0.py](test_celltype_v0.py) |
