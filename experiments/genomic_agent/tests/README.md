# `genomic_agent` 单元测试

验证短基因发育异构体（`v1`、严格同参数量 `v2` 与无拐杖协同发育 `v3`）的 CPU 离线回归测试：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent
```

| 文件 | 测什么 | 测试文件 |
|---|---|---|
| `06-celltype-graph` V0 5 类细胞 425D 稀疏有向图测试（12 项） | 检验 `425D` 七块基因编解码/零退化与 `canonicalize_nuclei_by_x` `0.0` 等价、`K_in=12` 拓扑零 `S->M` 直连、5 类极简细胞机制（`Inhib>=0`、`Mod` 成年冻结与单敲）、三套读出（`ro4_direct / ro2_sign / ro4_wta`）暗室归零/`tax_neg005`/`dual_perm==0.0`、动态 $N_{\text{mid}}$ 缩放、`meta4i_v3` 仿射不变性/整块保护与配对消融不变量 | [test_celltype_v0.py](test_celltype_v0.py) |
| `V10-A` 416D 拼图发育与瓶颈回写测试（7 项） | 检验 `416D` 七块基因组编解码与维度、末层全零精确退化为 V9（`0.0`）、`canonicalize_nuclei_by_x` 物理等价（`0.0`）、`24 选 8` 拓扑零 `S->M` 直连与无孤立节点、强制模块化拼图杂交不变量与 `mixability` 接口、以及尺度自适应闭式岭热启+近端 L2 瓶颈回写单调降损与拓扑行冻结不变量 | [test_mac_ns_v10a_puzzle.py](test_mac_ns_v10a_puzzle.py) |
| `mac-ns-fluid-v1` 8×8×8 / 16³ MAC NS 与闭盒/虚空源汇/V7/V8/V9 出端局部信用与四岛 GA 测试（16 项） | 检验 8 份证据 JSON 与 3 份交互 HTML 完整性及无路径泄漏、`mac_ns_interface` 八变体统一执行/双置换与离线看板渲染、V2/V3/V4/V6/V7 解码不变式、V4 封闭盒欧氏邻域与壁面零法向速度/`zero_forcing_null`、CPU `(S+M)` 双置换与开关、Mirror A 流与 `box768_k8_local_g16` 重抽、V7 51D 多核团几何与退化、V8 Arms A(54D)/B(56D)/C(56D) 护栏/控制/`(S+M)` 等变与 16 点蝶形/线性泊松基 CPU 等价性、V9 51D 出端/`ep3_a4`/G4 内核源码不变量、V8 G4 调度与 54D/56D GA 算子、`meta4i_v2` 四岛全局+局部 GA、纯教科书 GA，以及零模拟退火零分数先验四岛 GA（`meta4i_v3`，含 `1000*f+500` 严格仿射不变性与整块 MLP 保护） | [test_mac_ns_fluid.py](test_mac_ns_fluid.py) |
| `laminar-fluid-18d-v1` 18D 层流与 SHADE 测试（9 项） | 检验 18D 3 块基因组自然域双射与极端不饱和性、表型分种七重 sigmoid 尺度不变性、动态隔离 `dev` 与 `VAL_DEV/EVAL` 防泄漏、`current-to-pbest` / 3-block SHADE 收敛与致死熔断、带符号正/抑驱动与流速门控可塑性、CPU `(S+M)` 双置换精确等变，以及双卡聚合数据结构校验 | [test_highres_fluid_genetics.py](test_highres_fluid_genetics.py) |
| `true-step`、`minimal-flow-toy`、`highres-fluid` 与 `laminar-fluid-18d` 离线回归测试（3 项） | 检验 4 份新晋级正式证据 JSON 完整性与零 NaN/Inf、`unified_tissue / minimal_flow_toy / kernel_fluid / highres_fluid` 全部臂编码器形状与无界 `d_ticks >= 1` 极限稳定性，以及 CPU 下 `(S+M)` 双边联合置换等变性 | [test_fluid_and_tissue_probes.py](test_fluid_and_tissue_probes.py) |
| `minimal-graph-v1` 极简图不变式测试（5 项） | 检验 `NoRec_8_diag` / `ReadoutOnly_12` 物理零泄漏、纯 FP32 双端感官+动作置换精确等变（`0.0`）、脑死亡/`-0.05` 税/`25%` 敲除零重标定、NVRTC vs PyTorch 逐拍一致性及全量 `minimal_*` 禁用词扫描与 `minimal-graph-v1` 证据 JSON 有限性校验 | [test_minimal_graph.py](test_minimal_graph.py) |
| `v3` 四方程无拐杖测试（10 项） | 检验 `280 == 280 == 280` 参数对齐与 `6,332` 统一图槽位、全参数非零有限梯度、PyTorch 可微 / TorchScript / NVRTC 核 `< 1e-5` 逐拍等价、无坐标 GRN 分化与 `N=32..128` 扩缩、严格 Dale 分流 asymmetry、`torch.no_grad()` 与零别名、跨世界纯 FP32 双端置换等变、禁用旧补丁词表扫描与纯净 `overall_return` 单适应度 | [test_genomic_agent_v3.py](test_genomic_agent_v3.py) |
| `v2` 同参数量与演化发育测试（7 项） | 检验 `140 / 280 / 560` 精确整数参数一致与 `6,332` 新生突触、全参数非零有限梯度、成年 `torch.no_grad()` 隔离、零延迟/盲窗/6 时代流双端置换等变（`< 1e-5`）、`N=48..96` 零样本跨体量发育、黑窗遮蔽机制及 `detach_pred_from_h` | [test_genomic_agent_v2.py](test_genomic_agent_v2.py) |
| `v1` 原型基线测试（6 项，只读基线） | 检验 `v1` 四段流双置换等变、生内可塑性因果性、置乱阴性对照、无反传独活与开发/留出规则分割 | [test_genomic_agent.py](test_genomic_agent.py) |
