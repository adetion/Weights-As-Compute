# 实施路线图（ROADMAP）

> 版本：2026-12-14。需求与状态的唯一真源是根 [README.md](../README.md)
> §2/§4/§5；本文件只描述**阶段、依赖、验收与门禁**，不复制需求表。
> 所有路线项都受同一条纪律约束：**预注册先于实验，失败如实报告，
> 未运行不得标“已实现”**。

---

## 1. 路线图目的与原则

本项目采用“**先软件平台、再仿真证据、最后硬件门禁**”的顺序，原因
是物理约束不可绕过：外部内存控制器不能在 DRAM 行缓冲/感知放大器内
就地计算。因此：

1. **能个人完成的，做到可复现、可审计**：分页器、存储格式、完整性、
   直接 I/O、C 内核、数字 RTL 参考、命令级模拟器。
2. **不能个人完成的，明确列为门禁**：FPGA 近存、DRAM 裸片改造、
   真实模型全量验证。
3. **每个结论带证据标签**：`MEASURED_HOST`、`MODEL_ONLY`、
   `SIMULATED`、`DESIGNED`、`SERVER_GATE`、`VENDOR_GATE`。
4. **预注册与哈希冻结**：阈值、种子、协议先写死；不达标即负面。

---

## 2. 当前基线（2026-12-14）

| 项 | 状态 |
|---|---|
| 合成端到端 | 完成；分页 vs oracle `max_abs_diff = 0` |
| mock-real 全链路 | 完成；safetensors → pack → C 内核分页 |
| 生产 I/O/完整性 | 完成（软件层）；Linux 真实设备待 M1/M2 |
| PUD-MODEL | 完成（`MODEL_ONLY`） |
| PUD-DIG RTL | 静态可综合（`DESIGNED`，未功能仿真） |
| Stage 1 S1–S4 | S1/S2/S3 通过、S4 负面；`model_level_exceed` |
| Stage 2 T1–T6 | 通过；`mechanism_supported`（`SIMULATED`） |
| 测试 | 213 项 pytest 全过 |
| CI | 六个脚本全绿 |
| 最大未闭合门禁 | 相关工作全文审计、M1/M2、L1 FPGA、L2 硅 |

---

## 3. 阶段总览

| 阶段 | 目标 | 状态 | 入口条件 | 出口条件 |
|---|---|---|---|---|
| S0 | 软件分页平台与正确性 | 完成 | 无 | H1 合成通过；CI 绿 |
| S1 | 生产 I/O、完整性、内存、并发 | 完成 | S0 | 直接 I/O/审计/并发测试通过 |
| S2 | PUD-MODEL 与 PUD-DIG 参考 | 完成 | S0 | 模型测试 + 静态 RTL 门禁通过 |
| S3 | 模型级预注册 S1–S4 | 完成 | S2 | 结果与 JSON 工件冻结 |
| S4 | Stage 2 仿真级证据 T1–T6 | 完成 | 预注册冻结 | T1/T2 通过；T3 verdict 明确 |
| M1 | 真实 config/分片复核与打包 | 待服务器 | checkpoint + 服务器 | 字段复核、1–2 分片打包、抽样审计 |
| M2 | 全量打包与精度对照 | 待服务器 | M1 通过 | H1/H2/H4/H5 按阈值记录 |
| W1 | 相关工作全文审计闭合 | 进行中 | 文献全文可得 | 全部行 `FULL_TEXT_READ`；枢轴已应用 |
| P1 | 论文/工件整理与投稿 | 待 W1 + S4 | 门禁清单 | 可复现投稿包 + 限制声明 |
| L1 | FPGA 近存验证（E10） | `VENDOR_GATE` | 板卡/JTAG/仪器 | 设备 counters 对齐 oracle 向量 |
| L2 | DRAM-PIM 硅验证（E11） | `VENDOR_GATE` | 厂商 PDK/MPW/ATE | 数值/流量/能耗对齐参考 |

---

## 4. 已完成里程碑（交付与验收）

### 4.1 M0 — 合成端到端

**交付**：`ModelConfig`、合成模型、分页器、arena、前向、CLI。

**验收**：分页与常驻 oracle 逐位相等（`max_abs_diff = 0`）；
`ci_synthetic.sh` 绿。

### 4.2 M0.5 — 内核与真实格式

**交付**：C 内核、租约、预取、safetensors 读写、HF 打包器、
mock-real 夹具、受门禁 transformers 适配器。

**验收**：C vs numpy `7.15e-7`；`ci_mock_hf.sh` 绿；适配器默认拒绝，
`--accept-unverified` 才启用。

### 4.3 PUD-MODEL — 分析层与事件模拟

**交付**：`model.py`、`sim.py`、`stream.py`、`rtl_ref.py`、
`compute.py`、一阶误差模型、`docs/pud_vectors.json`。

**验收**：模型/RTL 周期算术一致；oracle 向量测试通过；
`ci_pud_model.sh` 绿。

### 4.4 SURPASS — 模型级预注册 S1–S4

**交付**：`shapes.py`、`fusion.py`、`offload.py`、`mxfp4.py`、
`schedule.py`、`experiments_surpass.py`、结果文档。

**验收**：S1 0.0660×/0.4615×；S2 最差 0.4193×/0.4662×；S3
0.53125 B/元素、SQNR ∞；S4 1.1316× 负面。`verdict =
model_level_exceed`。

### 4.5 PUD-DIG — 数字子系统

**交付**：`rtl/pud_top.sv` 及子模块、`csrc/pud_abi.h`、
`protocol.py`、`driver.py`、`source.py`、`device_compute.py`、
`pud_expert_fuse.sv`、四份硬件规格。

**验收**：参数/CSR/opcode 与 Python 一致；静态 elaboration/综合
通过；`ci_rtl.sh` 绿。**不声称功能仿真。**

### 4.6 POLICY/SOAK — 热集与缩比运行

**交付**：`hotset.py`、`experiments_synthetic.py`、`soak.py`。

**验收**：E3/E4 合成扫描可复现；15s soak 观测 RSS、tok/s、校验
统计；24h 仅为外推。

### 4.7 PROD — 真实生产路径

**交付**：直接 I/O、崩溃一致性、零拷贝常驻、`verify_store.py`、
并发测试。

**验收**：Linux `O_DIRECT`/macOS `F_NOCACHE` 路径；manifest-last；
审计非零退出；`ci_production.sh` 绿。

### 4.8 STAGE2 — 仿真级证据

**交付**：`configs/pud_dram.json`、`dram.py`、`dram_energy.py`、
`calib.py`、`workload.py`、`bitplane.py`、`mxfp4_mech.py`、
`experiments_stage2.py`、`ci_pud_sim.sh`、预注册与结果文档。

**验收**：预注册哈希校验；T1 12/12、T2 8/8、T3 周期 1.3333/能量
1.2244、T4 64/64、T5 1.1789、T6 null/win 如实；`build/stage2.json`
确定性可复现；`verdict = mechanism_supported`。

---

## 5. 近期路线：M1 与 M2（服务器门禁）

### 5.1 M1 — 字段复核与分片打包

**入口条件**

- 可访问真实 V4-Flash checkpoint 与官方 `config.json`。
- 服务器满足 [HW_SERVER.md](HW_SERVER.md)：≥32 核、192–256 GiB RAM、
  NVMe ≥1 TB、约 160 GiB 可用盘、Ubuntu 22.04。

**工作分解**

1. 逐字段复核 43 层、256 路由专家、top-6 + 1 共享、首 3 层 hash
   路由、隐藏维/中间维、w1/w3/w2 形状。
2. 分别核对两套 E8M0 语义：MXFP4 专家（`ldexp(byte)`，group-32）
   与 FP8 非专家（`2**(byte-127)`，128×128 block）；禁止混用。
3. 核对张量命名/别名、shared expert、attn/ffn 前缀。
4. 打包 1–2 个分片，抽样审计，记录边专家 blob 与常驻集实测尺寸。
5. 记录 YaRN/compress_ratios 状态；未确认即标 UNVERIFIED。

**出口条件**

- `verify_store.py --sha sample` 返回 0。
- manifest 张量数与官方一致。
- MXFP4/FP8 反量化抽样误差/余弦符合预期。
- 所有字段差异都已记录并解释；不符即硬失败。

**失败处理**：字段不符 → 停止 M2，回到命名/布局映射修正；不得用
猜测字段继续全量打包。

### 5.2 M2 — 全量打包与精度对照

**入口条件**：M1 通过；磁盘 ≥160 GiB；RAM 足够；Reference-R 可用。

**工作分解**

1. 全量打包；监控 RAM 与磁盘；必要时流式/分片。
2. `verify_store.py --sha all`。
3. 分页运行与 oracle 对照；保存 logits；运行 `check_parity.py`。
4. 测量真实 tok/s、peak RSS、bytes/token、命中率；运行 E3–E8。
5. 与 Reference-R 比较 Pearson corr 与贪心 top-1。

**出口条件（按 README §4）**

| 假设 | 阈值 |
|---|---|
| H1 | 逐位相等；否则 `max_abs_diff ≤ 1e-5` |
| H2 | bytes/token ≤ 258 × 12.75 MiB × 1.10 |
| H4 | peak RSS ≤ 常驻集 + arena + 15% |
| H5 | Pearson corr ≥ 0.99；贪心 top-1 ≥ 7/8 |

**失败处理**：H1/H5 不达标 → 保留结果 JSON，定位是路由语义、反
量化、注意力适配还是分页缺陷；不得放宽阈值。

---

## 6. 中期路线：W1 相关工作审计与 P1 投稿包

### 6.1 W1 — 相关工作全文审计（新颖性门禁）

**任务**

- 对 Duplex、PIMoE、SPIMOE、DeepPiC、PDSW'26、Omni-MP 等逐篇读
  正文，填写 [RELATED_WORK_AUDIT.md](RELATED_WORK_AUDIT.md) 的
  “同平面/不同平面/未确认”判定。
- 任一轴若已有同平面工作，按枢轴规则降级：只写“某轴同平面改进”，
  删除端到端超越表述。
- 所有行达到 `FULL_TEXT_READ` 才可闭合门禁。

**出口条件**：审计表无“未读/未确认”行；新颖性表述与审计结论一致。

### 6.2 P1 — 论文与工件

**主张—证据矩阵** 使用 [PAPER_OUTLINE.md](PAPER_OUTLINE.md)；每条
主张必须能追溯到 `build/stage2.json`、测试或文档。

**投稿门禁清单（全部勾选才可提交）**

- [ ] T1/T2 通过（模拟器可信）。
- [ ] 负载代表性有据；真实 trace 缺失时明示。
- [ ] 等精度比较公平：同组大小、同 SA/ADC、同 trace/种子、配对
      SQNR。
- [ ] 相关工作全文审计闭合。
- [ ] 负面结果如实：T3 失败即 `mechanism_negative`；T6 <1.05 即
      `null`；不改阈值。
- [ ] 工件可复现：预注册哈希、确定性 JSON、命令入库。
- [ ] 硬件门禁明示：E10、E11、M2。
- [ ] 无“首次/唯一/实测/14.2×”措辞；PAGE 仅作外部论文引用。

---

## 7. 长期路线：硬件门禁

### 7.1 L1 — FPGA 近存（E10）

**前置**：板卡、JTAG、示波器/功率探头、Linux 工具链（Vivado/Quartus）。

**工作**：把 `rtl/pud_top.sv` 与内存侧 harness 上板；用
`docs/pud_vectors.json` 作为设备 counters 的 oracle；记录频率、
带宽、功耗与温控。

**出口**：设备 counters 与 oracle 向量一致；测量条件可复现；明确
“数字近似/非裸片 MAC”标签。

**风险**：板卡不可得、时序收敛、DDR 接口带宽成为上限。失败不阻塞
软件与仿真路线，但 L1 状态保持 `DESIGNED`。

### 7.2 L2 — DRAM-PIM 硅（E11）

**前置**：DRAM 厂商合作、PDK、MPW shuttle、封装、ATE、硅测工位。

**工作**：修改裸片外围电路（三重行激活/SA 锁存/局部乘加/ADC）；
按 [HW_PIM.md](HW_PIM.md) 做数值、流量、能耗验收。

**出口**：硅后测试对齐参考与 oracle；误差/能耗/流量在预注册范围内。

**现实判断**：个人不可独立完成；本仓只提供模型、数字命令侧与验收
规格，不提供可制造版图。

---

## 8. 预注册与变更管理

1. **冻结对象**：[docs/STAGE2_PREREG.md](STAGE2_PREREG.md) 的阈值、
   种子、协议与等精度窗口。SHA256
   `7826197932494e016d770feddd2c62ac9a6dbaddf3ac4e3422b05c955d45dc4e`。
2. **禁止**：为过阈值改种子、改窗口、删负面项、选择性报告。
3. **允许的变更**：新增独立实验 v2，显式重哈希，并在 README/结果
   文档中并列报告；v1 结果保持不变。
4. **实验启动**：`scripts/freeze_prereg.py --check` 失败即中止。
5. **负面结果**：`mechanism_negative` 仍是合法交付；可发表模拟器、
   方法论与负结果，但不得写机制超越。

---

## 9. 风险登记册

| 风险 | 触发 | 影响 | 缓解/停止条件 |
|---|---|---|---|
| 服务器 RAM/磁盘不足 | M2 全量打包 OOM | 阻塞 M2 | 分片/流式；≥192–256 GiB；先 M1 |
| 真实字段不符 | M1 复核失败 | 阻塞 M2 | 本地 config 为唯一真源；硬失败 |
| 两套 E8M0 混淆 | 静默数值偏差 | 结论无效 | 分离实现 + 穷举单测 + 断言 |
| 真实 router/hash 语义未知 | 适配器 UNVERIFIED | H5 无意义 | 官方语义确认前不引用真实精度 |
| 模拟器不可信 | T1/T2 失败 | 机制结论无效 | 手推微基准 + 公式恒等；外部校准为加分 |
| 机制不达标 | T3 失败 | 只能报负面 | 预注册；不调阈值；保留模拟器工件 |
| 能量假设敏感 | `e_sa` 低于 0.0116 | 能量腿翻转 | 报告敏感性/break-even；不隐藏 |
| 系统级指标低于阈值 | makespan 1.2478 < 1.25 | 主张被削弱 | 主指标与系统指标分列；如实披露 |
| 相关工作占轴 | 审计发现同平面工作 | 新颖性降级 | 枢轴规则；删除超越表述 |
| 硬件不可得 | 无板卡/厂商 | L1/L2 长期门禁 | 不阻塞软件/仿真；状态保持门禁 |
| 长时稳定性未测 | 仅 15s soak | 不能写 24h | 1h 可跑；24h 仅外推并标注 |

---

## 10. 执行顺序与关键路径

```
S0 → S1 → S2 → S3 → S4（已完成）
                     │
                     ├─→ M1 → M2            （服务器门禁）
                     ├─→ W1 → P1            （新颖性/投稿门禁）
                     ├─→ L1                 （板卡门禁）
                     └─→ L2                 （厂商门禁）
```

- **关键路径**：W1 与 M1 可并行；P1 依赖 W1 + S4；M2 依赖 M1。
- **不阻塞项**：L1/L2 不影响软件与仿真交付，但决定端到端命题能否
  从“模型/仿真”升级为“硬件证据”。
- **回滚**：任何阶段失败，保留该阶段工件与 JSON，不删除、不改写
  历史结果；在 README §10 缺口清单中登记。

---

## 11. 验收总表

| 验收项 | 命令/证据 | 通过标准 |
|---|---|---|
| 单元/集成测试 | `pytest -q tests/` | 213 项全过 |
| 六个 CI | `scripts/ci_*.sh` | 全绿 |
| 预注册完整性 | `freeze_prereg.py --check` | 哈希匹配 |
| Stage 2 确定性 | 两次运行 `cmp` | 字节一致 |
| M1 | `verify_store.py --sha sample` | 返回 0 |
| M2 | 运行 JSON + parity | H1/H2/H4/H5 |
| 相关工作 | 审计表 | 全部 `FULL_TEXT_READ` |
| 投稿包 | 门禁清单 | 全部勾选 |

---

## 12. 路线图维护

- 每完成一个里程碑，更新本文件 §3/§4、README §11 与 §10 缺口。
- 每次门禁解除，同步 README §2/§4/§5、§0 标签与
  [HW_MATRIX.md](HW_MATRIX.md)。
- 任何新实验先写预注册、再写代码、最后跑数；顺序不可颠倒。
- 本文件不构成录用、新颖性或硬件可实现性承诺。
