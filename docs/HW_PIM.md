# L2 DRAM-PIM 硅硬件规格（HW_PIM）

本文件描述「权重即计算」在**裸片级**真正实现所需的硬件、环境、厂商合作与验收协议。属 `VENDOR_GATE`：个人不可独立制造。本仓只提供数字侧、ABI 与 oracle 向量，不声称已实现裸片内计算。

---

## 0. 个人不可制造声明（写死）

- 裸片内感知放大器（sense-amp）MAC 需要 **DRAM 厂商修改裸片外围电路**并 **tape-out**；个人无法完成。
- 商用 DRAM（DDR4/DDR5）**没有**「行缓冲内乘加」命令。JEDEC 命令集只有激活/读写/预充等；外部内存控制器**只能发命令、搬数据**，不能驱动行缓冲/感知放大器内部的逻辑。
- 因此「外部控制器在行缓冲内计算」在物理上不成立，已在根 `README.md` §0 写死为否定项。本层只能作为厂商合作门禁。
- 任何 MPW/tape-out 的**成本与周期**必须向 foundry 获取；本文**不臆造数字**。

---

## 1. 所需裸片外围电路（功能块）

| 块 | 作用 | 数字/模拟 |
|---|---|---|
| 三重行激活 / 行选择 | 同时激励参与 MAC 的源行与权重行 | 模拟/DRAM 外围 |
| 感知放大器锁存与局部乘加 | 在 bit-line/SA 阵列内对权重×激活做局部点积/累加 | 模拟（核心、厂商 Know-how） |
| 位线局部计算阵列 | 多列并行 MAC | 模拟 |
| ADC / 读出 | 把模拟部分和数字化为 `RES_W` 字 | 混合信号 |
| 控制 FSM / refresh 协调 | 与命令 ABI、刷新、ECC 交互 | 数字 |
| ECC / 干扰缓解 | 行锤、刷新扰动、读出误差 | 数字/混合 |

数字侧接口与 `rtl/pud_mac_port.sv` 对齐（见 §3）。

---

## 2. 与数字 ABI 的对应

| ABI 概念 | 数字侧（本仓） | 硅侧 |
|---|---|---|
| 命令包（48 B） | `csrc/pud_abi.h`、`sdq/pud/protocol.py`、`rtl/pud_pkg.sv cmd_t` | 设备解码，不接收权重负载 |
| 权重句柄（64 bit） | `rtl/pud_weight_map.sv` | tile→bank/row/col 物理映射 |
| 激活入 `act_addr` | `pud_top.act_*`、driver DMA | 载入激活到参与行 |
| 结果出 `out_addr` | `pud_top.res_*` | ADC 读出回写 |
| 计数器 | `COUNT_BYTES/MACS/CYCLES` CSR | 设备侧字节/MAC/周期计数 |

**权重不跨接口**：命令无权重字段；权重在装载期一次性写入裸片，之后只驻留。

---

## 3. 数字↔模拟边界信号与时序

边界严格对齐 `rtl/pud_mac_port.sv`：

| 信号 | 方向（数字→模拟） | 宽度 | 含义 |
|---|---|---|---|
| `mac_req` | 出 | 1 | 本 step 激活感知放大器 |
| `mac_row_sel` | 出 | 32 | 组内行基址（`group × ROWS_PER_GROUP`） |
| `mac_step_sel` | 出 | 32 | MAC step 索引 |
| `mac_act` | 出 | `MAC_LANES×ACT_W` = 64×16 bit = 128 B | 本 step 激活切片（bf16） |
| `mac_result_valid` | 入 | 1 | 部分和有效 |
| `mac_result` | 入 | 32（`RES_W`） | 数字化部分和（ADC 字） |
| `mac_result_row/step` | 入 | 32/32 | tag，供 readout 按行累加 |

时序（来自 `configs/pud_hw.json`，**注意 §6 的时序reconciliation 未完成**）：

- 每 group：`ACT`（t=0）→ 等 `T_RCD` → `mac_en` 持续 `mac_steps×T_MAC` → `PRE` → 等 `T_RP`。
- `T_RCD=4, T_MAC=1, T_RP=4`（时隙），`ROWS_PER_GROUP = ROWS_PARALLEL×BANKS = 8×32 = 256`，`MAC_LANES=64`。
- 模拟 MAC 的返回延迟必须落在 `T_MAC` 预算内；真实 DRAM 的 `tRCD/tRP`（`physical` 中 45 ns 级）与抽象时隙的对齐见 HW_FPGA.md §6，**上板/流片前必须重算并重新生成 oracle 向量**。

---

## 4. 装载成本与逐 token 流量（必须分开）

以本仓 V4-Flash 口径（每专家 w1/w3 = 2048×4096，w2 = 4096×2048；`ACT_W=16`、`RES_W=32`）：

| 项 | 计算 | 数值 |
|---|---|---|
| 单专家权重（MXFP4） | 3×2048×4096 elem × 0.53125 B/elem（4 bit + 每 32 elem 1 B E8M0） | 13,369,344 B = 12.75 MiB |
| 单专家一次 GEMV 接口（w1） | cols×2 + rows×4 = 4096×2 + 2048×4 | 16,384 B |
| 单专家一次 GEMV 接口（w3） | 同上 | 16,384 B |
| 单专家一次 GEMV 接口（w2） | 2048×2 + 4096×4 | 20,480 B |
| 单专家三 tile 合计 | 16,384+16,384+20,480 | 53,248 B = 52 KiB |
| 每 token 接口 | 258 专家 × 53,248 B | 13,737,984 B ≈ 13.1 MiB |
| **初始权重装载（一次性）** | 11,008 专家 × 12.75 MiB | 137.06 GiB |
| 全量（含非专家） | 专家 + 非专家常驻 | ≈145.5 GiB |

**禁止把 137.06 GiB 初始装载并入逐 token 流量**；二者物理意义不同（一次性 vs 每 token）。

---

## 5. 制造与测试环境（精确清单）

| 阶段 | 所需 | 说明 |
|---|---|---|
| PDK | 目标 foundry 的 DRAM 工艺 PDK（厂商内部，NDA） | 个人不可得 |
| 设计 | 数字 RTL（本仓）+ 模拟外围原理图/版图（厂商） | 混合信号协同 |
| 验证 | 混合信号仿真（厂商）、后仿、PVT corner | 本仓不做仿真作为验证 |
| 流片 | MPW shuttle 或 full mask；成本/周期**向 foundry 询价** | 不臆造 |
| 封装 | 与 DDR 封装兼容的 die stack | 厂商 |
| ATE / 硅测 | 自动测试设备、探针台、温控 | 厂商/实验室 |
| 仪器 | 示波器（≥1 GHz 带宽）、逻辑分析仪、功率分析仪、温控箱 | 硅后表征 |

---

## 6. 数值验收协议

1. **参考**：CPU 上 float64 或 `mpmath` 高精度重算同一 GEMV；保存逐元素参考。
2. **容差**：逐元素 `|x_dev − x_ref| ≤ tol(elem)`；`tol` 由 `noise_sigma_rel`（相对行/向量范数）与 `adc_bits` 推导并**预注册**，不得事后放宽。
3. **PVT corner**：至少覆盖工艺/电压/温度 corner（如 TT/SS/FF × 0.9/1.0/1.1 V × −40/25/85/125 °C，具体集合以 foundry 为准）。
4. **统计**：报告逐元素误差分布（max、p99、RMS）、与 `docs/pud_vectors.json` 的 cycles/mac_en/interface_bytes 对照。
5. **可复现**：固定随机种子（config `seed`）、记录设备版本与工作条件。

---

## 7. 接口流量与能耗测量协议

- **边界定义**：主机<->设备边界的字节，等于 `COUNT_BYTES` 差分；权重不计（装载期另计）。
- **周期**：`COUNT_CYCLES` 差分；与 oracle 时隙对照（见 §3 时序reconciliation）。
- **能耗**：板级/芯片级功率（分流电阻 + 高速采样）积分除以 token 数得 `energy/token`；同时报 `bytes/token`、`tok/s`。
- **刷新/干扰**：记录刷新率、行锤缓解、ECC 事件计数（`STATUS.ECC`、`error_count`）。

---

## 8. 刷新、干扰与 ECC

- `rtl/pud_status_refresh.sv` 提供 `refresh_req` 钩子与 `refresh_count`；真实插入暂停须由内存集成层完成（本仓未接线）。
- 行锤/刷新干扰与读出误差需在硅上表征；ECC 位与 `STATUS.ECC` 上报。
- 数字侧 `eng_ecc` 目前为厂商钩子（`pud_top` 中接 `'0`），接硅时必须替换为真实来源。

---

## 9. 交付/签核清单

- [ ] 裸片外围电路设计与 PDK 签核（厂商）。
- [ ] 数字 RTL（本仓）与模拟边界的接口一致性评审。
- [ ] `docs/pud_vectors.json` 全向量硅上 PASS（cycles/mac_en/interface_bytes/macs）。
- [ ] 数值验收全 corner 通过并归档。
- [ ] 能耗/流量/吞吐测量记录与脚本。
- [ ] 明确声明：这是**裸片感知放大器 MAC**，还是数字近似；若近似，不得声称硅上「权重即计算」。

## 10. 成本与周期

MPW/tape-out、封装、ATE 的成本与周期**必须向 foundry/封装厂/测试厂获取**，本文一律不写数字。任何渠道给出的数字都应记录来源与日期，并标注为引用而非本仓结论。
