# 系统白皮书：全尺寸 V4-Flash 的「权重即计算」分页原型与 PUD 仿真级研究

> 版本：2026-12-14。状态：软件层 `MEASURED_HOST`、模型层
> `MODEL_ONLY`、Stage 2 `SIMULATED`、数字子系统 `DESIGNED`、硬件
> `SERVER_GATE` / `VENDOR_GATE`。
>
> 本白皮书是面向评审与工程读者的**综合说明**，不复制需求表。需求的
> 唯一真源是根 [README.md](../README.md) §2（A–Q）、§4（H1–H5、S1–S4、
> T1–T6）、§5（E1–E13）。任何数字与本文件冲突时，以 README 与生成的
> JSON 工件为准。

---

## 0. 一页摘要

**问题。** 全尺寸 DeepSeek V4-Flash 约有 284B 总参数、约 13B 激活参数、
43 层、每层 256 个路由专家、top-6 + 1 个共享专家、专家权重为 MXFP4。
按本仓口径，路由专家约 137.06 GiB，非专家常驻约 7.27 GiB，全量约
145.5 GiB。单机无法把全部权重放入 RAM；而每个 token 只触碰 43 × 6 =
258 个路由专家，稀疏性提供了分页与近存计算的空间。

**本仓构建了什么。**

1. 一个自建的 SDQ 风格 MoE 专家分页器：有界 RAM arena + SSD 分页，
   专家在盘上保持 MXFP4 原样，运行期反量化；带租约、校验、预取、
   直接 I/O、崩溃一致性与离线审计。
2. 一个可替换的 GEMV 计算接缝：同一前向代码路径可切换到 numpy、C
   内核、PUD 分析模型、L1 近存流式模型或真实设备句柄式计算。
3. PUD-MODEL 分析层与 PUD-DIG 数字子系统：接口流量、延迟、周期、
   能耗下界的可证伪算术，以及可综合的控制器/主机接口/引擎 RTL
   参考（`DESIGNED`，未功能仿真）。
4. Stage 2 命令级 DRAM/PIM 模拟器：逐命令 bank 状态机、JEDEC 时序、
   DRAMPower 风格能量、刷新/ECC、预注册合成 MoE 负载，以及
   MXFP4 scale-aware 位串行感知放大器机制实验 T1–T6。

**已经得到的证据。**

- 合成与 mock-real 路径：分页 logits 与常驻 oracle **逐位相等**
  （`max_abs_diff = 0`）；213 项 pytest 全过；六个 CI 门槛全绿。
- 生产路径：Linux `O_DIRECT` / macOS `F_NOCACHE` 真实无缓存读、
  崩溃一致性、零拷贝常驻、离线存储审计、并发压力测试。
- 模型级预注册 S1–S4：S1/S2/S3 通过，S4 调度假设负面并如实记录，
  `verdict = model_level_exceed`（仅限接口/卸载轴，`MODEL_ONLY`）。
- Stage 2 预注册 T1–T6：T1 12/12 JEDEC 微基准精确，T2 8/8 能量
  向量 ≤1e-9，T3 等 SQNR 下 SA 周期比 1.3333、能量比 1.2244，
  `verdict = mechanism_supported`（`SIMULATED`，64 seeds）。

**没有宣称什么。** 没有硅实测，没有外部模拟器校准，没有真实模型
吞吐复现，没有 24h 稳定性实测，没有“首次/唯一”新颖性结论，没有
复现外部 PAGE 论文的 14.2× 电路结果。外部内存控制器**不能**在 DRAM
行缓冲或感知放大器内就地执行乘加；该能力需要 DRAM 厂商修改裸片
外围电路并流片。

---

## 1. 背景与物理边界

### 1.1 目标模型

| 项 | 值 |
|---|---|
| 隐藏维 / 专家中间维 | 4096 / 2048 |
| 层数 | 43 |
| 路由专家数 | 256 / 层 |
| top-k | 6 路由 + 1 共享 |
| 每 token 路由专家链 | 43 × 6 = 258 |
| 每 token 总专家链（含共享） | 258 + 43 = 301 |
| 每链 GEMV（w1/w3/w2） | 3 |
| 每 token GEMV 数 | 903 |
| 专家数值格式 | MXFP4（E2M1 + 每 32 元素 E8M0 scale） |

### 1.2 三条技术路径与硬边界

| 路径 | 本仓状态 | 物理/工程边界 |
|---|---|---|
| SSD/DDR 专家分页 | `MEASURED_HOST`（软件层） | 受 SSD 带宽与 RAM 容量约束；可个人实现 |
| L1 FPGA 近存流式 GEMV | 模型 `MODEL_ONLY`，数字子系统 `DESIGNED` | 需板卡、JTAG、仪器；仍受 DDR 接口带宽约束 |
| L2 DRAM-PIM（感知放大器 MAC） | 模型/仿真 + RTL 参考，裸片 `VENDOR_GATE` | 需 DRAM 厂商改裸片外围电路、PDK、MPW、封装、ATE |

**写死的物理事实。** 行缓冲与感知放大器在 DRAM 裸片内；外部控制器
只能发 ACT/PRE/READ/WRITE 等命令并搬运数据，不能把逻辑写进行缓冲。
因此“权重不离开 DRAM、由感知放大器直接做 GEMV”只能作为厂商合作
目标，不能作为本仓已实现能力。

---

## 2. 目标、非目标与约束

### 2.1 目标

- **R1 运行形态**：在有界 arena + SSD 分页下运行全尺寸拓扑；专家
  保持 MXFP4；提供“常驻通电”语义的软件实现。
- **R2 交付形态**：自建分页器，不套壳第三方推理器；提供可替换 GEMV
  接缝；合成与真实后端共用代码路径。
- **R3 科学严谨**：预注册可证伪假设；模型、仿真、实测严格分标签；
  明确物理不可行项。
- **R4 除实机验证外的全部开发**：C 热路径、租约、预取、safetensors、
  HF 打包、CLI、PUD 数字子系统与主机 ABI。
- **R5 PUD 软件层**：接口/延迟/能耗模型、事件级模拟器、流式模型、
  一阶误差模型、Stage 2 命令级模拟器与位串行机制。
- **R6 文档纪律**：文本文件入 `docs/`，README 为唯一真源。
- **R7 实机验证**：M1/M2 与 FPGA/硅门禁明确保留。
- **R8 可复现性**：锁定依赖、固定种子、记录环境、命令入库。
- **R9 真实生产环境**：直接 I/O、完整性、崩溃一致性、内存边界、
  并发。

### 2.2 非目标

- 不是 llama.cpp、vLLM 或第三方推理器的封装。
- 不是硅实测或厂商数据手册。
- 不声称外部控制器可在 DRAM 行缓冲内计算。
- 不声称 24h 稳定性、真实模型 tok/s 或命中率已实测。
- 主机侧零拷贝常驻**不算** PIM/近存。
- 不把静态综合或仿真结果当作功能验证或硬件验证。

### 2.3 依赖

仅 `numpy==1.24.4`、`pytest==7.4.4`（[requirements.txt](../requirements.txt)）。
真实 HF 路径的 `torch`/`transformers` 为可选、未锁定，只在服务器
`--backend hf` 路径使用。

---

## 3. 系统架构

### 3.1 分层视图

```
┌─────────────────────────────────────────────────────────────┐
│ 应用/CLI         sdq.cli run  ·  sdq.pack  ·  实验/CI 脚本   │
├─────────────────────────────────────────────────────────────┤
│ 前向             SyntheticModel / mock_hf / hf 适配器        │
│                  attention · MoE 路由 · SwiGLU · KV cache    │
├─────────────────────────────────────────────────────────────┤
│ 计算接缝         Numpy / Kernel(C) / PudModel / Stream / PUD │
├─────────────────────────────────────────────────────────────┤
│ 数据面           PagerSource · Arena · Prefetch · Verifier   │
│                  StoreIO(O_DIRECT/F_NOCACHE/buffered)        │
├─────────────────────────────────────────────────────────────┤
│ 存储             expert blob (MXFP4) · resident.bin · manifest│
├─────────────────────────────────────────────────────────────┤
│ 研究与硬件参考   PUD-MODEL · PUD-SIM(SIMULATED) · RTL(DESIGNED)│
└─────────────────────────────────────────────────────────────┘
```

### 3.2 数据面：打包、审计、分页、校验

1. **打包**：`sdq.pack` 将合成权重或 HF 分片写为
   `manifest.json + experts.bin + resident.bin`。每个专家一个固定
   `slot_bytes` 的 blob；resident 张量单独存放。
2. **崩溃一致性**：数据文件 `fsync` → 目录 `fsync` → manifest 写入
   临时文件并 `fsync` → 原子 `os.replace` → 再目录 `fsync`。
   **manifest-last**：崩溃只会留下可忽略的临时文件，旧 manifest 仍
   权威。
3. **离线审计**：`scripts/verify_store.py` 检查 schema、尺寸、越界、
   重复、区间重叠、张量形状，以及抽样/全量 sha256；失败非零退出。
4. **分页**：`PagerSource.acquire(layer, expert)` 在 arena 锁内载入、
   哈希校验并 pin，返回幂等释放的 `Lease`；全局 LRU 驱逐未被 pin 的
   槽；预取只填空闲槽、绝不驱逐、安装前独立校验。
5. **常驻集**：`resident.bin` 以私有写时复制 `mmap` 映射，numpy 视图
   直接指向该映射，避免“整文件读入 + 逐张量拷贝”的约 2× 常驻内存
   浪费；`mmap` 不可用时退回单 `bytearray`。
6. **校验**：`Verifier` 按 `--verify-interval` 周期重哈希常驻槽，跳过
   被 pin 的槽；失配则从 store 重载，store 也坏则抛错。

### 3.3 计算接缝

前向不直接依赖具体计算实现，而是通过可替换 dispatch：

| 内核 | 语义 | 证据标签 |
|---|---|---|
| `numpy` | 参考实现，逐位可对照 | `MEASURED_HOST` |
| `c` | C 内核 MXFP4/FP32 GEMV + 融合 SwiGLU | `MEASURED_HOST` |
| `pud-model` | 分析模型成本后端，默认逐位精确 | `MODEL_ONLY` |
| `stream` | L1 近存流式 GEMV 成本模型 | `MODEL_ONLY` |
| `pud` | 真实设备句柄式计算；无设备抛 `DeviceNotPresent` | `DESIGNED` / 设备门禁 |

该接缝使 FPGA 近存或 PUD 设备可以整块替换计算后端，而分页器与
前向代码零改动。这也是端到端架构命题的工程抓手。

### 3.4 PUD-MODEL 与 PUD-DIG

**PUD-MODEL**（`sdq/pud/model.py`、`sim.py`、`stream.py`、
`rtl_ref.py`）给出：

```
interface_bytes = cols * bytes_in + rows * bytes_out
energy_pj       = interface_bytes * e_byte_pj + rows * cols * e_mac_pj
latency_ns      = groups * (t_rcd_ns + mac_steps * t_mac_ns + t_rp_ns)
```

权重在模型中贡献 **0** 接口字节；这是算术结论，不是实测。对
V4-Flash 专家形状，模型给出约 53 KiB 接口流量对 12.75 MiB 专家 blob
的数量级差。

**PUD-DIG**（`rtl/`）是数字命令侧的可综合参考：`pud_controller.sv`
做 ACT → tRCD → MAC steps → PRE → tRP 序列；`pud_top.sv` 组合主机
CSR、命令队列、多引擎、权重映射、MAC 边界、读出与状态刷新；
`pud_expert_fuse.sv` 是 Q16.16 融合 SwiGLU + 路由权重累加的数字
参考。它们只通过静态 elaboration/综合检查，状态固定 `DESIGNED`。

### 3.5 Stage 2 命令级模拟器

Stage 2 在 `configs/pud_dram.json` 中定义单通道 DDR4-3200 类参数：
32 banks、32768 rows、8192 cols、64 data bits、tCK 0.625 ns；
tRCD 15 ns、tRP 14 ns、tRAS 32 ns、tRRD_S/L 4/6 ns、tFAW 20 ns、
tREFI 7800 ns、tRFC 350 ns、CL16/CWL12/BL8。PIM 模式使用
`rows_parallel = 8`、`mac_lanes = 64`、`t_mac = 1 ns`。

模拟器包含：

- **时序状态机**：bank 为 closed/active/refreshing；ACT 受 tRC、
  tRRD、rolling tFAW 约束；MAC 只在打开行上执行；PRE 不早于 tRAS；
  REF 按 tREFI 交错；共享命令总线每命令 1 周期。
- **能量引擎**：按同一命令轨迹套 DRAMPower 分解（ACT/PRE/RD/WR/
  REF/background），再叠加 SA/ADC 假设能量。假定
  `e_sa = e_adc = 0.02 pJ` per element-bit/output-bit，并报告
  sensitivity 与 break-even。
- **刷新/ECC**：刷新默认开启且按 bank 交错；ECC 默认关闭，开启时以
  8 check bits / 64 data bits 与一阶 MAC 周期开销建模，**不是**代码
  级 SECDED 模型。
- **确定性**：无 wall-clock、无未播种 RNG；种子由 SHA256 字面量
  派生；同一配置与种子产生字节一致的 JSON。

---

## 4. 关键设计决策

| 决策 | 理由 | 代价/边界 |
|---|---|---|
| 有界 arena + 固定槽位 | 内存可预测、可审计；一个槽一个原始专家 | 冷启动 I/O 受每 token 专家数约束 |
| 租约 + pin | 防止载入与使用之间被驱逐 | 校验器必须跳过 pinned 槽 |
| 预取只填空闲槽 | 不引入隐藏驱逐与抖动 | 无空闲槽时收益有限 |
| 每次载入哈希 | 把静默损坏挡在 arena 外 | CPU 成本；抽样策略可调 |
| manifest-last + 原子 rename | 崩溃后旧 manifest 仍权威 | 需要目录 fsync |
| 零拷贝 resident | 消除约 2× 常驻内存浪费 | 视图可写但不回写 |
| 直接 I/O 显式降级 | 测量必须说明实际模式 | 跨平台语义不同 |
| 单一全局 LRU | 简单、可解释 | 未实现 per-layer/热度分区 |
| 计算 dispatch 接缝 | 硬件可整块替换 | 接缝之外仍受主机内存/IO 约束 |
| 预注册 + 哈希冻结 | 防止事后改阈值/挑种子 | 失败必须如实报告负面 |

---

## 5. 规模算术（本仓口径）

单专家 MXFP4 blob（hidden 4096、inter 2048、4-bit + 每 32 元素
scale）：

| 分量 | 形状 | 权重字节 | scale 字节（g32） | 小计 |
|---|---|---|---|---|
| w1 | 2048 × 4096 | 4.00 MiB | 0.25 MiB | 4.25 MiB |
| w3 | 2048 × 4096 | 4.00 MiB | 0.25 MiB | 4.25 MiB |
| w2 | 4096 × 2048 | 4.00 MiB | 0.25 MiB | 4.25 MiB |
| **合计** | — | 12.00 MiB | 0.75 MiB | **12.75 MiB** |

| 量 | 值 | 说明 |
|---|---|---|
| 路由专家总量 | 137.06 GiB | 256 × 43 × 12.75 MiB |
| 非专家常驻 | ≈7.27 GiB | resident 张量（FP8/BF16 口径） |
| 全量 | ≈145.5 GiB | README 口径 |
| 每 token 路由专家 | 258 | 43 × 6 |
| 每 token 冷 I/O | ≈3.21 GiB | 258 × 12.75 MiB |
| H2 上界（×1.10） | ≈3.53 GiB/token | 预注册阈值 |
| 1.79 GiB arena | 143 槽 | floor(1.79 GiB / 12.75 MiB) |

MXFP4 存储密度：4 bit 权重 + 8 bit / 32 元素 scale =
4.25 bit/元素 = **0.53125 B/元素**。

---

## 6. 证据体系

### 6.1 六类标签

| 标签 | 含义 |
|---|---|
| `MEASURED_HOST` | 本机真实 syscall/文件/测试的软件测量 |
| `MODEL_ONLY` | 由显式参数块算出的闭式算术或事件级模型 |
| `SIMULATED` | 确定性命令级模拟器输出；参数与假设明示 |
| `DESIGNED` | 可综合/可 elaborate，但未功能仿真、未上机 |
| `SERVER_GATE` | 需要真实 checkpoint/大内存服务器的 M1/M2 |
| `VENDOR_GATE` | 需要 DRAM 厂商裸片改造/流片/板卡 |

任何结论必须携带标签；标签不能互相升级。仿真结果不能写成硬件
测量，静态综合不能写成功能验证。

### 6.2 生产与正确性证据

- **H1（合成已证）**：C 内核分页 vs oracle `max_abs_diff = 0`；
  C vs numpy `7.15e-7`。真实模型待 M2。
- **直接 I/O**：Linux `O_DIRECT`（页对齐匿名 mmap + `libc.pread`，
  不依赖 `preadv`）；macOS `F_NOCACHE=48`；打开时探测，任何降级
  记录在 `io.fallbacks`。本机 `--direct` 报 `mode=nocache`、
  `fallbacks=[]`。
- **完整性**：每次载入哈希；周期校验；预取独立校验；截断文件产生
  短读错误；`verify_store.py` 可在不加载模型的情况下检出。
- **并发**：4 线程 acquire/hash/release 与校验线程并行，断言零 pin
  泄漏、无重复槽、常驻不超上限。
- **测试与 CI**：213 项 pytest；六个 CI（`ci_synthetic`、
  `ci_mock_hf`、`ci_pud_model`、`ci_production`、`ci_rtl`、
  `ci_pud_sim`）。

### 6.3 模型级预注册 S1–S4（`MODEL_ONLY`）

| 编号 | 判据 | 结果 |
|---|---|---|
| S1 | layer-fused ≤0.125× 基线；expert-fused ≤0.5× | 通过：0.0660× / 0.4615× |
| S2 | 1.6–12.8 GB/s 全部带宽下 serial/overlapped ≤0.5× | 通过：最差 0.4193× / 0.4662× |
| S3 | max rel ≤1e-5、SQNR ≥20 dB、≤0.53125 B/元素、host 权重 0 B | 通过：0 / ∞ / 0.53125 / 0 |
| S4 | dependency-aware makespan ≤0.9× expert-FCFS | **未通过：1.1316×** |

判定：S1+S2+S3 全过 → `model_level_exceed`（仅接口/卸载轴）。
S4 负面如实记录；不声称调度超越。

### 6.4 Stage 2 预注册 T1–T6（`SIMULATED`）

预注册 SHA256：
`7826197932494e016d770feddd2c62ac9a6dbaddf3ac4e3422b05c955d45dc4e`，
实验启动时校验；阈值不可改。

| 编号 | 判据 | 64 seeds 结果 |
|---|---|---|
| T1 | ≥12 个手推 JEDEC 微基准精确；外部校准加分 | 12/12 精确；外部校准缺失 |
| T2 | 能量公式相对误差 ≤1e-9；SA/ADC 假设与 break-even 明示 | 8/8 精确；break-even 0.0260 pJ/element-bit |
| T3 | 等 SQNR 下 SA 周期比 ≥1.25、能量比 ≥1.20、CI 下界 >1 | 周期 1.3333 [1.3333, 1.3333]；能量 1.2244 |
| T4 | batch ≥8 时周期优势 ≥1.10 且 ≥90% seeds | 64/64 seeds，比例 1.3333 |
| T5 | 刷新+ECC 后优势 ≥1.10 | makespan 1.1789；refresh 4.39%、ECC 30.8% |
| T6 | 对依赖合法 FCFS 比较；<1.05 记 null | batch-1 1.000 → **null**；batch-8 1.1429 |

`verdict = mechanism_supported`：T1+T2 建立模拟器可信，T3 主机制
通过。T4/T5 只影响稳健性表述；T6 的 batch-1 null 如实记录。

**必须同时披露的边界：**

1. 全部 64 seeds 使用预注册“最接近 ≥20 dB”回退并被标记：整数 ADC
   阶梯（4 bit ≈19.3 dB、5 bit ≈25.5 dB）无法落入 [20, 20.5] dB
   窗口。
2. T3 主指标是 SA MAC 周期；系统级满 DRAM makespan 比为 1.2478，
   低于 1.25，单独报告。
3. 能量结论依赖 `e_sa`：比值在 `e_sa ≈ 0.0116 pJ/element-bit` 处
   穿过 1.20；配置假定 0.02。敏感性网格 0.005→1.1718、
   0.01→1.1942、0.02→1.2244、0.04→1.2574。
4. 精度是 32-tile Monte Carlo GEMV 集成，不是逐条 903-GEMV 精度
   追踪；周期/能量使用真实 903 请求轨迹。
5. 路由标签只改变专家身份，不改变请求形状与数量，因此时序/能量
   比值按构造对种子不变；种子主要改变精度操作点。
6. ECC 是一阶周期模型，不是代码模型；单通道单 rank。

### 6.5 结论的准确措辞

可以写：

> 在明示的 DDR4/PIM 参数与 `e_sa` 假设下，命令级模拟器通过 12 个
> JEDEC 时序微基准与 8 个能量恒等式；在等 SQNR 与同一 SA/ADC 模型
> 下，MXFP4 的符号路径相对带符号平面的 INT4 将 SA 周期降低到
> 0.75×（比值 1.3333），能量比 1.2244；该结论在 64 seeds、batch
> 1/8/64、刷新+ECC 开启时保持。所有数字是 `SIMULATED`。

不可以写：首次、唯一、实测、达到 14.2×、已实现 PIM、已被顶会
录用。

---

## 7. 创新定位与相关工作边界

- **分页器本身不是新颖点。** `sdq_pager.h`、llama.cpp PR #25294、
  MoE-Infinity 等已有前作。本仓价值是**开源、可复现、带精确
  oracle 与完整性语义的测量平台**，以及通向硬件近存的**接缝**。
- **Stage 2 机制主张**是“组内 E8M0 对齐 + MXFP4 符号路径省去符号
  位平面”的 scale-aware 位串行调度，在等精度下比较 SA 周期与能量。
  该主张是 `SIMULATED`，不是硅结论。
- **PAGE** 仅指 SK hynix 的外部论文；本仓的 PAGE 式基线是“文献
  参数化的本仓构造”，不是复现。不引用其 14.2× 作为本仓结果。
- **新颖性门禁未闭合**：[RELATED_WORK_AUDIT.md](RELATED_WORK_AUDIT.md)
  尚需逐篇全文审计（Duplex/PIMoE/SPIMOE/DeepPiC/PDSW'26/Omni-MP
  等）。在门禁闭合前，禁止“首次/唯一/端到端超越”表述。

---

## 8. 限制与门禁

1. **无硅物理**：SA/ADC 是参数化黑盒；`e_sa`/`e_adc` 与 MAC 时序
   是假设。
2. **无外部模拟器校准**：本机无 Ramulator2；`docs/calib_ramulator.json`
   不存在，T1 外部项记录为缺失，不算通过。
3. **拓扑是代表性参数，不是数据手册**：tRCD 与 CWL 是假设，其余为
   JEDEC/DDR4 类公开表值。
4. **ECC 一阶**；单通道单 rank；无 SECDED 译码/scrub/故障注入。
5. **负载为预注册合成路由**；真实 trace 未获取；路由标签不改变
   请求形状。
6. **精度窗口不可达**：整数 ADC 下 0.5 dB 窗口不可达，全 64 seeds
   使用标记回退。
7. **T3 系统级指标低于阈值**：满 DRAM makespan 1.2478 < 1.25。
8. **能量结论有假设依赖**：`e_sa` 低于约 0.0116 时能量腿失败。
9. **RTL 未功能仿真**；静态综合不等于功能正确。
10. **硬件门禁不变**：L1 FPGA（E10）、L2 硅（E11）、真实模型
    M1/M2 仍需服务器/厂商。
11. **相关工作全文审计未完成**，新颖性主张受限。
12. **长上下文 YaRN、真实 router/hash/layer 语义**仍为 UNVERIFIED，
    待 M1/M2。

---

## 9. 使用与维护入口

| 目的 | 入口 |
|---|---|
| 需求/状态唯一真源 | [README.md](../README.md) |
| 部署与复现 | [DEPLOYMENT.md](DEPLOYMENT.md) |
| 日常运维与事故响应 | [ADMIN_GUIDE.md](ADMIN_GUIDE.md) |
| 里程碑与门禁 | [ROADMAP.md](ROADMAP.md) |
| 模拟器模型 | [PUD_SIM.md](PUD_SIM.md) |
| 校准与缺失项 | [CALIBRATION.md](CALIBRATION.md) |
| T1–T6 结果 | [TOP_VENUE_RESULTS.md](TOP_VENUE_RESULTS.md) |
| 投稿门禁与图表 | [PAPER_OUTLINE.md](PAPER_OUTLINE.md) |
| 生产 I/O/完整性 | [PRODUCTION.md](PRODUCTION.md) |
| 硬件四层矩阵 | [HW_MATRIX.md](HW_MATRIX.md) |
| PUD 接口契约 | [PUD_SPEC.md](PUD_SPEC.md) |

维护规则：任何新实验、门禁解除或数字复核，必须同步 README §2/§4/§5、
§0 标签与 [HW_MATRIX.md](HW_MATRIX.md)；未实际运行的结果不得标
`已实现`；仿真不得写成实测。

---

## 10. 结论

本仓已经交付一个**个人可独立构建、可复现、带完整性语义**的全尺寸
MoE 分页原型，并在其上建立了从 `MODEL_ONLY` 到 `SIMULATED` 的
可证伪研究链：显式参数化的命令级 DRAM/PIM 模拟器、预注册合成负载、
等精度公平基线，以及 T1–T6 的完整结果与披露。Stage 2 的结论是
**仿真级机制支持**（`mechanism_supported`），不是录用、不是硅实测、
不是新颖性终判。

项目的下一步不在软件层继续堆叠声明，而在三个明示门禁：真实模型
M1/M2（服务器）、L1 FPGA 近存（板卡）、L2 DRAM-PIM（厂商合作与
流片）。在这些门禁闭合之前，本仓的所有周期、能量、吞吐与超越表述
都必须保持当前标签与限制。
