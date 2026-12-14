# Weights-As-Compute

[![ci](https://github.com/adetion/Weights-As-Compute/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adetion/Weights-As-Compute/actions/workflows/ci.yml) [![evidence](https://img.shields.io/badge/evidence-MODEL__ONLY%20%7C%20SIMULATED%20%7C%20DESIGNED-blue)](#0-六类陈述与认识论边界) [![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![English](https://img.shields.io/badge/README-English-blue)](README.en.md) [![中文主页](https://img.shields.io/badge/website-%E4%B8%AD%E6%96%87-238636)](https://adetion.github.io/Weights-As-Compute/zh.html) [![Launch kit](https://img.shields.io/badge/launch%20kit-docs%2FLAUNCH__KIT.md-ff69b4)](docs/LAUNCH_KIT.md)


> **English TL;DR (non-normative summary — the Chinese sections below remain the single source of truth.)**
>
> **Weights-As-Compute** is a reproducible research testbed for keeping a full-size DeepSeek V4-Flash-shaped MoE model's ~145.5 GiB of weights in the memory/storage hierarchy and paging in only what a token needs.
>
> - **Software layer — built & tested:** a self-built MoE expert pager (bounded RAM arena + SSD paging; MXFP4 experts stay on disk; lease/verify/prefetch; direct I/O; crash-consistent manifests). `213` pytest cases pass, six local CI scripts are green, and paged logits are bit-exact vs the resident oracle on synthetic/mock-real runs (`max_abs_diff = 0`).
> - **Model & simulation layer — labeled:** a pre-registered model-level study (`MODEL_ONLY`: S1–S3 pass, S4 negative) and a command-level DRAM/PIM simulator study (`SIMULATED`: T1–T6, 64 seeds, frozen hashes; verdict `mechanism_supported`).
> - **Hardware layer — not on silicon:** the PUD digital subsystem and RTL reference are `DESIGNED` (elaboration/synthesis checked, not functionally simulated, not on a board). FPGA and DRAM-PIM die work is `VENDOR_GATED`; full-size real-checkpoint packing/running is `SERVER_GATED` (M1/M2, pending).
> - **Not claimed:** real V4-Flash tok/s, a 24-hour stability run, silicon measurements, or an external memory controller computing inside DRAM row buffers.
>
> **Read in English:** [README.en.md](README.en.md) · **Website:** [adetion.github.io/Weights-As-Compute](https://adetion.github.io/Weights-As-Compute/) · **Whitepaper:** [docs/WHITEPAPER.md](docs/WHITEPAPER.md) · **Results:** [docs/TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md)
>
> **Independent project, not affiliated with DeepSeek.** License: MIT (see [LICENSE](LICENSE)).


## 项目目标：为全尺寸、未缩减的 DeepSeek V4-Flash（约 284B 总量 / 约 13B 激活；43 层；256 路由专家；top-6 + 1 共享；MXFP4 专家；本仓口径全量约 145.5 GiB）构建一个个人可独立构建的「权重即计算（weights-as-compute，在 DDR / 存储层次中）」落地原型。

# 一句话描述：

## 本项目想证明：大模型上百 GB 的权重不必刻进芯片，可以放在内存/硬盘里按需取来算；它先做了一个个人能搭的软件+仿真原型来验证这条路，并给未来硬件留好接口。

## 让大模型权重留在内存/硬盘里按需参与计算，而不是烧进芯片——先做一个普通人也能搭起来验证的原型。

**本文件是本项目的需求、规划、实现与追溯的唯一真源（single source of truth），随项目推进持续更新。**
【相关参考论文】PAGE- Processing-Using-DRAM Architecture-Circuits Co-Optimization for Efficient Acceleration of General Matrix-Vector Multiplication.pdf
其余所有文档/文本文件一律放在 [docs/](docs/)。

## 本项目旨在实现【可复现测量平台】

**全尺寸 MoE 的软件级分页器：有界 RAM arena + SSD 分页，每 token 只触碰 43×6=258 个路由专家，专家在盘上保持 MXFP4 原样。这是 PAGE 的 GEMV 加速要面对的真实负载形态，但 PAGE 不负责分页。**

**可替换 GEMV dispatch 的“物理接缝”：PagerSource 提供 acquire / get_expert / prefetch / stats / close 鸭子类型接口，GEMV 由可替换 compute dispatch 承担，FPGA 近存或 PUD 模拟器可以整块替换而前向零改动。这是把“软件原型”和“未来硬件”解耦的关键设计。**

**预注册的仿真实验：Stage 2 的 T1–T6 在实验前冻结哈希，T1 手推 JEDEC 微基准 12/12 精确，T2 能量引擎与 DRAMPower 公式相对误差 ≤1e-9，T3 等 SQNR 下 MXFP4 位串行相对 INT4 的 SA 周期比 1.3333、能量比 1.2244。这批数字不是硅实测，但它们的假设明示、可复算、可证伪，比“模型输出”高一个证据等级。**

![Stage 2 预注册仿真结果](docs/figures/stage2_results.svg)

---

- 更新日期：2026-12-14
- 软件层状态：**213 项 pytest 用例全过；六个 CI 脚本全绿（新增 `ci_pud_sim.sh`，Stage 2 模拟器门禁）。**
- 模型级超越实验：**S1/S2/S3 通过、S4 未通过，verdict=`model_level_exceed`（`MODEL_ONLY`，仅 MoE 接口/卸载轴）**；见 [docs/PUD_SURPASS_PROGRAM.md](docs/PUD_SURPASS_PROGRAM.md)。
- Stage 2 仿真实验：**T1/T2 可信、T3/T4/T5 通过、T6 batch-1 为 null；verdict=`mechanism_supported`（`SIMULATED`，64 seeds，预注册哈希冻结）**；见 [docs/TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md)。
- 硬件状态：**数字子系统 `DESIGNED`（静态 elaborate/综合通过，未仿真、未上机）；FPGA 上板与 DRAM-PIM 裸片为硬件/厂商门禁；M1/M2 待服务器。**
- 本机直接 I/O 实测：macOS `--direct` → `mode=nocache`、`fallbacks=[]`。

**状态图例**：`已实现` = 代码+测试可运行；`测试覆盖` = 有自动化测试；`模型输出` = 参数化模型结果，非硅/非实测；`SIMULATED` = 确定性模拟器在本机运行，参数/假设明示，**非硬件测量**；`缩比外推` = 小规模运行外推，非 24h 实测；`待服务器` = 需真实 checkpoint/服务器；`硬件门禁` = 需厂商/板卡；`未实现` = 明确缺口。

---

## 0. 六类陈述与认识论边界

本项目刻意区分六类陈述，禁止把愿景写成已证结论：

| 类别 | 含义 | 本项目的具体内容 | 可否直接引用 |
|---|---|---|---|
| ① 已实现可运行 | 真实 syscall / 真实文件 / 可复现测试 | 合成与 mock-real 分页器、C 内核、HF 打包器、直接 I/O、存储审计、并发压力测试 | 可（本机证据见 §9） |
| ② 分析/模型输出 | 由显式参数块算出的算术结果 | PUD-MODEL 分析模型、事件级 PUD 模拟器、L1 流式模型、RTL 周期参考 | 只能标注 **model output**；非硅、非厂商数据 |
| ③ 缩比外推 | 小规模运行后外推 | 15s soak、24h“常驻通电”稳定性、真实模型命中率 | 必须标注 **缩比外推**，不得当作 24h 实测 |
| ④ 硬件/厂商门禁 | 个人不可独立完成 | PUD 感知放大器 GEMV（需 DRAM 厂商改裸片外围电路）、L1 FPGA 近存板卡 | 不可；只能列为门禁 |
| ⑤ 已设计未验证 | 已写出、可综合/可 elaborate，但未功能仿真、未上机 | 全量 PUD 数字子系统（`rtl/pud_*.sv`）、主机 ABI/驱动、硬件规格 | 只能标注 **DESIGNED**；静态检查不等于验证 |
| ⑥ 仿真运行 | 确定性模拟器在本机运行，参数与假设明示 | Stage 2 命令级 DRAM/PIM 时序/能量模拟器、MXFP4 位串行机制实验（T1–T6，64 seeds） | 只能标注 **SIMULATED**；非硬件测量、非外部模拟器复现 |

**物理边界（写死）**：外部内存控制器**不能**在 DRAM 行缓冲 / 感知放大器内就地执行乘加——行缓冲与感知放大器在裸片内，控制器只能发命令、搬数据。PAGE 论文的“权重不离开 DRAM”必须由 DRAM 厂商在裸片上增加外围模拟电路；本仓只做软件模型、命令侧 RTL 与可证伪的算术研究。

**命名规则（写死）**：本仓内部软件分析层名为 **PUD-MODEL**（包 `sdq/pud/`），数字子系统为 **PUD-DIG**。**PAGE** 一词仅指 SK hynix 的外部论文，每次出现都必须带“PAGE 论文”限定，不表示本仓模块名。

**科学贡献定位**：本仓不是新分页算法。分页已有 `sdq_pager.h`、llama.cpp PR #25294、MoE-Infinity 等前作。本仓价值是**开源、可复现、带精确 oracle 对照与完整性语义的测量平台**，以及通向 FPGA 近存 / PUD 裸片的**物理接缝**（`PagerSource` 的可替换 GEMV dispatch）。颠覆性在于端到端架构命题与该接缝，而非分页器本身。

---

## 1. 项目定位与非目标

为**全尺寸、未缩减**的 DeepSeek V4-Flash（约 284B 总量 / 约 13B 激活；43 层；256 路由专家；top-6 + 1 共享；MXFP4 专家；本仓口径全量约 145.5 GiB）构建一个**个人可独立构建**的「权重即计算（weights-as-compute，在 DDR / 存储层次中）」落地原型。

交付物固定为：**自建 SDQ 风格 MoE 专家分页器**——有界 RAM arena + SSD 分页。

**非目标**：不是 llama.cpp / 第三方推理器封装；不是硅实测；不声称外部控制器可在 DRAM 行缓冲内计算；不声称 24h 稳定性已实测；不声称真实模型 tok/s 已复现；**主机侧零拷贝常驻不算 PIM/近存**；**不把静态综合或任何仿真结果当作验证**。

**依赖**：仅 `numpy==1.24.4`、`pytest==7.4.4`（`requirements.txt`）。真实 HF 后端所需 `torch`/`transformers` 为**可选、未锁定**，只在服务器 `--backend hf` 路径使用。

---

## 2. 原始诉求穷举与落点（A–Q）

| 编号 | 原始诉求 | 结论/状态 | 实现位置 | 证据（测试/脚本/文档） | 缺口 |
|---|---|---|---|---|---|
| A | 前提：全尺寸未缩减 V4-Flash，284B/13B、43 层、256 专家、top-6+1、MXFP4 | 软件层 `已实现`；真实字段 `待服务器` | [configs/v4flash.json](configs/v4flash.json)、[sdq/config.py](sdq/config.py)、[sdq/store/packer.py](sdq/store/packer.py)、[sdq/backends/hf_v4flash.py](sdq/backends/hf_v4flash.py) | [tests/test_hf_pack.py](tests/test_hf_pack.py)、[tests/test_dequant.py](tests/test_dequant.py)、[scripts/ci_mock_hf.sh](scripts/ci_mock_hf.sh) | M1 逐字段复核；13B 分解 UNVERIFIED |
| B | 路径一 PUD：感知放大器直接执行 GEMV，权重不离开 DRAM（PAGE 论文式）；模型级超越实验（MODEL_ONLY）+ Stage 2 仿真实验（SIMULATED） | 模型 `MODEL_ONLY`（S1/S2/S3 通过、S4 负面）；Stage 2 `SIMULATED`（T1–T6，`mechanism_supported`）；数字子系统 `DESIGNED`；裸片 `VENDOR_GATE` | [sdq/pud/model.py](sdq/pud/model.py)、[rtl_ref.py](sdq/pud/rtl_ref.py)、[shapes.py](sdq/pud/shapes.py)、[fusion.py](sdq/pud/fusion.py)、[offload.py](sdq/pud/offload.py)、[mxfp4.py](sdq/pud/mxfp4.py)、[schedule.py](sdq/pud/schedule.py)、[dram.py](sdq/pud/dram.py)、[dram_energy.py](sdq/pud/dram_energy.py)、[bitplane.py](sdq/pud/bitplane.py)、[mxfp4_mech.py](sdq/pud/mxfp4_mech.py)、[workload.py](sdq/pud/workload.py)、[calib.py](sdq/pud/calib.py)、[rtl/pud_top.sv](rtl/pud_top.sv)、[rtl/](rtl/)、[docs/PUD_SPEC.md](docs/PUD_SPEC.md)、[docs/PUD_SIM.md](docs/PUD_SIM.md)、[docs/HW_PIM.md](docs/HW_PIM.md) | [tests/test_pud_model.py](tests/test_pud_model.py)、[tests/test_pud_*.py](tests/)、[scripts/experiments_surpass.py](scripts/experiments_surpass.py)、[scripts/experiments_stage2.py](scripts/experiments_stage2.py)、[scripts/ci_pud_sim.sh](scripts/ci_pud_sim.sh)、[scripts/ci_rtl.sh](scripts/ci_rtl.sh)、[STAGE2_PREREG.md](docs/STAGE2_PREREG.md)、[TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md)、[docs/pud_vectors.json](docs/pud_vectors.json) | 裸片模拟 MAC 需厂商；RTL 未仿真、未上机；仿真结论标注 `SIMULATED`，非硅实测 |
| C | 路径二：SSD 专家分页 + DDR 行缓冲「就地激活」 | 分页器 `已实现`；「行缓冲内微操作」**物理否定**；MAC 黑盒 | [sdq/pager/](sdq/pager/)、[sdq/pud/sim.py](sdq/pud/sim.py)、[docs/PUD_SPEC.md](docs/PUD_SPEC.md)、[docs/HW_PIM.md](docs/HW_PIM.md) | [tests/test_pager.py](tests/test_pager.py)、[tests/test_pud_sim.py](tests/test_pud_sim.py)、[scripts/ci_synthetic.sh](scripts/ci_synthetic.sh) | 外部控制器不能写入行缓冲逻辑（物理门禁） |
| D | 路径三：热专家行缓冲驻留 + 定时刷新 / 常驻通电 | 机制 `已实现`；仅 `缩比外推` | [sdq/pager/arena.py](sdq/pager/arena.py)、[hotset.py](sdq/pager/hotset.py)、[verify.py](sdq/pager/verify.py)、[scripts/soak.py](scripts/soak.py) | [tests/test_pager.py](tests/test_pager.py)、[tests/test_pud_sim.py](tests/test_pud_sim.py)、15s soak（§9） | 1h/24h 未跑；行缓冲级驻留仅模型 |
| E | 分层收敛：PUD-MODEL / 数字控制器 / 分页 / 非专家常驻 | 已按此分层实现并文档化 | 本表 + [sdq/pud/](sdq/pud/)、[sdq/pager/](sdq/pager/)、[sdq/forward/](sdq/forward/)、[docs/PUD_SPEC.md](docs/PUD_SPEC.md) | 交叉链接与 R1/R2/R5 | 属架构映射，无单独“收敛”代码 |
| F | L1 FPGA 近存流式 GEMV（独立门禁层） | 模型 `MODEL_ONLY`；数字子系统 `DESIGNED`；板卡 `VENDOR_GATE` | [sdq/pud/stream.py](sdq/pud/stream.py)、CLI `--kernel stream`、[rtl/pud_top.sv](rtl/pud_top.sv)、[docs/HW_FPGA.md](docs/HW_FPGA.md) | [tests/test_pud_sim.py](tests/test_pud_sim.py)、[scripts/ci_rtl.sh](scripts/ci_rtl.sh) | 真实 FPGA 板卡上板（E10） |
| G | 非专家权重（约 7.27 GiB FP8/BF16）常驻 | 软件层 `已实现`；真实尺寸 `待服务器` | [sdq/store/dequant.py](sdq/store/dequant.py)、[sdq/store/packer.py](sdq/store/packer.py) `load_resident`、[hf_v4flash.py](sdq/backends/hf_v4flash.py) | [tests/test_dequant.py](tests/test_dequant.py)、[tests/test_hf_pack.py](tests/test_hf_pack.py)、[tests/test_production.py](tests/test_production.py) | 真实常驻集尺寸/权重名 M1 |
| H | 自建分页器；可替换 GEMV 接缝；合成/真实共用代码路径 | `已实现`（鸭子类型接缝，无 ABC） | [sdq/pager/pager.py](sdq/pager/pager.py)、[sdq/forward/](sdq/forward/)、[sdq/config.py](sdq/config.py) | [tests/test_parity.py](tests/test_parity.py)、[tests/test_mock_real_e2e.py](tests/test_mock_real_e2e.py) | per-layer 策略、真实 FPGA/PUD 替换 |
| I | 24h「常驻通电」稳定性 | `缩比外推` | [scripts/soak.py](scripts/soak.py)、[sdq/pager/verify.py](sdq/pager/verify.py) | 15s soak（§9） | 1h/24h 未跑 |
| J | SDQ 参考数字复现/校正（0.69 tok/s、2.18 GiB RSS、1.79 GiB/164 槽） | **未复现**；本仓数字已校正 | [tests/test_dequant.py](tests/test_dequant.py)、本文件 §8 | 尺寸算术 + 单测 | M2 实测后引用 |
| K | C/汇编热路径（用户问：是否必须 C/汇编） | C `已实现`；汇编未写且无必要 | [csrc/sdq_kernels.c](csrc/sdq_kernels.c)、[sdq/kernels.py](sdq/kernels.py)、[scripts/build_kernels.sh](scripts/build_kernels.sh) | [tests/test_kernels.py](tests/test_kernels.py)、[scripts/ci_synthetic.sh](scripts/ci_synthetic.sh) | 真实模型内核性能 M2 |
| L | 除实机验证外的全部开发；M1/M2 为服务器保留项 | `已实现`（软件层） | 全仓 | 六个 CI + 213 用例 | M1/M2 需真实 checkpoint/服务器 |
| M | 科学严谨：预注册 H1–H5、模型输出标注、物理不可行明确 | `已实现` | 本文件 §0、§4；[docs/PUD_SPEC.md](docs/PUD_SPEC.md) | H 表证据状态（§4） | 真实模型验证待 M2 |
| N | 文档纪律：文本文件入 `docs/`，根 README 为唯一真源 | `已实现`（本次重写） | 本文件、[docs/](docs/) | 路径检查 | 持续更新（§14） |
| Q | Stage 2：从 MODEL_ONLY 到架构顶会资格（仿真级证据） | 模拟器/负载/机制/实验/文档 `SIMULATED`；预注册哈希冻结；`verdict=mechanism_supported` | [docs/STAGE2_PREREG.md](docs/STAGE2_PREREG.md)、[sdq/pud/dram.py](sdq/pud/dram.py)、[dram_energy.py](sdq/pud/dram_energy.py)、[workload.py](sdq/pud/workload.py)、[bitplane.py](sdq/pud/bitplane.py)、[mxfp4_mech.py](sdq/pud/mxfp4_mech.py)、[scripts/experiments_stage2.py](scripts/experiments_stage2.py) | 213 用例 + `ci_pud_sim.sh` + `build/stage2.json` | 相关工作全文审计未闭合；硬件门禁不变 |
| O | 真实生产环境（非模拟）：直读 I/O、完整性、崩溃一致性、内存、并发 | 软件层 `已实现`；真实设备 `待服务器` | [sdq/pager/io_worker.py](sdq/pager/io_worker.py)、[sdq/store/audit.py](sdq/store/audit.py)、[sdq/store/packer.py](sdq/store/packer.py)、[docs/PRODUCTION.md](docs/PRODUCTION.md) | [tests/test_production.py](tests/test_production.py)、[scripts/ci_production.sh](scripts/ci_production.sh)、[scripts/verify_store.py](scripts/verify_store.py) | Linux 真实设备 O_DIRECT、长稳态 |
| P | 实验矩阵 E1–E13 | `部分实现` | 见 §5 | 见 §5 | E5/E8 未实现；E9 仅 15s；E10/E11 为硬件门禁；E12 为模型级；E13 为 `SIMULATED` |

---

## 3. 可验收需求清单 R1–R9

### R1 — 运行与数据形态
- [x] 全尺寸 V4-Flash 能在「有界 RAM arena + SSD 分页」下正确运行（软件层；真实字段 M1 复核）。
- [x] 稀疏性：每 token 仅触碰 43 层 × 6 = **258 个路由专家**；每层另有 1 个共享专家常驻。
- [x] 专家在盘上保持 **MXFP4 原样**（不缩减），运行期反量化。
- [x] 「常驻通电」语义：常驻集 + arena，配合定时校验与失配重载；长时稳定性仅做缩比外推并明确标注（**非整机 24h 实测**）。
- [x] 热集跟踪 `sdq/pager/hotset.py` 与缩比 soak 运行器 `scripts/soak.py`（**15s 烟测已跑**；`--seconds 3600` 可跑 1h；**24h 仅为外推**）。

### R2 — 交付形态与架构接缝
- [x] 自建分页器，禁止套壳第三方推理器。
- [x] **鸭子类型接缝**（没有 `ExpertSource` 抽象类）：`PagerSource.acquire(layer, expert) -> Lease`（pin + 载入校验 + 上下文管理）、`get_expert(layer, expert) -> tensors`、`prefetch(layer, experts) -> int`、`stats()`、`close()`。GEMV 由可替换 compute dispatch 承担，使 FPGA 近存 / PUD 模拟器可整块替换而前向零改动。
- [x] 合成后端与真实后端**共用同一代码路径**（同一 `ModelConfig`、pager、forward），只差尺寸与注意力核。

### R3 — 科学严谨（最高优先级）
- [x] 预注册可证伪假设与阈值（H1–H5，见 §4），实验前写死，禁止事后挑选。
- [x] 明确物理不可行项：外部控制器**不能**在 DRAM 行缓冲 / 感知放大器内就地计算；PAGE 论文式方案需 DRAM 厂商改裸片外围电路，属**合作门禁**；FPGA 近存为独立门禁层。
- [x] 保持颠覆性雄心的同时，不把愿景当作已证结论；所有模型数字标注为 model output。

### R4 — 「除实机验证外的全部开发」
- [x] C 热路径内核：MXFP4/FP32 GEMV + 融合 SwiGLU（double 累加），ctypes 加载、numpy 回退。
- [x] 租约式取用 `acquire()`（pin + 校验 + 释放）；校验器跳过被 pin 的槽。
- [x] 计算策略 `NumpyCompute` / `KernelCompute` / `PudModelCompute` / `StreamCompute`。
- [x] 并行预取：只填空闲容量、绝不驱逐。
- [x] safetensors 读写（F32/F16/BF16/I32/U8/F8_E4M3，含 BF16 位转换）。
- [x] HF V4-Flash 打包器（命名/别名、FP8 128×128 block 反量化、缺字段硬失败）。
- [x] mock-real 全链路与 CI（safetensors → pack → C kernel 分页运行）。
- [x] 受门禁 transformers 适配器（默认拒绝；`--accept-unverified` 才启用；标记 UNVERIFIED）。
- [x] CLI：`sdq run` 21 个参数（新增 `--kernel pud`、`--device`），详见 §12。

### R5 — PUD-MODEL 软件层
- [x] 分析模型：接口流量、延迟、周期、能耗下界（权重不计接口流量）。
- [x] 事件级 PUD 模拟器 `sdq/pud/sim.py`：多命令引擎 + bank 分区、FCFS 调度、makespan/利用率/能耗。
- [x] L1 近存流式 GEMV 模型 `sdq/pud/stream.py`：blob 流式与计算重叠，CLI `--kernel stream`。
- [x] 可选一阶模拟误差模型（读噪声 + ADC 量化）；默认关闭，保持逐位精确。
- [x] 全量可综合数字子系统 `DESIGNED`：`rtl/pud_top.sv` + host_if/cmd_queue/engine/weight_map/mac_port/readout/status_refresh + 融合专家参考 `pud_expert_fuse`（规范 [docs/PUD_SPEC.md](docs/PUD_SPEC.md) §5/§5a）。
- [x] 主机 ABI/驱动/设备常驻权重/句柄式计算：`csrc/pud_abi.h`、`sdq/pud/{protocol,driver,source,device_compute}.py`；CLI `--kernel pud`（无设备明确退出）。
- [x] 硬件 oracle 向量 [docs/pud_vectors.json](docs/pud_vectors.json) 与测试 `tests/test_pud_{params,protocol,vectors,driver,abi}.py`。
- [x] 静态 RTL 门禁 `scripts/lint_rtl.sh`（仅 elaboration/综合，**非仿真**）+ `scripts/ci_rtl.sh`。
- [x] 三条数据流的接口流量算术：PAGE 式逐 GEMV 基线 / expert-fused / layer-fused，全部由 `gemv_cost` 推导；`sdq/pud/{shapes,fusion}.py`。
- [x] 卸载/延迟模型 + 1.6–12.8 GB/s 敏感性与数字成本 break-even：`sdq/pud/offload.py`。
- [x] MXFP4 原生数字参考数据流（组内累加 + E8M0 折叠）：`sdq/pud/mxfp4.py`。
- [x] 专家级 FCFS 与依赖感知调度，MAC/字节相等硬断言：`sdq/pud/schedule.py`。
- [x] 模型级超越实验与预注册 S1–S4：**[S1/S2/S3 通过、S4 负面]**；`scripts/experiments_surpass.py`，结果与口径见 [docs/PUD_SURPASS_PROGRAM.md](docs/PUD_SURPASS_PROGRAM.md)。
- [x] 融合专家命令编码 + 参考数据通路（`DESIGNED`）：`FUSED_EXPERT_GEMV`（`csrc/pud_abi.h`、`protocol.py`、`pud_pkg.sv`）、Q16.16 SwiGLU + 加权累加 `rtl/pud_expert_fuse.sv`、`docs/pud_vectors.json` `fused_vectors`。命令队列**尚未**派发该 opcode；无仿真、无上机。
- [ ] RTL 功能验证：本机无仿真器；`scripts/ci_pud_model.sh` 在仿真器可用时自动编译并运行 `tb_pud_controller.sv`。裸片感知放大器 MAC 始终为黑盒。

### R6 — 文档结构
- [x] 所有文档/文本文件一律放入 [docs/](docs/)。
- [x] 根目录 `README.md`（本文件）为需求/规划/实现/追溯的唯一清单，持续更新（§14）。

### R7 — 实机验证（用户保留项；本机无法完成）
- [ ] M1：服务器逐字段复核本地 `config.json`；打包 1–2 分片；校验真实 MXFP4 与 FP8 两套 e8m0 语义、张量命名。
- [ ] M2：全量打包；与 Oracle-O（逐位）、Reference-R（Pearson corr ≥ 0.99、贪心 top-1 ≥ 7/8）对照；核对官方 router/hash/layer 语义后方可信任适配器。
- [ ] 门禁项：L1 FPGA 近存、L2 PUD 裸片级改造（PAGE 论文式），需硬件 / 厂商合作。
- [x] 软件层直接 I/O 已实现（见 R9）；真实设备上的 O_DIRECT 行为待 M1/M2 实测。

### R8 — 可复现性
- [x] 固定随机种子、锁定依赖、记录硬件/OS/固件；命令与预期输出入库。
- [x] CI 门槛脚本（六个）：[ci_synthetic.sh](scripts/ci_synthetic.sh)、[ci_mock_hf.sh](scripts/ci_mock_hf.sh)、[ci_pud_model.sh](scripts/ci_pud_model.sh)、[ci_production.sh](scripts/ci_production.sh)、[ci_rtl.sh](scripts/ci_rtl.sh)（静态 RTL，非仿真）、[ci_pud_sim.sh](scripts/ci_pud_sim.sh)（Stage 2 `SIMULATED`）。
- [x] 合成实验脚本 [experiments_synthetic.py](scripts/experiments_synthetic.py)（E3/E4）与缩比 soak [soak.py](scripts/soak.py)（E9）。

### R9 — 真实生产环境（非模拟）
- [x] 真实直接 I/O：Linux `O_DIRECT`（页对齐匿名 mmap 缓冲 + libc pread，不依赖 `preadv`）；macOS `F_NOCACHE=48`；open 时探测校验；任何降级到缓冲 I/O 都记录原因并在运行 JSON 的 `io` 块中报告。
- [x] 无缓存读实测：本机（Darwin）`--direct` 报 `mode=nocache`、`fallbacks=[]`；payload 字节与真实设备字节（`device_bytes_read`）分开计数。
- [x] 崩溃一致性：数据文件 fsync → 目录 fsync → manifest 临时文件 fsync + 原子 rename → 再目录 fsync；manifest-last。
- [x] 常驻集零拷贝：`resident.bin` 私有写时复制 mmap 视图，消除原「整文件读入 + 逐张量拷贝」的约 2× 常驻内存浪费；mmap 不可用时退回单 bytearray。
- [x] 离线存储审计 [scripts/verify_store.py](scripts/verify_store.py)：schema、尺寸、越界、重复、区间重叠、张量形状一致性、抽样/全量 sha256；失败返回非零。
- [x] 并发压力：4 线程 acquire/hash/release + 校验线程并行；断言无 pin 泄漏、无重复槽位、常驻槽位不超上限。
- [x] 生产测试 [tests/test_production.py](tests/test_production.py)（11 项）+ [scripts/ci_production.sh](scripts/ci_production.sh)。

---

## 4. 预注册验收阈值 H1–H5 与证据状态

| 编号 | 假设与判定 | 证据状态 | 证据路径 |
|---|---|---|---|
| H1 | 有界内存正确性：分页 logits 与常驻 oracle 逐位相等（单线程；否则 max-abs-diff ≤ 1e-5） | **合成已证**：C 内核 paged vs oracle `max_abs_diff=0`；C vs numpy `7.15e-7`。真实模型 `待 M2` | [tests/test_parity.py](tests/test_parity.py)、[ci_synthetic.sh](scripts/ci_synthetic.sh)、[ci_mock_hf.sh](scripts/ci_mock_hf.sh) |
| H2 | 冷启动 I/O 上界：bytes/token ≤ 258 × 12.75 MiB × 1.10 | `待 M2`；合成 tiny 的 4.36 MB/token 不适用于真实规模 | [scripts/experiments_synthetic.py](scripts/experiments_synthetic.py)（仅合成） |
| H3 | 完整性检测：单比特翻转 100%/100 次在 ≤1 个校验间隔内检出并重载 | **部分**：单次注入检出+重载单测通过；100/100 扫描未跑 | [tests/test_pager.py](tests/test_pager.py)、[sdq/pager/verify.py](sdq/pager/verify.py) |
| H4 | RSS 封顶：peak RSS ≤ 常驻集 + arena + 15% 运行时开销 | **部分**：15s soak 观测 RSS 51.8→56.0 MB（KV cache 增长）；真实常驻集公式 `待 M2` | [scripts/soak.py](scripts/soak.py)、[tests/test_production.py](tests/test_production.py) |
| H5 | 数值保真：vs Reference-R，Pearson corr ≥ 0.99、贪心 top-1 ≥ 7/8 | `待 M2` | 需真实模型与高精度参考 |

### 4.1 模型级超越预注册 S1–S4（`MODEL_ONLY`）

基线为**本仓构造**的 PAGE 式逐 GEMV MoE 数据流，不是外部 PAGE 论文的
测量结果；三条数据流同 shape、同 `gemv_cost`、同 link 带宽。详见
[docs/PUD_SURPASS_PROGRAM.md](docs/PUD_SURPASS_PROGRAM.md)。

| 编号 | 假设与判定（运行前写死） | 本轮结果（2026-12-14） | 证据路径 |
|---|---|---|---|
| S1 | layer-fused 接口字节 ≤ 0.125× 基线；expert-fused ≤ 0.5× | **通过**：0.0660× / 0.4615× | `sdq/pud/fusion.py`、`tests/test_pud_fusion.py` |
| S2 | 1.6–12.8 GB/s 全部带宽下，layer-fused 的 serial 与 overlapped 均 ≤ 0.5× 基线 | **通过**：最差 0.4193× / 0.4662× | `sdq/pud/offload.py`、`tests/test_pud_offload.py` |
| S3 | MXFP4：max rel ≤ 1e-5、SQNR ≥ 20 dB、≤ 0.53125 B/元素、host 权重 0 B | **通过**：0 / 无穷（误差恰为 0）/ 0.53125 / 0 | `sdq/pud/mxfp4.py`、`tests/test_pud_mxfp4.py` |
| S4 | units=4 时 dependency-aware makespan ≤ 0.9× expert-FCFS（不参与判定） | **未通过**：1.1316×（层间依赖合法但更慢；如实记录） | `sdq/pud/schedule.py`、`tests/test_pud_schedule.py` |

判定规则：S1+S2+S3 全过才允许模型级“接口/卸载轴超越”表述；本轮
`verdict = model_level_exceed`。**不**声称超越 PAGE 论文的 14.2× 电路
结果，**不**声称调度超越。

### 4.2 Stage 2 预注册仿真实验 T1–T6（`SIMULATED`）

预注册 [docs/STAGE2_PREREG.md](docs/STAGE2_PREREG.md) 先于实验冻结
（SHA256 `7826197932494e...5dc4e`）；阈值不可改。实验脚本启动时校验哈希。
结果 [docs/TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md)，工件
`build/stage2.json`（schema `pud_stage2/v1`，确定性可复现）。

| 编号 | 假设与判定 | 本轮结果（64 seeds） | 状态 |
|---|---|---|---|
| T1 | 命令级时序模拟器在 ≥12 个手推 JEDEC 微基准上精确一致；外部 Ramulator2 为加分项 | 12/12 精确；外部校准缺失（如实记录，不算通过） | **通过** |
| T2 | 能量引擎与 DRAMPower 公式重算相对误差 ≤1e-9；SA/ADC 假设与 break-even 明示 | 8/8 向量精确；break-even 0.0260 pJ/element-bit | **通过** |
| T3 | 等 SQNR 下 MXFP4 位串行相对 INT4：SA 周期比 ≥1.25、能量比 ≥1.20，bootstrap 95% 下界 >1 | 周期 1.3333 [1.3333,1.3333]、能量 1.2244；全 64 seeds | **通过**（主机制） |
| T4 | batch ≥8 时 T3 周期优势 ≥1.10 且 ≥90% seeds 成立 | 64/64 seeds 比例 1.3333 ≥1.10 | **通过** |
| T5 | 刷新+ECC 开启后优势 ≥1.10；开销以 makespan 百分比报告 | makespan 比 1.1789；refresh 4.39%、ECC 30.8% | **通过** |
| T6 | 与依赖合法 FCFS 比较；优势 <1.05 记为 null | batch-1 比 1.000 → **null**；batch-8 1.1429 | **null**（如实） |

判定规则：T1+T2 = `simulation_trusted`；再加 T3 = `mechanism_supported`
（本轮）。T3 失败则为 `mechanism_negative`。T4/T5/T6 只影响稳健性表述。
关键披露：**全部 64 seeds 使用预注册的“最接近 ≥20 dB”回退并被标记**
（整数 ADC 无法落入 [20,20.5] 窗口）；T3 主指标为 SA MAC 周期，系统级
满 DRAM makespan 比为 1.2478（低于 1.25 阈值，单列报告）；能量结论在
`e_sa≈0.0116 pJ/element-bit` 处翻转，配置假设 0.02。

---

## 5. 实验矩阵 E1–E13 与真实状态

| 编号 | 实验 | 状态 | 证据/说明 |
|---|---|---|---|
| E1 | arena=0.05/0.2 GiB，强制驱逐，logs vs Oracle-O | `测试覆盖`（合成） | test_parity + ci_synthetic；真实 `待 M2` |
| E2 | 采样张量 dequant 误差 / cos | `测试覆盖`（合成/mock） | test_dequant、test_hf_pack；真实分片 `待 M1` |
| E3 | arena 扫描 0.08/0.2/1.8/5/20/300 GiB | `部分`：合成 1–64 槽已跑 | `experiments_synthetic.py`；命中≈0.001、4.36 MB/token；真实 `待 M2` |
| E4 | 预取开/关与深度 | `部分`：合成已跑 | `experiments_synthetic.py`；无复用场景无明显收益；真实 `待 M2` |
| E5 | LRU / reuse-distance / per-layer 分区策略对比 | **未实现** | 当前仅单一全局 LRU（`sdq/pager/arena.py`） |
| E6 | 校验间隔 10s/60s/5min | `测试覆盖`（机制） | test_pager、test_prefetch；无间隔扫描 |
| E7 | O_DIRECT vs mmap | `部分`：direct-vs-buffered 字节相等测试 | test_production；无文件 mmap 对照；Linux 真实设备 `待 M1/M2` |
| E8 | 专家流行度分布 / Zipf 拟合 | **未实现** | 需真实路由统计 |
| E9 | 常驻模式缩比 soak（1h，外推 24h） | `部分`：15s 已跑 | `soak.py`；1h 命令就绪；24h 仅外推 |
| E10 | FPGA 近存设备向量验证：设备 counters 对齐 `docs/pud_vectors.json` | `门禁`（`DESIGNED`） | [docs/HW_FPGA.md](docs/HW_FPGA.md) bring-up 步骤；需板卡/JTAG/仪器 |
| E11 | DRAM-PIM 硅验证：数值/流量/能耗 vs 参考与 oracle | `门禁`（`VENDOR_GATE`） | [docs/HW_PIM.md](docs/HW_PIM.md)；需厂商 PDK/流片/ATE |
| E12 | 模型级超越实验：三数据流接口字节 + 带宽敏感性 + MXFP4 + 调度（S1–S4） | `测试覆盖`（模型，`MODEL_ONLY`） | [scripts/experiments_surpass.py](scripts/experiments_surpass.py)、`build/surpass.json`、[tests/test_pud_surpass.py](tests/test_pud_surpass.py) |
| E13 | Stage 2 仿真实验：命令级 DRAM/PIM 时序/能量 + 合成 MoE 负载 + 位串行 MXFP4 机制（T1–T6，64 seeds） | `测试覆盖`（`SIMULATED`，`mechanism_supported`） | [scripts/experiments_stage2.py](scripts/experiments_stage2.py)、`build/stage2.json`、[docs/TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md)、[scripts/ci_pud_sim.sh](scripts/ci_pud_sim.sh) |

---

## 6. 规划、风险与效度（M1/M2 与门禁）

### M1（服务器；只打包 1–2 分片 ~3.4 GB，绝不在 CI 全量）

1. 逐字段复核本地 `config.json`，以本地文件为唯一真源，不符即硬失败。
2. 打包 1–2 分片；校验真实 MXFP4（E2M1, group-32, E8M0）与 FP8 128×128 block 两套 E8M0 语义与张量命名。
3. 关键字：两套 E8M0 混淆 = 静默错误——MXFP4 `ldexp(byte)`；FP8-block `2**(byte-127)`。
4. 实测边专家 blob 尺寸、常驻集尺寸，校正本文件 §8。

### M2（服务器；全量整跑）

- 全量打包（需约 160 GiB 空闲盘，打包期注意 RAM/流式）。
- 与 Oracle-O 对照 H1（贪心 8/8 或容差）；与 Reference-R 对照 H5（corr ≥ 0.99、top-1 ≥ 7/8）。
- 测量真实 tok/s、peak RSS、bytes/token、命中率；运行 E3–E8。

### 风险登记册

| 风险 | 触发 | 缓解 |
|---|---|---|
| 注意力非 MLA、CSA/HCA 复杂 | 自写不现实 | 复用官方前向，仅换专家 FFN；必要时限定层子集 |
| config 字段误用 | M1 复核不符 | 本地 config.json 为唯一真源，硬失败 |
| 两套 e8m0 混淆 | E2 静默偏差 | 分离实现 + 穷举单测 + 断言 |
| 服务器 RAM 不足全常驻 | M2 打包 OOM | 分页/流式打包；建议 192–256 GiB 或 NVMe 直读 |
| 长上下文 YaRN 未知 | 超窗口测试 | 限定短上下文验证；YaRN 标记 UNVERIFIED |
| SSD 读带宽/热饱和 | E3 掉速 | 常驻模式为主；NVMe/PCIe4；记录热限频 |

### 效度威胁

- **构造效度**：合成≠真实 → 共享代码路径 + M1 真实打包 + 同拓扑；残余：蒸馏掉真实数值分布。
- **外部效度**：单一 Mac/服务器 → 参数化、记录硬件、报告可迁移性边界。
- **内部效度**：page cache 污染 RSS、BLAS 非确定性、O_DIRECT 对齐 → 直接 I/O 计数、单线程 parity、对齐断言。
- **结论效度**：N 小 → ≥3 运行 + 置信区间；soak 为缩比外推并显式标注。

### 可复现性协议

固定 HF 模型 revision commit + 每分片 sha256；`requirements.txt` 锁定；固定随机种子；日志记录 CPU/内存/OS/NVMe 型号与固件；全部命令与期望输出入库；六个 `scripts/ci_*.sh` 作为门槛。

### 门禁式后续（本仓不写硬件代码）

- **L1 FPGA 近存流式 GEMV**：经 `PagerSource` 把 GEMV 下发到 FPGA fabric；仍受 DDR 接口带宽约束，**不能**在行缓冲就地算。
- **L2 PUD 裸片（PAGE 论文式）**：需 SK hynix 等厂商改裸片外围电路；其 gem5 模拟器可做架构评估参考；个人不可实现。门禁：厂商合作 + 裸片级电路改造 + 计量验证。

### 硬件定制与采购详细清单（门禁）

**结论先行**：只有 **L2 DRAM-PIM 裸片**是需要向 DRAM 厂商定制的硬件；**L1 FPGA 近存**是采购成品板卡 + 自研内存侧 harness；**M1/M2 真实模型**用通用服务器。三者都未在本机执行，状态分别为 `VENDOR_GATE`、`VENDOR_GATE`（板卡）、`SERVER_GATE`。

#### L2 — 向 DRAM 厂商定制的裸片（唯一真正定制件）

需厂商修改 DRAM 裸片外围电路并 tape-out，功能块至少包括：

| 功能块 | 作用 | 类型 |
|---|---|---|
| 三重行激活 / 行选择 | 同时激励参与 MAC 的源行与权重行 | 模拟/DRAM 外围 |
| 感知放大器锁存与局部乘加 | 在 bit-line/SA 阵列内对权重×激活做局部点积/累加 | 模拟（核心 Know-how） |
| 位线局部计算阵列 | 多列并行 MAC | 模拟 |
| ADC / 读出 | 把模拟部分和数字化为 `RES_W` 结果字 | 混合信号 |
| 控制 FSM / 刷新协调 | 对接命令 ABI、刷新、ECC | 数字 |
| ECC / 干扰缓解 | 行锤、刷新扰动、读出误差 | 数字/混合 |

需满足的接口与时序规格（对齐 `rtl/pud_mac_port.sv`、`csrc/pud_abi.h`、`configs/pud_hw.json`）：

| 项 | 规格/约束 |
|---|---|
| 主机命令 | 48 B 命令包；64-bit 权重句柄；**命令与接口不含权重字段** |
| 权重驻留 | 装载期一次性写入裸片（全量专家约 137.06 GiB），之后驻留；不并入逐 token 流量 |
| 激活/结果流量 | 单专家三 GEMV 约 53,248 B；每 token 约 13.1 MiB（激活+结果） |
| MAC 边界信号 | `mac_req`；`mac_row_sel`/`mac_step_sel` 32 bit；`mac_act` 为 64×16 bit=128 B/拍（bf16）；`mac_result_valid`；`mac_result` 32 bit（`RES_W`）；row/step tag 32/32 bit |
| PIM 参数 | `ROWS_PARALLEL=8`、`MAC_LANES=64`、`T_MAC=1` 时隙；`ROWS_PER_GROUP = 8×32 = 256` |
| 时序 | 每 group：ACT → 等 `T_RCD` → `mac_en` 持续 `mac_steps×T_MAC` → PRE → 等 `T_RP`；模拟 MAC 返回须落在 `T_MAC` 预算内 |
| 时序对账（未完成） | `pud_hw.json` 的抽象时隙（`T_RCD=4, T_MAC=1, T_RP=4`）与 `physical` 的 45 ns 级真实 tRCD/tRP 尚未对齐；上板/流片前必须重算时隙并重建 `docs/pud_vectors.json`，不得把 12/640 冒充真实纳秒时序 |
| 计数器与状态 | 设备侧 `COUNT_BYTES`、`COUNT_MACS`、`COUNT_CYCLES`；`STATUS.ECC`、`error_count`；`refresh_req`/`refresh_count` 钩子 |
| 权重映射 | 64-bit 句柄 → layer/expert/tile → bank/row/col 物理映射（对应 `pud_weight_map.sv`） |

**厂商还需交付/具备**：目标 foundry 的 DRAM 工艺 PDK（NDA）；模拟外围原理图/版图与混合信号协同设计；混合信号仿真、后仿与 PVT corner 验证；MPW shuttle 或 full mask 流片；DDR 封装兼容的 die stack；ATE/探针台/温控测试；示波器（≥1 GHz）、逻辑分析仪、功率分析仪等硅后表征仪器。MPW/tape-out/封装/ATE 的成本与周期**必须向 foundry/封装厂/测试厂询价**，本仓不写数字。

**验收协议**（见 [docs/HW_PIM.md](docs/HW_PIM.md)）：

1. 对 `docs/pud_vectors.json` 全向量断言 `cycles`、`mac_en_cycles`、`interface_bytes`、`macs` 一致（或按重算后的时隙值）。
2. 逐元素对照 CPU float64/mpmath 参考；容差由预注册的 `noise_sigma_rel` 与 `adc_bits` 推导，不得事后放宽。
3. 覆盖 foundry 确认的 PVT corner（如 TT/SS/FF × 0.9/1.0/1.1 V × −40/25/85/125 °C），报告 max/p99/RMS。
4. 记录主机↔设备边界 `bytes/token`（权重不计）、`energy/token`、`tok/s`、刷新率、ECC 事件。
5. 明确声明是**裸片感知放大器 MAC** 还是数字近似；若为近似，不得声称硅上“权重即计算”已实现。

#### L1 — FPGA 近存（成品板卡 + 自研 harness）

**严格定义**：权重必须驻留在与 FPGA 直连的存储（封装内 HBM 或板上/DIMM 侧 DDR）；“FPGA 插主机、权重在主存 DDR、经 PCIe 读入”只算主机流式，**不能**标为近存。

| 候选板卡 | 直连存储 | 主机接口 | 备注 |
|---|---|---|---|
| AMD Alveo U55C | 16 GB HBM2（封装内），约 460 GB/s 级 | PCIe Gen4 ×16 | 最贴近近存语义，优先推荐；需 XRT + Vivado 2022.2+ |
| AMD Alveo U250 | 64 GB DDR4（4×16 GB），约 77 GB/s 级 | PCIe Gen3 ×16 | 容量更大，但是板上 DDR4 而非 HBM |
| Intel Agilex 7（带 HBM2e 的 I-series） | HBM2e（器件相关） | PCIe Gen5（器件相关） | 需核对 Quartus 器件-工具支持矩阵 |

容量说明：单板 16–64 GB 装不下全量约 137.06 GiB 专家；近存实验必须明确限定层/专家子集或多板，不能声称单板承载全模型。表中带宽/容量为公开数据表近似值，上板前以厂商最新数据表为准。

**配套系统**：x86_64 主机 ≥16 核、≥64 GiB RAM、PCIe Gen3/4 ×16、NVMe ≥512 GiB；JTAG 下载线（Xilinx USB Cable / Platform Cable USB II 或 USB-Blaster）；功率测量（板载 rails + 外部分流电阻 + INA219/PAC1931 + ≥100 MHz 示波器测瞬态）；温度传感器与可调风道；Ubuntu 20.04/22.04、Vivado 2022.2+/Vitis、XRT 2.17/2.18、`cmake`≥3.22、`gcc` 11（Intel 路径用 Quartus Prime Pro）。

**harness 接口映射**：`s_axi_*` 经 AXI4-Lite BAR 接主机 CSR；`act_*`/`res_*` 经 DMA 接 HBM/DDR；`mac_*` 接内存侧 MAC harness；`irq` 接主机中断；`refresh_req` 接刷新协调层（需实际插入暂停）。若 MAC 仅为数字近似，必须标注“非裸片感知放大器 MAC”。

**验收**：对 `docs/pud_vectors.json` 断言设备 counters（`cycles`/`mac_en`/`interface_bytes`/`macs`）；数值逐元素对照参考；记录 `bytes/token`、`energy/token`、`tok/s`、温度/风量；长稳按 `soak.py` 语义扩展到设备侧。详见 [docs/HW_FPGA.md](docs/HW_FPGA.md)。

#### M1/M2 — 通用服务器（无需定制硬件）

| 项 | 最低 | 推荐 |
|---|---|---|
| CPU | 32 物理核 | 64 核 |
| RAM | 192 GiB | 256 GiB |
| NVMe | PCIe4 ×4，≥1 TB | ≥2 TB |
| 可用磁盘 | ≈160 GiB | 300 GiB |
| OS | Ubuntu 22.04 LTS | 同左 |
| GPU（可选） | 无 | ≥24 GB，仅 `--backend hf` 前向 |

详见 [docs/HW_SERVER.md](docs/HW_SERVER.md)。

#### 不需要定制 / 物理否定

- 商用 DDR4/DDR5 **没有**“行缓冲内乘加”命令；JEDEC 命令集只有激活/读写/预充等，外部内存控制器只能发命令、搬数据，不能驱动行缓冲/感知放大器内部逻辑。
- 因此 L2 只能作为厂商合作与流片门禁；任何“外部控制器在行缓冲内计算”或“个人可造裸片”的表述均按 §14 规则删除。
- 本仓不提供可制造版图；只提供数字命令侧 RTL/ABI、模型/仿真、oracle 向量与验收规格。

#### 询价/合同必须写清的技术条款

1. 裸片功能块清单与数字接口信号定义（逐项对齐 `rtl/pud_mac_port.sv` 与 `csrc/pud_abi.h`）。
2. 权重驻留与装载方式、激活/结果接口、设备侧计数器与 ECC/刷新上报定义。
3. PDK 交付范围、流片节点（MPW/full mask）、封装形式、ATE 计划与验收夹具。
4. 数值容差、PVT corner 集合、`docs/pud_vectors.json` 作为硬件计数器 oracle 的通过判据。
5. 成本、周期、最小批量与产能承诺（向 foundry/封装厂/测试厂询价并记录来源与日期，标为引用而非本仓结论）。
6. 明确区分“模拟感知放大器 MAC”与“数字近似”，并写入交付/签核清单。



---

## 7. 追溯与仓库结构

### 7.1 反向索引（关键实现 → 需求/实验）

| 文件/目录 | 覆盖 |
|---|---|
| [sdq/config.py](sdq/config.py)、[sdq/store/packer.py](sdq/store/packer.py)、[sdq/store/codec.py](sdq/store/codec.py) | A、G、H |
| [sdq/backends/hf_v4flash.py](sdq/backends/hf_v4flash.py)、[safe_tensors.py](sdq/store/safe_tensors.py)、[dequant.py](sdq/store/dequant.py) | A、G、E2、K |
| [sdq/pager/pager.py](sdq/pager/pager.py)、[arena.py](sdq/pager/arena.py)、[io_worker.py](sdq/pager/io_worker.py)、[verify.py](sdq/pager/verify.py)、[hotset.py](sdq/pager/hotset.py) | C、D、H、I、O、E1、E4、E6、E7 |
| [sdq/forward/](sdq/forward/)、[sdq/backends/synthetic.py](sdq/backends/synthetic.py)、[mock_hf.py](sdq/backends/mock_hf.py) | H、H1 |
| [sdq/pud/model.py](sdq/pud/model.py)、[compute.py](sdq/pud/compute.py)、[sim.py](sdq/pud/sim.py)、[stream.py](sdq/pud/stream.py)、[rtl_ref.py](sdq/pud/rtl_ref.py) | B、C、F、E3 |
| [sdq/pud/shapes.py](sdq/pud/shapes.py)、[fusion.py](sdq/pud/fusion.py)、[offload.py](sdq/pud/offload.py)、[mxfp4.py](sdq/pud/mxfp4.py)、[schedule.py](sdq/pud/schedule.py)、[scripts/experiments_surpass.py](scripts/experiments_surpass.py) | B、E12、S1–S4（`MODEL_ONLY`） |
| [sdq/pud/dram.py](sdq/pud/dram.py)、[dram_energy.py](sdq/pud/dram_energy.py)、[calib.py](sdq/pud/calib.py)、[configs/pud_dram.json](configs/pud_dram.json)、[docs/calib_jedec.json](docs/calib_jedec.json)、[docs/calib_energy.json](docs/calib_energy.json) | Q、E13、T1/T2（命令级时序/能量，`SIMULATED`） |
| [sdq/pud/workload.py](sdq/pud/workload.py)、[bitplane.py](sdq/pud/bitplane.py)、[mxfp4_mech.py](sdq/pud/mxfp4_mech.py)、[schedule.py](sdq/pud/schedule.py)（`run_legal_fcfs`/`run_token_pipeline`）、[scripts/experiments_stage2.py](scripts/experiments_stage2.py)、[scripts/ci_pud_sim.sh](scripts/ci_pud_sim.sh) | Q、E13、T3–T6（位串行机制、负载、依赖合法调度，`SIMULATED`） |
| [docs/STAGE2_PREREG.md](docs/STAGE2_PREREG.md)、[docs/PUD_SIM.md](docs/PUD_SIM.md)、[docs/CALIBRATION.md](docs/CALIBRATION.md)、[docs/TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md)、[docs/PAPER_OUTLINE.md](docs/PAPER_OUTLINE.md)、[docs/RELATED_WORK_AUDIT.md](docs/RELATED_WORK_AUDIT.md) | Q：预注册、模拟器/校准说明、T1–T6 结果、投稿门禁、新颖性审计 |
| [docs/PAGE_PAPER_DECONSTRUCTION.md](docs/PAGE_PAPER_DECONSTRUCTION.md)、[docs/PUD_SURPASS_PROGRAM.md](docs/PUD_SURPASS_PROGRAM.md) | 新颖性审计、预注册 S1–S4、公平性协议与负面结果 |
| [rtl/pud_controller.sv](rtl/pud_controller.sv)、[tb_pud_controller.sv](rtl/tb_pud_controller.sv) | B（命令序列器，未仿真） |
| [rtl/pud_top.sv](rtl/pud_top.sv) 及 [pud_host_if](rtl/pud_host_if.sv)/[cmd_queue](rtl/pud_cmd_queue.sv)/[engine](rtl/pud_engine.sv)/[weight_map](rtl/pud_weight_map.sv)/[mac_port](rtl/pud_mac_port.sv)/[readout](rtl/pud_readout.sv)/[status_refresh](rtl/pud_status_refresh.sv)/[expert_fuse](rtl/pud_expert_fuse.sv) | B/F（数字子系统 `DESIGNED`，仅静态检查；expert_fuse 为 Q16.16 数字参考） |
| [configs/pud_hw.json](configs/pud_hw.json)、[sdq/pud/hwconfig.py](sdq/pud/hwconfig.py)、[rtl/pud_pkg.sv](rtl/pud_pkg.sv) | 模型/RTL 参数单一真源（测试强制一致） |
| [csrc/pud_abi.h](csrc/pud_abi.h)、[sdq/pud/protocol.py](sdq/pud/protocol.py)、[driver.py](sdq/pud/driver.py)、[source.py](sdq/pud/source.py)、[device_compute.py](sdq/pud/device_compute.py) | B（设备 ABI、常驻权重、句柄式计算；无设备抛 `DeviceNotPresent`） |
| [docs/HW_MATRIX.md](docs/HW_MATRIX.md)、[HW_FPGA.md](docs/HW_FPGA.md)、[HW_PIM.md](docs/HW_PIM.md)、[HW_SERVER.md](docs/HW_SERVER.md)、[docs/pud_vectors.json](docs/pud_vectors.json) | B/F、E10/E11、M1/M2 硬件与环境规格 |
| [csrc/sdq_kernels.c](csrc/sdq_kernels.c)、[sdq/kernels.py](sdq/kernels.py) | K |
| [sdq/store/audit.py](sdq/store/audit.py)、[scripts/verify_store.py](scripts/verify_store.py) | O、J |
| [scripts/soak.py](scripts/soak.py)、[scripts/experiments_synthetic.py](scripts/experiments_synthetic.py) | D、I、E3、E4、E9 |

### 7.2 仓库树（`build/`、`.venv/` 被忽略）

```
adetion/
├── README.md                     # 本文件：需求/规划/实现/追溯唯一真源
├── requirements.txt              # numpy==1.24.4, pytest==7.4.4
├── .gitignore                    # .venv/ build/ 缓存与编译产物
├── PAGE-...pdf                   # PAGE 论文本地参考（非代码）
├── sdq/
│   ├── config.py                 # ModelConfig，结构字段唯一真源
│   ├── cli.py                    # sdq run：分页/内核/PUD-MODEL/stream/I/O 参数
│   ├── pack.py                   # sdq pack：合成或 HF 分片 -> store
│   ├── kernels.py                # C 内核 ctypes 加载 + numpy 回退
│   ├── metrics.py                # peak/current RSS、JSON 写出
│   ├── forward/
│   │   ├── model.py              # SyntheticModel、prime/decode/generate
│   │   ├── attention.py          # 合成 MQA + KV cache
│   │   ├── moe.py                # 路由(sqrtsoftplus/noaux_tc/hash)->gather->SwiGLU
│   │   └── compute.py            # Numpy/Kernel/PudModel/Stream 计算策略
│   ├── pager/
│   │   ├── pager.py              # PagerSource、Lease、IntegrityError、预取
│   │   ├── arena.py              # 固定槽位、全局 LRU、pin/unpin
│   │   ├── io_worker.py          # O_DIRECT/F_NOCACHE/buffered + 字节计数
│   │   ├── verify.py             # 定时校验 + 失配重载（常驻通电）
│   │   └── hotset.py             # 衰减访问计数热集跟踪
│   ├── store/
│   │   ├── packer.py             # StoreWriter、原子 manifest、零拷贝 load_resident
│   │   ├── codec.py              # 专家 blob 布局/编解码
│   │   ├── dequant.py            # MXFP4(E2M1,g32,E8M0) + FP8 128x128
│   │   ├── safe_tensors.py       # 无依赖 safetensors 读写（含 BF16）
│   │   └── audit.py              # 离线 store 审计
│   ├── backends/
│   │   ├── synthetic.py          # 同拓扑 tiny 随机权重
│   │   ├── mock_hf.py            # V4 命名 safetensors 夹具
│   │   ├── hf_v4flash.py         # 真实/mock 分片 -> store；FP8 反量化
│   │   └── hf_forward.py         # 受门禁 transformers 适配器（UNVERIFIED）
│   └── pud/
│       ├── model.py              # PUD-MODEL 分析模型（接口流量/延迟/能耗）
│       ├── compute.py            # PudModelCompute 成本后端（默认逐位精确）
│       ├── rtl_ref.py            # 与 RTL 同一周期算术
│       ├── sim.py                # 事件级 PUD 模拟器（FCFS、多引擎）
│       ├── shapes.py             # 专家拓扑（每层 topk+shared）
│       ├── fusion.py             # 三条数据流接口字节（全部由 gemv_cost 推导）
│       ├── offload.py            # link/卸载时间、带宽敏感性、数字成本 break-even
│       ├── mxfp4.py              # MXFP4 组内累加 + E8M0 折叠数字参考
│       ├── schedule.py           # 专家级 FCFS vs 依赖感知 + 依赖合法 FCFS/token 流水线
│       ├── dram.py               # 命令级 DDR4/PIM 时序模拟器（SIMULATED）
│       ├── dram_energy.py        # DRAMPower 风格命令能量 + SA/ADC（SIMULATED）
│       ├── calib.py              # T1/T2 校准：JEDEC 微基准 + 能量向量
│       ├── workload.py           # 预注册合成 MoE 路由负载 + manifest
│       ├── bitplane.py           # MXFP4/INT4 量化、截断、ADC、SQNR、操作点选择
│       ├── mxfp4_mech.py         # scale-aware 位串行机制 + 自适应截断上界
│       ├── stream.py             # L1 近存流式 GEMV 模型
│       ├── hwconfig.py           # 共享硬件配置加载器（含 DDR4 兼容参数）
│       ├── protocol.py           # 命令/响应编解码 + CSR（与 pud_abi.h 同步）
│       ├── driver.py             # UIO/BAR 驱动；无设备抛 DeviceNotPresent
│       ├── source.py             # 设备常驻权重（句柄映射）
│       └── device_compute.py     # 句柄式 GEMV 接缝（不收 weight blob）
├── scripts/
│   ├── build_kernels.sh          # 编译 csrc -> libsdq.dylib/.so
│   ├── ci_synthetic.sh           # M0 合成分页 vs oracle 门槛
│   ├── ci_mock_hf.sh             # mock-real 打包 + C 内核门槛
│   ├── ci_pud_model.sh           # PUD-MODEL 测试 + 成本运行 + 超越实验 + 可选 RTL
│   ├── ci_production.sh          # 生产测试 + 审计 + 直接 I/O
│   ├── ci_rtl.sh                 # PUD 协议/向量测试 + 静态 RTL 门禁
│   ├── ci_pud_sim.sh             # Stage 2 SIMULATED 门禁：哈希 + 测试 + 微轨迹冒烟
│   ├── freeze_prereg.py          # 预注册哈希冻结/校验
│   ├── experiments_stage2.py     # E13：T1–T6 仿真实验（SIMULATED）
│   ├── lint_rtl.sh               # 仅 elaboration/综合（verilator 或 yosys），非仿真
│   ├── gen_pud_vectors.py        # 生成 docs/pud_vectors.json（oracle）
│   ├── check_parity.py           # 两个 logits .npy 的差异检查
│   ├── experiments_synthetic.py  # E3 arena 扫描 / E4 预取
│   ├── experiments_surpass.py    # E12：三数据流 + S1–S4（MODEL_ONLY）
│   ├── make_mock_hf.py           # 生成 mock HF safetensors 夹具
│   ├── soak.py                   # 缩比 soak（E9/I）
│   └── verify_store.py           # 离线存储审计入口
├── tests/
│   ├── conftest.py               # 会话级 C 内核夹具（编译或跳过）
│   ├── test_dequant.py           # E2/J：编解码、blob 尺寸
│   ├── test_hf_pack.py           # A/G/E2：safetensors/pack/FP8/BF16
│   ├── test_hf_adapter.py        # L/H：受门禁适配器
│   ├── test_mock_real_e2e.py     # H/H1：mock-real 逐位对照
│   ├── test_parity.py            # H1：fp32/mxfp4 参数化逐位
│   ├── test_pager.py             # D/H3：驱逐、pin、校验、损坏
│   ├── test_prefetch.py          # E4/E6：预取与校验
│   ├── test_kernels.py           # K：C vs numpy、回退
│   ├── test_pud_model.py         # B：分析模型/PudModelCompute/rtl_ref
│   ├── test_pud_sim.py           # B/C/D/F：事件模拟、流式、热集
│   ├── test_pud_fusion.py        # S1：三数据流接口字节精确算术
│   ├── test_pud_offload.py       # S2：link/卸载/break-even 算术
│   ├── test_pud_mxfp4.py         # S3：组 scale 折叠 vs dequant 参考
│   ├── test_pud_schedule.py      # S4：等 MAC、依赖顺序、层屏障、依赖合法调度
│   ├── test_pud_surpass.py       # E12：JSON schema、有限值、verdict 由阈值决定
│   ├── test_pud_dram.py          # E13：时序状态机、刷新、ECC、确定性
│   ├── test_pud_dram_energy.py   # E13：命令能量向量、SA/ADC、break-even
│   ├── test_pud_calib.py         # E13/T1–T2：JEDEC 微基准、能量向量
│   ├── test_pud_workload.py      # E13：种子确定性、manifest、等工作量
│   ├── test_pud_bitplane.py      # E13：量化/截断/ADC/SQNR、操作点选择
│   ├── test_pud_mxfp4_mech.py    # E13/T3–T6：位串行机制、残差上界、自适应截断
│   ├── test_pud_params.py        # pud_pkg.sv 参数 == pud_hw.json
│   ├── test_pud_protocol.py      # 命令/响应往返 + CSR 与 RTL 一致
│   ├── test_pud_vectors.py       # docs/pud_vectors.json == 模型/rtl_ref
│   ├── test_pud_driver.py        # 无设备 DeviceNotPresent、句柄算术、拒收 blob
│   ├── test_pud_abi.py           # pud_abi.h CSR/opcode == Python；结构体 48/32 B
│   └── test_production.py        # O：直读、审计、并发、零拷贝
├── configs/
│   ├── synthetic_tiny.json       # 43 层/256 专家 tiny 合成
│   ├── mock_hf.json              # mock-real 3 层/8 专家
│   ├── v4flash.json              # 真实结构 4096/2048、43 层/256 专家
│   ├── pud_hw.json               # PUD 硬件参数单一真源（模型+RTL+DDR4 兼容块）
│   └── pud_dram.json             # Stage 2 命令级 DDR4/PIM 时序/能量参数（SIMULATED）
├── docs/
│   ├── PUD_SPEC.md               # PUD-MODEL 模型/数字子系统契约
│   ├── PAGE_PAPER_DECONSTRUCTION.md  # 外部 PAGE 论文解构 + 新颖性审计
│   ├── PUD_SURPASS_PROGRAM.md    # 预注册 S1–S4、公平性协议、结果与门禁
│   ├── STAGE2_PREREG.md          # Stage 2 预注册（冻结哈希；不可编辑阈值）
│   ├── PUD_SIM.md                # Stage 2 模拟器说明、方程与限制
│   ├── CALIBRATION.md            # T1/T2 校准与外部校准缺失说明
│   ├── TOP_VENUE_RESULTS.md      # Stage 2 T1–T6 结果（SIMULATED）
│   ├── PAPER_OUTLINE.md          # 主张—证据矩阵、图表清单、投稿门禁
│   ├── RELATED_WORK_AUDIT.md     # 新颖性全文审计（门禁未闭合）
│   ├── calib_jedec.json          # 12 个手推 JEDEC 微基准
│   ├── calib_energy.json         # 8 个能量向量（≤1e-9）
│   ├── PRODUCTION.md             # 生产 I/O、完整性、内存、并发
│   ├── HW_MATRIX.md              # 四层硬件/环境/状态总表
│   ├── HW_FPGA.md                # L1 FPGA 近存规格与 bring-up
│   ├── HW_PIM.md                 # L2 DRAM-PIM 硅规格（厂商门禁）
│   ├── HW_SERVER.md              # M1/M2 服务器规格与命令
│   ├── WHITEPAPER.md             # 系统白皮书：定位/架构/证据/限制
│   ├── ROADMAP.md                # 实施路线图：里程碑/门禁/验收
│   ├── DEPLOYMENT.md             # 部署详细说明书（可直接执行命令）
│   ├── ADMIN_GUIDE.md            # 管理员操作说明书：运维/健康/事故
│   └── pud_vectors.json          # 设备 oracle 向量（cycles/bytes/macs）
├── csrc/
│   ├── sdq_kernels.c             # MXFP4/FP32 GEMV + 融合 SwiGLU
│   └── pud_abi.h                 # PUD 主机 ABI（48B 命令/32B 响应/CSR）
└── rtl/
    ├── pud_pkg.sv                # 参数/opcode/CSR/地址算术（= pud_hw.json）
    ├── pud_controller.sv         # 数字命令序列器（ACT->RCD->MAC->PRE->RP）
    ├── pud_weight_map.sv         # 句柄 -> layer/expert/tile -> bank/row/col
    ├── pud_mac_port.sv           # 数字<->模拟 MAC 边界
    ├── pud_readout.sv            # 行部分和累加
    ├── pud_engine.sv             # 单请求引擎（controller+fetch+readout）
    ├── pud_cmd_queue.sv          # FIFO + FCFS 多引擎派发
    ├── pud_host_if.sv            # AXI4-Lite CSR + 中断 + 计数器
    ├── pud_status_refresh.sv     # 状态聚合 + 刷新钩子
    ├── pud_expert_fuse.sv        # 融合专家 Q16.16 SwiGLU + 加权累加（数字参考）
    ├── pud_top.sv                # 顶层（主机 CSR <-> 多引擎 <-> MAC 边界）
    └── tb_pud_controller.sv      # 自检 testbench（本机未仿真）
```

---

## 8. 原始数字与本仓校正

单专家 MXFP4 blob（hidden=4096, inter=2048, 4-bit + group-32 scale）：

| 分量 | 形状 | 权重 | scales(g32) | 小计 |
|---|---|---|---|---|
| w1 gate | [2048,4096] | 4.00 MiB | 0.25 MiB | 4.25 MiB |
| w3 up | [2048,4096] | 4.00 MiB | 0.25 MiB | 4.25 MiB |
| w2 down | [4096,2048] | 4.00 MiB | 0.25 MiB | 4.25 MiB |
| **合计** | — | 12.00 MiB | 0.75 MiB | **12.75 MiB（13.37 MB）** |

| 原始陈述 | 本仓校正 / 说明 |
|---|---|
| 全尺寸 ~284B 总 / ~13B 激活 | 作为前提保留；**精确活跃参数分解 UNVERIFIED**，M1 复核 |
| 97.7% 稀疏度 | 按“每层 6/256 路由专家未使用”计 = 1 − 6/256 = **97.66%**；这是逐层路由稀疏定义，非端到端实测 |
| 单专家约 19 MB | **12.75 MiB（13.37 MB）** |
| 每 token 约 114 MB | 6 专家/层 = **80.2 MB**；但每 token 跨 43 层共 **258 个专家 → 冷 I/O ≈ 3.21 GiB（3.45 GB）** |
| 路由专家总量 120 / 127.27 GiB | **137.06 GiB**（43×256×12.75 MiB）；全量约 **145.5 GiB**（含非专家 ~7.27 GiB） |
| 1.79 GiB arena = 164 槽 | **143 槽**（12.75 MiB/槽） |
| SDQ 0.69 tok/s、2.18 GiB peak RSS | 来自另一实现/打包，**本仓尚未复现**；M2 实测后再引用 |
| 24h 通电稳定性 | **仅缩比 soak 外推**，非 24h 实测 |
| YaRN 因子 / compress_ratios 精确表 | **UNVERIFIED**，M1 复核 |

---

## 9. 本机已跑结果（合成 tiny / mock，非真实模型）

- **E3 槽位扫描 1–64**：命中率约 **0.001**（随机 tiny 权重无跨 token 复用，符合预测），bytes/token 约 **4.36 MB**（含 prime 摊销）。
- **E4 预取**：无复用场景下无明显收益。
- **Soak 15s**：230 tokens、15.3 tok/s、RSS 51.8→56.0 MB（KV cache 增长）、校验 46 次 0 失配、paged-vs-oracle parity 0。
- **生产路径（合成 11,008 专家）**：`verify_store.py --sha all` 全量校验 11,008 专家 + 436 常驻张量通过；`--direct` 在 macOS 报 `mode=nocache`、`fallbacks=[]`；`device_bytes_read` 独立计数。
- **CI/测试**：213 项 pytest 全过；六个 CI 脚本全绿（含 `ci_rtl.sh` 静态 RTL、`ci_pud_sim.sh` Stage 2 仿真门禁）。
- **E12 模型级超越实验**（`MODEL_ONLY`，V4-Flash 口径）：接口字节 基线 15.285 MiB → expert-fused 7.055 MiB（0.4615×）→ layer-fused 1.009 MiB（0.0660×）；1.6–12.8 GB/s 下 layer-fused serial 0.120–0.419×、overlapped 0.091–0.466× 基线；MXFP4 0.53125 B/元素、host 权重 0 B；调度 dependency-aware 为 FCFS 的 1.13×（S4 负面）。verdict=`model_level_exceed`（仅 S1+S2+S3）。
- **E13 Stage 2 仿真实验**（`SIMULATED`，64 seeds，预注册哈希冻结）：T1 12/12 精确、T2 8/8 精确（外部校准缺失）；T3 等精度下位串行 MXFP4 对 INT4 的 SA 周期比 **1.3333** [1.3333,1.3333]、能量比 **1.2244** [1.2244,1.2244]（系统级满 DRAM makespan 比 1.2478，单列报告）；全部 64 seeds 使用预注册的“最接近 ≥20 dB”回退并被标记；T4 batch 8/64 的 64/64 seeds ≥1.10；T5 刷新+ECC 下 makespan 比 1.1789（refresh 4.39%、ECC 30.8%）；T6 batch-1 比 1.000→`null`、batch-8 1.1429。verdict=`mechanism_supported`（T1+T2+T3）。
- **PUD 数字子系统**：`yosys` 静态 elaborate/综合通过（`pud_top` 顶层，4 引擎）；**未功能仿真、未上机**。协议/向量/驱动测试为纯软件真跑。
- 1h soak 命令：`.venv/bin/python scripts/soak.py --seconds 3600 ...`（**本次未运行**；24h 仅为外推）。

---

## 10. 缺口与门禁（明确清单）

1. **M1/M2 实机**：真实 `config.json` 逐字段复核、1–2 分片打包、两套 E8M0 与命名、全量打包与 Oracle-O/Reference-R 对照。
2. **真实模型上的 E3–E8**（E3/E4 目前只有合成结果）；**E5（策略）与 E8（流行度）未实现**。
3. **1h soak 未跑；24h 仅外推**。
4. **RTL 功能验证未做**：本机无仿真器，仅静态 elaborate/综合（`scripts/lint_rtl.sh`，非仿真）；`ci_pud_model.sh` 会在仿真器可用时自动编译运行 `tb_pud_controller.sv`。融合专家参考 `pud_expert_fuse.sv` 虽已接入 `pud_top`，但由外部 harness 驱动，命令队列尚不派发 `FUSED_EXPERT_GEMV`，且未仿真、未上机。
5. **真实 tok/s 与 peak RSS 未测**；SDQ 参考数字未复现。
6. **硬件门禁**：L1 FPGA 近存上板（E10，[docs/HW_FPGA.md](docs/HW_FPGA.md)）、L2 DRAM-PIM 裸片级感知放大器改造（E11，[docs/HW_PIM.md](docs/HW_PIM.md)），需厂商合作与计量验证。
7. **时序 reconciliation 部分完成**：Stage 2 新增 [configs/pud_dram.json](configs/pud_dram.json) 对齐 JEDEC 时序并用于仿真；Stage 1 的 `cycle_timing`（抽象时隙，oracle 用）与 `physical` ns 字段保持不变，尚未回填真实 DRAM 时序（见 [docs/HW_FPGA.md](docs/HW_FPGA.md) §6）。
8. **PUD 驱动/设备路径本机不可测**：无设备节点，`--kernel pud` 明确退出；驱动全部真实代码，无软件回退。
9. **新颖性与论文门禁**：模型级结论（S1–S3）只限接口/卸载轴；Stage 2 结论为 `SIMULATED`。投稿前必须按 [docs/RELATED_WORK_AUDIT.md](docs/RELATED_WORK_AUDIT.md) 逐篇读全文闭合审计（当前未闭合），不得写“首次/唯一”；FPGA（E10）与 DRAM-PIM 硅（E11）仍是硬件/厂商门禁。
10. **Stage 2 仿真边界**：无外部模拟器校准（Ramulator2 缺失，如实记录）；SA/ADC 为参数化假设（能量结论在 `e_sa≈0.0116 pJ/element-bit` 处翻转）；精度是 32-tile 蒙特卡洛估计而非逐 903-GEMV；ECC 为一阶周期开销；整数 ADC 使 [20,20.5] dB 窗口不可达，全 seeds 使用预注册回退并标记；T3 主指标为 SA 周期（系统 makespan 比 1.2478 低于 1.25）；真实 MoE 路由 trace 未抓取（可选外部效度项，未下载，不阻塞）。详见 [docs/TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md)。

---

## 11. 里程碑与状态

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M0 | 合成端到端；分页 vs oracle 逐位相等 | 完成（2026-12-14） |
| M0.5 | C 内核、租约、预取、safetensors、HF 打包、mock-real、受门禁适配器 | 完成（2026-12-14） |
| PUD-MODEL | 分析模型 + 事件级模拟器 + 流式模型 + 误差模型 + 规范 | 完成（2026-12-14） |
| SURPASS | 三数据流接口算术 + 卸载模型 + MXFP4 数据流 + 双调度 + 预注册 S1–S4 实验 | 完成（2026-12-14；S1/S2/S3 通过、S4 负面，`MODEL_ONLY`） |
| PUD-DIG | 全量可综合数字子系统 + 融合专家参考 + 主机 ABI/驱动/设备常驻权重 + oracle 向量 + 静态门禁 + 四份 HW 规格 | 设计完成（2026-12-14；`DESIGNED`，未仿真、未上机） |
| POLICY/SOAK | 热集跟踪 + E3/E4 合成实验 + 缩比 soak | 完成（2026-12-14） |
| PROD | 直接 I/O + 崩溃一致性 + 零拷贝常驻 + 存储审计 + 并发压力 | 完成（2026-12-14；见 [docs/PRODUCTION.md](docs/PRODUCTION.md)） |
| STAGE2 | 命令级 DRAM/PIM 模拟器 + 合成 MoE 负载 + MXFP4 位串行机制 + 预注册 T1–T6 + 投稿包文档 | 完成（2026-12-14；`SIMULATED`，`verdict=mechanism_supported`；见 [docs/TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md)） |
| M1 | 真实 config / 分片复核与打包 | 待服务器 |
| M2 | 真实整跑与精度对照 | 待服务器 |
| L1/L2 | FPGA 近存 / PUD 裸片（PAGE 论文式） | 门禁项 |

测试现状：**213 项 pytest 全过；六个 CI 脚本全绿**（`ci_synthetic`、`ci_mock_hf`、`ci_pud_model`、`ci_production`、`ci_rtl`、`ci_pud_sim`）。

---

## 12. CLI 与命令

### 12.1 `sdq run`（21 个参数）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--backend {synthetic,mock_hf,hf}` | `synthetic` | 后端；`hf` 需 `--accept-unverified` |
| `--config PATH` | `configs/synthetic_tiny.json` | `ModelConfig` JSON |
| `--store PATH` | `build/synth_store` | 打包后的 store 目录 |
| `--seed INT` | `1` | 合成打包种子 |
| `--arena-gib FLOAT` | `0.05` | arena 容量（按槽位取整） |
| `--arena-slots INT` | `0` | 指定槽位数（覆盖 `--arena-gib`） |
| `--oracle` | off | 所有专家常驻（精确对照） |
| `--tokens INT` | `16` | 生成 token 数 |
| `--prompt CSV` | `1,2,3` | 初始 token |
| `--verify-interval FLOAT` | `0.0` | 校验线程间隔秒；0 关闭 |
| `--kernel {auto,c,numpy,pud-model,stream,pud}` | `auto` | 计算后端/成本模型；`pud` 需真实设备 |
| `--device PATH` | — | PUD 设备节点（默认探测 `/dev/uio0`、`/dev/pud0`）；无设备明确退出 |
| `--pud-model-noise FLOAT` | `0.0` | PUD-MODEL 读噪声（相对行/向量范数） |
| `--pud-model-adc-bits INT` | `32` | PUD-MODEL ADC 位；32 关闭量化 |
| `--prefetch {off,on}` | `off` | 并行预取（只填空闲槽） |
| `--direct` | off | 请求无缓存 I/O；失败降级并记录 |
| `--model PATH` | — | HF checkpoint 目录（`--backend hf`） |
| `--trust-remote-code` | off | 允许 HF remote code |
| `--accept-unverified` | off | 启用未核验的 hf 适配器 |
| `--dump-logits PATH` | — | 保存 logits `.npy` |
| `--json PATH` | — | 运行结果 JSON |

### 12.2 `sdq pack`（7 个参数）

`--backend {synthetic,hf}`、`--config`、`--out`（必填）、`--seed`、`--model`、`--shards`、`--allow-missing-resident`。

### 12.3 常用命令

```bash
# 编译 C 内核
bash scripts/build_kernels.sh

# 六个 CI 门槛
bash scripts/ci_synthetic.sh
bash scripts/ci_mock_hf.sh
bash scripts/ci_pud_model.sh
bash scripts/ci_production.sh
bash scripts/ci_rtl.sh            # 静态 RTL（elaboration/综合，非仿真）
bash scripts/ci_pud_sim.sh        # Stage 2 SIMULATED：哈希 + 测试 + 微轨迹冒烟

# PUD 设备（无设备时明确退出，无软件回退）
.venv/bin/python -m sdq.cli run --kernel pud --device /dev/uio0

# 全量测试
.venv/bin/python -m pytest -q tests/

# 打包 + 离线审计
.venv/bin/python -m sdq.pack --backend synthetic --config configs/synthetic_tiny.json \
  --seed 1 --out build/synth_store
.venv/bin/python scripts/verify_store.py --store build/synth_store --sha all

# 分页运行 / oracle 对照 / 直接 I/O
.venv/bin/python -m sdq.cli run --backend synthetic --config configs/synthetic_tiny.json \
  --store build/synth_store --arena-slots 8 --kernel c --tokens 8 --direct \
  --json build/direct.json
.venv/bin/python -m sdq.cli run --backend synthetic --config configs/synthetic_tiny.json \
  --store build/synth_store --oracle --kernel c --tokens 8 --json build/oracle.json

# E3/E4 与 soak
.venv/bin/python scripts/experiments_synthetic.py
.venv/bin/python scripts/soak.py --seconds 60

# PUD-MODEL 成本运行（模型输出，非硅、非厂商数据）
.venv/bin/python -m sdq.cli run --backend synthetic --config configs/synthetic_tiny.json \
  --store build/pud_model_store --arena-slots 16 --kernel pud-model --tokens 4 \
  --json build/pud_model_run.json

# E12 模型级超越实验（S1–S4；MODEL_ONLY，基线由本仓构造）
.venv/bin/python scripts/experiments_surpass.py \
  --config configs/v4flash.json --hw configs/pud_hw.json \
  --link-gbps 1.6,3.2,6.4,12.8 --units 4 --seed 0 --out build/surpass.json

# E13 Stage 2 仿真实验（T1–T6；SIMULATED，预注册哈希先校验）
.venv/bin/python scripts/freeze_prereg.py --check
.venv/bin/python scripts/experiments_stage2.py \
  --config configs/v4flash.json --dram configs/pud_dram.json \
  --units 4 --seeds 64 --batch 1,8,64 --system-batch 8 --out build/stage2.json

# mock HF 夹具（可选）
PYTHONPATH="$PWD" .venv/bin/python scripts/make_mock_hf.py \
  --config configs/mock_hf.json --out build/mock_hf --seed 11 --shards 3
```

---

## 13. 文档索引

- [docs/PUD_SPEC.md](docs/PUD_SPEC.md)：PUD-MODEL 模型 + PUD 数字子系统接口/时序/能耗契约；裸片模拟 MAC 为黑盒。
- [docs/PAGE_PAPER_DECONSTRUCTION.md](docs/PAGE_PAPER_DECONSTRUCTION.md)：外部 PAGE 论文解构、可/不可同平面复现清单、新颖性矩阵与枢轴规则。
- [docs/PUD_SURPASS_PROGRAM.md](docs/PUD_SURPASS_PROGRAM.md)：预注册 S1–S4、基线定义、公平性协议、bandwidth/break-even 结果与负面调度结果。
- [docs/STAGE2_PREREG.md](docs/STAGE2_PREREG.md)：Stage 2 预注册（T1–T6 阈值、种子表、等精度协议；冻结哈希，不可编辑）。
- [docs/PUD_SIM.md](docs/PUD_SIM.md)：命令级 DDR4/PIM 模拟器状态机、时序/能量方程、刷新/ECC、确定性、限制（`SIMULATED`）。
- [docs/CALIBRATION.md](docs/CALIBRATION.md)：T1 JEDEC 微基准与 T2 能量向量；外部 Ramulator2 校准缺失的如实记录。
- [docs/TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md)：T1–T6 结果、阈值、敏感性、负面项与全部披露（`SIMULATED`）。
- [docs/PAPER_OUTLINE.md](docs/PAPER_OUTLINE.md)：主张—证据矩阵、图表清单、限制与投稿门禁清单。
- [docs/RELATED_WORK_AUDIT.md](docs/RELATED_WORK_AUDIT.md)：新颖性全文审计（门禁未闭合，禁止“首次/唯一”表述）。
- [docs/PRODUCTION.md](docs/PRODUCTION.md)：生产 I/O、完整性、崩溃一致性、零拷贝常驻、并发与部署步骤。
- [docs/HW_MATRIX.md](docs/HW_MATRIX.md)：四层硬件/环境/状态总表与六类状态标签。
- [docs/HW_FPGA.md](docs/HW_FPGA.md)：L1 FPGA 近存精确规格、候选板卡、bring-up 与 E10 判据。
- [docs/HW_PIM.md](docs/HW_PIM.md)：L2 DRAM-PIM 硅规格、模拟边界、装载 vs 逐 token 流量、数值验收。
- [docs/HW_SERVER.md](docs/HW_SERVER.md)：M1/M2 服务器配置、打包/运行/审计命令与验收。
- [docs/WHITEPAPER.md](docs/WHITEPAPER.md)：系统白皮书——问题、架构、六类证据、S1–S4/T1–T6、限制与门禁。
- [docs/ROADMAP.md](docs/ROADMAP.md)：实施路线图——已完成里程碑、M1/M2、相关工作审计、FPGA/硅门禁与验收。
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)：实施部署详细说明书——环境、构建、打包、审计、运行、Stage 2 复现与故障排查。
- [docs/ADMIN_GUIDE.md](docs/ADMIN_GUIDE.md)：管理员操作说明书——SOP、健康指标、完整性事故响应、迁移、升级回滚与审计留痕。
- 本文 §2/§4/§5 为需求、假设、实验的唯一真源；docs 只放展开说明，不复制需求表。

---

## 14. 持续更新规则

1. 任何新实验、门禁解除、数字复核，必须同步更新**三张表**：§2（A–Q）、§4（H1–H5、S1–S4、T1–T6）、§5（E1–E13），以及 §0 状态标签与 [docs/HW_MATRIX.md](docs/HW_MATRIX.md)。
2. 未实际运行的结果不得标 `已实现`；真实模型结论必须等 M1/M2，模型/外推数字必须保留对应标签。
3. 新文件/脚本/测试必须进入 §7 仓库树与反向索引；新 CLI 参数必须进入 §12。
4. 本文与 `docs/` 冲突时，以本文需求/状态为准，并修正 docs 的展开说明。
5. 任何“外部控制器可在 DRAM 行缓冲内计算 / PAGE 论文式方案个人可造 / 24h 已实测”的表述均视为错误，必须删除。
6. 模型级超越结论必须引用 §4.1 的 S1–S4 与 `MODEL_ONLY` 标签；S1+S2+S3 未全过时 `verdict` 必须是 `negative`，不得改阈值或挑带宽。S4 为事实记录，不构成超越声明。
7. Stage 2 结论必须引用 §4.2 的 T1–T6 与 `SIMULATED` 标签；`docs/STAGE2_PREREG.md` 已按 SHA256 冻结，**禁止编辑**其阈值/种子/协议，必要时只能新建 v2 并显式重哈希。T3 失败时 `verdict` 必须是 `mechanism_negative`，不得为过阈值改种子或放松等精度窗口；仿真结果不得写成硬件实测。
