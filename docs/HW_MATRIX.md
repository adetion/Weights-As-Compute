# 硬件/环境矩阵（HW_MATRIX）

本文件是一张总表：列出四层落地形态的硬件配置、环境、对应规格文档、状态与验证位置。状态标签全仓统一，含义见根 `README.md` §0 与下表。

| 标签 | 含义 | 是否可在本机产生 |
|---|---|---|
| `MEASURED_HOST` | 本机真实运行的软件测量（真实 syscall / 文件 / 测试） | 是 |
| `MODEL_ONLY` | 闭式算术或事件级模型输出（非硅、非厂商数据） | 是（算术） |
| `SIMULATED` | 确定性命令级模拟器在本机运行，参数与假设明示；**非硬件测量、非外部模拟器复现** | 是（仿真） |
| `DESIGNED` | 已写出、可综合、通过静态 elaboration/综合；**未做功能仿真、未上机** | 仅静态检查 |
| `SERVER_GATE` | 需要真实 checkpoint / 大内存服务器的 M1/M2 | 否 |
| `VENDOR_GATE` | 需要 DRAM 厂商改裸片外围电路 / tape-out / 板卡 | 否 |

**硬约束**：本机（macOS，无 RTL 仿真器、无 FPGA、无 PIM 硅）只做静态检查与纯软件协议/向量测试。任何仿真结果都不作为成果或验证。

---

## 1. 四层总表

| # | 形态 | 硬件配置 | 环境（OS / 工具链 / 仪器） | 规格文档 | 状态 | 在哪验证 |
|---|---|---|---|---|---|---|
| L0 | 宿主软件（本机） | Apple/Intel x86_64；RAM 由运行参数限定 arena；NVMe/APFS | macOS 10.15.6（Darwin 19.6.0）；Python 3.8.2；numpy 1.24.4；pytest 7.4.4；yowasp-yosys 0.55（仅静态） | 根 `README.md`；[PUD_SPEC.md](PUD_SPEC.md) | 软件 `MEASURED_HOST`；RTL `DESIGNED` | 六个 CI（`scripts/ci_*.sh`，本机） |
| L1 | FPGA 近存流式 GEMV | 内存侧直连的 FPGA：in-package/attached HBM 或 DIMM 侧 DDR（候选见 HW_FPGA.md） | Linux（Ubuntu 20.04/22.04 LTS）；Vivado/Quartus；JTAG；示波器/功率探头；温控风道 | [HW_FPGA.md](HW_FPGA.md) | `DESIGNED`（板卡 `VENDOR_GATE`） | FPGA 上板 bring-up，按 `docs/pud_vectors.json` 比对 |
| L2 | DRAM-PIM 硅（感知放大器 MAC） | DRAM 裸片 + 改写外围电路（三重行激活/SA 锁存/局部乘加/ADC）；PDK → MPW → tape-out | 厂商 PDK、MPW shuttle、封装、ATE、硅测工位、仪器 | [HW_PIM.md](HW_PIM.md) | `VENDOR_GATE` | 硅后测试，按 `docs/pud_vectors.json` 与数值验收 |
| L3 | 真实模型服务器（M1/M2） | CPU ≥ 32 核；RAM 192–256 GiB；NVMe PCIe4；可选 GPU | Ubuntu 22.04；Python 3.8+；锁定 torch/transformers（若走 HF 路径）；checkpoint 访问；磁盘 ≈160 GiB | [HW_SERVER.md](HW_SERVER.md) | `SERVER_GATE` | M1 字段复核；M2 全量 + Oracle-O/Reference-R |

---

## 2. 各层与仓库产物的对应

| 层 | 数字/软件产物 | 模拟/硅边界 |
|---|---|---|
| L0 | `sdq/pager/`、`sdq/forward/`、`sdq/pud/{model,sim,rtl_ref,compute,shapes,fusion,offload,mxfp4,schedule}.py`；Stage 2 仿真器 `sdq/pud/{dram,dram_energy,calib,workload,bitplane,mxfp4_mech}.py` | 无（纯主机软件；Stage 2 输出为 `SIMULATED`） |
| L1 | `rtl/pud_top.sv` 及子模块；`sdq/pud/{protocol,driver,source,device_compute}.py`；`docs/pud_vectors.json` | `pud_mac_port.sv` 端口接内存侧 harness；近存 MAC 可为数字近似，**必须标注非裸片 MAC** |
| L2 | 同 L1 的数字子系统 + ABI | `pud_mac_port.sv` 接厂商模拟外围；裸片 MAC 始终黑盒 |
| L3 | `sdq/pack.py`、`sdq/backends/hf_*`、`scripts/ci_production.sh` | 无 |

---

## 3. 状态判定规则

- 只有本机真实运行并通过的测试才记 `MEASURED_HOST`（见根 `README.md` §9）。
- 任何由参数块算出的周期/字节/能耗只记 `MODEL_ONLY`；向量文件 `docs/pud_vectors.json` 是这类算术的固化，供硬件比对。
- Stage 2 命令级时序/能量模拟器的输出记 `SIMULATED`（见 [PUD_SIM.md](PUD_SIM.md)、[TOP_VENUE_RESULTS.md](TOP_VENUE_RESULTS.md)）。它比 `MODEL_ONLY` 更细（逐命令状态机、刷新、ECC），但仍**不是**硬件测量、不是外部模拟器校准，也不得据此升级 L1/L2。
- RTL 通过 `scripts/lint_rtl.sh` 只说明**可解析、可 elaborate、可综合**，不等于功能正确；状态固定 `DESIGNED`。
- FPGA 上板比对通过后才可把 L1 从 `DESIGNED` 升级；硅后测试通过后才可升级 L2。升级必须同时更新本表、根 `README.md` §2/§5 与门禁清单。

---

## 4. 明确未验证项（本机）

1. RTL 功能行为（无仿真器；只做静态检查）。
2. FPGA 上板（无板卡、无 JTAG、无仪器）。
3. DRAM-PIM 硅（个人不可制造；需厂商改裸片外围电路）。
4. 真实模型数值（M1/M2 需 checkpoint 与服务器）。
5. 任何字节/能耗/吞吐的硬件实测数字。
6. Stage 2 的外部模拟器校准（本机无 Ramulator2；`docs/calib_ramulator.json` 不存在，如实记录）。
