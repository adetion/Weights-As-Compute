# L1 FPGA 近存硬件规格（HW_FPGA）

本文件给出把 `rtl/pud_top.sv` 数字子系统接到一块**内存侧直连** FPGA 上的精确硬件与环境规格，供上板 bring-up。本机无板卡、无 JTAG、无仪器，故所有内容为 `DESIGNED` / 待上板，**不是实测**。

---

## 1. 「近存」的严格定义（先澄清）

- **计入 L1 近存**：权重驻留在**与计算单元直连的存储侧**，例如 FPGA 封装内/旁挂 HBM、DIMM 侧 DDR、内存侧加速卡。数据从该存储到计算单元不经过主机 PCIe。
- **不计入 L1 近存**：任何「PCIe 插在主机上、权重在主存 DDR、经 PCIe 读入 FPGA」的形态。这属**主机侧流式**，与现有 `--kernel stream`/主机 GEMV 同类，不能标为近存。
- **结论**：bring-up 必须让权重 tile 驻留在 FPGA 直连存储（HBM/DDR-DIMM 侧），命令只带激活入、结果出；否则测得的不是近存命题。

---

## 2. 候选板卡与选择理由

下表的容量/带宽为公开数据表口径的**近似值**，上板前以厂商最新数据表与工具链支持矩阵为准；不得把近似值当作验收数字。

| 板卡 | 直连存储 | 主机接口 | 选它的理由 | 注意 |
|---|---|---|---|---|
| AMD Alveo U55C | 16 GB HBM2（封装内），约 460 GB/s 级 | PCIe Gen4 ×16 | HBM 就在封装内，权重可完全驻留，最贴近 L1 近存语义 | 需 XRT + Vivado 2022.2+；HBM 由 FPGA 自身控制器管理，**不是** DRAM 裸片内计算 |
| AMD Alveo U250 | 64 GB DDR4（4×16 GB），约 77 GB/s 级 | PCIe Gen3 ×16 | 容量大，适合多专家常驻/批量扫描 | DDR4 在板上、经 FPGA 内存控制器；PCIe 段不承载权重 |
| Intel Agilex 7（I-series，带 HBM2e 的器件） | HBM2e（器件相关） | PCIe Gen5（器件相关） | 更高带宽、内存侧 | Quartus Prime Pro 版本严格受限，需核对器件-工具支持 |

**推荐**：优先 U55C（封装内 HBM，最贴合「权重不离开近存」）；容量不足时用 U250 做多专家驻留实验，但必须在文档里注明其为板上 DDR4 而非 HBM。

---

## 3. 最小硬件系统配置

| 项 | 规格 |
|---|---|
| 加速卡 | 上表其一；散热套件；足够供电（按厂商功耗上限选 PSU/辅助供电） |
| 主机 | x86_64，≥16 核，≥64 GiB RAM，PCIe 插槽满足卡带宽（Gen3/Gen4 ×16） |
| 主机盘 | NVMe SSD ≥512 GiB（放权重源、bitstream、xclbin、日志） |
| JTAG | Xilinx USB Cable / Platform Cable USB II（或 openFPGALoader 支持线缆）；Quartus 用 USB-Blaster |
| 功率测量 | 板载 rails 读数（XRT `xbutil examine --report electrical`）+ 外部分流电阻 + INA219/PAC1931 + 示波器（≥100 MHz，测瞬态） |
| 温度/风道 | 温度传感器读数 + 可调风扇，记录进风温度与风量 |
| 网络 | 访问 checkpoint 与上传 bitstream/xclbin（内网即可） |

---

## 4. 软件环境（精确版本）

| 层 | 选择 | 说明 |
|---|---|---|
| OS | Ubuntu 20.04 LTS 或 22.04 LTS，内核 5.15 | XRT 官方支持矩阵为准 |
| AMD 工具链 | Vivado 2022.2+（与 U55C 支持矩阵一致）；Vitis | 生成 bitstream / xclbin / `.hwdef` |
| 运行时 | XRT 2.17/2.18（与 Vivado 版本匹配）；`cmake` ≥3.22；`gcc` 11 | 加载 xclbin、管理 HBM |
| Intel 工具链 | Quartus Prime Pro（支持所选 Agilex 7 器件的版本） | 生成 `.sof`/`.rbf` |
| 开源静态流 | `yosys` / `verilator`（仅 lint/综合） | 已在 `scripts/lint_rtl.sh` 封装；**不做功能仿真作为验证** |
| Python | 3.8+；`numpy==1.24.4`、`pytest==7.4.4` | 主机侧驱动/向量比对与仓库一致 |

---

## 5. 数字子系统接口映射

`rtl/pud_top.sv` 对外的数据面端口由内存侧 harness 承接：

| pud_top 端口 | 方向 | 接到 | 语义 |
|---|---|---|---|
| `s_axi_aw/w/b/ar/r*` | 主↔从 | 主机 AXI4-Lite 桥（BAR） | CSR 命令窗，48 字节命令字段 |
| `act_req` / `act_addr_flat` | 出 | HBM/DDR 读 DMA 或 AXI4-Stream 读主机 | 每 MAC step 一拍激活 |
| `act_valid` / `act_data_flat` | 入 | 同上 | `MAC_LANES×ACT_W` = 64×16 bit = 128 B/拍 |
| `mac_req` / `mac_row_sel` / `mac_step_sel` / `mac_act` | 出 | 内存侧 MAC harness | 若仅为数字近似，必须标注「非裸片感知放大器 MAC」 |
| `mac_result*` | 入 | 同上 | 32 bit ADC/部分和字 + row/step tag |
| `res_valid` / `res_data_flat` / `res_addr_flat` | 出 | 写 DMA 到 HBM/DDR | 每行结果，`RES_W`=32 bit |
| `irq` | 出 | 主机中断 | 完成/错误 |
| `refresh_req` | 出 | DRAM 刷新协调层 | 定时刷新钩子，需内存集成层实际插入暂停 |

参数取自 `configs/pud_hw.json`，`rtl/pud_pkg.sv` 与之由 `tests/test_pud_params.py` 强制一致。

---

## 6. 时序与「已知不一致」（必须诚实标注）

- `configs/pud_hw.json` 有两组数：`cycle_timing`（数字控制器抽象时隙：`t_rcd=4, t_mac=1, t_rp=4`，用于 `docs/pud_vectors.json` 的周期 oracle）与 `physical`（`t_rcd_ns=45, t_mac_ns=1, t_rp_ns=45, clock_ghz=1.6`）。
- **这两组尚未按真实 DRAM 时序对齐**：1.6 GHz 下 45 ns 需约 72 个时隙，而 oracle 用 4 个时隙。oracle 的周期数是**控制器时隙模型**的可证伪基准，不是硅上纳秒数。
- 上板前必须做一次「时序reconciliation」：选定 DRAM 时钟与真实 `tRCD/tRP/tMAC`，重算时隙，**重新生成** `docs/pud_vectors.json` 并同步 `tests/test_pud_vectors.py` 的已知参考值（当前 12 / 640），或明确声明 FPGA harness 使用抽象时隙计数器。绝不把 12/640 冒充真实纳秒时序。

---

## 7. Bring-up 步骤与命令

1. **静态门禁**（本机可复现）：`bash scripts/lint_rtl.sh`，输出必须含 `static only` 语义；通过仅代表可综合。
2. **生成 bitstream/xclbin**：Vivado 工程以 `pud_top` 为顶层，绑定 AXI4-Lite 到 BAR、激活/结果 DMA 到 HBM 通道；导出 `.xclbin`。Quartus 流程同理生成 `.rbf`。
3. **加载**：`xbutil program -d <bdf> -u <xclbin>`；`xbutil examine` 确认 HBM 与时钟。
4. **设备识别**：主机运行 `sdq.pud.driver.PudDriver(device="/dev/uio0")`（或板卡 PCIe BAR 路径）；`enumerate()` 读 `MAGIC=0x50554431`、`VERSION=1`、`CAPABILITIES`（`MAC` 位仅在数字近似/裸片 MAC 存在时置位，必须如实）。
5. **向量比对（核心判据）**：对 `docs/pud_vectors.json` 每条命令，用 `PudDriver.run_gemv(...)` 下发，断言设备返回：
   - `cycles` 等于 `expected.cycles`（或按 §6 重新生成的时隙值）；
   - `mac_en` 计数等于 `expected.mac_en_cycles`；
   - `interface_bytes` 等于 `expected.interface_bytes`（主机<->设备边界字节，权重不计）；
   - `macs` 等于 `expected.macs`。
6. **数值比对**：逐元素对照 float64/mpmath 参考，容差按 `docs/HW_PIM.md` §数值验收；记录 `noise_sigma_rel`、`adc_bits` 设置。
7. **计量**：记录 `bytes/token = 258 × 53,248 B`（仅激活/结果，= 13,737,984 B ≈ 13.1 MiB/token）；权重初始装载（全量 11,008 专家 × 12.75 MiB = 137.06 GiB）单独计，**不并入逐 token 流量**。用功率探头测 `energy/token`，用计时器测 `tok/s`。
8. **热与长期**：记录进风温度、板温、风扇转速；长稳实验由 `scripts/soak.py` 语义扩展到设备侧。

---

## 8. 预注册指标与 H1–H5 对照

| 指标 | 定义 | 对照假设 | 说明 |
|---|---|---|---|
| bytes/token | 每 token 过主机<->设备边界的激活+结果字节 | H2（分页 I/O 上界） | 权重不计（常驻近存） |
| energy/token | 板卡功率 × 时间 / token | H1/H5 之外的效率指标 | 需功率探头 |
| tok/s | 端到端 token 生成率 | 对照 SDQ 参考数字（未复现，见 README §8） | 诚实报告，不外推 |
| 逐元素误差 | 设备输出 vs 参考 | H1/H5 | 容差见 HW_PIM.md |
| interface_bytes 与 cycles | 与 `docs/pud_vectors.json` 比对 | oracle | 设备计数器直读 |

---

## 9. 期望产物（上板交付）

- `pud_top` bitstream + `.xclbin`/`.rbf` + 工程脚本与版本锁文件。
- 设备向量比对日志（逐条 PASS/FAIL，写入 `.json`）。
- 功率/温度/吞吐原始记录与计算脚本。
- 明确标注：近存 MAC 是数字近似还是裸片传感器 MAC；若为近似，**不得声称权重即计算已在硅上实现**。

## 10. 未上机声明

本仓未在 FPGA 上运行过任何东西。`rtl/` 只通过静态 elaboration/综合；`sdq/pud/driver.py` 在无设备时抛 `DeviceNotPresent`。任何把上述步骤描述为「已验证」的表述都违反本仓 §0 认识论边界。
