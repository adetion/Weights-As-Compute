# 真实模型服务器规格（HW_SERVER，M1/M2）

本文件给出真实 V4-Flash checkpoint 在服务器上完成 M1（字段复核/分片打包）与 M2（全量打包 + 精度对照）的精确硬件与环境要求、命令与验收。状态 `SERVER_GATE`：本机无 checkpoint、无此内存规模，未执行。

---

## 1. 硬件配置

| 项 | 最低 | 推荐 | 说明 |
|---|---|---|---|
| CPU | 32 物理核 | 64 核 | 打包/反量化/审计并行 |
| 内存 | 192 GiB | 256 GiB | 常驻集（约 7.27 GiB）+ 全量 store 校验缓冲 + arena + 运行时 |
| NVMe | PCIe4 ×4，≥1 TB | PCIe4/5，≥2 TB | store ≈145.5 GiB + 校验/日志 |
| 磁盘余量 | ≈160 GiB 可用 | 300 GiB | 145.5 GiB store + manifest/临时 + 运行输出 |
| GPU（可选） | 无 | 单卡 ≥24 GB | 仅 `--backend hf` 前向需要；打包/分页可纯 CPU |
| 网络 | 内网 | — | 访问 checkpoint 与回调 |

内存论证：全量专家约 137.06 GiB，非专家常驻约 7.27 GiB，总计约 145.5 GiB。arena 有界（如 143 槽 × 12.75 MiB = 1.79 GiB，见 README §8 校正），但 M2 打包/校验需要额外缓冲，故 RAM 取 192–256 GiB。

---

## 2. 软件环境

| 项 | 版本 | 说明 |
|---|---|---|
| OS | Ubuntu 22.04 LTS，内核 5.15 | 支持 O_DIRECT；记录 `uname -a` |
| Python | 3.8+（推荐 3.10–3.11） | 工程依赖锁定 `numpy==1.24.4`、`pytest==7.4.4` |
| torch / transformers | **按 checkpoint 参考版本锁定并记录** | `--backend hf` 路径；不锁死版本号以免与官方权重不兼容，但必须写入结果 JSON |
| CUDA / 驱动（如用 GPU） | CUDA 12.x + 匹配驱动（如 535+） | 记录 `nvidia-smi` |
| 编译 | `gcc` ≥11、`cmake` ≥3.22 | C 内核与直接 I/O |
| 存储 | `O_DIRECT` 可用 | `--direct` 时验证 `io.mode=direct`、`fallbacks=[]` |

---

## 3. M1 — 字段复核与分片打包

### 3.1 逐字段复核

对照官方 `config.json` 与本仓 `configs/v4flash.json`，逐项确认：

- `num_hidden_layers`=43、`n_routed_experts`=256、`num_experts_per_tok`=6（+1 共享）、首 3 层 hash 路由。
- 专家中间维 `moe_intermediate_size`、隐藏维 `hidden_size`；确认 w1/w3/w2 形状（2048×4096 / 4096×2048 口径）。
- **两套 E8M0 语义**：MXFP4 专家（每 32 元素一个 E8M0 scale）与 FP8 非专家（128×128 block scale）**分别**核对；不得混用。
- 张量命名/别名映射（`mlp.experts.*`、shared expert、attn/ffn 前缀）。
- YaRN 因子 / `compress_ratios` 精确表：**UNVERIFIED**，必须以官方为准。

### 3.2 分片打包

```bash
# 打包分片索引 0、1（先小规模验证命名/反量化；--shards 是索引列表）
.venv/bin/python -m sdq.pack --backend hf --config configs/v4flash.json \
  --model /path/to/v4flash-checkpoint --shards 0 1 --out build/v4flash_m1

# 离线审计（schema/尺寸/重叠/形状/抽样 sha）
.venv/bin/python scripts/verify_store.py --store build/v4flash_m1 --sha sample
```

判据：`verify_store.py` 返回 0；manifest 张量数与官方一致；MXFP4/FP8 反量化抽样误差/余弦符合预期（E2 语义）。

---

## 4. M2 — 全量打包与精度对照

```bash
# 全量打包（需 ≥192 GiB RAM，磁盘 ≥160 GiB；默认要求完整 resident）
.venv/bin/python -m sdq.pack --backend hf --config configs/v4flash.json \
  --model /path/to/v4flash-checkpoint --out build/v4flash_full

# 全量审计
.venv/bin/python scripts/verify_store.py --store build/v4flash_full --sha all

# 分页运行 + oracle 对照（H1）
.venv/bin/python -m sdq.cli run --backend hf --config configs/v4flash.json \
  --model /path/to/v4flash-checkpoint --store build/v4flash_full \
  --arena-slots 143 --kernel c --tokens 8 --accept-unverified --json build/m2_run.json
.venv/bin/python -m sdq.cli run --backend hf --config configs/v4flash.json \
  --model /path/to/v4flash-checkpoint --store build/v4flash_full \
  --oracle --kernel c --tokens 8 --accept-unverified --json build/m2_oracle.json
```

### 4.1 验收阈值（来自 README §4）

- **H1**：分页 logits 与 oracle 逐位相等；否则 `max_abs_diff ≤ 1e-5`。
- **H2**：冷启动 `bytes/token ≤ 258 × 12.75 MiB × 1.10`。
- **H5**：对 Reference-R，Pearson corr ≥ 0.99、贪心 top-1 ≥ 7/8。
- **H4**：peak RSS ≤ 常驻集 + arena + 15%。

### 4.2 可复现记录（结果 JSON 必含）

OS/内核、CPU 型号与核数、RAM、NVMe 型号与固件、Python/torch/transformers 版本、CUDA/驱动、checkpoint 路径与 sha、命令原文、随机种子、`io` 块（direct/nocache/fallbacks/device_bytes）、`bytes/token`、`tok/s`、peak RSS。

---

## 5. 设备路径（PUD）交叉引用

真实服务器若接 FPGA/硅设备，用 `sdq.pud.driver.PudDriver` 经 CSR 下发命令，命令/向量与 `docs/pud_vectors.json` 对照。无设备时 `--kernel pud` 明确退出（`DeviceNotPresent`），绝不回退到主机模拟。协议见 [HW_FPGA.md](HW_FPGA.md) / [HW_PIM.md](HW_PIM.md)。

---

## 6. 未执行声明

本仓未在服务器上运行 M1/M2；本文为待执行规格与命令。任何未附结果 JSON 的精度/吞吐数字都不得标注为实测。
