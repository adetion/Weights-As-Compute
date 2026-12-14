# 实施部署详细说明书（DEPLOYMENT）

> 版本：2026-12-14。读者：负责在本机或服务器上安装、打包、运行与
> 复现的工程师。所有命令均在仓库根目录执行；默认使用 `.venv`。
>
> 需求与状态的唯一真源是根 [README.md](../README.md)；本文件只提供
> **可直接执行的部署步骤**。任何未附运行 JSON 的数字都不得标为实测。
> 硬件门禁（FPGA/硅）不在本说明书的可执行范围内。

---

## 0. 快速开始（本机合成路径，约 1 分钟）

```bash
cd /path/to/adetion
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash scripts/build_kernels.sh
.venv/bin/python -m pytest -q tests/
bash scripts/ci_synthetic.sh
```

预期：测试全过；`ci_synthetic.sh` 打印
`CI OK: pager logits match oracle`。产物在 `build/paged.json`、
`build/oracle.json`、`build/paged_numpy.json`。

> 说明：`.venv/` 与 `build/` 不纳入版本控制。Python 目标版本 3.8，
> 依赖固定为 `numpy==1.24.4`、`pytest==7.4.4`。

---

## 1. 主机前置条件

### 1.1 本机 / 合成路径

| 项 | 要求 |
|---|---|
| OS | macOS（Darwin）或 Linux |
| CPU | x86_64 或 arm64；建议 ≥4 核 |
| RAM | ≥8 GiB（合成 tiny）；真实模型见 §5 |
| 磁盘 | ≥2 GiB 空闲（合成 + 构建产物） |
| Python | 3.8+；创建独立 venv |
| C 编译器 | `cc` / `clang` / `gcc`（编译 C 内核） |
| 可选 | `yosys`（`yowasp-yosys` 亦可）或 `verilator`，仅静态 RTL 检查 |
| 可选 | `iverilog`，仅当存在时才运行 RTL testbench |

### 1.2 真实模型服务器（M1/M2）

| 项 | 最低 | 推荐 |
|---|---|---|
| CPU | 32 物理核 | 64 核 |
| RAM | 192 GiB | 256 GiB |
| NVMe | PCIe4 ×4，≥1 TB | PCIe4/5，≥2 TB |
| 可用磁盘 | ≈160 GiB | 300 GiB |
| OS | Ubuntu 22.04 LTS | 同左 |
| Python | 3.8+ | 3.10–3.11 |
| 编译 | `gcc` ≥11 | 同左 |
| GPU（可选） | 无 | ≥24 GB，仅 `--backend hf` 前向 |

真实模型全量口径：路由专家约 137.06 GiB，非专家常驻约 7.27 GiB，
合计约 145.5 GiB。详细规格见 [HW_SERVER.md](HW_SERVER.md)。

---

## 2. 安装与构建

### 2.1 创建环境

```bash
cd /path/to/adetion
python3 -m venv .venv
.venv/bin/python -V
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

若服务器需要真实 HF 路径，额外安装与 checkpoint 匹配的
`torch`/`transformers`，并**把版本记录进运行 JSON**；本仓不锁定这两个
可选依赖。

### 2.2 编译 C 内核

```bash
bash scripts/build_kernels.sh
```

产物：macOS 为 `csrc/libsdq.dylib`，Linux 为 `csrc/libsdq.so`。
脚本使用 `CC=${CC:-cc}`、`-O3 -shared`；可通过环境变量覆盖编译器：

```bash
CC=gcc bash scripts/build_kernels.sh
```

未编译时 `--kernel auto` 会回退到 numpy；`--kernel c` 则要求内核可用。

### 2.3 静态 RTL 检查（可选）

```bash
bash scripts/lint_rtl.sh
```

仅做 elaboration/综合，**不是功能仿真**。本机无 `yosys`/`verilator`
时该步骤不可用，不影响软件测试。

---

## 3. 部署验证

### 3.1 全量测试

```bash
.venv/bin/python -m pytest -q tests/
```

预期：213 项全过。若 C 内核夹具编译失败，相关测试会跳过并在输出中
说明；请先完成 §2.2。

### 3.2 六个 CI 门槛

```bash
bash scripts/ci_synthetic.sh
bash scripts/ci_mock_hf.sh
bash scripts/ci_pud_model.sh
bash scripts/ci_production.sh
bash scripts/ci_rtl.sh
bash scripts/ci_pud_sim.sh
```

| CI | 覆盖 | 备注 |
|---|---|---|
| `ci_synthetic.sh` | 合成分页 vs oracle、C vs numpy、预取 | 逐位对照 |
| `ci_mock_hf.sh` | safetensors → pack → C 内核分页 | mock-real 全链路 |
| `ci_pud_model.sh` | PUD-MODEL 测试 + 成本运行 + 超越实验 | 可选 RTL testbench |
| `ci_production.sh` | 生产测试 + 存储审计 + 直接 I/O | 真实 syscall/文件 |
| `ci_rtl.sh` | 协议/向量 + 静态 RTL | 非功能仿真 |
| `ci_pud_sim.sh` | 预注册哈希 + 72 项 Stage 2 测试 + 微轨迹冒烟 | **完整 64-seed 不在快速 CI** |

`ci_rtl.sh` 在缺少综合工具时可能只完成协议/向量部分；这是环境限制，
不是产品失败。任何跳过都应在部署记录中注明。

---

## 4. 合成与 mock-real 部署

### 4.1 合成 store

```bash
rm -rf build/synth_store
.venv/bin/python -m sdq.pack --backend synthetic \
  --config configs/synthetic_tiny.json --seed 1 --out build/synth_store

.venv/bin/python scripts/verify_store.py --store build/synth_store --sha all
```

`verify_store.py` 成功时打印 `STORE OK...` 并返回 0；失败返回非零。
生产环境建议 `--sha all`；快速检查可用默认 `--sha sample`（抽样
16 个）。

### 4.2 分页运行与 oracle 对照

```bash
# 分页（C 内核，8 槽）
.venv/bin/python -m sdq.cli run --backend synthetic \
  --config configs/synthetic_tiny.json --store build/synth_store \
  --arena-slots 8 --kernel c --tokens 8 \
  --dump-logits build/paged.npy --json build/paged.json

# 全常驻 oracle
.venv/bin/python -m sdq.cli run --backend synthetic \
  --config configs/synthetic_tiny.json --store build/synth_store \
  --oracle --kernel c --tokens 8 \
  --dump-logits build/oracle.npy --json build/oracle.json

# 逐位对照
.venv/bin/python scripts/check_parity.py build/paged.npy build/oracle.npy
```

预期：`check_parity.py` 返回 0；合成路径 `max_abs_diff = 0`。

### 4.3 直接 I/O 与预取

```bash
.venv/bin/python -m sdq.cli run --backend synthetic \
  --config configs/synthetic_tiny.json --store build/synth_store \
  --arena-slots 8 --kernel c --tokens 8 --direct \
  --json build/direct.json

.venv/bin/python -m sdq.cli run --backend synthetic \
  --config configs/synthetic_tiny.json --store build/synth_store \
  --arena-slots 16 --kernel c --prefetch on --tokens 8 \
  --json build/prefetch.json
```

检查 `build/direct.json` 的 `io.mode` 与 `io.fallbacks`：

| 平台 | 期望 `io.mode` | 机制 |
|---|---|---|
| Linux | `o_direct` | 页对齐 mmap + `libc.pread` |
| macOS | `nocache` | `fcntl(F_NOCACHE=48)` + `pread` |
| 不支持/文件系统拒绝 | `buffered` | 打开时探测并记录降级 |

`io.fallbacks` 非空不是错误，但**引用吞吐前必须说明实际模式**。

### 4.4 实验与 soak

```bash
.venv/bin/python scripts/experiments_synthetic.py \
  --config configs/synthetic_tiny.json --store build/exp_store \
  --tokens 8 --slots "1,2,4,8,16,32,64" --seed 1 \
  --json build/experiments.json

.venv/bin/python scripts/soak.py \
  --config configs/synthetic_tiny.json --store build/soak_store \
  --arena-slots 16 --seconds 60 --verify-interval 5.0 \
  --kernel numpy --tokens-cycle "1,2,3,4" --seed 1 \
  --json build/soak.json
```

`soak.py` 是**缩比**运行；24h 稳定性未实测，不能据此宣称长时稳定。

### 4.5 mock-real 全链路

```bash
PYTHONPATH="$PWD" .venv/bin/python scripts/make_mock_hf.py \
  --config configs/mock_hf.json --out build/mock_hf --seed 11 --shards 3

.venv/bin/python -m sdq.pack --backend hf --config configs/mock_hf.json \
  --model build/mock_hf --out build/mock_store

.venv/bin/python scripts/verify_store.py --store build/mock_store --sha all

.venv/bin/python -m sdq.cli run --backend mock_hf \
  --config configs/mock_hf.json --store build/mock_store \
  --arena-slots 4 --kernel c --tokens 8 \
  --dump-logits build/mock_paged.npy --json build/mock_paged.json

.venv/bin/python -m sdq.cli run --backend mock_hf \
  --config configs/mock_hf.json --store build/mock_store \
  --oracle --kernel c --tokens 8 \
  --dump-logits build/mock_oracle.npy --json build/mock_oracle.json

.venv/bin/python scripts/check_parity.py \
  build/mock_paged.npy build/mock_oracle.npy
```

---

## 5. 真实模型 M1 — 字段复核与分片打包

### 5.1 前置检查

- 已获得真实 V4-Flash checkpoint 与官方 `config.json`。
- 服务器满足 §1.2；至少在盘上留出分片 + store + 审计缓冲。
- 先读 [HW_SERVER.md](HW_SERVER.md) 的字段清单。

### 5.2 逐字段复核

对照官方 `config.json` 与 `configs/v4flash.json`，至少确认：

1. 43 层、256 路由专家、top-6 + 1 共享、首 3 层 hash 路由。
2. `hidden_size`、`moe_intermediate_size`、w1/w3/w2 形状。
3. **两套 E8M0 语义分别核对**：
   - MXFP4 专家：每 32 元素一个 scale，`ldexp(byte)`；
   - FP8 非专家：128×128 block scale，`2**(byte-127)`。
4. 张量命名/别名、shared expert、attn/ffn 前缀。
5. YaRN/compress_ratios：未确认即标 `UNVERIFIED`，不得写入已验证
   结论。

不符即停止；本地 `config.json` 是唯一真源，禁止“猜字段”继续。

### 5.3 打包 1–2 个分片

`--shards` 接收的是**分片索引**（排序后的 `*.safetensors` 下标），
不是数量：

```bash
.venv/bin/python -m sdq.pack --backend hf \
  --config configs/v4flash.json \
  --model /path/to/v4flash-checkpoint \
  --shards 0 1 \
  --out build/v4flash_m1

.venv/bin/python scripts/verify_store.py \
  --store build/v4flash_m1 --sha sample
```

默认 `require_resident=True`：若 resident 张量缺失，打包失败。只有做
**编解码/命名局部检查**、不打算完整运行时，才使用：

```bash
.venv/bin/python -m sdq.pack --backend hf \
  --config configs/v4flash.json \
  --model /path/to/v4flash-checkpoint \
  --shards 0 1 --allow-missing-resident \
  --out build/v4flash_partial
```

注意：本仓没有 `--require-resident` 参数；“要求完整 resident”是默认
行为。

### 5.4 M1 验收

- `verify_store.py` 返回 0。
- manifest 张量数与官方一致。
- MXFP4/FP8 抽样反量化误差/余弦符合预期。
- 记录边专家 blob 尺寸、常驻集尺寸、命名差异与未映射张量数。

---

## 6. 真实模型 M2 — 全量打包与精度对照

### 6.1 全量打包

```bash
.venv/bin/python -m sdq.pack --backend hf \
  --config configs/v4flash.json \
  --model /path/to/v4flash-checkpoint \
  --out build/v4flash_full
```

需要约 145.5 GiB store 与额外临时空间；建议 ≥160 GiB 可用盘。
默认要求完整 resident；不要加不存在的 `--require-resident`。

### 6.2 全量审计

```bash
.venv/bin/python scripts/verify_store.py \
  --store build/v4flash_full --sha all --json build/v4flash_audit.json
```

必须返回 0 才能进入运行阶段。

### 6.3 分页与 oracle 运行

```bash
# 分页：143 槽 ≈ 1.79 GiB arena
.venv/bin/python -m sdq.cli run --backend hf \
  --config configs/v4flash.json --model /path/to/v4flash-checkpoint \
  --store build/v4flash_full --arena-slots 143 --kernel c \
  --tokens 8 --accept-unverified --direct \
  --dump-logits build/m2_paged.npy --json build/m2_run.json

# 全常驻 oracle
.venv/bin/python -m sdq.cli run --backend hf \
  --config configs/v4flash.json --model /path/to/v4flash-checkpoint \
  --store build/v4flash_full --oracle --kernel c \
  --tokens 8 --accept-unverified \
  --dump-logits build/m2_oracle.npy --json build/m2_oracle.json

.venv/bin/python scripts/check_parity.py \
  build/m2_paged.npy build/m2_oracle.npy
```

`--backend hf` 必须带 `--accept-unverified`；该适配器在官方
router/hash/layer 语义确认前标记 `UNVERIFIED`。

### 6.4 验收阈值

| 假设 | 阈值 | 数据来源 |
|---|---|---|
| H1 | 逐位相等；否则 `max_abs_diff ≤ 1e-5` | 两个运行 JSON + `check_parity.py` |
| H2 | bytes/token ≤ 258 × 12.75 MiB × 1.10 ≈ 3.53 GiB | 运行 JSON `io` |
| H4 | peak RSS ≤ 常驻集 + arena + 15% | 运行 JSON |
| H5 | Pearson corr ≥ 0.99；贪心 top-1 ≥ 7/8 | 与 Reference-R 对照 |

未达标时保留 JSON 与 logits，定位问题；**不得放宽阈值**。

---

## 7. Stage 2 仿真复现（T1–T6）

### 7.1 预注册校验

```bash
.venv/bin/python scripts/freeze_prereg.py --check
```

哈希必须匹配
`7826197932494e016d770feddd2c62ac9a6dbaddf3ac4e3422b05c955d45dc4e`。
不匹配时脚本拒绝实验；**禁止编辑冻结文件**。

### 7.2 完整实验

```bash
.venv/bin/python scripts/experiments_stage2.py \
  --config configs/v4flash.json \
  --dram configs/pud_dram.json \
  --units 4 --seeds 64 --batch 1,8,64 --system-batch 8 \
  --out build/stage2.json
```

输出 schema `pud_stage2/v1`。关键预期（64 seeds）：

| 项 | 预期 |
|---|---|
| T1 | 12/12 JEDEC 微基准精确；外部 Ramulator2 缺失 |
| T2 | 8/8 能量向量 ≤1e-9；break-even 0.0260 pJ/element-bit |
| T3 | SA 周期比 1.3333；能量比 1.2244 |
| T4 | 64/64 seeds 周期比 ≥1.10 |
| T5 | refresh+ECC makespan 比 1.1789 |
| T6 | batch-1 `null`（1.000）；batch-8 `win`（1.1429） |
| verdict | `mechanism_supported` |

同时检查披露项：全 64 seeds 的 ADC 回退标记；系统级 makespan
1.2478；`e_sa` 敏感性；ECC 一阶模型。

### 7.3 确定性复核

```bash
.venv/bin/python scripts/experiments_stage2.py \
  --config configs/v4flash.json --dram configs/pud_dram.json \
  --units 4 --seeds 1 --batch 1,8 --system-batch 8 \
  --out /tmp/stage2_a.json
.venv/bin/python scripts/experiments_stage2.py \
  --config configs/v4flash.json --dram configs/pud_dram.json \
  --units 4 --seeds 1 --batch 1,8 --system-batch 8 \
  --out /tmp/stage2_b.json
cmp /tmp/stage2_a.json /tmp/stage2_b.json && echo DETERMINISTIC_OK
```

注意：1-seed 运行不满足 T3 的“≥64 seeds”判定规则，只用于验证
确定性；不要把它的 verdict 当作实验结论。

---

## 8. PUD 设备路径（可选）

```bash
.venv/bin/python -m sdq.cli run --kernel pud --device /dev/uio0 \
  --store build/store --config configs/v4flash.json --tokens 1
```

- 无设备时抛 `DeviceNotPresent` 并明确退出；**没有软件回退**。
- 设备 counters 应与 `docs/pud_vectors.json` 对齐。
- 本机无 FPGA/硅，该路径为 `DESIGNED` 门禁，不是可执行的本地步骤。

---

## 9. 输出与工件

### 9.1 Store 布局

```
store/
├── manifest.json      # schema、专家表、resident 表、尺寸/偏移/哈希
├── experts.bin        # 固定 slot_bytes 的专家 blob
└── resident.bin       # 非专家常驻张量
```

manifest 最后写入；临时文件 `manifest.json.tmp.<pid>` 在崩溃时可忽略。

### 9.2 运行 JSON 常见字段

| 字段 | 含义 |
|---|---|
| `io.mode` | `o_direct` / `nocache` / `buffered` |
| `io.fallbacks` | 降级原因列表；空表示未降级 |
| `io.bytes_read` | pager 请求的 payload 字节（H2 用） |
| `io.device_bytes_read` | 实际传输字节（直接 I/O 含窗口填充） |
| `tok/s`、peak RSS | 本机性能与内存测量 |
| pager/verifier 统计 | 命中、驱逐、校验次数、重载次数 |

不同运行可能包含更多字段；以实际 JSON 为准。

### 9.3 重要工件

| 路径 | 内容 |
|---|---|
| `build/stage2.json` | T1–T6 结果（`pud_stage2/v1`） |
| `build/surpass.json` | S1–S4 模型级结果（`MODEL_ONLY`） |
| `build/soak.json` | 缩比 soak 统计 |
| `build/*_audit.json` | 存储审计结果 |
| `build/*.npy` | logits，用于 parity |

---

## 10. 运维参数选择

| 参数 | 建议 | 说明 |
|---|---|---|
| `--arena-slots` | 合成 8–16；真实 143 | 真实 143 槽 ≈1.79 GiB |
| `--kernel` | 生产 `c`；对照 `numpy`；模型 `pud-model` | `auto` 在无 C 内核时回退 |
| `--direct` | Linux 生产开启 | 失败会降级并记录；必须报告实际模式 |
| `--prefetch on` | 有复用/可预测访问时 | 只填空闲槽，不驱逐 |
| `--verify-interval` | 生产 60–300 s；测试 5 s | 0 关闭；校验会占 CPU/IO |
| `--tokens` | 按测试目的 | 冷启动 I/O 随 token 数摊销 |
| `--seed` | 固定并记录 | 合成打包与实验可复现 |

---

## 11. 故障排查

| 症状 | 可能原因 | 处理 |
|---|---|---|
| `unrecognized arguments: --require-resident` | 该参数不存在 | 默认即要求 resident；局部打包用 `--allow-missing-resident` |
| `--shards 2` 只打包了一个分片 | `--shards` 是索引列表 | 用 `--shards 0 1` 打包前两个分片 |
| `IntegrityError` | store 损坏/截断/拷贝不完整 | 停止运行；`verify_store.py --sha all`；重新拷贝或重打包 |
| `verify_store.py` 非零 | schema/尺寸/重叠/哈希错误 | 按错误行修复；不要跳过审计 |
| 直接 I/O 报 `EINVAL` | 设备对齐大于 4096 或文件系统拒绝 | 改用 buffered 重跑；不要中途混用语义 |
| `io.mode=buffered` | tmpfs/文件系统/打开探测失败 | 查看 `io.fallbacks`；在结果中注明 |
| `DeviceNotPresent` | 无 PUD 设备 | 属预期；不要在无设备时用 `--kernel pud` |
| `--backend hf` 拒绝运行 | 未加 `--accept-unverified` | 确认适配器语义后再加；仍标 UNVERIFIED |
| 预注册哈希不匹配 | 冻结文件被编辑/版本不符 | 恢复冻结文件；或新建 v2 并重哈希，禁止改 v1 |
| `ci_rtl.sh` 跳过部分步骤 | 无 verilator/yosys | 安装工具或记录环境限制；静态检查不等于仿真 |
| T1 外部校准缺失 | 无 Ramulator2 | 如实记录；T1 仍由 12 个手推基准判定 |
| 测试因 numpy 版本失败 | 环境未按锁安装 | 重装 `requirements.txt`；不要升级 numpy |
| 打包中途磁盘满 | store 过大/临时空间不足 | 旧 manifest 仍权威；清理 tmp，扩容后重跑 |
| SSD 拷贝后运行报短读 | 文件截断 | 重新拷贝；`verify_store.py` 全量审计 |

---

## 12. 安全与权限

- 本系统是**本地文件处理工具**，不启动网络服务、不监听端口。
- checkpoint 与 store 可能受许可约束；按模型许可使用，不对外分发。
- `--trust-remote-code` 会执行 checkpoint 附带代码；只在审查后、隔离
  环境中使用。
- 仓库不包含密钥；不要把 token、云端凭据写入配置或运行 JSON。
- store 目录建议仅运行用户可读写；审计与哈希结果单独保留。
- 不要把 `.venv/`、`build/`、真实 checkpoint 或含许可的权重提交到
  版本库。

---

## 13. 回滚与清理

```bash
# 清理单个合成产物（确认不再需要）
rm -rf build/synth_store build/synth_store_tmp

# 回滚依赖环境：删除并重建 venv
rm -rf .venv
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash scripts/build_kernels.sh
```

- 打包失败时不要删除旧 store；manifest-last 保证旧 manifest 仍可用。
- Stage 2 结果回滚只能“保留旧 JSON + 新建 v2 实验”，不能编辑冻结
  预注册或覆盖历史结果。

---

## 14. 部署验收清单

- [ ] `python -V` 与依赖版本符合 `requirements.txt`。
- [ ] `bash scripts/build_kernels.sh` 成功；`--kernel c` 可用。
- [ ] `pytest -q tests/` 213 项全过。
- [ ] 六个 CI 全绿（环境缺失导致的跳过已记录）。
- [ ] 合成 paged vs oracle `max_abs_diff = 0`。
- [ ] `verify_store.py --sha all` 返回 0。
- [ ] 直接 I/O 的 `io.mode` 与 `io.fallbacks` 已记录。
- [ ] M1（若执行）：字段复核、1–2 分片、抽样审计通过。
- [ ] M2（若执行）：全量审计、H1/H2/H4/H5 记录完整。
- [ ] Stage 2：预注册哈希匹配、`build/stage2.json` 可复现、
      `verdict` 与披露项一致。
- [ ] 所有未运行项（M1/M2、FPGA、硅、24h）仍明确标为门禁/外推。
