# 管理员操作说明书（ADMIN_GUIDE）

> 版本：2026-12-14。读者：负责日常运行、健康检查、完整性响应、
> 升级回滚与审计留痕的系统管理员。
>
> 本系统是**本地文件处理与模拟工具**，不是常驻网络服务；没有内置
> 监控守护进程、HTTP 端点或自动扩缩容。管理动作围绕 store、运行
> JSON、CI 与预注册工件展开。需求真源仍是根
> [README.md](../README.md)；部署步骤见 [DEPLOYMENT.md](DEPLOYMENT.md)。

---

## 1. 管理员职责边界

| 职责 | 管理员可做 | 不可做 |
|---|---|---|
| 运行 | 打包、审计、分页运行、soak、Stage 2 复现 | 修改冻结预注册阈值/种子 |
| 完整性 | 全量审计、重新拷贝、重打包 | 跳过失败审计继续生产 |
| 性能 | 调整 arena/预取/校验间隔并记录 | 把缩比/仿真数字写成实测 |
| 升级 | 重建 venv、跑测试与 CI、回滚 | 原地编辑 manifest 或历史 JSON |
| 硬件 | 记录门禁状态 | 声称 FPGA/硅已运行 |

最重要的三条纪律：

1. **未运行不标记。** 没有运行 JSON 的 M1/M2、FPGA、硅、24h 结论
   一律保持门禁/外推标签。
2. **审计失败即停。** `verify_store.py` 非零、`IntegrityError`、
   校验器检出失配，都必须先隔离与修复。
3. **预注册不可编辑。** T1–T6 的阈值/种子/协议由 SHA256 冻结。

---

## 2. 日常标准操作规程（SOP）

### 2.1 运行前

- [ ] 确认仓库版本与依赖：`git rev-parse HEAD`（若有版本库）、
      `.venv/bin/python -V`、`pip show numpy pytest`。
- [ ] 确认 C 内核：`ls csrc/libsdq.*`；否则
      `bash scripts/build_kernels.sh`。
- [ ] 确认磁盘余量：合成 ≥2 GiB；真实全量 ≥160 GiB。
- [ ] 确认 store 审计通过（生产环境 `--sha all`）。
- [ ] 记录本次运行的命令、种子、arena、I/O 模式、硬件与 OS。
- [ ] Stage 2 前执行 `freeze_prereg.py --check`。

### 2.2 运行时

- 观察 `tok/s`、peak RSS、`io.mode`、`io.fallbacks`、驱逐与校验
  统计。
- 出现 `IntegrityError`、短读或审计失败，立即停止并转 §4。
- 不要在运行中修改 store 或切换 I/O 模式（同一次运行必须语义一致）。

### 2.3 运行后

- [ ] 保存运行 JSON 与 logits；不要覆盖历史工件。
- [ ] 校验 parity：`check_parity.py` 返回 0；合成应为
      `max_abs_diff = 0`。
- [ ] 检查 `io.fallbacks`，在报告中注明实际 I/O 模式。
- [ ] 若为真实模型，核对 H1/H2/H4/H5 阈值。
- [ ] 若为 Stage 2，核对 verdict、回退标记与披露项。
- [ ] 将运行摘要写入运维日志（时间、命令、结果、异常）。

---

## 3. 健康指标与判据

### 3.1 核心指标

| 指标 | 健康 | 警告 | 处置 |
|---|---|---|---|
| `verify_store.py` 退出码 | 0 | 非零 | 立即停用该 store，转 §4 |
| `IntegrityError` | 无 | 出现 | 隔离、全量审计、重拷/重打包 |
| `io.mode`（Linux + `--direct`） | `o_direct` | `buffered` | 查 `io.fallbacks`；报告实际模式 |
| `io.mode`（macOS + `--direct`） | `nocache` | `buffered` | 同上 |
| `io.fallbacks` | 空 | 非空 | 记录原因；吞吐结论须注明 |
| bytes/token（真实） | ≤3.53 GiB | 超阈值 | 检查专家数、slot 尺寸、重复载入 |
| peak RSS | ≤常驻集 + arena + 15% | 超预算 | 检查零拷贝是否生效、KV cache、并发 |
| parity `max_abs_diff` | 0（合成） | >1e-5（真实 H1） | 停止；定位路由/反量化/注意力/分页 |
| 校验器检出/重载 | 0 | ≥1 | 视为完整性事件，转 §4 |
| pin 泄漏/重复槽 | 0 | 非零 | 停止并发任务；检查租约释放 |
| 可用磁盘 | ≥20% | <10% | 清理临时文件或扩容；不要删唯一 store |
| CI 结果 | 六个全绿 | 任一失败 | 阻止发布/升级，先修复 |

### 3.2 如何解读性能数字

- `tok/s` 只在**同硬件、同模型、同 arena、同 I/O 模式**下横向比较；
  本仓没有真实模型基线，不得把缩比或仿真数字当实测。
- 命中率/驱逐率随负载变化；合成 tiny 的命中率接近 0，不代表真实
  V4-Flash 的分布。
- `bytes_read` 是 payload；`device_bytes_read` 含直接 I/O 窗口填充，
  两者不可相加，也不可混用计算 H2。
- Stage 2 的周期/能量是 `SIMULATED`，不是运维指标；不要把 T3/T5
  的数字写进生产容量规划并声称实测。

---

## 4. 完整性事故响应

### 4.1 事件分级

| 级别 | 事件 | 影响 |
|---|---|---|
| P1 | 载入哈希失配、`IntegrityError`、审计发现重叠/越界 | 结果不可信，立即停用 |
| P2 | 短读、文件截断、拷贝后审计失败 | 局部不可用，隔离该 store |
| P3 | 校验器重载成功、单次失配已恢复 | 需根因分析，防止扩散 |
| P4 | I/O 降级、性能回退 | 结果可用但口径需修正 |

### 4.2 处置流程

1. **停止**：终止使用该 store 的运行；保留进程日志与 JSON。
2. **隔离**：将 store 目录改名/移出生产路径，禁止继续写入。
3. **审计**：

   ```bash
   .venv/bin/python scripts/verify_store.py \
     --store /path/to/store --sha all --json /path/to/audit.json
   ```

4. **定位**：
   - 审计报尺寸/重叠/越界 → 打包或拷贝损坏；
   - 审计报 sha 失配 → 位翻转、截断或不完整拷贝；
   - 审计通过但运行仍失配 → 运行期写入/并发/文件系统问题。
5. **恢复**：
   - 优先从原始 checkpoint 重新打包；
   - 或在**校验源文件哈希**后重新拷贝，再全量审计；
   - 不得手工修补 `experts.bin`、`resident.bin` 或 manifest 字段。
6. **复核**：恢复后跑合成/mock CI 与一次真实小规模运行，确认
   parity 与 I/O 正常。
7. **留痕**：记录事件时间、命令、审计 JSON、根因、恢复动作。

### 4.3 常见事故对照

| 现象 | 根因假设 | 首要动作 |
|---|---|---|
| `IntegrityError` on load | store 损坏/截断 | 隔离 + 全量审计 |
| manifest 存在但文件短 | 拷贝中断 | 重新拷贝 + 审计 |
| 审计报重叠区间 | 打包偏移错误 | 重打包；不要改 manifest |
| 校验器反复重载 | 底层介质不稳定 | 换盘/重拷；检查 SMART/文件系统 |
| 直接 I/O `EINVAL` | 对齐/文件系统 | 改 buffered 重跑并记录 |
| 预注册哈希不匹配 | 冻结文件被改 | 恢复原文件；新建 v2，不改 v1 |

---

## 5. 存储迁移与校验

迁移 store（换机、换盘、归档）必须执行：

```bash
# 1. 源端全量审计
.venv/bin/python scripts/verify_store.py --store /src/store --sha all

# 2. 拷贝（保留 manifest-last 语义，不要只拷数据文件）
cp -a /src/store /dst/store

# 3. 目标端再次全量审计
.venv/bin/python scripts/verify_store.py --store /dst/store --sha all
```

- 拷贝是静默截断的高发环节；**目标端审计不可省略**。
- 不要只拷贝 `experts.bin`/`resident.bin` 而漏掉 manifest。
- 归档时同时保存 manifest、审计 JSON 与对应运行 JSON。
- 迁移后先跑一次分页 + oracle parity，再恢复生产。

---

## 6. 升级与回滚

### 6.1 升级前

- [ ] 备份当前 `.venv` 的依赖清单与关键 store 的审计 JSON。
- [ ] 阅读变更说明；确认没有改动 manifest schema、CLI 语义或预注册。
- [ ] 在隔离目录跑：

  ```bash
  .venv/bin/python -m pytest -q tests/
  bash scripts/ci_synthetic.sh
  bash scripts/ci_mock_hf.sh
  bash scripts/ci_pud_model.sh
  bash scripts/ci_production.sh
  bash scripts/ci_rtl.sh
  bash scripts/ci_pud_sim.sh
  ```

- [ ] 用合成与 mock-real 做 canary；确认 parity 与 I/O 正常。

### 6.2 升级顺序

1. 更新代码与 `requirements.txt`，重建 venv，重编 C 内核。
2. 保持现有 store 不动；先只读运行验证兼容。
3. 再切换生产命令；逐项记录新版本、命令与结果。
4. 若涉及数据布局变化，必须新建 store，不得原地升级。

### 6.3 回滚

```bash
# 依赖回滚
rm -rf .venv
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash scripts/build_kernels.sh

# 代码回滚：恢复到上一个已验证版本（按版本库流程）
```

- 旧 store 不删除；manifest-last 保证崩溃/升级失败后仍可回退。
- 历史运行 JSON 与 Stage 2 工件只追加，不覆盖。
- 预注册文件不随代码“顺手更新”；只能新建 v2 并显式重哈希。

---

## 7. 监控与告警建议

系统不内置守护进程；建议用外部包装脚本或调度器执行周期检查：

| 频率 | 检查 | 建议动作 |
|---|---|---|
| 每次运行 | parity、`io.mode`、`io.fallbacks`、退出码 | 失败即停 |
| 每日 | 磁盘余量、最近运行 JSON 是否完整 | 低于阈值扩容/清理 |
| 每周 | 生产 store 抽样审计（默认 sample） | 失败转 §4 |
| 每月 | 生产 store 全量审计、六个 CI | 失败阻止升级 |
| 每季度 | 备份恢复演练、迁移审计 | 验证可恢复性 |
| 每次发布 | 213 测试 + 六 CI + 合成 canary | 全绿才发布 |

告警阈值建议：

- 可用磁盘 <10% → 告警；<5% → 停止新打包。
- 任一次校验器检出 → 告警并保留现场。
- `io.mode` 从 `o_direct`/`nocache` 变为 `buffered` → 告警（口径
  变化）。
- peak RSS 超预算 15% → 告警；超 30% → 停止并排查。
- Stage 2 预注册校验失败 → 禁止运行实验并告警。

---

## 8. 命令速查

```bash
# 测试与 CI
.venv/bin/python -m pytest -q tests/
bash scripts/ci_synthetic.sh
bash scripts/ci_mock_hf.sh
bash scripts/ci_pud_model.sh
bash scripts/ci_production.sh
bash scripts/ci_rtl.sh
bash scripts/ci_pud_sim.sh

# 打包 + 审计（合成）
.venv/bin/python -m sdq.pack --backend synthetic \
  --config configs/synthetic_tiny.json --seed 1 --out build/synth_store
.venv/bin/python scripts/verify_store.py --store build/synth_store --sha all

# 分页 / oracle / 直接 I/O
.venv/bin/python -m sdq.cli run --backend synthetic \
  --config configs/synthetic_tiny.json --store build/synth_store \
  --arena-slots 8 --kernel c --tokens 8 --direct \
  --json build/direct.json
.venv/bin/python -m sdq.cli run --backend synthetic \
  --config configs/synthetic_tiny.json --store build/synth_store \
  --oracle --kernel c --tokens 8 --json build/oracle.json
.venv/bin/python scripts/check_parity.py build/paged.npy build/oracle.npy

# 缩比 soak 与合成实验
.venv/bin/python scripts/soak.py --seconds 60 --json build/soak.json
.venv/bin/python scripts/experiments_synthetic.py

# Stage 2 复现
.venv/bin/python scripts/freeze_prereg.py --check
.venv/bin/python scripts/experiments_stage2.py \
  --config configs/v4flash.json --dram configs/pud_dram.json \
  --units 4 --seeds 64 --batch 1,8,64 --system-batch 8 \
  --out build/stage2.json
```

参数全集见 README §12 与 [DEPLOYMENT.md](DEPLOYMENT.md)。

---

## 9. 安全与合规

- **无网络服务**：本系统不监听端口；不要把 store 目录暴露为公共
  下载源。
- **权限**：store 与运行产物仅运行用户可读写；审计 JSON 单独保留。
- **checkpoint 许可**：模型权重可能受许可限制；迁移/归档前确认许可。
- **`--trust-remote-code`**：会执行 checkpoint 附带代码；只在审查后
  的隔离环境使用。
- **凭据**：仓库不需要密钥；不要把 token、云凭据写入配置、命令历史
  或 JSON。
- **版本库**：不要提交 `.venv/`、`build/`、真实权重或含许可的数据。

---

## 10. 审计留痕与工件保留

每次生产运行至少保留：

| 工件 | 作用 | 保留建议 |
|---|---|---|
| 运行命令与种子 | 复现 | 永久（运维日志） |
| 运行 JSON | 指标/阈值/io 块 | ≥1 年或按合规 |
| logits `.npy` | parity 复核 | 关键运行保留 |
| store 审计 JSON | 完整性证据 | 与 store 同生命周期 |
| Stage 2 `build/stage2.json` | T1–T6 结论 | 永久（论文工件） |
| CI 日志 | 发布门禁 | ≥1 年 |
| 硬件/OS/依赖版本 | 可复现性 | 与运行 JSON 一起 |

禁止：覆盖历史 JSON、编辑 manifest、修改冻结预注册、删除负面结果。

---

## 11. 故障升级路径

1. **L0 运维**：先按 §4 与 [DEPLOYMENT.md](DEPLOYMENT.md) §11 排查。
2. **维护者**：涉及代码缺陷、CLI 行为、测试失败、schema 变化。
3. **服务器门禁（M1/M2）**：真实 checkpoint、字段语义、H1/H2/H4/H5
   不达标。保留 JSON 与 logits，不要放宽阈值。
4. **厂商门禁（L1/L2）**：FPGA 板卡、DRAM 裸片改造、流片与硅测。
   在门禁闭合前，不得把相关能力写成已实现。

升级时必须附：事件时间、命令、环境、运行 JSON、审计 JSON、已尝试
的修复、当前证据标签。

---

## 12. 维护日历（建议）

| 周期 | 动作 |
|---|---|
| 每日 | 查看最近运行退出码、磁盘、`io` 块 |
| 每周 | 生产 store 抽样审计；清理无用临时文件 |
| 每月 | 全量审计；跑六个 CI；复核 README 数字一致性 |
| 每季度 | 备份恢复演练；迁移审计；复核门禁状态 |
| 每次发布 | 213 测试 + 六 CI + 合成 canary + 升级记录 |
| 每年 | 复核依赖/OS 支持、许可、工件保留策略 |

---

## 13. 管理员验收清单

- [ ] 能独立完成合成与 mock-real 的打包、审计、分页、parity。
- [ ] 能解释 `io.mode`/`io.fallbacks`，并正确报告实际 I/O 模式。
- [ ] 能在 `IntegrityError` 或审计失败时隔离、全量审计、恢复。
- [ ] 能执行 store 迁移并完成目标端全量审计。
- [ ] 能复现 Stage 2 并核对 verdict、回退标记与披露项。
- [ ] 能执行升级/回滚，且不触碰冻结预注册与历史工件。
- [ ] 清楚 M1/M2、FPGA、硅、24h 仍是门禁/外推，不得写成实测。
