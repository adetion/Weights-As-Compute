# PUD-MODEL 模型级超越计划（预注册 S1–S4）

> 状态：`MODEL_ONLY`。本文全部数字由 `scripts/experiments_surpass.py` 的
> 闭式算术产生（2026-12-14，`build/surpass.json`），不是硅实测、不是厂商
> 数据，也不代表外部 PAGE 论文的报告值。结论只限定在一个轴上：**MoE
> 端到端的接口/卸载字节与延迟**，且仅在本文写死的公平性协议下成立。
>
> 前置：新颖性审计见
> [PAGE_PAPER_DECONSTRUCTION.md](PAGE_PAPER_DECONSTRUCTION.md)。该审计
> 要求“PAGE 论文未评估”不等于“同行未做”；本文不声明“首次”“唯一”。
>
> 后续：Stage 2 在同一 MoE 拓扑上加入命令级 DRAM/PIM 模拟器与 MXFP4 位串行
> 机制，标签 `SIMULATED`，见 [PUD_SIM.md](PUD_SIM.md)、
> [CALIBRATION.md](CALIBRATION.md)、[TOP_VENUE_RESULTS.md](TOP_VENUE_RESULTS.md)；
> 预注册 [STAGE2_PREREG.md](STAGE2_PREREG.md)。本文 S1–S4 结论不变。

## 1. 基线是什么（先写死，防止稻草人）

**PAGE 式基线是本仓构造的 MoE 数据流**，不是 PAGE 论文的测量结果：

- 每层 `topk + shared` 个专家，每个专家三个 GEMV：w1(inter, hidden)、
  w3(inter, hidden)、w2(hidden, inter)。
- 每个 GEMV 都从接口装载激活、向接口卸载结果（SwiGLU 与 w2 输入都在主机
  侧），因此每专家接口字节 = 三次 `gemv_cost` 之和。
- 权重驻留 DRAM、不占接口字节，与 PAGE 论文的电路前提一致；但本仓不实现
  也不声称其电路/感知放大器结果。

**公平性协议**（全部在代码中强制，测试见 `tests/test_pud_{fusion,offload,
schedule}.py`）：

1. 三条数据流共用同一 `ExpertTopology`、同一 `PudParams`、同一
   `gemv_cost`。接口字节公式相同，只有“哪些张量必须跨越接口”不同。
2. 三条数据流共用同一 compute 时间：同一 `CycleTiming` 下的引擎周期
   （`chain_cycles × 链数 / clock`），不因融合而改变。
3. 三条数据流共用同一 link 带宽；同时报告 1.6/3.2/6.4/12.8 GB/s 敏感性。
4. 融合带来的额外片上数字工作**计入融合方案的时间**（保守），并给出
   数字化成本的 break-even 阈值，供读者替换自己的假设。
5. 调度对比在**同一请求集合**上运行，MAC 数与接口字节必须完全相等，否则
   抛 `AssertionError`。

## 2. 三条数据流（`sdq/pud/fusion.py`）

| 数据流 | 接口字节按 token | 相对基线 | 构成 |
|---|---:|---:|---|
| PAGE 式逐 GEMV（301 链） | 16,027,648 B = 15.285 MiB | 1.00× | 每 GEMV 装激活 + 卸结果 |
| expert-fused | 7,397,376 B = 7.055 MiB | 0.4615×（2.167× 更少） | w1/w3 共享输入、SwiGLU 留片、只卸 w2 输出 |
| layer-fused | 1,057,972 B = 1.009 MiB | 0.0660×（15.15× 更少） | 片内加权合并 7 专家，每层只卸一个 y + 7×4 B 路由权重 |

V4-Flash 口径：hidden=4096、inter=2048、43 层、top-6 + 1 shared =
301 条专家链/token。权重接口字节恒为 0（权重不出 DRAM 裸片）。

## 3. 延迟模型（`sdq/pud/offload.py`）

- compute：每链 1,792 周期（三种数据流相同），301 链 × 1,792 =
  539,392 周期 @1.6 GHz = **337,120 ns**。
- I/O：`interface_bytes / gbps`（1 GB/s = 1 byte/ns）。
- digital：`DigitalCosts(t_ns_per_op=0.1, e_pj_per_op=1.0)` 为**假设值**，
  必须随结果一起打印；expert-fused 计 hidden×链数 个元素-op，layer-fused
  再加 hidden×7×层 个合并-op。
- serial = compute + I/O + digital；overlapped = max(compute, I/O) + digital。

layer-fused 相对基线的比例（越低越好）：

| 带宽 GB/s | serial 比例 | overlapped 比例 | 数字成本上限 t* (ns/op) |
|---:|---:|---:|---:|
| 1.6 | 0.1202 | 0.0906 | 3.794 |
| 3.2 | 0.1710 | 0.1165 | 1.897 |
| 6.4 | 0.2636 | 0.2331 | 0.949 |
| 12.8 | 0.4193 | 0.4662 | 0.474 |

`t*` 的含义：若每个片上数字元素-op 的延迟超过该值，layer-fused 在该带宽
下不再快于基线。默认假设 0.1 ns/op，在 12.8 GB/s 仍有约 4.7× 余量；
能量侧的 break-even 为 **121.4 pJ/op**（默认 1 pJ/op）。带宽越高，接口
优势越接近 compute 下界——这是模型层面的真实限制，不是可隐藏的细节。

## 4. MXFP4 原生数据流（`sdq/pud/mxfp4.py`）

- 数字参考：E2M1 权重 + 每 32 元素一个 E8M0 scale；组内先累加，再折叠
  scale，组间相加。
- 结果（64×256 合成 tile，seed=0）：与 dequant 参考 `max_rel = 0`
  （E8M0 尺度是 2 的幂，乘除在 float64 中精确，故两种求和顺序一致），
  SQNR 为无穷（误差恰为 0，JSON 记为 `null`），**0.53125 B/元素**
  （0.5 B 权重 + 0.03125 B scale，较 INT4 +6.25%），**host 权重字节 = 0**。
- 边界：这是算术数据流验证，不是感知放大器/电路模型；非 32 整倍数的
  形状、掩码组与 NaN scale 一律拒绝。

## 5. 调度（`sdq/pud/schedule.py`）

- 301 条链、903 个 GEMV；两种调度 MAC 总数均为 7,574,913,024，接口字节
  相同（`compare_schedules` 硬断言）。
- units=4：expert-FCFS makespan **544,768 周期**（利用率 0.990）；
  dependency-aware **616,448 周期**（利用率 0.875）。dependency-aware
  是 FCFS 的 **1.13×**，即更慢。
- 解释：单 token 的层间依赖是物理真实的（第 n+1 层需要第 n 层合并后的
  y），dependency-aware 的层屏障因此合法；FCFS 允许跨层重叠，是
  **依赖非法但更快**的乐观上界。S4 未达标，本文只报事实，不写“调度
  超越”。

## 6. 预注册阈值与判定（S1–S4）

阈值在运行前写进脚本常量，未因结果调整：

- **S1 流量**：layer-fused ≤ 0.125× 基线；expert-fused ≤ 0.5×。
- **S2 延迟**：全部扫描带宽下，layer-fused 的 serial 与 overlapped 均
  ≤ 0.5× 基线。
- **S3 MXFP4**：max rel ≤ 1e-5；SQNR ≥ 20 dB；≤ 0.53125 B/元素；
  host 权重字节 = 0。
- **S4 调度**（不参与判定）：units=4 时 dependency-aware ≤ 0.9× FCFS。

**判定**：S1 + S2 + S3 全过才允许“PUD-MODEL 在 MoE 接口/卸载轴上超越
PAGE 式基线”的模型级表述；任一失败则 `verdict = "negative"`，如实报告。
S4 失败只记录事实。

## 7. 本轮结果（2026-12-14，MODEL_ONLY）

| 假设 | 实测值 | 阈值 | 结果 |
|---|---|---:|---|
| S1 | layer 0.0660×、expert 0.4615× | ≤0.125 / ≤0.5 | **通过** |
| S2 | serial 最差 0.4193×、overlap 最差 0.4662× | ≤0.5 | **通过** |
| S3 | max rel 0、0.53125 B/元素、host 0 B | ≤1e-5 / ≥20 dB / ≤0.53125 | **通过** |
| S4 | dependency/FCFS = 1.1316 | ≤0.9 | **未通过（如实记录）** |

**verdict = `model_level_exceed`**，严格限定为：在 `MODEL_ONLY` 的
闭式算术下、在本文 §1 的公平性协议下，MoE 融合数据流把接口字节与
卸载延迟压到 PAGE 式逐 GEMV 基线的阈值以下。它**不**表示：

- 超越 PAGE 论文报告的 14.2× 电路/架构增益；
- 任何硅上或电路上的结论；
- 对单 token 调度（S4）的改进声明。

## 8. 复现

```bash
.venv/bin/python scripts/experiments_surpass.py \
  --config configs/v4flash.json --hw configs/pud_hw.json \
  --link-gbps 1.6,3.2,6.4,12.8 --units 4 --seed 0 \
  --out build/surpass.json
```

`build/surpass.json` 的 `caveats` 与 `hypotheses` 必须随任何引用一起出现；
未重跑不得改写本文数字。若后续参数或带宽改变导致某项失败，保持
`negative`，不修改阈值。

## 9. 论文路径与门禁

1. 先 workshop/短文：模型级接口/卸载轴 + MXFP4 数据流 + 负面调度结果。
2. 投稿前逐篇读 [PAGE_PAPER_DECONSTRUCTION.md](PAGE_PAPER_DECONSTRUCTION.md)
   §4 的矩阵正文，任一轴若已有同平面工作即从“超越”轴删除。
3. FPGA（E10）与 DRAM-PIM 裸片（E11）仍为硬件/厂商门禁；本文不跨过。
4. 融合命令编码与 `rtl/pud_expert_fuse.sv` 是 `DESIGNED` 数字参考（Q16.16，
   非 IEEE-754、非模拟感知放大器），命令队列尚未派发；它不改变本文任何
   `MODEL_ONLY` 数字。
