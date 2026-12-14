# Weights-As-Compute — Launch Kit

Reference copy and talking points for a legitimate community launch. **Do not** spam, buy engagement, use bots, or astroturf. Post once per community, disclose you are the author, and answer technical questions honestly — including the limitations.

> **Platform-rule warning (Hacker News, Reddit):** HN and Reddit (including r/LocalLLaMA and r/ComputerArchitecture) restrict AI-generated copy and self-promotion. The HN/Reddit text below is **talking points — rewrite it in your own words and submit it manually**. Do not paste it verbatim, do not automate these posts, and do not ask anyone to upvote or comment. Verify each community's current rules before posting.

**Repo:** https://github.com/adetion/Weights-As-Compute

**Core pitch (accurate):** An open, reproducible, simulation-class research testbed for MoE expert paging and weights-as-compute on full-size DeepSeek V4-Flash-shaped workloads — with a replaceable GEMV backend seam, a JEDEC-calibrated cycle-level DRAM/PIM simulator, pre-registered T1–T6 experiments, and honest evidence labels (`MODEL_ONLY`, `SIMULATED`, `DESIGNED`).

**Key hooks:**
- Full-size V4-Flash accounting: ~284B total / ~13B active, 43 layers, 256 routed experts, top-6 + 1 shared, MXFP4, ~145.5 GiB.
- 213 pytest tests, 6 CI gates.
- Stage 2 T1–T6 frozen pre-registration, 64 seeds: T1 12/12 JEDEC microbenchmarks, T2 energy error ≤1e-9, T3 MXFP4 bit-serial vs INT4 cycle ratio 1.3333 / energy ratio 1.2244 at equal SQNR.
- Honest negatives kept in: S4 failed, T6 batch-1 null, no silicon claims, hardware/vendor gates explicit.

---

## 1. Hacker News — Show HN (rewrite in your own words; manual submission only)

**Title:** Show HN: Weights-As-Compute – MoE expert pager and DRAM/PIM simulator

**Body:**
> I built an open research testbed for "weights as compute": keeping MoE expert weights in memory/storage and computing on them on demand, instead of baking weights into silicon.
>
> It models a full-size DeepSeek V4-Flash-shaped workload (~284B total / ~13B active, 43 layers, 256 routed experts, top-6 + 1 shared, MXFP4), and includes:
> - a bounded-RAM + SSD expert pager (258 routed experts touched per token);
> - a replaceable GEMV backend seam for future FPGA / PIM hardware;
> - a JEDEC-calibrated cycle-level DRAM/PIM simulator with DRAMPower-style energy accounting;
> - a pre-registered Stage 2 study (T1–T6) on adaptive MXFP4 bit-plane truncation, with a strong INT4 group-scaled baseline.
>
> Everything is clearly labeled MODEL_ONLY / SIMULATED / DESIGNED. There is no silicon measurement here and I don't claim to reproduce PAGE's 14.2x circuit result — the point is a reproducible, falsifiable, single-person-buildable platform and an honest negative-results trail.
>
> 213 pytest tests, 6 CI gates. Reproducible Stage 2 command in the README. Feedback on the simulator assumptions, pre-registration, and related work is very welcome.

---

## 2. Reddit — r/LocalLLaMA (rewrite in your own words; follow subreddit rules)

**Title:** Weights-As-Compute: open testbed for MoE expert paging + MXFP4 bit-serial simulation

**Body:**
> I open-sourced a full-size DeepSeek V4-Flash-shaped MoE paging and weights-as-compute study.
>
> What's in it:
> - bounded RAM arena + SSD expert paging, MXFP4 experts kept on disk (~145.5 GiB accounting)
> - replaceable compute dispatch seam (so future FPGA/PIM backends plug in without touching the forward path)
> - cycle-level DRAM/PIM simulator calibrated against hand-derived JEDEC microbenchmarks
> - pre-registered T1–T6 experiments (64 seeds) with an INT4 group-scaled baseline at equal SQNR
> - 213 tests, 6 CI scripts, reproducible experiment JSON
>
> Important: results are MODEL_ONLY or SIMULATED, not silicon measurements. I kept the negative results in too (S4 failed; T6 batch-1 null).
>
> Repo: https://github.com/adetion/Weights-As-Compute
>
> Happy to answer questions about the evidence labels, simulator assumptions, or why an external memory controller can't MAC inside a DRAM row buffer.

---

## 3. Reddit — r/ComputerArchitecture (rewrite in your own words; follow subreddit rules)

**Title:** Open simulation testbed + pre-registered study: DRAM/PIM weights-as-compute for MoE inference

**Body:**
> Sharing a reproducible simulation-class study on weights-as-compute for MoE inference:
>
> - JEDEC-calibrated command-level DRAM/PIM simulator (12/12 hand-derived microbenchmarks exact; DRAMPower-style energy within 1e-9 on 8 vectors)
> - refresh + ECC modeled; overhead reported as makespan percentages
> - pre-registered T1–T6, 64 seeds, bootstrap CIs
> - adaptive MXFP4 bit-plane truncation vs. INT4 group-scaled baseline at equal SQNR: SA cycle ratio 1.3333, energy ratio 1.2244
> - negative results included: S4 failed, T6 batch-1 is null
>
> No silicon or external-simulator reproduction claimed. The goal is a falsifiable, reproducible artifact for critique.
>
> https://github.com/adetion/Weights-As-Compute

---

## 4. X / Twitter thread

> 1/ I open-sourced **Weights-As-Compute** — a reproducible research testbed for keeping MoE weights in memory/storage and computing on them on demand, instead of baking them into silicon.
> https://github.com/adetion/Weights-As-Compute
>
> 2/ Full-size DeepSeek V4-Flash-shaped workload: ~284B total / ~13B active, 43 layers, 256 routed experts, top-6 + 1 shared, MXFP4, ~145.5 GiB accounting. Each token touches 43 × 6 = 258 routed experts.
>
> 3/ It includes a bounded-RAM + SSD expert pager, a replaceable GEMV backend seam, a JEDEC-calibrated cycle-level DRAM/PIM simulator, and pre-registered T1–T6 experiments (64 seeds).
>
> 4/ Stage 2 result (SIMULATED, not silicon): adaptive MXFP4 bit-plane truncation vs. INT4 group-scaled baseline at equal SQNR — SA cycle ratio 1.3333, energy ratio 1.2244.
>
> 5/ Evidence discipline is part of the design: MODEL_ONLY / SIMULATED / DESIGNED labels, frozen pre-registration, and negative results kept in (S4 failed, T6 batch-1 null). No "first", no "measured", no fabricated 14.2x.
>
> 6/ 213 pytest tests, 6 CI gates. Issues/PRs welcome — especially calibration, real routing traces with license/SHA256, and methodology critique.
>
> 7/ Read the results: https://github.com/adetion/Weights-As-Compute/blob/main/docs/TOP_VENUE_RESULTS.md

---

## 5. LinkedIn

> I've open-sourced **Weights-As-Compute**, a reproducible simulation-class research testbed for MoE expert paging and weights-as-compute on full-size DeepSeek V4-Flash-shaped workloads.
>
> It combines a bounded-RAM + SSD expert pager, a replaceable GEMV backend seam, a JEDEC-calibrated cycle-level DRAM/PIM simulator, and a pre-registered Stage 2 study (T1–T6, 64 seeds). Every result is explicitly labeled MODEL_ONLY, SIMULATED, or DESIGNED — and negative results are kept visible.
>
> This is a foundation for collaboration on near-memory/PIM architecture, not a silicon claim. Feedback and independent reproduction are welcome.
>
> https://github.com/adetion/Weights-As-Compute

---

## 6. 知乎 / 微博 / 即刻 / V2EX

**标题：** 开源「Weights-As-Compute」：把大模型权重留在内存/硬盘里按需计算的可复现研究平台

**正文：**
> 项目地址：https://github.com/adetion/Weights-As-Compute
>
> 这是一个针对全尺寸 DeepSeek V4-Flash 形态 MoE（约 284B 总量 / 约 13B 激活，43 层，256 路由专家，top-6 + 1 共享，MXFP4，约 145.5 GiB）的「权重即计算」研究原型：
>
> - 有界 RAM arena + SSD 专家分页；每 token 只触碰 43×6=258 个路由专家
> - 可替换 GEMV backend 接缝，为未来 FPGA/PIM 硬件留口
> - 按 JEDEC 手推微基准校准的命令级 DRAM/PIM 时序与能量模拟器
> - 预注册 T1–T6 实验（64 seeds），MXFP4 自适应位平面 vs. 强 INT4 分组基线等 SQNR 对比
> - 213 项 pytest、6 个 CI 门禁
>
> 所有结论都标注证据等级（MODEL_ONLY / SIMULATED / DESIGNED），不冒充硅实测；失败结果（S4、T6 batch-1 null）也如实保留。欢迎做独立复现、模拟器校准与相关工作审计。

---

## 7. Outreach targets (no mass PRs)

- Hacker News (Show HN), Reddit communities above, X, LinkedIn, 知乎/微博/V2EX/即刻 — post once each with author disclosure.
- Newsletters / aggregators that curate systems/architecture artifacts: submit via their public tip form.
- Awesome lists for computer architecture / PIM / LLM inference: open a single PR only if the project clearly meets the list's contribution criteria.
- Researchers cited in `docs/RELATED_WORK_AUDIT.md`: direct, personalized note with the artifact and a specific question about calibration/limitations — no bulk mail.

## 8. Launch checklist

- [x] Repo description + topics filled
- [x] English README + Chinese README cross-linked
- [x] LICENSE added
- [x] Release v0.1.0 published
- [ ] Post Show HN (author present to answer)
- [ ] Post r/LocalLLaMA + r/ComputerArchitecture (follow each subreddit's self-promotion rules)
- [ ] Post X thread / LinkedIn / 知乎
- [ ] Reply to every technical question with evidence labels intact
