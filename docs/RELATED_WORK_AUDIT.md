# Related-work audit (Stage 2 novelty gate)

> **Status: INCOMPLETE — submission gate CLOSED.**
> This file records what has actually been read in full text so far. Until every
> row below is `FULL_TEXT_READ`, no "first", "unique", or novelty claim may be
> made, and the Stage 2 result stays at `mechanism_supported` (or
> `mechanism_negative`), never "novel mechanism". Experiments may run; claims
> may not.

**Last updated:** 2026-12-14.

## 1. Why this gate exists

The Stage 2 pre-registration (`docs/STAGE2_PREREG.md` §11) requires a full-text
review before any submission claim. Abstract-only reading is not enough: this
repository's axis is narrow — **FP4-class bit-serial sense-amp / PUD
scheduling** — and it would be easy to mistake "PAGE did not evaluate X" for
"no one has done X". The gate records evidence, not impressions.

**Axes under audit**

1. MXFP4 / E2M1 + E8M0 group-scale arithmetic in a PIM/PUD datapath.
2. Bit-serial / bit-plane sense-amplifier scheduling with precision-driven
   cycle reduction.
3. MoE expert scheduling against a dependency-legal FCFS baseline.
4. Equal-accuracy comparison protocols for PIM precision variants.

If any audited paper already occupies one axis, the pivot rule applies: the
claim narrows to a same-plane improvement on the surviving axis, and the
end-to-end "exceed" wording is removed.

## 2. Evidence log

| Work | Venue / identity | Source obtained | Full text? | Axis findings (what was searched) |
|---|---|---|---|---|
| PIMoE | DAC 2025, NPU–PIM MoE offloading | not obtained | **NO** | none yet |
| Duplex | xPU + Logic-PIM, SNU dissertation chapter | not obtained | **NO** | none yet |
| SPIMOE | arXiv 2609.34612 (heterogeneous SRAM-PIM + HBM-PIM) | `https://arxiv.org/html/2609.34612v1`, 2026-12-14, sha256 `7d24dddf57beda4fa2c2e96056d75bf6af019e2f7527488b50392271fca9a0ba` | **HTML full text searched** | 0 hits for MXFP4/FP4/E2M1/E8M0/INT4/bit-serial/bit-plane/sense-amp/PUD; FP16 appears once; scheduling/baseline are system-level (15 baseline, 16 scheduling hits) |
| DeepPiC | ASP-DAC 2026, xPU + HBM-PIM cluster | `https://www.aspdac.com/aspdac2026/archive/pdf/3A-1.pdf`, 2026-12-14, sha256 `faef332cff10cec912f766b5507ed5e79ad899bb15710ff872046a0eceaa9647` | **NO — slides only** (24-page deck; full paper is ACM paywalled, DOI 10.1109/ASP-DAC66049.2026.11420504) | 0 hits for FP4/E2M1/E8M0/INT4/bit-serial/sense-amp; Ramulator appears twice (simulation); scheduling is cluster orchestration (17 hits) |
| PDSW'26 expert decomposition | venue/identity unresolved | not obtained | **NO** | none yet |
| Omni-MP | ACM, DOI 10.1145/3774895.3819987 (real HBM-PIM measurement) | not obtained | **NO** | none yet |

"Full text searched" means the complete downloadable document was converted to
text and searched for the listed terms; it does **not** mean every section was
read closely. The gate requires close reading before submission.

## 3. Current axis assessment

- **Axis 1 (MXFP4 × PUD):** no evidence of occupation in the two documents
  obtained. Incomplete coverage means this is *not* a novelty claim.
- **Axis 2 (bit-serial SA scheduling):** no hits in the two documents obtained.
  Still unverified across PIMoE, Duplex, PDSW'26, Omni-MP.
- **Axis 3 (dependency-legal FCFS for MoE):** SPIMOE and DeepPiC address
  system scheduling, not this comparator. Unverified elsewhere.
- **Axis 4 (equal-accuracy protocol):** no audited work found that matches
  SQNR and compares cycles/energy per paired seed. Unverified elsewhere.

**Consequence:** Stage 2 may report simulator validity (T1/T2) and mechanism
result (T3–T6) as `SIMULATED`, but may not claim novelty or "first". The
submission checklist in `docs/PAPER_OUTLINE.md` stays blocked on this file.

## 4. Remaining work to close the gate

1. Obtain and full-text read PIMoE (DAC 2025) — look for FP4/quantization,
   sense-amp, and scheduling baselines.
2. Obtain the Duplex dissertation chapter and read the Logic-PIM datapath and
   precision sections.
3. Obtain the DeepPiC full paper (camera-ready or author copy) — the deck is
   insufficient.
4. Identify the exact PDSW'26 expert-decomposition paper (title, authors, PDF)
   and read it; "PDSW'26 expert decomposition" is not a citable identity yet.
5. Obtain Omni-MP (ACM) full text and read its GEMV mapping and precision
   handling.
6. For each: append URL, access date, SHA256, sections read, and explicit
   axis-by-axis verdict to §2.
7. If an axis is occupied: apply the pivot rule, edit the claim documents, and
   record the pivot here.

## 5. Prohibited shortcuts

- Do not cite a title or abstract as a "review".
- Do not mark a row `FULL_TEXT_READ` from a slide deck or a search snippet.
- Do not infer non-occupation from absent keywords in a truncated document.
- Do not weaken this gate to unblock a deadline.
