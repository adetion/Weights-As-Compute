# Production path: real I/O, integrity, and memory bounds

> Requirements, current status, and traceability live in the root
> [README.md](../README.md) §2 (A–Q), §4 (H1–H5、S1–S4、T1–T6), and §5 (E1–E13).
> This file is
> the expanded production detail only; it does not restate the requirement
> tables.

This document covers the parts of the prototype that run as real production
infrastructure rather than as a model: the packer, the store auditor, the paged
I/O layer, integrity checking, crash consistency, memory bounding, and
concurrency. Everything here is exercised against real files with real syscalls
by `scripts/ci_production.sh`.

The DRAM-die PUD tier (`docs/PUD_SPEC.md`) is explicitly **out of scope**: it
requires foundry-level peripheral-circuit changes and a vendor partnership. No
amount of software makes an external controller execute arithmetic inside a DRAM
row buffer. This document never claims otherwise.

## 1. Store lifecycle

```
pack_synthetic / pack_hf  ->  manifest.json + experts.bin + resident.bin
        |                              |
        |                              +--> verify_store.py (offline audit)
        v
sdq.cli run --direct  ->  PagerSource -> StoreIO (direct or buffered)
                               |
                               +--> checksum on every load
                               +--> periodic Verifier sweep (--verify-interval)
```

### Crash consistency

- `experts.bin` and `resident.bin` are flushed and `fsync`ed before the
  manifest is written.
- The manifest is written to `manifest.json.tmp.<pid>`, `fsync`ed, then
  `os.replace`d atomically; the parent directory is `fsync`ed afterwards so the
  rename itself is durable. **Manifest-last** means a crash before the rename
  leaves the previous manifest authoritative and the tmp file ignorable.
- `StoreWriter.close()` closes both data files in a `finally` block, so a
  mid-pack failure cannot leak file descriptors.

### Offline audit

`scripts/verify_store.py --store DIR [--sha none|sample|all] [--sample N]`
reloads nothing into the model; it validates:

- required manifest keys and `n_experts_total == len(experts)`;
- every expert's `nbytes == slot_bytes`, offset in range, no duplicate
  `(layer, expert)`, no overlapping byte spans;
- every resident tensor's `nbytes == prod(shape) * 4`, dtype known, spans in
  range and non-overlapping;
- sha256 of sampled or all experts and resident tensors.

Exit code is non-zero on any error. Run it after packing and after **copying a
store between machines** (copying is where silent truncation appears).

## 2. I/O modes

| Platform | Requested (`--direct`) | Mode reported | Mechanism |
|---|---|---|---|
| Linux | yes | `o_direct` | `O_DIRECT` fd; `libc.pread` into a page-aligned anonymous `mmap` buffer; offset/length widened to 4096-byte windows |
| macOS | yes | `nocache` | `fcntl(F_NOCACHE=48)` disables the unified buffer cache, then ordinary `pread` |
| any | yes, unsupported | `buffered` | open/`fcntl` failure is caught and recorded |
| any | no | `buffered` | ordinary `pread` |

- `os.preadv` is **not** required; it is absent on the Python 3.8 build this
  project targets.
- Direct-I/O reads widen `[offset, offset+nbytes)` to the enclosing aligned
  window and slice the payload out, so expert records do not need to be
  block-aligned. `slot_bytes` for the real MXFP4 expert is 13,369,344 B
  (3264 x 4096), so real reads are naturally aligned.
- Every downgrade from a requested direct mode is recorded in `io.fallbacks`
  and printed by `ci_production.sh`. A measurement must state the mode that
  actually ran.
- On Linux the mode is validated with one aligned probe read at open time: an
  `O_DIRECT` fd on a filesystem that rejects aligned reads (e.g. tmpfs) is
  downgraded to buffered immediately, with the reason recorded, instead of
  failing mid-run.
- If a later `O_DIRECT` read still fails with `EINVAL` (device alignment larger
  than 4096), it raises a clear `OSError` instead of silently reverting; choose
  buffered mode and re-run rather than mixing semantics mid-run.

### Byte accounting

- `bytes_read` counts **payload** bytes requested by the pager (used for H2).
- `device_bytes_read` counts bytes actually transferred; it is larger under
  `o_direct` because of window padding.
- Both appear in the run JSON under `io`.

## 3. Integrity

- Every expert load hashes its bytes and compares against the manifest before
  the arena accepts them; a mismatch raises `IntegrityError` and the slot is not
  installed.
- The `Verifier` (enabled with `--verify-interval SECONDS`) re-hashes resident
  slots periodically, skips slots under an active lease, and reloads any
  mismatch from the store. If the store copy is also bad it raises.
- Prefetch verifies independently; a prefetch failure is counted and later
  surfaces as a real error on the acquiring call.
- A truncated `experts.bin` produces an `IOError` short-read on the affected
  expert; `verify_store.py` detects it without running the model.

## 4. Memory bounds

- The arena holds exactly `n_slots` blobs; each slot stores one raw expert.
  With `--arena-slots N` (or `--arena-gib`), total raw expert bytes are bounded
  by `N * slot_bytes`.
- `load_resident` maps `resident.bin` private copy-on-write (`mmap` +
  `ACCESS_COPY`) and returns numpy views over that one mapping. This removes
  the previous full-buffer + per-tensor copy, which doubled resident memory
  (~7.3 GiB wasted at real V4-Flash sizes). Views are writable but never write
  back to disk. A single `bytearray` fallback is used if `mmap` is unavailable.
- Peak RSS target (H4): resident set + arena + 15% runtime overhead.

## 5. Concurrency

- `acquire()` holds the arena lock while loading and pinning, so a slot cannot
  be evicted between load and pin. It returns a `Lease` whose `release()` is
  idempotent.
- Prefetch runs on a bounded thread pool, fills only free slots, never evicts,
  and verifies before installing.
- The verifier skips pinned slots; leases guarantee bytes are not mutated while
  in use.
- `tests/test_production.py` runs four threads doing acquire/hash/release
  against an eight-slot arena while the verifier sweeps, then asserts zero pin
  leaks, no duplicate slot keys, and bounded residency.

## 6. Deployment sequence (real store)

```bash
# 1. Pack (server; M1 uses 1-2 shards first)
.venv/bin/python -m sdq.pack --backend hf --config configs/v4flash.json \
  --model /data/v4flash --out /data/store

# 2. Audit before trusting it
.venv/bin/python scripts/verify_store.py --store /data/store --sha all

# 3. Paged run with direct I/O
.venv/bin/python -m sdq.cli run --backend mock_hf --config configs/v4flash.json \
  --store /data/store --arena-gib 1.8 --direct --prefetch on --tokens 8 \
  --json build/real_run.json
```

Inspect `io.mode` and `io.fallbacks` in the JSON before quoting throughput.
`--backend hf` still requires `--accept-unverified` until M1 confirms the real
router/hash/layer semantics.

## 7. What remains outside this code

- Real V4-Flash `config.json` reconciliation, MXFP4/FP8 E8M0 checks, tensor
  naming, and full-real-model parity: **M1/M2 on a server**.
- RTL simulation: requires `iverilog`/`verilator`, absent on the development
  Mac.
- FPGA near-memory and DRAM-die PUD arithmetic: hardware/vendor gates.
