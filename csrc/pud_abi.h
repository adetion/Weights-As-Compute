/* Host ABI for a PUD (Processing-Using-DRAM) device.
 *
 * STATUS: DESIGNED, not functional verification. This header defines the wire
 * contract between the host driver (sdq/pud/driver.py) and the digital
 * controller described in rtl/. It is kept byte-compatible with
 * sdq/pud/protocol.py; the Python tests assert the sizes and offsets.
 *
 * The device is assumed to expose:
 *   - a memory-mapped CSR window (AXI4-Lite / PCIe BAR / UIO), 32-bit regs;
 *   - a command queue or a single command doorbell (CSR_CMD_GO);
 *   - DMA-visible regions for the activation vector and the result vector;
 *   - device-resident weight tiles addressed by a 64-bit handle.
 *
 * No part of this file claims the analog sense-amp MAC exists. That tier is a
 * vendor gate (docs/HW_PIM.md).
 */
#ifndef PUD_ABI_H
#define PUD_ABI_H

#include <stdint.h>
#include <sys/ioctl.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PUD_ABI_VERSION 1u
#define PUD_MAGIC       0x50554431u /* "PUD1" */

/* Host opcodes. Must match pud_pkg.sv opcode_e and sdq/pud/protocol.py Opcode. */
typedef enum {
    PUD_OP_NOP                = 0x0,
    PUD_OP_ENUMERATE          = 0x1,
    PUD_OP_CAPABILITIES       = 0x2,
    PUD_OP_UPLOAD             = 0x3,
    PUD_OP_ACT_GEMV           = 0x4,
    PUD_OP_READOUT            = 0x5,
    PUD_OP_STATUS             = 0x6,
    PUD_OP_RESET              = 0x7,
    PUD_OP_COUNTERS           = 0x8,
    /* Fused routed expert: w1/w3/w2 on-die, SwiGLU on-die, weighted merge
     * on-die. Encoding convention (DESIGNED, see docs/PUD_SPEC.md):
     *   rows = hidden          cols = inter
     *   weight_handle = base handle of the expert's w1/w3/w2 tiles
     *   act_addr = activation vector       out_addr = merged output
     *   user = address of the routing-weight vector (one fp32 per expert)
     *   flags = PUD_FLAG_ACCUMULATE | PUD_FLAG_ROUTING_WEIGHTS
     */
    PUD_OP_FUSED_EXPERT_GEMV  = 0x9
} pud_opcode_t;

/* Command flags. FUSED_EXPERT_GEMV requires both bits. */
enum {
    PUD_FLAG_ACCUMULATE      = 1u << 0, /* on-die weighted expert merge */
    PUD_FLAG_ROUTING_WEIGHTS = 1u << 1  /* host supplies fp32 routing weights */
};

/* Status bits. */
enum {
    PUD_ST_BUSY  = 1u << 0,
    PUD_ST_DONE  = 1u << 1,
    PUD_ST_ERROR = 1u << 2,
    PUD_ST_ECC   = 1u << 3
};

/* Capability bits. */
enum {
    PUD_CAP_MAC      = 1u << 0, /* die-side MAC present */
    PUD_CAP_COUNTERS = 1u << 1, /* device-side byte/mac counters */
    PUD_CAP_ECC      = 1u << 2,
    PUD_CAP_FUSED    = 1u << 3  /* FUSED_EXPERT_GEMV supported */
};

/* CSR byte offsets (32-bit registers). Must match pud_pkg.sv and Python. */
enum {
    PUD_CSR_MAGIC           = 0x000,
    PUD_CSR_VERSION         = 0x004,
    PUD_CSR_CAPABILITIES    = 0x008,
    PUD_CSR_STATUS          = 0x00C,
    PUD_CSR_CMD_OPCODE      = 0x010,
    PUD_CSR_CMD_ROWS        = 0x014,
    PUD_CSR_CMD_COLS        = 0x018,
    PUD_CSR_CMD_HANDLE_LO   = 0x01C,
    PUD_CSR_CMD_HANDLE_HI   = 0x020,
    PUD_CSR_CMD_ACT_LO      = 0x024,
    PUD_CSR_CMD_ACT_HI      = 0x028,
    PUD_CSR_CMD_OUT_LO      = 0x02C,
    PUD_CSR_CMD_OUT_HI      = 0x030,
    PUD_CSR_CMD_FLAGS       = 0x034,
    PUD_CSR_CMD_GO          = 0x038,
    PUD_CSR_IRQ_STATUS      = 0x03C,
    PUD_CSR_IRQ_CLEAR       = 0x040,
    PUD_CSR_COUNT_BYTES_LO  = 0x044,
    PUD_CSR_COUNT_BYTES_HI  = 0x048,
    PUD_CSR_COUNT_MACS_LO   = 0x04C,
    PUD_CSR_COUNT_MACS_HI   = 0x050,
    PUD_CSR_COUNT_CYCLES_LO = 0x054,
    PUD_CSR_COUNT_CYCLES_HI = 0x058
};

/* Command descriptor (48 bytes, little-endian). Mirrors PudCommand. */
typedef struct __attribute__((packed)) {
    uint32_t opcode;
    uint32_t rows;
    uint32_t cols;
    uint32_t flags;
    uint64_t weight_handle;
    uint64_t act_addr;
    uint64_t out_addr;
    uint64_t user;
} pud_cmd_t;

/* Response descriptor (32 bytes, little-endian). Mirrors PudResponse. */
typedef struct __attribute__((packed)) {
    uint32_t status;
    uint32_t cycles;
    uint64_t interface_bytes;
    uint64_t macs;
    uint64_t user;
} pud_resp_t;

_Static_assert(sizeof(pud_cmd_t) == 48, "pud_cmd_t must be 48 bytes");
_Static_assert(sizeof(pud_resp_t) == 32, "pud_resp_t must be 32 bytes");

/* ioctl numbers (UIO/char-device drivers). Chosen to be stable locally. */
#define PUD_IOC_MAGIC   0xA0
#define PUD_IOC_ISSUE   _IOW(PUD_IOC_MAGIC, 1, pud_cmd_t)
#define PUD_IOC_WAIT    _IOR(PUD_IOC_MAGIC, 2, pud_resp_t)
#define PUD_IOC_STATUS  _IOR(PUD_IOC_MAGIC, 3, uint32_t)

#ifdef __cplusplus
}
#endif

#endif /* PUD_ABI_H */
