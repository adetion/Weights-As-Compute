// PUD digital package: parameters, opcodes, CSR map, and shared address math.
//
// The parameter block below MUST match configs/pud_hw.json. The Python test
// tests/test_pud_params.py parses these `localparam int` assignments and fails
// on any drift, so the analytic model and the synthesizable design stay in sync.
//
// STATUS: DESIGNED. This is a synthesizable digital design; it is NOT claimed
// to be functionally verified on the development machine. Verification runs in
// the hardware environment described by docs/HW_FPGA.md and docs/HW_PIM.md.
`timescale 1ns/1ps
`default_nettype none

package pud_pkg;

  // -- cycle timing (must equal configs/pud_hw.json cycle_timing) ----------
  localparam int BANKS         = 32;
  localparam int ROWS_PARALLEL = 8;
  localparam int MAC_LANES     = 64;
  localparam int T_RCD         = 4;
  localparam int T_MAC         = 1;
  localparam int T_RP          = 4;

  // -- host interface widths (must equal configs/pud_hw.json interface) ----
  localparam int CSR_ADDR_BITS = 16;
  localparam int CSR_DATA_BITS = 32;
  localparam int ACT_W         = 16;   // bf16 activation element
  localparam int RES_W         = 32;   // fp32 result element
  localparam int MAX_ENGINES   = 4;

  // -- derived ------------------------------------------------------------
  localparam int ROWS_PER_GROUP = ROWS_PARALLEL * BANKS;

  // -- host opcodes (mirror csrc/pud_abi.h and sdq/pud/protocol.py) --
  typedef enum logic [3:0] {
    OP_NOP         = 4'h0,
    OP_ENUMERATE   = 4'h1,
    OP_CAPABILITIES= 4'h2,
    OP_UPLOAD      = 4'h3,
    OP_ACT_GEMV    = 4'h4,
    OP_READOUT     = 4'h5,
    OP_STATUS      = 4'h6,
    OP_RESET       = 4'h7,
    OP_COUNTERS    = 4'h8,
    OP_FUSED_EXPERT_GEMV = 4'h9
  } opcode_e;

  // -- command flags (mirror csrc/pud_abi.h) ------------------------------
  localparam logic [31:0] FLAG_ACCUMULATE      = 32'h1;
  localparam logic [31:0] FLAG_ROUTING_WEIGHTS = 32'h2;

  // -- CSR byte offsets (mirror csrc/pud_abi.h) ---------------------------
  localparam logic [15:0] CSR_MAGIC        = 16'h000;
  localparam logic [15:0] CSR_VERSION      = 16'h004;
  localparam logic [15:0] CSR_CAPABILITIES = 16'h008;
  localparam logic [15:0] CSR_STATUS       = 16'h00C;
  localparam logic [15:0] CSR_CMD_OPCODE   = 16'h010;
  localparam logic [15:0] CSR_CMD_ROWS     = 16'h014;
  localparam logic [15:0] CSR_CMD_COLS     = 16'h018;
  localparam logic [15:0] CSR_CMD_HANDLE_LO= 16'h01C;
  localparam logic [15:0] CSR_CMD_HANDLE_HI= 16'h020;
  localparam logic [15:0] CSR_CMD_ACT_LO   = 16'h024;
  localparam logic [15:0] CSR_CMD_ACT_HI   = 16'h028;
  localparam logic [15:0] CSR_CMD_OUT_LO   = 16'h02C;
  localparam logic [15:0] CSR_CMD_OUT_HI   = 16'h030;
  localparam logic [15:0] CSR_CMD_FLAGS    = 16'h034;
  localparam logic [15:0] CSR_CMD_GO       = 16'h038;
  localparam logic [15:0] CSR_IRQ_STATUS   = 16'h03C;
  localparam logic [15:0] CSR_IRQ_CLEAR    = 16'h040;
  localparam logic [15:0] CSR_COUNT_BYTES_LO = 16'h044;
  localparam logic [15:0] CSR_COUNT_BYTES_HI = 16'h048;
  localparam logic [15:0] CSR_COUNT_MACS_LO  = 16'h04C;
  localparam logic [15:0] CSR_COUNT_MACS_HI  = 16'h050;
  localparam logic [15:0] CSR_COUNT_CYCLES_LO= 16'h054;
  localparam logic [15:0] CSR_COUNT_CYCLES_HI= 16'h058;

  // -- internal command descriptor (host_if -> queue -> engine) -----------
  typedef struct packed {
    opcode_e          opcode;
    logic [31:0]      rows;
    logic [31:0]      cols;
    logic [31:0]      flags;
    logic [63:0]      weight_handle;
    logic [63:0]      act_addr;
    logic [63:0]      out_addr;
    logic [63:0]      user;
  } cmd_t;

  // -- status bits --------------------------------------------------------
  localparam int ST_BUSY  = 0;
  localparam int ST_DONE  = 1;
  localparam int ST_ERROR = 2;
  localparam int ST_ECC   = 3;

  function automatic logic [31:0] ceil_div(input logic [31:0] a,
                                           input logic [31:0] b);
    ceil_div = (b == 0) ? 32'd0 : (a + b - 32'd1) / b;
  endfunction

  function automatic logic [31:0] mac_steps(input logic [31:0] cols);
    mac_steps = ceil_div(cols, MAC_LANES[31:0]);
  endfunction

  function automatic logic [31:0] groups(input logic [31:0] rows);
    groups = ceil_div(rows, ROWS_PER_GROUP[31:0]);
  endfunction

endpackage

`default_nettype wire
