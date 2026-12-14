// PUD host interface: AXI4-Lite CSR slave, command assembly, and interrupt.
//
// The host writes a 48-byte command through the CSR window (the same field
// order as csrc/pud_abi.h / sdq/pud/protocol.py), then writes CSR_CMD_GO.
// This module assembles a pud_pkg::cmd_t and hands it to the queue. Bulk data
// movement is out of band: activations are read and results written through the
// device memory system at act_addr / out_addr (DMA), never through this window.
//
// CAPABILITIES reports COUNTERS only. The MAC capability bit stays clear unless
// a vendor die-side MAC is populated; this digital subsystem does not set it.
//
// STATUS: DESIGNED. Synthesizable; not functionally verified on this machine.
`timescale 1ns/1ps
`default_nettype none

module pud_host_if #(
  parameter int ADDR_BITS = pud_pkg::CSR_ADDR_BITS,
  parameter int DATA_BITS = pud_pkg::CSR_DATA_BITS,
  parameter logic [31:0] CAPS = 32'h2  // COUNTERS; MAC bit set only with vendor die
) (
  input  logic        clk,
  input  logic        rst_n,

  // AXI4-Lite slave.
  input  logic [ADDR_BITS-1:0]       s_axi_awaddr,
  input  logic                       s_axi_awvalid,
  output logic                       s_axi_awready,
  input  logic [DATA_BITS-1:0]       s_axi_wdata,
  input  logic [DATA_BITS/8-1:0]     s_axi_wstrb,
  input  logic                       s_axi_wvalid,
  output logic                       s_axi_wready,
  output logic [1:0]                 s_axi_bresp,
  output logic                       s_axi_bvalid,
  input  logic                       s_axi_bready,
  input  logic [ADDR_BITS-1:0]       s_axi_araddr,
  input  logic                       s_axi_arvalid,
  output logic                       s_axi_arready,
  output logic [DATA_BITS-1:0]       s_axi_rdata,
  output logic [1:0]                 s_axi_rresp,
  output logic                       s_axi_rvalid,
  input  logic                       s_axi_rready,

  // Command push to pud_cmd_queue.
  output pud_pkg::cmd_t cmd_out,
  output logic          cmd_valid,
  input  logic          cmd_ready,

  // Device status / counters.
  input  logic [3:0]    status_in,
  input  logic [63:0]   count_bytes_in,
  input  logic [63:0]   count_macs_in,
  input  logic [63:0]   count_cycles_in,

  // Interrupt.
  input  logic          irq_set,
  input  logic [3:0]    irq_src,
  output logic          irq
);

  localparam logic [31:0] MAGIC_CONST   = 32'h50554431;  // "PUD1"
  localparam logic [31:0] VERSION_CONST = 32'd1;

  // Command staging registers.
  logic [31:0] opcode_q, rows_q, cols_q, flags_q;
  logic [31:0] handle_lo_q, handle_hi_q;
  logic [31:0] act_lo_q, act_hi_q;
  logic [31:0] out_lo_q, out_hi_q;

  // Interrupt state.
  logic [3:0]  irq_status_q;

  // Write channel bookkeeping.
  logic              aw_pending, w_pending;
  logic [ADDR_BITS-1:0] awaddr_q;
  logic [DATA_BITS-1:0] wdata_q;
  logic              bvalid_q;
  logic              cmd_pending;
  logic              rvalid_q;
  logic [DATA_BITS-1:0] rdata_q;

  assign s_axi_awready = ~aw_pending && ~bvalid_q;
  assign s_axi_wready  = ~w_pending  && ~bvalid_q;
  assign s_axi_bvalid  = bvalid_q;
  assign s_axi_bresp   = 2'b00;
  assign s_axi_arready = ~rvalid_q;
  assign s_axi_rvalid  = rvalid_q;
  assign s_axi_rresp   = 2'b00;
  assign s_axi_rdata   = rdata_q;

  assign irq     = |irq_status_q;
  assign cmd_valid = cmd_pending;

  always_comb begin
    cmd_out = '0;
    cmd_out.opcode        = pud_pkg::opcode_e'(opcode_q[3:0]);
    cmd_out.rows          = rows_q;
    cmd_out.cols          = cols_q;
    cmd_out.flags         = flags_q;
    cmd_out.weight_handle = {handle_hi_q, handle_lo_q};
    cmd_out.act_addr      = {act_hi_q, act_lo_q};
    cmd_out.out_addr      = {out_hi_q, out_lo_q};
    cmd_out.user          = 64'd0;
  end

  // -- write application -------------------------------------------------
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      aw_pending  <= 1'b0;
      w_pending   <= 1'b0;
      bvalid_q    <= 1'b0;
      awaddr_q    <= '0;
      wdata_q     <= '0;
      opcode_q    <= '0;
      rows_q      <= '0;
      cols_q      <= '0;
      flags_q     <= '0;
      handle_lo_q <= '0;
      handle_hi_q <= '0;
      act_lo_q    <= '0;
      act_hi_q    <= '0;
      out_lo_q    <= '0;
      out_hi_q    <= '0;
      irq_status_q<= '0;
      cmd_pending <= 1'b0;
    end else begin
      // Capture AXI address and data phases independently.
      if (s_axi_awvalid && s_axi_awready) begin
        aw_pending <= 1'b1;
        awaddr_q   <= s_axi_awaddr;
      end
      if (s_axi_wvalid && s_axi_wready) begin
        w_pending <= 1'b1;
        wdata_q   <= s_axi_wdata;
      end

      if (aw_pending && w_pending) begin
        case (awaddr_q)
          pud_pkg::CSR_CMD_OPCODE:    opcode_q    <= wdata_q;
          pud_pkg::CSR_CMD_ROWS:      rows_q      <= wdata_q;
          pud_pkg::CSR_CMD_COLS:      cols_q      <= wdata_q;
          pud_pkg::CSR_CMD_FLAGS:     flags_q     <= wdata_q;
          pud_pkg::CSR_CMD_HANDLE_LO: handle_lo_q <= wdata_q;
          pud_pkg::CSR_CMD_HANDLE_HI: handle_hi_q <= wdata_q;
          pud_pkg::CSR_CMD_ACT_LO:    act_lo_q    <= wdata_q;
          pud_pkg::CSR_CMD_ACT_HI:    act_hi_q    <= wdata_q;
          pud_pkg::CSR_CMD_OUT_LO:    out_lo_q    <= wdata_q;
          pud_pkg::CSR_CMD_OUT_HI:    out_hi_q    <= wdata_q;
          pud_pkg::CSR_CMD_GO:        cmd_pending <= 1'b1;
          pud_pkg::CSR_IRQ_CLEAR:     irq_status_q<= '0;
          default: ; // read-only / reserved: ignore
        endcase
        aw_pending <= 1'b0;
        w_pending  <= 1'b0;
        bvalid_q   <= 1'b1;
      end
      if (bvalid_q && s_axi_bready) begin
        bvalid_q <= 1'b0;
      end

      if (cmd_pending && cmd_ready) begin
        cmd_pending <= 1'b0;
      end

      if (irq_set) begin
        irq_status_q <= irq_status_q | irq_src;
      end
    end
  end

  // -- read path ---------------------------------------------------------
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rvalid_q <= 1'b0;
      rdata_q  <= '0;
    end else begin
      if (s_axi_arvalid && s_axi_arready) begin
        rvalid_q <= 1'b1;
        case (s_axi_araddr)
          pud_pkg::CSR_MAGIC:           rdata_q <= MAGIC_CONST;
          pud_pkg::CSR_VERSION:         rdata_q <= VERSION_CONST;
          pud_pkg::CSR_CAPABILITIES:    rdata_q <= CAPS;
          pud_pkg::CSR_STATUS:          rdata_q <= {28'd0, status_in};
          pud_pkg::CSR_IRQ_STATUS:      rdata_q <= {28'd0, irq_status_q};
          pud_pkg::CSR_COUNT_BYTES_LO:  rdata_q <= count_bytes_in[31:0];
          pud_pkg::CSR_COUNT_BYTES_HI:  rdata_q <= count_bytes_in[63:32];
          pud_pkg::CSR_COUNT_MACS_LO:   rdata_q <= count_macs_in[31:0];
          pud_pkg::CSR_COUNT_MACS_HI:   rdata_q <= count_macs_in[63:32];
          pud_pkg::CSR_COUNT_CYCLES_LO: rdata_q <= count_cycles_in[31:0];
          pud_pkg::CSR_COUNT_CYCLES_HI: rdata_q <= count_cycles_in[63:32];
          pud_pkg::CSR_CMD_OPCODE:      rdata_q <= opcode_q;
          pud_pkg::CSR_CMD_ROWS:        rdata_q <= rows_q;
          pud_pkg::CSR_CMD_COLS:        rdata_q <= cols_q;
          pud_pkg::CSR_CMD_FLAGS:       rdata_q <= flags_q;
          pud_pkg::CSR_CMD_HANDLE_LO:   rdata_q <= handle_lo_q;
          pud_pkg::CSR_CMD_HANDLE_HI:   rdata_q <= handle_hi_q;
          pud_pkg::CSR_CMD_ACT_LO:      rdata_q <= act_lo_q;
          pud_pkg::CSR_CMD_ACT_HI:      rdata_q <= act_hi_q;
          pud_pkg::CSR_CMD_OUT_LO:      rdata_q <= out_lo_q;
          pud_pkg::CSR_CMD_OUT_HI:      rdata_q <= out_hi_q;
          default:                      rdata_q <= 32'd0;
        endcase
      end else if (rvalid_q && s_axi_rready) begin
        rvalid_q <= 1'b0;
      end
    end
  end

endmodule

`default_nettype wire
