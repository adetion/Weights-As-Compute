// PUD top: host CSR + command queue + multi-engine GEMV subsystem.
//
// Wiring only:
//   AXI4-Lite CSR -> pud_host_if -> pud_cmd_queue -> pud_engine[N]
//   pud_engine analog boundary <-> vendor die-side MAC (exported ports)
//   pud_engine activation/result streams <-> device memory / DMA (exported)
//   per-engine done -> pud_status_refresh -> STATUS/IRQ/refresh hook
//   pud_expert_fuse Q16.16 SwiGLU accumulator <-> memory-side harness (exported)
//
// The die-side analog MAC and the DDR array are NOT part of this module. They
// are the vendor gate (docs/HW_PIM.md); on an FPGA near-memory board the MAC
// ports are driven by the memory-side test harness (docs/HW_FPGA.md).
//
// All per-engine buses are flattened so the top is portable across tools.
//
// STATUS: DESIGNED. Synthesizable; not functionally verified on this machine.
`timescale 1ns/1ps
`default_nettype none

module pud_top #(
  parameter int ENGINES    = pud_pkg::MAX_ENGINES,
  parameter int DEPTH      = 8,
  parameter int ADDR_BITS  = pud_pkg::CSR_ADDR_BITS,
  parameter int DATA_BITS  = pud_pkg::CSR_DATA_BITS,
  parameter int MAC_LANES  = pud_pkg::MAC_LANES,
  parameter int ACT_W      = pud_pkg::ACT_W,
  parameter int RES_W      = pud_pkg::RES_W
) (
  input  logic        clk,
  input  logic        rst_n,

  // AXI4-Lite CSR slave.
  input  logic [ADDR_BITS-1:0]   s_axi_awaddr,
  input  logic                   s_axi_awvalid,
  output logic                   s_axi_awready,
  input  logic [DATA_BITS-1:0]   s_axi_wdata,
  input  logic [DATA_BITS/8-1:0] s_axi_wstrb,
  input  logic                   s_axi_wvalid,
  output logic                   s_axi_wready,
  output logic [1:0]             s_axi_bresp,
  output logic                   s_axi_bvalid,
  input  logic                   s_axi_bready,
  input  logic [ADDR_BITS-1:0]   s_axi_araddr,
  input  logic                   s_axi_arvalid,
  output logic                   s_axi_arready,
  output logic [DATA_BITS-1:0]   s_axi_rdata,
  output logic [1:0]             s_axi_rresp,
  output logic                   s_axi_rvalid,
  input  logic                   s_axi_rready,

  output logic                   irq,
  output logic                   refresh_req,

  // Activation fetch (one stream per engine) from device memory / DMA.
  output logic [ENGINES-1:0]                   act_req,
  output logic [ENGINES*64-1:0]                act_addr_flat,
  input  logic [ENGINES-1:0]                   act_valid,
  input  logic [ENGINES*MAC_LANES*ACT_W-1:0]   act_data_flat,

  // Analog MAC boundary (exported to vendor periphery / memory-side harness).
  output logic [ENGINES-1:0]                   mac_req,
  output logic [ENGINES*32-1:0]                mac_row_sel_flat,
  output logic [ENGINES*32-1:0]                mac_step_sel_flat,
  output logic [ENGINES*MAC_LANES*ACT_W-1:0]   mac_act_flat,
  input  logic [ENGINES-1:0]                   mac_result_valid,
  input  logic [ENGINES*RES_W-1:0]             mac_result_flat,
  input  logic [ENGINES*32-1:0]                mac_result_row_flat,
  input  logic [ENGINES*32-1:0]                mac_result_step_flat,

  // Result egress to device memory / DMA.
  output logic [ENGINES-1:0]                   res_valid,
  output logic [ENGINES*RES_W-1:0]             res_data_flat,
  output logic [ENGINES*64-1:0]                res_addr_flat,

  // Fused routed expert digital reference (Q16.16), driven by the
  // memory-side harness. The fused command is DESIGNED; the queue does not
  // dispatch it yet, so this boundary is exported for bring-up only.
  input  logic                                 fuse_start,
  input  logic                                 fuse_in_valid,
  input  logic [RES_W-1:0]                     fuse_gate_q,
  input  logic [RES_W-1:0]                     fuse_up_q,
  input  logic [RES_W-1:0]                     fuse_route_q,
  input  logic                                 fuse_flush,
  output logic                                 fuse_in_ready,
  output logic                                 fuse_out_valid,
  output logic [63:0]                          fuse_acc_q
);

  // -- cross-module wires ------------------------------------------------
  pud_pkg::cmd_t cmd_w;
  logic          cmd_valid_w, cmd_ready_w;

  logic [3:0]    status_w;
  logic          irq_pulse_w;
  logic [3:0]    irq_src_w;
  logic [63:0]   acc_bytes, acc_macs, acc_cycles;

  // -- host command path -------------------------------------------------

  pud_host_if #(
    .ADDR_BITS (ADDR_BITS),
    .DATA_BITS (DATA_BITS)
  ) u_host_if (
    .clk            (clk),
    .rst_n          (rst_n),
    .s_axi_awaddr   (s_axi_awaddr),
    .s_axi_awvalid  (s_axi_awvalid),
    .s_axi_awready  (s_axi_awready),
    .s_axi_wdata    (s_axi_wdata),
    .s_axi_wstrb    (s_axi_wstrb),
    .s_axi_wvalid   (s_axi_wvalid),
    .s_axi_wready   (s_axi_wready),
    .s_axi_bresp    (s_axi_bresp),
    .s_axi_bvalid   (s_axi_bvalid),
    .s_axi_bready   (s_axi_bready),
    .s_axi_araddr   (s_axi_araddr),
    .s_axi_arvalid  (s_axi_arvalid),
    .s_axi_arready  (s_axi_arready),
    .s_axi_rdata    (s_axi_rdata),
    .s_axi_rresp    (s_axi_rresp),
    .s_axi_rvalid   (s_axi_rvalid),
    .s_axi_rready   (s_axi_rready),
    .cmd_out        (cmd_w),
    .cmd_valid      (cmd_valid_w),
    .cmd_ready      (cmd_ready_w),
    .status_in      (status_w),
    .count_bytes_in (acc_bytes),
    .count_macs_in  (acc_macs),
    .count_cycles_in(acc_cycles),
    .irq_set        (irq_pulse_w),
    .irq_src        (irq_src_w),
    .irq            (irq)
  );

  // -- queue / dispatch --------------------------------------------------
  logic [ENGINES-1:0] eng_ready, disp_valid, disp_onehot;
  pud_pkg::cmd_t      disp_cmd;
  logic               queue_empty;
  logic [$clog2(DEPTH+1)-1:0] queue_count;

  pud_cmd_queue #(
    .DEPTH   (DEPTH),
    .ENGINES (ENGINES)
  ) u_queue (
    .clk        (clk),
    .rst_n      (rst_n),
    .push_cmd   (cmd_w),
    .push_valid (cmd_valid_w),
    .push_ready (cmd_ready_w),
    .eng_ready  (eng_ready),
    .disp_valid (disp_valid),
    .disp_cmd   (disp_cmd),
    .disp_onehot(disp_onehot),
    .empty      (queue_empty),
    .count_o    (queue_count)
  );

  // -- engines -----------------------------------------------------------
  logic [ENGINES-1:0]        eng_done, eng_error;
  logic [31:0]               eng_cycles [ENGINES];
  logic [63:0]               eng_iface  [ENGINES];
  logic [63:0]               eng_macs   [ENGINES];

  genvar gi;
  generate
    for (gi = 0; gi < ENGINES; gi = gi + 1) begin : g_eng
      pud_engine #(
        .BANKS         (pud_pkg::BANKS),
        .ROWS_PARALLEL (pud_pkg::ROWS_PARALLEL),
        .MAC_LANES     (MAC_LANES),
        .ACT_W         (ACT_W),
        .RES_W         (RES_W)
      ) u_eng (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (disp_valid[gi]),
        .cmd              (disp_cmd),
        .ready            (eng_ready[gi]),
        .act_req          (act_req[gi]),
        .act_addr         (act_addr_flat[gi*64 +: 64]),
        .act_valid        (act_valid[gi]),
        .act_data         (act_data_flat[gi*MAC_LANES*ACT_W +: MAC_LANES*ACT_W]),
        .mac_req          (mac_req[gi]),
        .mac_row_sel      (mac_row_sel_flat[gi*32 +: 32]),
        .mac_step_sel     (mac_step_sel_flat[gi*32 +: 32]),
        .mac_act          (mac_act_flat[gi*MAC_LANES*ACT_W +: MAC_LANES*ACT_W]),
        .mac_result_valid (mac_result_valid[gi]),
        .mac_result       (mac_result_flat[gi*RES_W +: RES_W]),
        .mac_result_row   (mac_result_row_flat[gi*32 +: 32]),
        .mac_result_step  (mac_result_step_flat[gi*32 +: 32]),
        .res_valid        (res_valid[gi]),
        .res_data         (res_data_flat[gi*RES_W +: RES_W]),
        .res_addr         (res_addr_flat[gi*64 +: 64]),
        .done             (eng_done[gi]),
        .error            (eng_error[gi]),
        .cycles           (eng_cycles[gi]),
        .interface_bytes  (eng_iface[gi]),
        .macs             (eng_macs[gi])
      );
    end
  endgenerate

  // -- accounting --------------------------------------------------------
  logic [63:0] done_iface_sum, done_macs_sum, done_cycles_sum;

  always_comb begin : account
    integer k;
    done_iface_sum  = '0;
    done_macs_sum   = '0;
    done_cycles_sum = '0;
    for (k = 0; k < ENGINES; k = k + 1) begin
      if (eng_done[k]) begin
        done_iface_sum  = done_iface_sum + eng_iface[k];
        done_macs_sum   = done_macs_sum + eng_macs[k];
        done_cycles_sum = done_cycles_sum + eng_cycles[k];
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      acc_bytes  <= '0;
      acc_macs   <= '0;
      acc_cycles <= '0;
    end else begin
      acc_bytes  <= acc_bytes + done_iface_sum;
      acc_macs   <= acc_macs + done_macs_sum;
      acc_cycles <= acc_cycles + done_cycles_sum;
    end
  end

  // -- fused routed expert (digital reference) ---------------------------
  // Q16.16 SwiGLU + routing-weight accumulate. This is a fixed-point digital
  // reference, not the analog sense-amp datapath. It is harness-driven here;
  // dispatching FUSED_EXPERT_GEMV from the command queue is DESIGNED only.
  pud_expert_fuse #(
    .W     (RES_W),
    .ACC_W (64),
    .FRAC  (16)
  ) u_expert_fuse (
    .clk         (clk),
    .rst_n       (rst_n),
    .start       (fuse_start),
    .in_valid    (fuse_in_valid),
    .gate_q      (fuse_gate_q),
    .up_q        (fuse_up_q),
    .route_q     (fuse_route_q),
    .flush       (fuse_flush),
    .in_ready    (fuse_in_ready),
    .out_valid   (fuse_out_valid),
    .acc_q       (fuse_acc_q)
  );

  // -- status / refresh --------------------------------------------------
  logic [31:0] refresh_count_w;
  logic [63:0] done_count_w, error_count_w;

  pud_status_refresh #(
    .ENGINES (ENGINES)
  ) u_status (
    .clk           (clk),
    .rst_n         (rst_n),
    .eng_busy      (~eng_ready),
    .eng_done      (eng_done),
    .eng_error     (eng_error),
    .eng_ecc       ('0),          // ECC source is a vendor-memory hook
    .status        (status_w),
    .irq_pulse     (irq_pulse_w),
    .irq_src       (irq_src_w),
    .refresh_req   (refresh_req),
    .refresh_count (refresh_count_w),
    .done_count    (done_count_w),
    .error_count   (error_count_w)
  );

endmodule

`default_nettype wire
