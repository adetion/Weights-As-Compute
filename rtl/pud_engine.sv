// PUD GEMV engine.
//
// One engine executes a single ACT_GEMV command against device-resident
// weights: it uses pud_controller as the DRAM cycle sequencer, fetches
// activation slices from device memory (act_addr in the command), drives the
// analog MAC boundary through pud_mac_port, accumulates returned partials in
// pud_readout, and streams completed rows back to device memory (out_addr).
//
// Only the activation vector enters and the result vector leaves; the weight
// tile identified by cmd.weight_handle stays on the device. This is the
// structural property that distinguishes the PUD path from a host-side GEMV.
//
// Activation fetch is open-loop: one MAC_LANES-wide beat is requested per MAC
// step and must return within the controller's T_RCD/T_MAC budget. The memory
// subsystem that meets this budget is specified in docs/HW_FPGA.md.
//
// STATUS: DESIGNED. Synthesizable; not functionally verified on this machine.
`timescale 1ns/1ps
`default_nettype none

module pud_engine #(
  parameter int BANKS         = pud_pkg::BANKS,
  parameter int ROWS_PARALLEL = pud_pkg::ROWS_PARALLEL,
  parameter int MAC_LANES     = pud_pkg::MAC_LANES,
  parameter int T_RCD         = pud_pkg::T_RCD,
  parameter int T_MAC         = pud_pkg::T_MAC,
  parameter int T_RP          = pud_pkg::T_RP,
  parameter int ACT_W         = pud_pkg::ACT_W,
  parameter int RES_W         = pud_pkg::RES_W
) (
  input  logic        clk,
  input  logic        rst_n,

  input  logic        start,       // one-cycle pulse latches `cmd`
  input  pud_pkg::cmd_t cmd,
  output logic        ready,       // idle, will accept a start this cycle

  // Activation fetch from device memory (one beat per MAC step).
  output logic                     act_req,
  output logic [63:0]              act_addr,
  input  logic                     act_valid,
  input  logic [MAC_LANES*ACT_W-1:0] act_data,

  // Analog MAC boundary.
  output logic                     mac_req,
  output logic [31:0]              mac_row_sel,
  output logic [31:0]              mac_step_sel,
  output logic [MAC_LANES*ACT_W-1:0] mac_act,
  input  logic                     mac_result_valid,
  input  logic [RES_W-1:0]         mac_result,
  input  logic [31:0]              mac_result_row,
  input  logic [31:0]              mac_result_step,

  // Completed result stream to device memory.
  output logic                     res_valid,
  output logic [RES_W-1:0]         res_data,
  output logic [63:0]              res_addr,

  // Completion and accounting.
  output logic                     done,
  output logic                     error,
  output logic [31:0]              cycles,
  output logic [63:0]              interface_bytes,
  output logic [63:0]              macs
);

  localparam int BEAT_BYTES = (MAC_LANES * ACT_W) / 8;
  localparam int RES_BYTES  = RES_W / 8;
  localparam int ROWS_PER_GROUP = ROWS_PARALLEL * BANKS;

  pud_pkg::cmd_t cmd_q;

  // -- controller --------------------------------------------------------
  logic        ctrl_act, ctrl_pre, ctrl_mac_en, ctrl_done, ctrl_idle;
  logic [31:0] ctrl_mac_step, ctrl_group, ctrl_cycles;

  pud_controller #(
    .BANKS         (BANKS),
    .ROWS_PARALLEL (ROWS_PARALLEL),
    .MAC_LANES     (MAC_LANES),
    .T_RCD         (T_RCD),
    .T_MAC         (T_MAC),
    .T_RP          (T_RP)
  ) u_ctrl (
    .clk         (clk),
    .rst_n       (rst_n),
    .start       (start),
    .rows        (cmd.rows),
    .cols        (cmd.cols),
    .act         (ctrl_act),
    .pre         (ctrl_pre),
    .mac_en      (ctrl_mac_en),
    .mac_step    (ctrl_mac_step),
    .group       (ctrl_group),
    .done        (ctrl_done),
    .idle        (ctrl_idle),
    .cycle_count (ctrl_cycles)
  );

  wire [31:0] step_count = pud_pkg::mac_steps(cmd_q.cols);

  // -- command latch -----------------------------------------------------
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cmd_q <= '0;
    end else if (start && ready) begin
      cmd_q <= cmd;
    end
  end

  // Ready exactly when the sequencer is idle; the queue only issues then, so a
  // start pulse can never race the controller's FINISH->IDLE transition.
  assign ready = ctrl_idle;

  // -- activation beat tracking -----------------------------------------
  logic        beat_done;
  logic [31:0] step_q, group_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      beat_done <= 1'b0;
      step_q    <= '0;
      group_q   <= '0;
    end else if (ctrl_mac_en) begin
      if ((ctrl_mac_step != step_q) || (ctrl_group != group_q)) begin
        step_q    <= ctrl_mac_step;
        group_q   <= ctrl_group;
        beat_done <= 1'b0;
      end else if (act_valid) begin
        beat_done <= 1'b1;
      end
    end
  end

  assign act_req  = ctrl_mac_en && !beat_done && !act_valid;
  assign act_addr = cmd_q.act_addr + ({32'd0, ctrl_mac_step} * BEAT_BYTES);

  // -- analog boundary ---------------------------------------------------
  logic             mac_port_result_valid;
  logic [RES_W-1:0] mac_port_result_data;
  logic [31:0]      mac_port_result_row;
  logic [31:0]      mac_port_result_step;
  logic [31:0]      out_row;

  pud_mac_port #(
    .ACT_W     (ACT_W),
    .RES_W     (RES_W),
    .MAC_LANES (MAC_LANES)
  ) u_mac (
    .clk              (clk),
    .rst_n            (rst_n),
    .mac_en           (ctrl_mac_en),
    .mac_step         (ctrl_mac_step),
    .group_row_base   (ctrl_group * ROWS_PER_GROUP),
    .act_valid        (act_valid),
    .act_data         (act_data),
    .mac_req          (mac_req),
    .mac_row_sel      (mac_row_sel),
    .mac_step_sel     (mac_step_sel),
    .mac_act          (mac_act),
    .mac_result_valid (mac_result_valid),
    .mac_result       (mac_result),
    .mac_result_row   (mac_result_row),
    .mac_result_step  (mac_result_step),
    .result_valid     (mac_port_result_valid),
    .result_data      (mac_port_result_data),
    .result_row       (mac_port_result_row),
    .result_step      (mac_port_result_step)
  );

  // -- readout -----------------------------------------------------------
  wire flush = mac_port_result_valid && (mac_port_result_step + 32'd1 == step_count);

  pud_readout #(
    .RES_W (RES_W),
    .ACC_W (64)
  ) u_readout (
    .clk       (clk),
    .rst_n     (rst_n),
    .in_data   (mac_port_result_data),
    .in_valid  (mac_port_result_valid),
    .in_row    (mac_port_result_row),
    .flush     (flush),
    .out_data  (res_data),
    .out_valid (res_valid),
    .out_row   (out_row)
  );

  assign res_addr = cmd_q.out_addr + ({32'd0, out_row} * RES_BYTES);

  // -- completion / accounting ------------------------------------------
  assign done            = ctrl_done;
  assign error           = 1'b0;  // ECC/error elevation is a status hook (see pud_status_refresh)
  assign cycles          = ctrl_cycles;
  assign interface_bytes = ({32'd0, cmd_q.cols} * BEAT_BYTES)
                         + ({32'd0, cmd_q.rows} * RES_BYTES);
  assign macs            = {32'd0, cmd_q.rows} * {32'd0, cmd_q.cols};

endmodule

`default_nettype wire
