// Digital reference for the fused routed expert: SwiGLU + routing weight.
//
// Streams one output element per cycle:
//   act_q  = silu(gate_q) * up_q          (SwiGLU, Q(16).16 fixed point)
//   acc_q += act_q * route_q              (weighted expert contribution)
//
// `start` clears the accumulator; `flush` pulses `out_valid` with the current
// accumulator. The host/die sequencer runs one instance per expert and sums the
// flushes, or reuses one instance across experts of a layer.
//
// IMPORTANT: this is a fixed-point *digital reference*, not an IEEE-754
// datapath. Inputs are Q(16).16 words produced by a converter that is out of
// scope here; SiLU is a 17-entry nearest-point LUT on [-4, 4] with linear
// extrapolation outside (silu(x) ~ x for x >= 4, ~ 0 for x <= -4). Multiplies
// truncate the high bits instead of saturating. Values are only as good as that
// fixed-point contract.
//
// The fused command encoding is DESIGNED in docs/PUD_SPEC.md
// (FUSED_EXPERT_GEMV). No simulation runs on this machine; status is DESIGNED.
`timescale 1ns/1ps
`default_nettype none

module pud_expert_fuse #(
  parameter int W     = 32,   // Q16.16 element width
  parameter int ACC_W = 64,   // accumulator width
  parameter int FRAC  = 16    // fractional bits
) (
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    start,
  input  logic                    in_valid,
  input  logic signed [W-1:0]     gate_q,
  input  logic signed [W-1:0]     up_q,
  input  logic signed [W-1:0]     route_q,
  input  logic                    flush,
  output logic                    in_ready,
  output logic                    out_valid,
  output logic signed [ACC_W-1:0] acc_q
);

  // silu(x) at x = -4.0, -3.5, ..., 4.0 in Q16.16 (nearest point).
  // A case function, not an array: portable across the static yosys gate.
  function automatic logic signed [W-1:0] silu_lut(input int idx);
    begin
      case (idx)
        0:       silu_lut = -32'sd4715;
        1:       silu_lut = -32'sd6724;
        2:       silu_lut = -32'sd9324;
        3:       silu_lut = -32'sd12429;
        4:       silu_lut = -32'sd15624;
        5:       silu_lut = -32'sd17933;
        6:       silu_lut = -32'sd17625;
        7:       silu_lut = -32'sd12371;
        8:       silu_lut = 32'sd0;
        9:       silu_lut = 32'sd20397;
        10:      silu_lut = 32'sd47911;
        11:      silu_lut = 32'sd80371;
        12:      silu_lut = 32'sd115448;
        13:      silu_lut = 32'sd151411;
        14:      silu_lut = 32'sd187284;
        15:      silu_lut = 32'sd222652;
        16:      silu_lut = 32'sd257429;
        default: silu_lut = '0;
      endcase
    end
  endfunction

  function automatic logic signed [W-1:0] silu_q(
    input logic signed [W-1:0] g
  );
    logic signed [W+1:0] shifted;
    int idx;
    begin
      shifted = g + (4 <<< FRAC);
      idx     = shifted >>> (FRAC - 1);   // 0.5 grid step
      if (g >= (4 <<< FRAC)) begin
        silu_q = g;                        // silu(x) ~ x for x >= 4
      end else if (g <= -(4 <<< FRAC)) begin
        silu_q = '0;                       // silu(x) ~ 0 for x <= -4
      end else begin
        if (idx < 0)  idx = 0;
        if (idx > 16) idx = 16;
        silu_q = silu_lut(idx);
      end
    end
  endfunction

  logic signed [W-1:0]        silu_val;
  logic signed [2*W-1:0]      act_full, contrib_full;
  logic signed [W-1:0]        act_q, contrib_q;

  assign silu_val    = silu_q(gate_q);
  assign act_full    = silu_val * up_q;
  assign act_q       = act_full[FRAC +: W];
  assign contrib_full = act_q * route_q;
  assign contrib_q   = contrib_full[FRAC +: W];

  assign in_ready = 1'b1;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      acc_q     <= '0;
      out_valid <= 1'b0;
    end else begin
      out_valid <= flush;
      if (start) begin
        acc_q <= '0;
      end else if (in_valid) begin
        acc_q <= acc_q + {{(ACC_W-W){contrib_q[W-1]}}, contrib_q};
      end
    end
  end

endmodule

`default_nettype wire
