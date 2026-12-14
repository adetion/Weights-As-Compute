// PUD command controller: synthesizable digital sequencer only.
//
// One `start` pulse issues a single GEMV-shaped request (rows x cols). The
// controller broadcasts ACT to BANKS banks, waits T_RCD, pulses mac_en for each
// MAC step over MAC_LANES columns, then PRE, waits T_RP, and repeats per
// output-row group. The die-side sense-amp MAC is a black box; no analog
// behavior is modeled here. See docs/PUD_SPEC.md.
`timescale 1ns/1ps
`default_nettype none

module pud_controller #(
  parameter int BANKS         = 32,
  parameter int ROWS_PARALLEL = 8,
  parameter int MAC_LANES     = 64,
  parameter int T_RCD         = 4,
  parameter int T_MAC         = 1,
  parameter int T_RP          = 4
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic [31:0] rows,
  input  logic [31:0] cols,
  output logic        act,
  output logic        pre,
  output logic        mac_en,
  output logic [31:0] mac_step,
  output logic [31:0] group,
  output logic        done,
  output logic        idle,
  output logic [31:0] cycle_count
);

  typedef enum logic [1:0] {IDLE, RUN, FINISH} state_t;
  state_t state;

  localparam int ROWS_PER_GROUP = ROWS_PARALLEL * BANKS;

  logic [31:0] rows_q, cols_q;
  logic [31:0] cyc, grp, t;

  function automatic logic [31:0] ceil_div(input logic [31:0] a, input logic [31:0] b);
    ceil_div = (b == 0) ? 32'd0 : (a + b - 32'd1) / b;
  endfunction

  wire [31:0] mac_steps  = ceil_div(cols_q, MAC_LANES);
  wire [31:0] groups     = ceil_div(rows_q, ROWS_PER_GROUP);
  wire [31:0] mac_span   = mac_steps * T_MAC;
  wire [31:0] per_group  = T_RCD + mac_span + T_RP;
  wire [31:0] mac_off    = T_RCD + mac_span;

  assign act         = (state == RUN) && (t == 32'd0);
  assign mac_en      = (state == RUN) && (t >= T_RCD) && (t < mac_off);
  assign mac_step    = (t >= T_RCD) ? (t - T_RCD) / T_MAC : 32'd0;
  assign pre         = (state == RUN) && (t == mac_off);
  assign group       = grp;
  assign done        = (state == FINISH);
  assign idle        = (state == IDLE);
  assign cycle_count = cyc;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state  <= IDLE;
      rows_q <= 32'd0;
      cols_q <= 32'd0;
      cyc    <= 32'd0;
      grp    <= 32'd0;
      t      <= 32'd0;
    end else begin
      unique case (state)
        IDLE: begin
          if (start) begin
            rows_q <= rows;
            cols_q <= cols;
            cyc    <= 32'd0;
            grp    <= 32'd0;
            t      <= 32'd0;
            state  <= RUN;
          end
        end
        RUN: begin
          cyc <= cyc + 32'd1;
          if (t + 32'd1 == per_group) begin
            t   <= 32'd0;
            grp <= grp + 32'd1;
            if (grp + 32'd1 == groups) state <= FINISH;
          end else begin
            t <= t + 32'd1;
          end
        end
        FINISH: begin
          if (!start) state <= IDLE;
        end
        default: state <= IDLE;
      endcase
    end
  end

endmodule

`default_nettype wire
