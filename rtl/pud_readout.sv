// PUD readout accumulator.
//
// The analog periphery returns one digitized partial word per MAC step. This
// block sums those partials for a row in a wide two's-complement accumulator
// and emits the completed row when the engine pulses `flush` on the final step.
//
// Numeric contract: `in_data` is a signed RES_W ADC word; the sum is kept in
// ACC_W bits (64 by default) so 2^31 partials of full scale cannot overflow in
// practice. The emitted RES_W word is the truncated sum; the host applies the
// documented per-tile ADC scale to reconstruct fp32. No floating-point math is
// performed here, so nothing about the die-side MAC's numeric behavior is
// implied. See docs/HW_PIM.md for the ADC/scale contract.
//
// STATUS: DESIGNED. Synthesizable; not functionally verified on this machine.
`timescale 1ns/1ps
`default_nettype none

module pud_readout #(
  parameter int RES_W = 32,
  parameter int ACC_W = 64
) (
  input  logic            clk,
  input  logic            rst_n,

  input  logic [RES_W-1:0] in_data,
  input  logic             in_valid,
  input  logic [31:0]      in_row,
  input  logic             flush,

  output logic [RES_W-1:0] out_data,
  output logic             out_valid,
  output logic [31:0]      out_row
);

  logic signed [ACC_W-1:0] acc;
  wire  signed [ACC_W-1:0] ext = $signed({{(ACC_W-RES_W){in_data[RES_W-1]}}, in_data});
  wire  signed [ACC_W-1:0] acc_next = in_valid ? (acc + ext) : acc;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      acc       <= '0;
      out_valid <= 1'b0;
      out_data  <= '0;
      out_row   <= '0;
    end else begin
      out_valid <= 1'b0;
      if (flush) begin
        out_data  <= acc_next[RES_W-1:0];
        out_row   <= in_row;
        out_valid <= 1'b1;
        acc       <= '0;
      end else if (in_valid) begin
        acc <= acc_next;
      end
    end
  end

endmodule

`default_nettype wire
