// PUD digital<->analog boundary port.
//
// This module is the ONLY seam between the synthesizable digital subsystem and
// the die-side sense-amplifier MAC. Everything on the `mac_req` / `mac_*_sel`
// side drives the vendor analog periphery; `mac_result*` comes back from it.
// The analog MAC is a black box. It is not modeled, simulated, or claimed to
// exist without vendor silicon (docs/HW_PIM.md).
//
// Digital job here is narrow and real: select the MAC_LANES-wide activation
// slice for the current step, hold it stable for the analog row activation,
// and register the returned partial word along with its row and step tags.
//
// STATUS: DESIGNED. Synthesizable; not functionally verified on this machine.
`timescale 1ns/1ps
`default_nettype none

module pud_mac_port #(
  parameter int ACT_W     = 16,
  parameter int RES_W     = 32,
  parameter int MAC_LANES = 64
) (
  input  logic                          clk,
  input  logic                          rst_n,

  // Command-side controls from pud_controller.
  input  logic                          mac_en,
  input  logic [31:0]                   mac_step,
  input  logic [31:0]                   group_row_base,

  // Activation slice for the current step, fetched from device memory by the
  // engine and presented here one MAC_LANES-wide beat at a time.
  input  logic                          act_valid,
  input  logic [MAC_LANES*ACT_W-1:0]    act_data,

  // Analog boundary (drive to vendor periphery).
  output logic                          mac_req,
  output logic [31:0]                   mac_row_sel,
  output logic [31:0]                   mac_step_sel,
  output logic [MAC_LANES*ACT_W-1:0]    mac_act,

  // Analog boundary (return from vendor periphery).
  input  logic                          mac_result_valid,
  input  logic [RES_W-1:0]              mac_result,
  input  logic [31:0]                   mac_result_row,
  input  logic [31:0]                   mac_result_step,

  // Digital result stream to the readout accumulator.
  output logic                          result_valid,
  output logic [RES_W-1:0]              result_data,
  output logic [31:0]                   result_row,
  output logic [31:0]                   result_step
);

  // Capture the activation slice when the engine hands it over, and hold it
  // through the activation window so the analog side sees stable inputs.
  logic [MAC_LANES*ACT_W-1:0] act_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      act_q <= '0;
    end else if (act_valid) begin
      act_q <= act_data;
    end
  end

  // The periphery activates the whole ROWS_PER_GROUP block starting at
  // group_row_base and returns one digitized partial per (row, step). Results
  // arrive row-major: for a row, its partials stream in ascending step order.
  assign mac_req      = mac_en;
  assign mac_row_sel  = group_row_base;
  assign mac_step_sel = mac_step;
  assign mac_act      = act_q;

  // Register the returned partial word one cycle to break the analog combinational
  // path; the tag (row, step) travels with it so readout can flush per row.
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      result_valid <= 1'b0;
      result_data  <= '0;
      result_row   <= '0;
      result_step  <= '0;
    end else begin
      result_valid <= mac_result_valid;
      if (mac_result_valid) begin
        result_data <= mac_result;
        result_row  <= mac_result_row;
        result_step <= mac_result_step;
      end
    end
  end

endmodule

`default_nettype wire
