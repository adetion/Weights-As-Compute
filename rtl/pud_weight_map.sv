// PUD device-resident weight map: weight handle -> layer/expert/tile and
// tile -> (bank, row, column) placement.
//
// Weights never cross the host interface. The host only passes a 64-bit handle;
// this module decodes it into the physical tile coordinates the row-buffer MAC
// will address. The handle bit layout is authoritative in
// configs/pud_hw.json `weight_handle` and enforced by tests/test_pud_params.py.
//
// Handle layout (little-endian slice): [tile_bits-1:0] tile,
// [tile_bits+expert_bits-1:tile_bits] expert, then layer.
//
// STATUS: DESIGNED. Synthesizable; not functionally verified on this machine.
`timescale 1ns/1ps
`default_nettype none

module pud_weight_map #(
  parameter int LAYER_BITS  = 6,
  parameter int EXPERT_BITS = 8,
  parameter int TILE_BITS   = 14,
  parameter int BANK_BITS   = 5,
  parameter int ROW_BITS    = 17,
  parameter int COL_BITS    = 11
) (
  input  logic [63:0]            weight_handle,
  output logic [LAYER_BITS-1:0]  layer,
  output logic [EXPERT_BITS-1:0] expert,
  output logic [TILE_BITS-1:0]   tile,
  output logic [BANK_BITS-1:0]   bank_sel,
  output logic [ROW_BITS-1:0]    row_sel,
  output logic [COL_BITS-1:0]    col_base
);

  localparam int EXPERT_LSB = TILE_BITS;
  localparam int LAYER_LSB  = TILE_BITS + EXPERT_BITS;

  assign tile   = weight_handle[TILE_BITS-1:0];
  assign expert = weight_handle[LAYER_LSB-1:EXPERT_LSB];
  assign layer  = weight_handle[LAYER_LSB+LAYER_BITS-1:LAYER_LSB];

  // One weight tile occupies one bank at a time. Tiles are striped across the
  // banks so consecutive tiles land in consecutive banks, and the tile quotient
  // selects the DRAM row within each bank.
  assign bank_sel = tile[BANK_BITS-1:0];
  assign row_sel  = tile[TILE_BITS-1:BANK_BITS];
  assign col_base = '0;

endmodule

`default_nettype wire
