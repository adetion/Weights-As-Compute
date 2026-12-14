// PUD status aggregation and DRAM refresh insertion hook.
//
// Aggregates per-engine busy/done/error/ECC into the 4-bit STATUS word, counts
// completions and errors, and raises a periodic `refresh_req`. On a real DDR
// device the controller must pause row activation for tREFI refresh windows;
// this block owns the timing hook and exposes it to the memory-integration
// layer described in docs/HW_PIM.md. It does NOT itself stall the engines: that
// wiring belongs to the vendor DRAM/controller integration.
//
// STATUS: DESIGNED. Synthesizable; not functionally verified on this machine.
`timescale 1ns/1ps
`default_nettype none

module pud_status_refresh #(
  parameter int ENGINES        = pud_pkg::MAX_ENGINES,
  parameter int REFRESH_PERIOD = 8192  // cycles between refresh requests
) (
  input  logic        clk,
  input  logic        rst_n,

  input  logic [ENGINES-1:0] eng_busy,
  input  logic [ENGINES-1:0] eng_done,   // one-cycle pulses
  input  logic [ENGINES-1:0] eng_error,
  input  logic [ENGINES-1:0] eng_ecc,

  output logic [3:0]  status,            // {ECC, ERROR, DONE, BUSY}
  output logic        irq_pulse,
  output logic [3:0]  irq_src,

  output logic        refresh_req,
  output logic [31:0] refresh_count,
  output logic [63:0] done_count,
  output logic [63:0] error_count
);

  logic done_sticky, error_sticky, ecc_sticky;
  logic [31:0] refresh_timer;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      done_sticky   <= 1'b0;
      error_sticky  <= 1'b0;
      ecc_sticky    <= 1'b0;
      done_count    <= '0;
      error_count   <= '0;
      refresh_timer <= '0;
      refresh_count <= '0;
      refresh_req   <= 1'b0;
    end else begin
      refresh_req <= 1'b0;

      if (|eng_done) begin
        done_sticky <= 1'b1;
        done_count  <= done_count + 64'd1;
      end
      if (|eng_error) begin
        error_sticky <= 1'b1;
        error_count  <= error_count + 64'd1;
      end
      if (|eng_ecc) begin
        ecc_sticky <= 1'b1;
      end

      // Refresh hook: pulse one cycle per REFRESH_PERIOD.
      if (refresh_timer + 32'd1 >= REFRESH_PERIOD) begin
        refresh_timer <= '0;
        refresh_req   <= 1'b1;
        refresh_count <= refresh_count + 32'd1;
      end else begin
        refresh_timer <= refresh_timer + 32'd1;
      end
    end
  end

  assign status = {ecc_sticky, error_sticky, done_sticky, |eng_busy};

  assign irq_pulse = |eng_done | |eng_error | |eng_ecc;
  assign irq_src   = {|eng_ecc, |eng_error, |eng_done, 1'b0};

endmodule

`default_nettype wire
