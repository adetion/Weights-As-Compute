// Self-checking testbench for pud_controller.
//
// Expected cycle counts must match sdq/pud/rtl_ref.py request_cycles():
//   rows=64,   cols=256  -> 1 group,  4 mac steps, 12 cycles
//   rows=4096, cols=2048 -> 16 groups, 32 mac steps, 640 cycles
`timescale 1ns/1ps
`default_nettype none

module tb_pud_controller;

  localparam int BANKS         = 32;
  localparam int ROWS_PARALLEL = 8;
  localparam int MAC_LANES     = 64;
  localparam int T_RCD         = 4;
  localparam int T_MAC         = 1;
  localparam int T_RP          = 4;

  logic clk = 0;
  logic rst_n = 0;
  logic start = 0;
  logic [31:0] rows = 0;
  logic [31:0] cols = 0;
  logic act, pre, mac_en, done;
  logic [31:0] mac_step, group, cycle_count;

  pud_controller #(
    .BANKS(BANKS), .ROWS_PARALLEL(ROWS_PARALLEL), .MAC_LANES(MAC_LANES),
    .T_RCD(T_RCD), .T_MAC(T_MAC), .T_RP(T_RP)
  ) dut (
    .clk(clk), .rst_n(rst_n), .start(start), .rows(rows), .cols(cols),
    .act(act), .pre(pre), .mac_en(mac_en), .mac_step(mac_step),
    .group(group), .done(done), .cycle_count(cycle_count)
  );

  always #5 clk = ~clk;  // 100 MHz simulation clock

  int errors = 0;

  task automatic run_case(input int r, input int c, input int exp_cycles,
                          input int exp_groups, input int exp_mac_steps);
    int seen_macs;
    @(negedge clk);
    rows = r;
    cols = c;
    start = 1;
    @(negedge clk);
    start = 0;

    seen_macs = 0;
    while (!done) begin
      @(negedge clk);
      if (mac_en) seen_macs++;
    end

    if (cycle_count !== exp_cycles) begin
      $display("FAIL rows=%0d cols=%0d cycles=%0d expected %0d",
               r, c, cycle_count, exp_cycles);
      errors++;
    end else begin
      $display("PASS rows=%0d cols=%0d cycles=%0d (groups=%0d, mac_en=%0d)",
               r, c, cycle_count, exp_groups, seen_macs);
    end

    if (seen_macs !== exp_groups * exp_mac_steps) begin
      $display("FAIL mac_en cycles=%0d expected %0d",
               seen_macs, exp_groups * exp_mac_steps);
      errors++;
    end
    @(negedge clk);
  endtask

  initial begin
    repeat (2) @(negedge clk);
    rst_n = 1;

    run_case(64, 256, 12, 1, 4);
    run_case(4096, 2048, 640, 16, 32);

    if (errors == 0) $display("RTL OK: pud_controller matches rtl_ref cycle counts");
    else $display("RTL FAIL: %0d error(s)", errors);
    $finish;
  end

endmodule

`default_nettype wire
