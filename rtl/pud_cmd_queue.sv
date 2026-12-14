// PUD command queue and FCFS engine dispatcher.
//
// Commands pushed by the host interface wait in a circular FIFO. When any
// engine is idle, the oldest command is issued to the lowest-numbered idle
// engine (first-come, first-served). This mirrors the software scheduler in
// sdq/pud/sim.py: multiple engines, in-order issue, out-of-order completion.
//
// STATUS: DESIGNED. Synthesizable; not functionally verified on this machine.
`timescale 1ns/1ps
`default_nettype none

module pud_cmd_queue #(
  parameter int DEPTH   = 8,
  parameter int ENGINES = pud_pkg::MAX_ENGINES
) (
  input  logic        clk,
  input  logic        rst_n,

  // Push side (from pud_host_if).
  input  pud_pkg::cmd_t push_cmd,
  input  logic        push_valid,
  output logic        push_ready,

  // Engine availability and dispatch.
  input  logic [ENGINES-1:0] eng_ready,
  output logic [ENGINES-1:0] disp_valid,
  output pud_pkg::cmd_t      disp_cmd,
  output logic [ENGINES-1:0] disp_onehot,

  output logic        empty,
  output logic [$clog2(DEPTH+1)-1:0] count_o
);

  localparam int PTR_W = (DEPTH > 1) ? $clog2(DEPTH) : 1;

  pud_pkg::cmd_t mem [DEPTH];
  logic [PTR_W-1:0] head, tail;
  logic [PTR_W:0]   count;

  // Lowest-numbered ready engine wins: isolate the least-significant set bit.
  wire [ENGINES-1:0] ready_mask = eng_ready & {ENGINES{(count != 0)}};
  assign disp_onehot = ready_mask & (~ready_mask + {{(ENGINES-1){1'b0}}, 1'b1});
  assign disp_valid  = disp_onehot;

  assign disp_cmd   = mem[head];
  assign push_ready = (count != DEPTH);
  assign empty      = (count == 0);
  assign count_o    = count;

  wire push = push_valid && push_ready;
  wire pop  = |disp_onehot;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      head  <= '0;
      tail  <= '0;
      count <= '0;
    end else begin
      if (push) begin
        mem[tail] <= push_cmd;
        tail      <= tail + 1'b1;
      end
      if (pop) begin
        head <= head + 1'b1;
      end
      case ({push, pop})
        2'b10:   count <= count + 1'b1;
        2'b01:   count <= count - 1'b1;
        default: count <= count;
      endcase
    end
  end

endmodule

`default_nettype wire
