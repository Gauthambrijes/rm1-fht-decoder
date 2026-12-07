// ============================================================================
// Self-checking testbench for rm1_fht_decoder.
//
// Reads input vectors and expected outputs produced by the bit-exact Python
// model, streams them into the DUT with random idle cycles (in_valid low,
// random garbage on the data bus), and checks every output in order:
//   * u_hat and out_metric must match the model exactly
//   * the number of outputs must equal the number of inputs
//   * the first output must appear exactly LAT = 2M+2 cycles after its input
// It also writes every DUT output to a file so Python can recompute BER.
//
// Plusargs: +NV=<vectors> +IN=<file> +EXP=<file> +OUT=<file>
//           +SEED=<n> +IDLE_PCT=<0..100>
// ============================================================================
`timescale 1ns/1ps

module tb_rm1_fht_decoder;

  parameter int M = 5;
  parameter int W = 6;
  parameter int MAXV = 300000;

  localparam int N   = 1 << M;
  localparam int WF  = W + M;
  localparam int LAT = 2 * M + 2;

  logic               clk = 0;
  logic               rst_n = 0;
  logic               in_valid = 0;
  logic [N*W-1:0]     in_soft = '0;
  logic               out_valid;
  logic [M:0]         u_hat;
  logic [WF-1:0]      out_metric;

`ifdef GATE
  // Post-synthesis netlist: parameters are already baked in by Yosys.
  rm1_fht_decoder dut (.*);
`else
  rm1_fht_decoder #(.M(M), .W(W)) dut (.*);
`endif

  always #5 clk = ~clk;   // 100 MHz in simulation (timing is not modelled)

  logic [N*W-1:0]       vin  [0:MAXV-1];
  logic [M+WF:0]        vexp [0:MAXV-1];   // {metric, u_hat}

  int nv, seed, idle_pct, fout;
  string fin, fexp, fname_out;
  int sent = 0, got = 0, errors = 0;
  int cycle = 0, first_in_cycle = -1, first_out_cycle = -1;

  initial begin
    if (!$value$plusargs("NV=%d", nv))         nv = 0;
    if (!$value$plusargs("IN=%s", fin))        fin = "vec_in.hex";
    if (!$value$plusargs("EXP=%s", fexp))      fexp = "vec_exp.hex";
    if (!$value$plusargs("OUT=%s", fname_out)) fname_out = "rtl_out.hex";
    if (!$value$plusargs("SEED=%d", seed))     seed = 1;
    if (!$value$plusargs("IDLE_PCT=%d", idle_pct)) idle_pct = 20;
    if (nv <= 0 || nv > MAXV) begin
      $display("FATAL: NV=%0d out of range (1..%0d)", nv, MAXV);
      $finish;
    end
    $readmemh(fin, vin, 0, nv - 1);
    $readmemh(fexp, vexp, 0, nv - 1);
    fout = $fopen(fname_out, "w");
    void'($urandom(seed));
  end

  always @(posedge clk) cycle <= cycle + 1;

  // ---------------------------------------------------------------- stimulus
  initial begin
    repeat (3) @(posedge clk);
    // Check outputs stay idle in reset.
    if (out_valid !== 1'b0) begin
      $display("ERROR: out_valid not low during reset");
      errors++;
    end
    rst_n <= 1;
    @(posedge clk);
    while (sent < nv) begin
      if (($urandom % 100) < idle_pct) begin
        in_valid <= 1'b0;
        for (int i = 0; i < N * W; i += 32) in_soft[i +: 32] <= $urandom;  // garbage
      end else begin
        in_valid <= 1'b1;
        in_soft  <= vin[sent];
        if (sent == 0) first_in_cycle = cycle + 1;   // DUT samples it at the next edge
        sent++;
      end
      @(posedge clk);
    end
    in_valid <= 1'b0;
    repeat (LAT + 5) @(posedge clk);

    if (got != nv) begin
      $display("ERROR: received %0d outputs, expected %0d", got, nv);
      errors++;
    end
    if (first_out_cycle - first_in_cycle != LAT) begin
      $display("ERROR: latency %0d cycles, expected %0d",
               first_out_cycle - first_in_cycle, LAT);
      errors++;
    end
    $fclose(fout);
    if (errors == 0)
      $display("PASS: M=%0d W=%0d  %0d vectors, 0 mismatches, latency %0d cycles",
               M, W, nv, LAT);
    else
      $display("FAIL: M=%0d W=%0d  %0d errors", M, W, errors);
    $finish;
  end

  // ---------------------------------------------------------------- checker
  always @(posedge clk) begin
    if (rst_n && out_valid) begin
      if (got == 0) first_out_cycle = cycle;
      $fdisplay(fout, "%h", {out_metric, u_hat});
      if (got >= nv) begin
        $display("ERROR: unexpected extra output");
        errors++;
      end else if ({out_metric, u_hat} !== vexp[got]) begin
        if (errors < 10)
          $display("MISMATCH vector %0d: got u_hat=%h metric=%0d, expected u_hat=%h metric=%0d",
                   got, u_hat, out_metric, vexp[got][M:0], vexp[got][M+WF:M+1]);
        errors++;
      end
      got++;
    end
  end

endmodule
