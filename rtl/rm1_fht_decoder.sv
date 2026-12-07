`timescale 1ns/1ps
// ============================================================================
// rm1_fht_decoder
//
// Soft-decision maximum-likelihood decoder for the first-order Reed-Muller
// code RM(1, M) (length N = 2^M, M+1 message bits), using the fast Hadamard
// transform (FHT).
//
//   in_soft : N signed W-bit soft values, sample x in bits [x*W +: W].
//             Positive means "bit 0 more likely" (BPSK: 0 -> +1, 1 -> -1).
//   u_hat   : decoded message, u_hat[0] = a0 (constant term),
//             u_hat[i+1] = a_i, for the codeword c(x) = a0 + a.x mod 2.
//
// Algorithm: correlating the received word with every codeword is the
// Hadamard transform of the input. The ML codeword is the index a with the
// largest |FHT[a]|; a0 = 1 when FHT[a] is negative. Ties go to the lowest
// index, matching numpy's argmax in the Python model.
//
// Micro-architecture (fully pipelined, one codeword per clock):
//   stage 0         : register inputs
//   stages 1..M     : one FHT butterfly level each (N/2 add/sub pairs),
//                     word length grows by one bit per stage
//   stage M+1       : magnitude and sign of every spectrum value
//   stages M+2..2M+1: argmax comparator tree, one level per stage
//   Latency = 2M + 2 clock cycles. A valid bit travels with the data.
// ============================================================================
module rm1_fht_decoder #(
  parameter int M = 5,              // RM(1, M); N = 2^M
  parameter int W = 6               // input soft-value width (signed)
) (
  input  logic               clk,
  input  logic               rst_n,     // asynchronous, active-low (valid bits only)
  input  logic               in_valid,
  input  logic [(1<<M)*W-1:0] in_soft,
  output logic               out_valid,
  output logic [M:0]         u_hat,
  output logic [W+M-1:0]     out_metric // |FHT| of the winning index (for debug/LLR)
);

  localparam int N  = 1 << M;
  localparam int WF = W + M;          // full FHT word length: no overflow possible

  // --------------------------------------------------------------------------
  // Valid pipeline: 1 input stage + M FHT stages + 1 magnitude stage + M tree
  // levels = 2M+2 registers.
  // --------------------------------------------------------------------------
  localparam int LAT = 2 * M + 2;
  logic [LAT-1:0] vld;

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) vld <= '0;
    else        vld <= {vld[LAT-2:0], in_valid};

  assign out_valid = vld[LAT-1];

  // --------------------------------------------------------------------------
  // FHT datapath. st[k] holds the N values after k butterfly levels, each
  // stored sign-extended to WF bits; level k computes with exactly W+k+1 bits.
  // Datapath registers have no reset (saves area); only valid bits are reset.
  // --------------------------------------------------------------------------
  logic [N*WF-1:0] st [0:M];

  // Stage 0: register and sign-extend the inputs.
  always_ff @(posedge clk) begin
    for (int i = 0; i < N; i++)
      st[0][i*WF +: WF] <= {{(WF-W){in_soft[i*W+W-1]}}, in_soft[i*W +: W]};
  end

  // Stages 1..M: butterfly level k pairs element i with i + 2^k (bit k of i clear).
  for (genvar k = 0; k < M; k++) begin : g_fht
    localparam int H  = 1 << k;       // butterfly span
    localparam int WI = W + k;        // valid bits at the input of this level
    always_ff @(posedge clk) begin
      for (int i = 0; i < N; i++) begin
        if ((i & H) == 0) begin : b_bfly
          logic signed [WI:0] a, b;   // one extra bit for the growth
          a = {st[k][i*WF+WI-1], st[k][i*WF +: WI]};
          b = {st[k][(i+H)*WF+WI-1], st[k][(i+H)*WF +: WI]};
          st[k+1][i*WF +: WF]     <= WF'(signed'(a + b));
          st[k+1][(i+H)*WF +: WF] <= WF'(signed'(a - b));
        end
      end
    end
  end

  // --------------------------------------------------------------------------
  // Magnitude stage. |FHT| fits in WF unsigned bits (the most negative value
  // -2^(WF-1) has magnitude 2^(WF-1), which still fits).
  // --------------------------------------------------------------------------
  logic [WF-1:0] mag0 [0:N-1];
  logic          sgn0 [0:N-1];

  always_ff @(posedge clk) begin
    for (int i = 0; i < N; i++) begin : b_mag
      logic signed [WF-1:0] v;
      v       = st[M][i*WF +: WF];
      sgn0[i] <= v[WF-1];
      mag0[i] <= v[WF-1] ? WF'(-v) : WF'(v);
    end
  end

  // --------------------------------------------------------------------------
  // Argmax tree. Level l has N >> l candidates, each carrying its magnitude,
  // sign and index. At each node the right (higher-index) candidate wins only
  // if its magnitude is strictly larger, so ties keep the lowest index.
  // Candidates are kept in flat buses so each level is one register stage.
  // --------------------------------------------------------------------------
  localparam int CW = WF + 1 + M;     // candidate = {mag, sign, index}

  logic [N*CW-1:0] cand [0:M];

  always_comb begin
    for (int i = 0; i < N; i++)
      cand[0][i*CW +: CW] = {mag0[i], sgn0[i], M'(i)};
  end

  for (genvar l = 0; l < M; l++) begin : g_tree
    localparam int NOUT = N >> (l + 1);
    always_ff @(posedge clk) begin
      for (int j = 0; j < NOUT; j++) begin : b_cmp
        logic [CW-1:0] lft, rgt;
        lft = cand[l][(2*j)*CW   +: CW];
        rgt = cand[l][(2*j+1)*CW +: CW];
        cand[l+1][j*CW +: CW] <= (rgt[CW-1 -: WF] > lft[CW-1 -: WF]) ? rgt : lft;
      end
      // Unused upper slots of this level stay at zero (constant, removed in synthesis).
      for (int j = NOUT; j < N; j++)
        cand[l+1][j*CW +: CW] <= '0;
    end
  end

  // Winner: index gives a1..aM, sign gives a0.
  logic [CW-1:0] win;
  assign win        = cand[M][0 +: CW];
  assign u_hat      = {win[M-1:0], win[M]};
  assign out_metric = win[CW-1 -: WF];

endmodule
