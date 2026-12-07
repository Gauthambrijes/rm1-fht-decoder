# RM(1,m) Soft-Decision Decoder in RTL: FHT Architecture, Verification and Synthesis

A fully pipelined hardware decoder for first-order Reed-Muller codes RM(1, m), written in SystemVerilog. It performs exact soft-decision maximum-likelihood (ML) decoding using the fast Hadamard transform (FHT), decodes one codeword per clock cycle, and is:

- **verified bit-exactly** against a Python fixed-point model on more than 200,000 vectors for m = 3 to 6 at RTL, and again on the synthesised gate netlist for m = 3 to 5
- **synthesised with Yosys** onto the open NanGate 45 nm standard-cell library, with area and maximum clock frequency reported

This builds on the floating-point decoders and BER simulations in [reed-muller-codes](https://github.com/Gauthambrijes/reed-muller-codes).

## Results (W = 6-bit inputs, NanGate 45 nm, typical corner)

| Code | n | k | Latency (cycles) | Flip-flops | Cells | Area (µm²) | Critical logic delay | Est. f_max | Throughput (info bits) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RM(1,3) | 8 | 4 | 8 | 385 | 1,584 | 3,059 | 442 ps | ~1.75 GHz | ~7.0 Gbit/s |
| RM(1,4) | 16 | 5 | 10 | 953 | 4,091 | 7,795 | 458 ps | ~1.70 GHz | ~8.5 Gbit/s |
| RM(1,5) | 32 | 6 | 12 | 2,297 | 10,304 | 19,243 | 479 ps | ~1.64 GHz | ~9.8 Gbit/s |
| RM(1,6) | 64 | 7 | 14 | 5,433 | 25,346 | 46,322 | 475 ps | ~1.65 GHz | ~11.6 Gbit/s |

f_max = 1 / (clock-to-Q + logic delay + setup), using DFF_X1's ~90 ps clock-to-Q and ~40 ps setup from the library. This is a **pre-layout estimate**: typical corner, no wire load, clock skew or uncertainty. Post-layout, at a slow corner, expect it to be noticeably lower. The numbers are best used to compare architectures. Full data: [`results/synthesis_summary.csv`](results/synthesis_summary.csv).

**What the numbers show**

- **Area grows about 2.4–2.5× for each step in m**, as expected: the FHT needs (n/2)·m butterflies, and word length grows with m.
- **Flip-flops are just over half the area** (10,397 of 19,243 µm² for RM(1,5)), because every butterfly level and every comparator level is registered. That's the price of one codeword per clock at ~1.6 GHz.
- **The clock period hardly changes with m**: each pipeline stage holds a single add/subtract or a single compare, so only the word length (W + m bits) grows. The critical path is a single (W + m)-bit magnitude comparator plus a mux in the argmax tree (for m = 6, one adder in the last FHT level).

## Verification

![RTL vs models](results/rtl_vs_model_ber.png)

| m | Directed | Random | AWGN | Total | Result |
| --- | --- | --- | --- | --- | --- |
| 3 | 83 | 5,000 | 14,000 | 19,083 | PASS |
| 4 | 99 | 5,000 | 14,000 | 19,099 | PASS |
| 5 | 131 | 5,000 | 140,000 | 145,131 | PASS |
| 6 | 195 | 5,000 | 14,000 | 19,195 | PASS |

- **Bit-exact checking**: the self-checking testbench compares every decoded message *and* the winning correlation magnitude with the Python fixed-point model, checks the output count, and checks that latency is exactly 2m + 2 cycles. The Python runner cross-checks the dumped outputs independently.
- **Stimulus**:
    - **Directed**: all-zero input (every index ties), all +max and all −min (worst-case bit growth), every codeword noiseless at full scale, and constructed exact ties between two spectrum values.
    - **Random**: uniform W-bit inputs over the full range.
    - **AWGN**: quantised BPSK channel outputs from 0 to 6 dB.
- **Flow control**: 20% of cycles are random idle cycles (`in_valid` low with garbage on the data bus), to prove the valid pipeline gates the outputs.
- **The testbench catches real bugs**: changing the argmax tie-break from `>` to `>=` makes it fail on the very first vector.
- **End-to-end BER**: on 20,000 AWGN blocks per point, the RTL's bit error rate is identical to the fixed-point model's, and both track the ideal floating-point ML decoder.
- **Gate-level simulation**: the same testbench was re-run on Yosys's post-synthesis gate netlist for m = 3, 4 and 5 (about 1,100 vectors each, all PASS), confirming synthesis preserved the RTL's behaviour. m = 6 was skipped: its 25,000-cell netlist simulates too slowly with generic cell models. See [`results/verification_summary_gate.csv`](results/verification_summary_gate.csv).

## Fixed-point design: choosing the input word length

![Word length study](results/fixed_point_ber.png)

`model/fixed_point_study.py` quantises the channel output to W bits (saturating, scale chosen per W to minimise the average log-BER over 2–5 dB) and compares BER with the floating-point decoder:

- **W = 6** (scale 6, so ±1.0 maps to ±6) is indistinguishable from floating point and is the default.
- **W = 4–5** cost roughly 0.1–0.2 dB.
- **W = 3** costs about 0.5 dB.

Inside the decoder no precision is ever lost: each butterfly level grows the word by one bit, so the FHT is exact, and the output width W + m bits holds the largest possible correlation (n · 2^(W−1)) without overflow.

## Architecture

```
in_soft[N][W] ─► [reg] ─► FHT level 1 ─► [reg] ─► ... ─► FHT level m ─► [reg]
                   │      N/2 add/sub pairs           word length W+m bits
                   │      (i, i+1)                    (i, i+2^(m-1))
                   ▼
            |.| and sign ─► [reg] ─► compare tree level 1 ─► [reg] ─► ... ─► level m ─► [reg] ─► u_hat, metric
                                     N/2 comparators                 1 comparator
in_valid ─► 2m+2-stage valid shift register ──────────────────────────────────────────► out_valid
```

1. **Correlation via FHT.** The BPSK images of RM(1,m) codewords are ±(−1)^(a·x), so correlating the received word with all 2^(m+1) codewords is exactly the Walsh–Hadamard transform. Level k pairs element i with i + 2^k (for every i with bit k clear) and outputs their sum and difference, in the same order as the Python model. It uses only adders: no multipliers and no stored codewords.
2. **Magnitude and sign** of every spectrum value. The most negative value still has a representable magnitude, because the magnitude is stored unsigned.
3. **Argmax tree**: m levels of pairwise comparisons, each candidate carrying its magnitude, sign and index. The higher-index candidate wins only if strictly larger, so ties resolve to the lowest index, matching `numpy.argmax` in the model.
4. **Output**: the winning index gives a₁…a_m, and the sign of the winning correlation gives a₀. `out_metric` exposes the winning magnitude, which can serve as a reliability measure.

Design choices worth noting:

- Datapath registers have no reset; only the valid pipeline is reset. This saves area, and garbage in unreset registers can never reach the output because `out_valid` gates it.
- Every intermediate value is stored sign-extended to W + m bits, but each level computes with exactly the bits it needs. Synthesis removes the duplicated sign bits.
- The interface is a simple `in_valid`/`out_valid` stream with no back-pressure, as in a typical DSP datapath.

## Repository layout

```
rtl/rm1_fht_decoder.sv           parameterised decoder (M, W)
tb/tb_rm1_fht_decoder.sv         self-checking testbench (RTL or gate netlist)
model/rm1_model.py               float + bit-exact fixed-point models, quantiser, vector I/O
model/fixed_point_study.py       word-length / scale study
scripts/run_verification.py      vector generation, Icarus simulation, checking, BER plot
scripts/run_synthesis.py         Yosys + ABC on NanGate 45, area and f_max report
syn/abc_timing.abc               ABC mapping script with timing report (stime)
syn/rm1_fht_decoder_m5_netlist.v synthesised RM(1,5) netlist (NanGate 45 cells)
results/                         CSVs and plots from the runs above
```

## Running it

Requirements: Python 3 with NumPy and Matplotlib, [Icarus Verilog](https://steveicarus.github.io/iverilog/) 12+, and [Yosys](https://github.com/YosysHQ/yosys) (0.33 was used). On Ubuntu: `sudo apt install iverilog yosys`.

```bash
pip install -r requirements.txt
make lib      # download NanGate45 liberty (~6.7 MB, not committed)
make study    # fixed-point study            (~1 min)
make verify   # RTL regression, m = 3..6     (~2.5 min)
make synth    # area and timing, m = 3..6    (~40 s)
make gate     # gate-level regression, m = 3..5 (~30 min)
```

Single runs: `python scripts/run_verification.py --m 5`, `python scripts/run_synthesis.py --m 5 --target-ps 500`.

## Limitations and next steps

- **Timing is an estimate.** A proper flow would run OpenROAD place-and-route and OpenSTA with real wire parasitics and multiple corners.
- **Area/throughput trade-offs to explore**:
    - Register every second butterfly level, cutting about a third of the flip-flops at roughly half the clock rate.
    - A folded, streaming architecture (like a pipelined single-delay-feedback FFT) that accepts a few samples per cycle instead of all n, for links that don't need ~10 Gbit/s.
- **Formal checks**: SystemVerilog Assertions for the valid pipeline and an equivalence check between RTL and netlist.
- **Extend to higher-order RM codes**, using recursive (Plotkin-structure) decoding built from this block.
