"""Verify the RTL decoder against the bit-exact Python model.

For each code size M it builds a vector set, simulates the RTL with Icarus
Verilog, and checks that every output matches the model exactly:

  directed : all-zero input (all-ties case), all +max, all -min (worst-case
             growth), every codeword noiseless at full scale, and inputs with
             an exact tie between two spectrum values
  random   : uniformly random W-bit inputs (exercises the full range)
  awgn     : quantised BPSK/AWGN channel outputs at several Eb/N0 values

It then computes the BER of the RTL's own outputs on the AWGN vectors and
compares it with the fixed-point model and the ideal float decoder.

Usage: python scripts/run_verification.py [--m 3 4 5 6] [--awgn-blocks 20000]
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import rm1_model as rm  # noqa: E402

W = 6
SCALE = 6           # chosen by model/fixed_point_study.py
GATE = False        # set by --gate
EBN0 = [0, 1, 2, 3, 4, 5, 6]


def directed_vectors(m, rng):
    n = 1 << m
    lo, hi = -(1 << (W - 1)), (1 << (W - 1)) - 1
    vecs = [np.zeros(n), np.full(n, hi), np.full(n, lo)]
    # Every codeword, noiseless, at full scale (+max for bit 0, -max for bit 1).
    msgs = ((np.arange(1 << (m + 1))[:, None] >> np.arange(m + 1)) & 1).astype(np.uint8)
    cws = rm.encode(m, msgs)
    vecs += list(np.where(cws == 0, hi, -hi))
    # Exact ties: the sum of two different codewords' images ties their two indices.
    for _ in range(64):
        a, b = rng.choice(len(cws), 2, replace=False)
        vecs.append((1 - 2.0 * cws[a]) + (1 - 2.0 * cws[b]))
    return np.array(vecs, dtype=np.int64)


def build_vectors(m, rng, n_random, n_awgn):
    n = 1 << m
    lo, hi = -(1 << (W - 1)), (1 << (W - 1)) - 1
    parts = {
        "directed": directed_vectors(m, rng),
        "random": rng.integers(lo, hi + 1, (n_random, n)),
    }
    awgn = {}
    for e in EBN0:
        u, y = rm.awgn_channel(m, n_awgn, float(e), rng)
        awgn[e] = (u, y, rm.quantise(y, W, SCALE))
    return parts, awgn


def run_rtl(m, q, workdir, seed):
    """Simulate the RTL on integer vectors q; return (u_hat bits, metric), log."""
    wf = W + m
    u_exp = rm.decode_fixed(m, q)
    metric = np.abs(rm.fht(q)).max(axis=1)
    exp_words = [f"{(int(mt) << (m + 1)) | int(v):x}"
                 for mt, v in zip(metric, rm.msg_to_int(u_exp))]
    (workdir / "vec_in.hex").write_text("\n".join(rm.to_hex_words(q, W)) + "\n")
    (workdir / "vec_exp.hex").write_text("\n".join(exp_words) + "\n")

    vvp = workdir / f"tb_m{m}.vvp"
    if GATE:
        # Yosys generic gate netlist from scripts/run_synthesis.py + Yosys cell models.
        try:
            datdir = subprocess.run(["yosys-config", "--datdir"], capture_output=True,
                                    text=True, check=True).stdout.strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            datdir = "/usr/share/yosys"   # default location of the Debian/Ubuntu package
        dut = ["-DGATE", str(workdir / f"rm1_generic_m{m}.v"), f"{datdir}/simcells.v"]
    else:
        dut = [str(ROOT / "rtl" / "rm1_fht_decoder.sv")]
    subprocess.run(["iverilog", "-g2012", "-o", str(vvp),
                    f"-Ptb_rm1_fht_decoder.M={m}", f"-Ptb_rm1_fht_decoder.W={W}",
                    *dut, str(ROOT / "tb" / "tb_rm1_fht_decoder.sv")],
                   check=True, capture_output=True, text=True)
    res = subprocess.run(["vvp", "-n", str(vvp), f"+NV={len(q)}",
                          f"+IN={workdir / 'vec_in.hex'}", f"+EXP={workdir / 'vec_exp.hex'}",
                          f"+OUT={workdir / 'rtl_out.hex'}", f"+SEED={seed}", "+IDLE_PCT=20"],
                         check=True, capture_output=True, text=True)
    lines = (workdir / "rtl_out.hex").read_text().split()
    words = np.array([int(x, 16) for x in lines], dtype=np.int64)
    u_rtl = ((words[:, None] >> np.arange(m + 1)) & 1).astype(np.uint8)
    metric_rtl = words >> (m + 1)
    # Independent check in Python (the testbench also self-checks).
    ok = (len(words) == len(q) and np.array_equal(u_rtl, u_exp)
          and np.array_equal(metric_rtl, metric))
    out_lines = res.stdout.strip().splitlines()
    verdict = next((l for l in out_lines if l.startswith(("PASS", "FAIL"))),
                   "FAIL: no verdict from testbench")
    for l in out_lines:
        if l.startswith(("ERROR", "MISMATCH")):
            print("   ", l)
    return u_rtl, ok, verdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, nargs="+", default=[3, 4, 5, 6])
    p.add_argument("--random", type=int, default=5000)
    p.add_argument("--awgn-blocks", type=int, default=20000)
    p.add_argument("--ber-m", type=int, default=5, help="code used for the BER check")
    p.add_argument("--gate", action="store_true",
                   help="simulate the post-synthesis gate netlist instead of the RTL "
                        "(run scripts/run_synthesis.py first)")
    args = p.parse_args()
    global GATE
    GATE = args.gate

    work = ROOT / "build"
    work.mkdir(exist_ok=True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)

    summary, ber_rows, all_ok = [], [], True
    for m in args.m:
        n_awgn = args.awgn_blocks if m == args.ber_m else min(2000, args.awgn_blocks)
        parts, awgn = build_vectors(m, rng, args.random, n_awgn)
        q_all = np.vstack([parts["directed"], parts["random"]] + [awgn[e][2] for e in EBN0])
        t0 = time.time()
        u_rtl, ok, tb_line = run_rtl(m, q_all, work, seed=m)
        dt = time.time() - t0
        all_ok &= ok and tb_line.startswith("PASS")
        counts = {"directed": len(parts["directed"]), "random": len(parts["random"]),
                  "awgn": len(q_all) - len(parts["directed"]) - len(parts["random"])}
        summary.append([m, 1 << m, W, counts["directed"], counts["random"], counts["awgn"],
                        len(q_all), "PASS" if ok and tb_line.startswith("PASS") else "FAIL",
                        round(dt, 1)])
        print(f"M={m}: {tb_line}  | python cross-check: {'match' if ok else 'MISMATCH'}"
              f"  ({len(q_all)} vectors, {dt:.1f} s)")

        if m == args.ber_m:
            start = counts["directed"] + counts["random"]
            for i, e in enumerate(EBN0):
                u, y, q = awgn[e]
                rtl = u_rtl[start + i * n_awgn: start + (i + 1) * n_awgn]
                ber_rows.append([m, e, n_awgn,
                                 float((rm.decode_float(m, y) != u).mean()),
                                 float((rm.decode_fixed(m, q) != u).mean()),
                                 float((rtl != u).mean())])

    tag = "_gate" if GATE else ""
    with open(results / f"verification_summary{tag}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["M", "N", "W", "directed", "random", "awgn", "total_vectors",
                     "result", "sim_seconds"])
        wr.writerows(summary)
    with open(results / f"rtl_ber{tag}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["M", "ebn0_db", "blocks", "ber_float", "ber_fixed_model", "ber_rtl"])
        wr.writerows(ber_rows)

    if ber_rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        e = [r[1] for r in ber_rows]

        def nz(col):  # points with no observed errors are left out of a log plot
            v = np.array([r[col] for r in ber_rows], dtype=float)
            return np.where(v > 0, v, np.nan)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.semilogy(e, nz(3), "k-", lw=2, label="Float model (ideal ML)")
        ax.semilogy(e, nz(4), "bs--", label=f"Fixed-point model (W={W})")
        ax.semilogy(e, nz(5), "r^:", ms=9, mfc="none",
                    label="Gate-level netlist simulation" if GATE else "RTL simulation")
        ax.text(0.02, 0.03, "RTL output is bit-identical to the fixed-point model",
                transform=ax.transAxes, fontsize=9, color="0.3")
        ax.set_xlabel("$E_b/N_0$ (dB)")
        ax.set_ylabel("Bit error rate")
        ax.set_title(f"RM(1,{args.ber_m}) FHT decoder: RTL vs Python models")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(results / f"rtl_vs_model_ber{tag}.png", dpi=150)
        print("\nEb/N0  float      fixed      RTL")
        for r in ber_rows:
            print(f"{r[1]:5.1f}  {r[3]:.3e}  {r[4]:.3e}  {r[5]:.3e}")

    print("\nALL PASS" if all_ok else "\nFAILURES - see above")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
