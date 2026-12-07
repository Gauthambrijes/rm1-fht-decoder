"""Choose the input word length W and quantiser scale for the RTL.

For each W, sweeps the scale (LSBs per unit of channel amplitude) and measures
the bit error rate of the fixed-point decoder against the ideal float decoder.
Writes results/fixed_point_study.csv and results/fixed_point_ber.png.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rm1_model as rm


def ber(u_hat, u):
    return float((u_hat != u).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, default=5)
    p.add_argument("--blocks", type=int, default=200_000)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    m = args.m
    rng = np.random.default_rng(1)

    widths = [3, 4, 5, 6, 8]
    scales = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]

    # 1. Best scale for each width: minimise the mean log-BER over the
    #    operating range 2-5 dB, so one scale works across SNRs.
    sweep_points = [2.0, 3.0, 4.0, 5.0]
    channel = [rm.awgn_channel(m, args.blocks, e, rng) for e in sweep_points]
    best = {}
    rows = []
    for w in widths:
        results = []
        for s in scales:
            if s > (1 << (w - 1)):        # scale beyond the range only clips
                continue
            bers = []
            for e, (u, y) in zip(sweep_points, channel):
                b = ber(rm.decode_fixed(m, rm.quantise(y, w, s)), u)
                bers.append(b)
                rows.append(["scale_sweep", w, s, e, b])
            results.append((float(np.mean(np.log10(np.maximum(bers, 1e-9)))), s))
        best[w] = min(results)[1]

    # 2. BER curves with the best scale for each width.
    ebn0 = np.arange(0.0, 7.01, 1.0)
    curves = {w: [] for w in widths}
    curves["float"] = []
    for e in ebn0:
        u, y = rm.awgn_channel(m, args.blocks, float(e), rng)
        curves["float"].append(ber(rm.decode_float(m, y), u))
        for w in widths:
            curves[w].append(ber(rm.decode_fixed(m, rm.quantise(y, w, best[w])), u))
    for key, vals in curves.items():
        for e, b in zip(ebn0, vals):
            rows.append(["ber_curve", key, best.get(key, ""), float(e), b])

    with open(out / "fixed_point_study.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["experiment", "width", "scale", "ebn0_db", "ber"])
        wr.writerows(rows)

    def nz(v):  # points with no observed errors are left out of a log plot
        v = np.asarray(v, dtype=float)
        return np.where(v > 0, v, np.nan)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogy(ebn0, nz(curves["float"]), "k-", lw=2, label="Float (ideal ML)")
    for w in widths:
        ax.semilogy(ebn0, nz(curves[w]), "o--", label=f"W = {w} bits (scale {best[w]})")
    ax.set_xlabel("$E_b/N_0$ (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_title(f"RM(1,{m}) FHT decoding: input word length vs float")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fixed_point_ber.png", dpi=150)

    print("best scale per width:", best)
    print(f"{'Eb/N0':>6} {'float':>10} " + " ".join(f"{'W='+str(w):>10}" for w in widths))
    for i, e in enumerate(ebn0):
        print(f"{e:6.1f} {curves['float'][i]:10.2e} " +
              " ".join(f"{curves[w][i]:10.2e}" for w in widths))


if __name__ == "__main__":
    main()
