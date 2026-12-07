"""Synthesise the decoder with Yosys + ABC onto the NanGate 45 nm library and
report area and an estimated maximum clock frequency.

For each M it:
  1. runs Yosys (synth -flatten, dfflibmap, abc with the liberty file)
  2. reads total cell area from `stat -liberty`, and splits flip-flop vs logic area
  3. reads the longest register-to-register combinational delay from ABC's
     `stime` report (ABC sees the logic between flip-flops, so its critical
     path is the slowest pipeline stage)
  4. estimates f_max = 1 / (t_clk-to-Q + t_logic + t_setup), with DFF_X1's
     clock-to-Q and setup read from the library at a small load and slew

Caveats: typical corner, no wire load, no clock skew or uncertainty, no
placement - a real post-layout result will be slower. Treat f_max as an
upper-bound estimate for comparing design options.

Usage: python scripts/run_synthesis.py [--m 3 4 5 6] [--target-ps 500]
"""

import argparse
import csv
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "lib" / "NangateOpenCellLibrary_typical.lib"
W = 6

# DFF_X1, typical corner, ~4 fF load and small input slew, worst of rise/fall
# (from the library's cell_rise/cell_fall and setup_rising tables).
T_CLK_TO_Q_PS = 90.0
T_SETUP_PS = 40.0


def cell_areas(lib_text):
    """Map cell name -> area, taking the first `area` attribute after each `cell (...)`."""
    areas = {}
    for m in re.finditer(r"cell\s*\(\s*\"?(\w+)\"?\s*\)", lib_text):
        a = re.compile(r"area\s*:\s*([\d.]+)").search(lib_text, m.end())
        if a:
            areas[m.group(1)] = float(a.group(1))
    return areas


def synthesise(m, target_ps, build):
    script_abc = build / f"abc_m{m}.abc"
    script_abc.write_text((ROOT / "syn" / "abc_timing.abc").read_text()
                          .replace("{D}", str(target_ps)))
    netlist = build / f"rm1_fht_decoder_m{m}_netlist.v"
    ys = build / f"synth_m{m}.ys"
    ys.write_text(f"""read_verilog -sv {ROOT / 'rtl' / 'rm1_fht_decoder.sv'}
chparam -set M {m} -set W {W} rm1_fht_decoder
synth -top rm1_fht_decoder -flatten
write_verilog -noattr {build / f'rm1_generic_m{m}.v'}
dfflibmap -liberty {LIB}
abc -liberty {LIB} -D {target_ps} -script {script_abc}
opt_clean
stat -liberty {LIB}
write_verilog -noattr {netlist}
""")
    log = build / f"synth_m{m}.log"
    subprocess.run(["yosys", "-q", "-l", str(log), str(ys)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return log.read_text(), netlist


def parse(log_text, areas):
    total = float(re.search(r"Chip area for module .*?: ([\d.]+)", log_text).group(1))
    stat = log_text[log_text.rindex("Number of cells:"):]
    cells = int(re.search(r"Number of cells:\s+(\d+)", stat).group(1))
    counts = {c: int(n) for c, n in re.findall(r"^\s+(\w+_X\d+)\s+(\d+)\s*$", stat, re.M)}
    ff = {c: n for c, n in counts.items() if c.startswith(("DFF", "SDFF"))}
    ff_area = sum(n * areas[c] for c, n in ff.items())
    delay = float(re.findall(r"Delay =\s+([\d.]+) ps", log_text)[-1])
    sp = re.findall(r"Start-point = \S+ \((.*?)\)\.\s+End-point = \S+ \((.*?)\)", log_text)[-1]
    return {"cells": cells, "flops": sum(ff.values()), "area_total_um2": total,
            "area_flops_um2": ff_area, "area_logic_um2": total - ff_area,
            "logic_delay_ps": delay, "start": sp[0], "end": sp[1]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, nargs="+", default=[3, 4, 5, 6])
    p.add_argument("--target-ps", type=int, default=500,
                   help="delay target passed to ABC (drives gate sizing)")
    args = p.parse_args()
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    areas = cell_areas(LIB.read_text())

    rows = []
    for m in args.m:
        log, netlist = synthesise(m, args.target_ps, build)
        r = parse(log, areas)
        period = T_CLK_TO_Q_PS + r["logic_delay_ps"] + T_SETUP_PS
        fmax = 1e3 / period                          # GHz -> MHz below
        row = {"M": m, "N": 1 << m, "W": W, "latency_cycles": 2 * m + 2, **r,
               "min_period_ps": round(period, 1), "fmax_mhz": round(fmax * 1e3),
               "throughput_gbps": round(fmax * (m + 1), 2)}
        rows.append(row)
        if m == 5:
            (ROOT / "syn" / "rm1_fht_decoder_m5_netlist.v").write_text(netlist.read_text())
        print(f"M={m}: area {r['area_total_um2']:9.1f} um^2 "
              f"(flops {r['area_flops_um2']:8.1f}, logic {r['area_logic_um2']:8.1f}), "
              f"{r['cells']} cells, {r['flops']} flops | logic delay {r['logic_delay_ps']:.0f} ps "
              f"-> f_max ~{row['fmax_mhz']} MHz | critical path {r['start']} -> {r['end']}")

    cols = ["M", "N", "W", "latency_cycles", "cells", "flops", "area_total_um2",
            "area_flops_um2", "area_logic_um2", "logic_delay_ps", "min_period_ps",
            "fmax_mhz", "throughput_gbps", "start", "end"]
    with open(results / "synthesis_summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({c: (round(r[c], 1) if isinstance(r[c], float) else r[c]) for c in cols})


if __name__ == "__main__":
    main()
