# RM(1,m) FHT decoder: model, RTL verification and synthesis
#
#   make lib      download the NanGate 45 nm open cell library (needed for synthesis)
#   make study    fixed-point word-length study (Python only)
#   make verify   RTL vs bit-exact Python model, M = 3..6 (Icarus Verilog)
#   make synth    Yosys synthesis on NanGate 45: area and f_max, M = 3..6
#   make gate     re-run verification on the post-synthesis gate netlist
#   make all      everything above, in order

PY  ?= python3
LIB := lib/NangateOpenCellLibrary_typical.lib
LIB_URL := https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib

.PHONY: all lib study verify synth gate clean

all: study verify synth gate

lib: $(LIB)
$(LIB):
	mkdir -p lib
	curl -sSfL -o $@ $(LIB_URL)

study:
	cd model && $(PY) fixed_point_study.py --out ../results

verify:
	$(PY) scripts/run_verification.py --m 3 4 5 6

synth: $(LIB)
	$(PY) scripts/run_synthesis.py --m 3 4 5 6

gate: synth
	$(PY) scripts/run_verification.py --gate --m 3 4 5 --random 300 --awgn-blocks 100 --ber-m 5

clean:
	rm -rf build
