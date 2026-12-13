# SIMT-Programming -- entry points.  `make help` lists them.
#
# CONFIG selects the hardware (config/<name>.json); everything is built per configuration
# under build/<name>/.  The same choice can be made with the environment: SIMT_CONFIG=p8n32.
SHELL := /bin/bash
.DEFAULT_GOAL := help

CONFIG ?= $(or $(SIMT_CONFIG),p4n16)
export SIMT_CONFIG := $(CONFIG)
# Machine-specific settings (not tracked), e.g. `UV := /path/to/uv` when uv is not on PATH.
-include local.mk
UV ?= $(shell command -v uv 2>/dev/null)
SIMT := toolchain/simt
SIMTPY := toolchain/simtpy
OUT := build/$(CONFIG)
EXAMPLES := $(OUT)/examples
HOSTFLAGS = $(shell $(SIMT) hostflags)

.PHONY: help info configs device firmware hello examples run-examples test py-env py-env-torch clean distclean

help:
	@echo "SIMT-Programming: a SIMT core in RTL, programmed in C, OpenCL and Python.  Start with README.md."
	@echo ""
	@echo "  make device            build the simulated device (Verilator) and the firmware     [CONFIG=p4n16]"
	@echo "  make device TRACE=1    also build the waveform-capable device (for --trace / SIMT_TRACE)"
	@echo "  make hello             run the smallest program on the device"
	@echo "  make examples          build the C and C++ OpenCL host examples into $(EXAMPLES)/"
	@echo "  make run-examples      run every example (bare-metal, C, C++, Python)"
	@echo "  make test              regression tests of the runtime, the operators and the NN compiler"
	@echo "  make py-env            Python environment with numpy (.venv)"
	@echo "  make py-env-torch      ... plus CPU-only PyTorch (about 900 MB)"
	@echo "  make info | configs    show the selected configuration | list all configurations"
	@echo "  make clean             remove build/ ;  make distclean  also removes .venv"
	@echo ""
	@echo "Tools: toolchain/simt (run bare-metal programs), toolchain/simtcc (compile),"
	@echo "       toolchain/simtpy (python with the project's packages).  Labs: labs/README.md"

info:
	@$(SIMT) info

configs:
	@$(SIMT) configs

device:
	@$(SIMT) device
ifdef TRACE
	@$(SIMT) device --trace
endif

hello: device
	$(SIMT) run examples/bare/hello.c

# C and C++ host programs: an ordinary compile against the OpenCL header, linked with the
# runtime library of the selected configuration (`toolchain/simt hostflags` prints the flags).
examples: device
	@mkdir -p $(EXAMPLES)
	gcc -O2 -Wall examples/opencl/saxpy.c $(HOSTFLAGS) -o $(EXAMPLES)/saxpy
	g++ -std=c++17 -O2 -Wall examples/opencl/matmul.cpp $(HOSTFLAGS) -o $(EXAMPLES)/matmul

run-examples: examples
	$(SIMT) run examples/bare/hello.c
	$(SIMT) run examples/bare/threads.S
	$(SIMT) run examples/bare/divergence.c
	$(SIMT) run examples/bare/reduce.c
	$(EXAMPLES)/saxpy
	$(EXAMPLES)/matmul 32 matmul
	$(SIMTPY) examples/python/saxpy.py
	$(SIMTPY) examples/python/matmul.py
	$(SIMTPY) examples/python/hardware_ops.py
	$(SIMTPY) examples/python/mlp_torch.py

test: device
	$(SIMTPY) -m unittest discover -s tests

py-env:
	@test -n "$(UV)" || { echo "uv not found: install it (https://docs.astral.sh/uv/) or create .venv yourself with numpy"; exit 1; }
	@test -d .venv || $(UV) venv .venv --python python3
	$(UV) pip install --python .venv/bin/python numpy

py-env-torch: py-env
	$(UV) pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu

clean:
	rm -rf build

distclean: clean
	rm -rf .venv
