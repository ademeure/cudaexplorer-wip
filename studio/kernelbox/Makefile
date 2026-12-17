CC        = gcc
# Resolve a CUDA_HOME that actually HAS the headers we compile against.
# `dirname $(dirname $(which nvcc))` alone is not enough: one build box ships a
# 45-byte /usr/local/bin/nvcc shim that execs /usr/local/cuda/bin/nvcc, so
# the naive walk-up lands on /usr/local (no include/cuda.h) and the C worker
# build dies with "cuda.h: No such file or directory". Probe candidates in
# order and take the first whose include/cuda.h is readable; fall back to
# the naive answer so the SKIP diagnostics below still name a real path.
CUDA_HOME ?= $(shell \
  naive=$$(nvcc_path=$$(command -v nvcc 2>/dev/null) && dirname $$(dirname "$$nvcc_path")); \
  for c in "$$naive" "$$(dirname $$(dirname $$(readlink -f $$(command -v nvcc 2>/dev/null) 2>/dev/null) 2>/dev/null) 2>/dev/null)" /usr/local/cuda; do \
    [ -n "$$c" ] && [ -r "$$c/include/cuda.h" ] && { echo "$$c"; exit 0; }; \
  done; echo "$${naive:-/usr/local/cuda}")

# Platform detection — the C worker daemon + its CUDA link step only
# build on Linux with a CUDA toolkit. On macOS (Mode C MacBook mode)
# we skip C builds entirely and install the Python package only; all
# GPU work happens on Modal.
UNAME_S := $(shell uname -s)

CFLAGS    = -Wall -Wextra -O2 -g -I$(CUDA_HOME)/include -Isrc -Isrc/worker -Itools -MMD -MP
LDFLAGS   = -lcuda -lnvrtc -ldl -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs
HARDEN_CFLAGS  =
HARDEN_LDFLAGS =
ifeq ($(UNAME_S),Linux)
# Position-independent by request (-fPIE, -pie), whatever the host compiler's default is, so the
# system loads the worker's own code and data at a new address in every process.
HARDEN_CFLAGS  = -fstack-protector-strong -fPIE -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2
HARDEN_LDFLAGS = -Wl,-z,relro,-z,now -Wl,-z,noexecstack -pie
override CFLAGS  += $(HARDEN_CFLAGS)
override LDFLAGS += $(HARDEN_LDFLAGS)
endif

B         = build
OBJ       = $(B)/obj
TEST_BIN  = $(B)/tests
TOOL_BIN  = $(B)/tools

CORE_SRCS = src/cuda_check.c src/ipc.c src/vmm.c src/multigpu.c src/kparams.c src/oom.c src/confine.c
CORE_OBJS = $(patsubst src/%.c,$(OBJ)/%.o,$(CORE_SRCS))
WORKER_SRCS = $(sort $(wildcard src/worker/*.c))
WORKER_OBJS = $(patsubst src/%.c,$(OBJ)/%.o,$(WORKER_SRCS))
DEPS      = $(CORE_OBJS:.o=.d) $(WORKER_OBJS:.o=.d) $(TOOL_BIN)/kbox_worker_daemon.d

TOOLS     = $(TOOL_BIN)/kbox $(TOOL_BIN)/kbox_worker_daemon
# the mix seed fill's C loop moved with seed_mix to kerneltools, whose Makefile builds it
# beside that package (no CUDA, so it builds first and on boxes without the toolkit);
# `make seedmix` and `make tools` here still build it
SEEDMIX   = ../kerneltools/build/lib/libkbox_seedmix.so

.PHONY: tools seedmix

tools: $(SEEDMIX) $(TOOLS)

seedmix: $(SEEDMIX)

$(SEEDMIX): ../kerneltools/src/seedmix.c
	$(MAKE) -C ../kerneltools seedmix

$(OBJ) $(TEST_BIN) $(TOOL_BIN):
	@mkdir -p $@

$(OBJ)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(TOOL_BIN)/kbox: tools/kbox.c | $(TOOL_BIN)
	$(CC) -Wall -Wextra -O2 -g $(HARDEN_CFLAGS) $< -o $@ $(HARDEN_LDFLAGS)

# The worker's own ioctl() must be the one libcuda calls (src/worker/worker_uvm.c), so it is exported.
# A worker linked without it sets no switch, and then refuses wherever the driver's HMM is on.
WORKER_LDFLAGS = -Wl,--export-dynamic-symbol=ioctl

$(TOOL_BIN)/kbox_worker_daemon: tools/kbox_worker_daemon.c tools/kbox_protocol.h \
		tools/kbox_protocol_gen.h src/worker/worker_state.h $(CORE_OBJS) $(WORKER_OBJS) | $(TOOL_BIN)
	$(CC) $(CFLAGS) $< $(CORE_OBJS) $(WORKER_OBJS) -o $@ $(LDFLAGS) $(WORKER_LDFLAGS)

-include $(DEPS)

# ── Local development and installation ──────────────────────────────────
#
# The KernelBox environment is the uv project in this directory (pyproject.toml), so `uv sync`
# here makes .venv with kernelbox, kerneltools and rsi-core installed editable from the checkout.
# The kbox launcher finds that .venv on its own. On macOS nothing CUDA builds: GPU work runs
# through a KernelBox deployment (docs/kernelbox.md), and only the Python side is installed.
PREFIX     ?= /usr/local
BINDIR      = $(PREFIX)/bin
VENV_PYTHON = $(CURDIR)/.venv/bin/python3
UV         ?= uv
SRC_PATH    = PYTHONPATH=python:../kerneltools/python:../../core
# Run the toolchain command without -m: importing kernelbox first preloads the pinned NVRTC.
KBOX_TC     = -c 'import sys; from kerneltools.cuda_toolchain import _main; sys.exit(_main(sys.argv[1:]))'

CHECK_C_SRCS = $(CORE_SRCS) $(WORKER_SRCS) tools/kbox.c tools/kbox_worker_daemon.c
CHECK_CFLAGS = -Wall -Wextra -O2 -g -I$(CUDA_HOME)/include -Isrc -Isrc/worker -Itools $(HARDEN_CFLAGS)

.PHONY: setup setup-mcp sync-python check-cuda cuda-pin cuda-verify cuda-version smoke \
        example-data check-c test-cli install uninstall clean

sync-python:
	@command -v $(UV) >/dev/null 2>&1 || { echo "uv is not on PATH: see https://docs.astral.sh/uv/"; exit 1; }
	$(UV) sync

ifeq ($(UNAME_S),Darwin)
setup: setup-mcp
	@echo "macOS: the Python side only, because the worker and kbox's GPU commands need Linux and CUDA."
else
setup: check-cuda sync-python tools example-data smoke
	@echo "Setup complete. Use ./build/tools/kbox, or run 'make install' to put kbox on PATH."
endif

# The Python environment with the MCP client and server, and no C or CUDA build.
setup-mcp: sync-python
	@echo "Python environment ready in $(CURDIR)/.venv"

# Is the system CUDA toolkit the pinned one (rsi_core.toolkit.VERSION)? Setup stops here
# before downloading anything when it is not.
check-cuda:
	@if [ "$(UNAME_S)" != "Linux" ]; then \
		echo "SKIP check-cuda: the local compile path is Linux only (current: $(UNAME_S))."; \
	elif [ "$$KBOX_NVRTC_SOURCE" = "wheel" ] || [ -n "$$KBOX_SKIP_CUDA_CHECK" ]; then \
		echo "SKIP check-cuda: KBOX_NVRTC_SOURCE=wheel or KBOX_SKIP_CUDA_CHECK is set."; \
	else \
		$(SRC_PATH) python3 $(KBOX_TC) check-system || { \
		  echo ""; \
		  echo "Install the pinned CUDA toolkit (or point CUDA_HOME or KBOX_NVRTC_LIB at it) and run"; \
		  echo "setup again. Without a toolkit, KBOX_NVRTC_SOURCE=wheel make setup installs the pinned"; \
		  echo "NVRTC wheel instead, and KBOX_SKIP_CUDA_CHECK=1 make setup sets up the Python side only."; \
		  exit 1; }; \
	fi

# Make the environment's NVRTC wheel the pinned one, for machines without a CUDA toolkit.
cuda-pin:
	@ARGS=$$($(SRC_PATH) "$(VENV_PYTHON)" $(KBOX_TC) pin-args --nvrtc-only); \
	echo "$(UV) pip install $$ARGS"; \
	$(UV) pip install --python "$(VENV_PYTHON)" $$ARGS

# Which toolchain is actually loaded here, by file hashes rather than version banners.
cuda-verify:
	@$(SRC_PATH) "$(VENV_PYTHON)" $(KBOX_TC) verify

cuda-version:
	@$(SRC_PATH) "$(VENV_PYTHON)" $(KBOX_TC) version

# After setup or any dependency change: the environment's own report of what works.
smoke:
	@$(SRC_PATH) "$(VENV_PYTHON)" -m kernelbox.doctor

# The HDF5 and .pt data that examples/dev reads.
example-data:
	"$(VENV_PYTHON)" tools/generate_example_data.py

# A syntax check of every C source against the real CUDA headers, with no link.
check-c:
	@if [ "$(UNAME_S)" != "Linux" ]; then \
		echo "SKIP check-c: the C worker builds on Linux with CUDA only (current: $(UNAME_S))."; \
	elif [ ! -r "$(CUDA_HOME)/include/cuda.h" ] || [ ! -r "$(CUDA_HOME)/include/nvrtc.h" ]; then \
		echo "SKIP check-c: no CUDA headers under $(CUDA_HOME)/include."; \
	else \
		for src in $(CHECK_C_SRCS); do \
			printf "  %-35s " "$$src"; \
			$(CC) $(CHECK_CFLAGS) -fsyntax-only "$$src" >/dev/null || exit $$?; \
			echo "OK"; \
		done; \
	fi

# The kbox command end to end on this machine's GPU: iterate, batch and the examples.
test-cli: tools
	@bash ../../extra-tests/kernelbox/kbox_cli.sh

# A wrapper on PATH that runs this checkout's launcher with this checkout's environment, so a
# pull and rebuild take effect without installing again.
install: $(TOOL_BIN)/kbox
	install -d $(BINDIR)
	@{ echo '#!/bin/sh'; \
	   if [ -x "$(VENV_PYTHON)" ]; then echo 'export KBOX_PYTHON="$(VENV_PYTHON)"'; fi; \
	   echo 'exec "$(CURDIR)/$(TOOL_BIN)/kbox" "$$@"'; } > $(BINDIR)/kbox
	chmod 755 $(BINDIR)/kbox
	@echo "installed $(BINDIR)/kbox"

uninstall:
	rm -f $(BINDIR)/kbox

clean:
	rm -rf $(B)
