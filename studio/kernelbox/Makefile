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
