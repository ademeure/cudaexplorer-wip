# kerneltools builds one native piece: the seed mix's C loop, which python/kerneltools/seed_mix.py
# loads from build/lib beside the package. It needs no CUDA, so it builds on boxes without the
# toolkit. -ffp-contract=off keeps the bytes equal to the numpy reference's IEEE adds.
# Written by the kerneltools codemod (codemod/move.py). KernelBox's `make seedmix` and `make tools`
# call this target, so every existing build path still builds the library.
CC       = gcc
B        = build
SEEDMIX  = $(B)/lib/libkbox_seedmix.so
UNAME_S := $(shell uname -s)
HARDEN_CFLAGS  := $(if $(filter Darwin,$(UNAME_S)),,-fstack-protector-strong)
HARDEN_LDFLAGS := $(if $(filter Darwin,$(UNAME_S)),,-Wl,-z,relro,-z,now,-z,noexecstack)

.PHONY: all seedmix
all: seedmix

seedmix: $(SEEDMIX)

$(SEEDMIX): src/seedmix.c
	@mkdir -p $(@D)
	$(CC) -O3 -fPIC -shared -ffp-contract=off -pthread -Wall -Wextra $(HARDEN_CFLAGS) $< -o $@ $(HARDEN_LDFLAGS) -lm

