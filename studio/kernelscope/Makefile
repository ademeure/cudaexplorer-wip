# KernelScope's one-command example demos (examples/README.md). Each target
# starts a serve on its own port and data folder unless one already answers,
# installs the example's projects and plans, and prints the URL. Re-running
# updates the same serve.
#
# Override any tool with KSCOPE_PYTHON, SASS_SERVE_BIN and CUDA_EDIT.

PORT ?= 8410
NC_PORT ?= 8411
DS_PORT ?= 8412

.PHONY: help llmc-demo nanochat-demo deepseek-demo

help:
	@echo "llmc-demo      one command: serve + both llm.c projects + captures (PORT=$(PORT))"
	@echo "nanochat-demo  one command: serve + the nanochat block project + captures (NC_PORT=$(NC_PORT))"
	@echo "deepseek-demo  one command: serve + the four FP8/FP4 reference kernels (DS_PORT=$(DS_PORT))"

llmc-demo:
	examples/llmc/demo.sh $(PORT)

nanochat-demo:
	examples/nanochat/demo.sh $(NC_PORT)

# DS_PORT is this demo's own default; `make deepseek-demo PORT=8412`
# works too, because a PORT given on the command line wins.
deepseek-demo:
	examples/deepseek/demo.sh $(if $(findstring command,$(origin PORT)),$(PORT),$(DS_PORT))
