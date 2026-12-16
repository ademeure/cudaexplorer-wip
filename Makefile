# Developer builds. The UI installers manage their own verified tools.
CARGO ?= cargo
PYTHON ?= python3
CHECK_TOOLS ?= $(PYTHON) tests/tools.py
TOOLS_GUIDE ?= See docs/assembler.md for examples and docs/local.md for the UI.

.PHONY: help tools check-tools sass-native cuda-edit sass-engine-native
help:
	@echo 'make test           Quick CPU checks of the riskiest code, in seconds'
	@echo 'make extra-tests    The rest of the CPU tests, optionally ARGS="extra-tests/isa"'
	@echo 'make native-tests   The Rust tests of every Cargo workspace (slow)'
	@echo 'make tools          Build the standalone assembler and cubin editor'
	@echo 'make check-tools    Build and test both commands without a GPU'
	@echo 'make native-libs    Build the Python runtime libraries'
	@echo '$(TOOLS_GUIDE)'

UV ?= uv
.PHONY: test extra-tests native-tests
test:
	$(UV) run tests/unit.py $(ARGS)
extra-tests:
	$(UV) run tests/extra.py $(ARGS)

# Runs every workspace even after a failure, then fails if any did.
CARGO_WORKSPACES := core/native/idwalk cudaparsers cudaparsers/ffi \
	$(addprefix sass-isa/native/,cfgwalk regflow sass_engine sassrw stallwalk timing viewerstore) \
	sass-isa/regen-rs sass-isa/sched_rs studio/kernelscope/native/tracedec
native-tests: need-cargo
	@failed=; for dir in $(CARGO_WORKSPACES); do \
		echo "== $$dir"; \
		$(CARGO) test --locked --release --no-fail-fast --manifest-path "$$dir/Cargo.toml" || failed="$$failed $$dir"; \
	done; \
	if [ -n "$$failed" ]; then echo "Failed:$$failed"; exit 1; fi

# Say what to install before a Rust build, rather than "cargo: No such file or directory".
.PHONY: need-cargo
need-cargo:
	@command -v $(CARGO) >/dev/null 2>&1 || { \
	  echo 'The Rust builds need Cargo, which is not on PATH. Install Rust from https://rustup.rs, open a new terminal'; \
	  echo 'and repeat the command. docs/assembler.md#build-the-tools-once explains the build.'; exit 1; }

# Put the result where the loaders look even with CARGO_TARGET_DIR set.
build = $(CARGO) build --locked --release --manifest-path "$(1)/Cargo.toml" --target-dir "$(1)/target" $(2)
tools: sass-native cuda-edit
check-tools: tools
	$(CHECK_TOOLS)

sass-native:
	$(call build,sass-isa/regen-rs,--bin sass)
cuda-edit:
	$(call build,cudaparsers,--bin cuda-edit)
sass-engine-native:
	$(call build,sass-isa/native/sass_engine)

LIBS := cfgwalk-native stallwalk-native tracedec-native idwalk-native regflow-native \
        cudaparsers-ffi sassrw-native viewerstore-native timing-native sched-rs-native
.PHONY: native-libs $(LIBS)
native-libs: $(LIBS)
sass-native cuda-edit sass-engine-native $(LIBS): need-cargo

cfgwalk-native stallwalk-native regflow-native sassrw-native viewerstore-native timing-native:
	$(call build,sass-isa/native/$(patsubst %-native,%,$@))
tracedec-native:
	$(call build,studio/kernelscope/native/tracedec)
idwalk-native:
	$(call build,core/native/idwalk)
cudaparsers-ffi:
	$(call build,cudaparsers/ffi)
sched-rs-native:
	$(call build,sass-isa/sched_rs,-p sass-sched-ffi)
