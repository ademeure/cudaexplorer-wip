# Developer builds. The UI installers manage their own verified tools.
CARGO ?= cargo
PYTHON ?= python3
CHECK_TOOLS ?= $(PYTHON) tests/tools.py
TOOLS_GUIDE ?= See docs/assembler.md for examples and docs/local.md for the UI.

.PHONY: help tools check-tools sass-native cuda-edit sass-engine-native corpus-index
help:
	@echo 'make test           Quick CPU checks of the riskiest code, in seconds'
	@echo 'make extra-tests    The rest of the CPU tests, optionally ARGS="extra-tests/isa"'
	@echo 'make native-tests   The Rust tests of every Cargo workspace (slow)'
	@echo 'make quick          The CPU tests your change reaches, from units.toml and the import graph'
	@echo 'make check-regular  Every CPU, corpus and browser test under 0.25 s, and one slot in 16 of the slower ones'
	@echo 'make check-extreme  Every CPU, corpus and browser test, and the Rust tests'
	@echo 'make check-gpu      The gpu and modal tiers (a CUDA device, or KernelBox through KBOX_MCP_URL)'
	@echo '                    UNITS=a,b picks units; TIER_ARGS, QUICK_ARGS and "-- pytest args" pass on; BUILDS=0 skips the'
	@echo '                    native builds they start with (docs/dev/TEST_TIERS.md)'
	@echo 'make tools          Build the standalone assembler and cubin editor'
	@echo 'make check-tools    Build and test both commands without a GPU'
	@echo 'make native-libs    Build the Python runtime libraries'
	@echo 'make corpus-index   Build the Corpus Search helper (Unix only)'
	@echo 'make lint           The repository lints: secrets, private values, workflows, vendored folders, docs'
	@echo 'make api-check      The generated docs are current and every public surface in units.toml answers'
	@echo 'make install-hooks  Run quick checks before each commit, and the lints and make test before each push'
	@echo 'make kg-edge        Build the self-host gateway in Rust (studio/gateway)'
	@echo '$(TOOLS_GUIDE)'

UV ?= uv
.PHONY: test extra-tests native-tests
test:
	$(UV) run tests/unit.py $(ARGS)
extra-tests:
	$(UV) run tests/extra.py $(ARGS)

# The tier runner (testing/tier.py) runs each unit's tests (units.toml) as pytest legs that share the
# machine's memory and cores. SLOT=K names check-regular's slot, WHOLE=1 and SAMPLE=PCT shape a quick.
# Each target first builds what the tests need (the assembler, cuda-edit, the runtime libraries and kg-check),
# because on Linux a test that skips for a missing build fails its tier; BUILDS=0 leaves the builds out.
TIER ?= $(UV) run testing/tier.py run
CHECK_BUILDS := $(if $(filter 0,$(BUILDS)),,tools native-libs kg-check)
.PHONY: quick check-regular check-extreme check-gpu flakes
quick: $(CHECK_BUILDS)
	$(UV) run testing/affected.py $(QUICK_ARGS)
check-regular: $(CHECK_BUILDS)
	$(TIER) --tier cpu,corpus,browser --regular $(TIER_ARGS)
check-extreme: $(CHECK_BUILDS)
	$(TIER) --tier cpu,corpus,browser $(TIER_ARGS)
check-gpu: $(CHECK_BUILDS)
	$(TIER) --tier gpu,modal --no-cargo $(TIER_ARGS)
flakes:
	$(PYTHON) testing/flake_ledger.py report

# Runs every workspace even after a failure, then fails if any did.
CARGO_WORKSPACES := core/native/idwalk cudaparsers cudaparsers/ffi \
	$(addprefix sass-isa/native/,cfgwalk corpus_index regflow sass_engine sassrw stallwalk timing viewerstore) \
	sass-isa/regen-rs sass-isa/sched_rs studio/kernelscope/native/tracedec studio/gateway/kg-edge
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
# Corpus Search's helper, which the viewer finds in sass-isa/native/corpus_index/target/release.
corpus-index:
	$(call build,sass-isa/native/corpus_index)

# kg-edge, the self-host gateway in Rust (studio/gateway/README.md). Its crates live in one cargo home, which
# kg-edge-crates fills once over the network, so every later build is --offline. A fetch that fails is reported and
# ignored, so a build that is there still serves; a build that needs a missing crate then fails in cargo, naming it.
KG_EDGE_CARGO_HOME ?= $(or $(XDG_CACHE_HOME),$(HOME)/.cache)/cudaexplorer/cargo
KG_EDGE_FETCH = CARGO_HOME=$(KG_EDGE_CARGO_HOME) $(CARGO) fetch --locked --manifest-path studio/gateway/kg-edge/Cargo.toml
.PHONY: kg-edge kg-edge-crates
kg-edge-crates: need-cargo
	-@$(KG_EDGE_FETCH) --offline -q 2>/dev/null || $(KG_EDGE_FETCH)
kg-edge: kg-edge-crates
	CARGO_HOME=$(KG_EDGE_CARGO_HOME) $(call build,studio/gateway/kg-edge,--offline)

LIBS := cfgwalk-native stallwalk-native tracedec-native idwalk-native regflow-native \
        cudaparsers-ffi sassrw-native viewerstore-native timing-native sched-rs-native
.PHONY: native-libs $(LIBS)
native-libs: $(LIBS)
sass-native cuda-edit sass-engine-native corpus-index $(LIBS): need-cargo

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

# The repository lints (docs/development.md#run-the-repository-lints). The secret lint's judge is the
# kg-check binary, stamped with the sha256 of its sources so that a stale build is refused.
.PHONY: lint kg-check install-hooks
kg-check: need-cargo
	src=$$($(PYTHON) scripts/kg_check.py --source) && KG_CHECK_SOURCE=$$src $(call build,scripts/kg-check)
	@$(PYTHON) scripts/kg_check.py --check
lint: kg-check
	$(PYTHON) scripts/kg_check.py --all

# The docs units.toml defines (docs/PUBLIC_API.md, the unit table of docs/ARCHITECTURE.md) and the public surfaces'
# probes. make api-check runs both checks; docs-gen rewrites the generated docs after a units.toml edit.
.PHONY: docs-gen docs-check contract-smoke api-check pin-audit
docs-gen:
	$(PYTHON) scripts/docs.py gen
docs-check:
	$(PYTHON) scripts/docs.py check
contract-smoke:
	$(UV) run scripts/contract_smoke.py --allow-skip $(SMOKE_ARGS)
api-check: docs-check contract-smoke
pin-audit:
	$(PYTHON) scripts/pin_audit.py patches

# Copies scripts/hooks/* into this clone's hooks folder; run it again after a hook changes.
install-hooks:
	@hooks=$$(git rev-parse --git-path hooks) && mkdir -p "$$hooks" && \
	for h in scripts/hooks/*; do \
		install -m 0755 "$$h" "$$hooks/" && echo "installed $$hooks/$${h##*/}"; \
	done
