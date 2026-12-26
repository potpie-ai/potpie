# Potpie root Makefile
#
#   make programs   # build potpie and potpie-daemon with the graph explorer
#   make test       # test the native programs and the SDK
#   make help       # list all targets

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

.DEFAULT_GOAL := help
.PHONY: help ui-build ui-build-ci programs test test-sdk test-python test-context-engine check-specs check-graph-write

##@ Help

help: ## Show this help
	@awk 'BEGIN {FS = ":.*?## "} \
	     /^##@ / {sub(/^##@ /, ""); printf "\n\033[1m%s\033[0m\n", $$0; next} \
	     /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}' \
	     $(MAKEFILE_LIST)

##@ Native programs

UI_FRONTEND_DIR := potpie/daemon/http/ui/frontend

ui-build: ## Build the graph explorer (npm install + vite) into frontend/dist
	cd $(UI_FRONTEND_DIR) && npm install && npm run build

ui-build-ci: ## Build the graph explorer from package-lock.json
	cd $(UI_FRONTEND_DIR) && npm ci && npm run build

programs: ui-build-ci ## Build both programs in target/release, with the graph explorer beside them
	cargo build --release --locked -p potpie-cli -p potpie-daemon \
	  --features potpie-cli/onnx-runtime,potpie-daemon/onnx-runtime
	rm -rf target/release/ui
	cp -R $(UI_FRONTEND_DIR)/dist target/release/ui

##@ Tests

UV_RUN := uv run --frozen --all-packages --all-extras --no-extra embeddings-gpu
TEST_TIER ?=

test: test-sdk ## Test the native programs, then the Python SDK
	cargo test --workspace --locked

test-sdk: ## Test the Python SDK against this checkout's debug build
	cargo build --locked -p potpie-cli -p potpie-daemon
	uv run --no-cache --no-project --isolated --with pytest --with ./sdk/python \
	  python -m pytest -q -c /dev/null --rootdir sdk/python sdk/python/tests

test-python: ## Test the Python that a managed host imports, the parser and the hosted ledger
	$(UV_RUN) python -m pytest -q -n auto --dist loadfile tests scripts/tests
	cd potpie/parsing && $(UV_RUN) python -m pytest -q tests
	cd potpie/integrations && $(UV_RUN) python -m pytest -q tests
	cargo test --locked --manifest-path potpie/parsing/Cargo.toml --no-default-features --features documents

test-context-engine: ## Test the Python engine; TEST_TIER selects a CI acceptance tier
	cd potpie/context-engine && $(UV_RUN) python -m pytest -q \
	  $(if $(filter restart,$(TEST_TIER)),,-n auto --dist loadfile) \
	  $(if $(TEST_TIER),-p tests.required_acceptance --acceptance-tier $(TEST_TIER))

##@ Verification

check-specs: ## Check every TLA+ model and its negative controls (needs Java)
	./scripts/check-specs.sh

check-graph-write: ## Model-check the pot graph write door, plan commit and idempotency keys (needs Java)
	./scripts/check-graph-write.sh
