# Copyright 2026 PolitePixels Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

GO ?= go
GOLANGCI_LINT ?= golangci-lint
QEMU_ARM64 ?= qemu-aarch64-static
QEMU_AMD64 ?= qemu-x86_64-static

# Emulate an AVX2 CPU without FMA, as some hypervisors expose.
NOFMA_CPU ?= Haswell-noTSX,-fma

WASM_EXEC = $(shell $(GO) env GOROOT)/lib/wasm/go_js_wasm_exec

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

.PHONY: generate
generate: ## Generate the Plan 9 assembly (.s) files
	$(GO) run ./cmd/asmgen

.PHONY: generate-validate
generate-validate: ## Verify the committed .s files are up to date
	$(GO) run ./cmd/asmgen -validate

.PHONY: build
build: ## Build all packages
	$(GO) build ./...

.PHONY: test
test: ## Run the test suite
	$(GO) test ./...

.PHONY: test-race
test-race: ## Run the test suite with the race detector
	$(GO) test -race ./...

.PHONY: test-safe
test-safe: ## Run the test suite with the pure-Go safe build
	$(GO) test -tags safe ./...

.PHONY: test-cover
test-cover: ## Run the test suite with per-package coverage
	$(GO) test -cover ./...

.PHONY: test-wasm
test-wasm: ## Run the root tests under js/wasm with and without SIMD128 (needs node)
	GOOS=js GOARCH=wasm $(GO) test -exec "$(WASM_EXEC)" .
	GOOS=js GOARCH=wasm $(GO) test -tags nosimd -exec "$(WASM_EXEC)" .

.PHONY: test-arm64
test-arm64: ## Run the root tests on arm64 under qemu user emulation (needs qemu-aarch64-static)
	@command -v $(QEMU_ARM64) >/dev/null 2>&1 || { echo "test-arm64: $(QEMU_ARM64) not found; install qemu-user-static" >&2; exit 1; }
	GOARCH=arm64 $(GO) test -exec $(QEMU_ARM64) .

.PHONY: test-nofma
test-nofma: ## Run the root tests on an AVX2 CPU model without FMA under qemu (needs qemu-x86_64-static)
	@command -v $(QEMU_AMD64) >/dev/null 2>&1 || { echo "test-nofma: $(QEMU_AMD64) not found; install qemu-user-static" >&2; exit 1; }
	GOARCH=amd64 VECTORMATHS_EXPECT_CPU=avx2-nofma $(GO) test -exec "$(QEMU_AMD64) -cpu $(NOFMA_CPU)" .

.PHONY: test-all
test-all: test-cover test-safe test-wasm test-arm64 test-nofma ## Run every test lane

.PHONY: lint
lint: ## Run golangci-lint over the default, safe, arm64 and js/wasm builds
	$(GOLANGCI_LINT) run ./...
	$(GOLANGCI_LINT) run --build-tags safe ./...
	GOARCH=arm64 $(GOLANGCI_LINT) run ./...
	GOOS=js GOARCH=wasm $(GOLANGCI_LINT) run .

.PHONY: vet
vet: ## Run go vet over every build configuration
	$(GO) vet ./...
	$(GO) vet -tags safe ./...
	GOARCH=arm64 $(GO) vet ./...
	GOOS=js GOARCH=wasm $(GO) vet .
	GOOS=js GOARCH=wasm $(GO) vet -tags nosimd .

.PHONY: crossarch
crossarch: ## Cross-compile for arm64, js/wasm and wasip1
	GOARCH=arm64 $(GO) build ./...
	GOOS=js GOARCH=wasm $(GO) build .
	GOOS=js GOARCH=wasm $(GO) build -tags nosimd .
	GOOS=wasip1 GOARCH=wasm $(GO) build .

.PHONY: tidy
tidy: ## Tidy the module dependencies
	$(GO) mod tidy

.PHONY: fmt
fmt: ## Format the source tree
	$(GO) fmt ./...
