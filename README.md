# vectormaths

A small library for **float32 vector similarity and normalisation**, SIMD-accelerated on
amd64 and arm64.

Vector search, recommendation, and embedding workloads spend most of their time in a handful
of tight numeric loops, such as: dot products, squared distances and L2 norms. `vectormaths` 
provides exactly those primitives and nothing else. Each one has a hand-written Plan 9 assembly 
kernel for amd64 (AVX2) and arm64, and a pure Go fallback everywhere else, so the same call is 
fast where SIMD is available and correct where it is not. The package is pure maths with no 
domain types, you bring your own vectors as plain `[]float32` slices.

Module `piko.sh/vectormaths`. Go 1.26. Apache-2.0.

## Install

```sh
go get piko.sh/vectormaths
```

## Usage

```go
package main

import (
	"fmt"

	"piko.sh/vectormaths"
)

func main() {
	a := []float32{1, 2, 3}
	b := []float32{4, 5, 6}

	// Pick a metric explicitly...
	fmt.Println(vectormaths.ComputeSimilarity(a, b, vectormaths.Cosine))

	// ...or call the metric directly.
	fmt.Println(vectormaths.CosineSimilarity(a, b))
	fmt.Println(vectormaths.DotProductSimilarity(a, b))

	// Normalise in place, then compare with a single dot product.
	vectormaths.NormaliseF32(a) // a now has unit length
	vectormaths.NormaliseF32(b)
	fmt.Println(vectormaths.DotProductSimilarity(a, b))
}
```

## What it provides

Similarity between two `[]float32` vectors. Mismatched-length or empty inputs return `0`
rather than panicking.

- `ComputeSimilarity(a, b, metric)` - dispatch by `Metric`: `Cosine`, `Euclidean`, or
  `DotProduct`.
- `CosineSimilarity(a, b)` - cosine similarity in `[-1, 1]`.
- `EuclideanSimilarity(a, b)` - Euclidean distance mapped to a similarity score in `[0, 1]`.
- `DotProductSimilarity(a, b)` - the raw dot product.
- `EuclidSqF32(a, b)` - squared Euclidean distance; preserves ordering while skipping the
  `sqrt`, ideal for nearest-neighbour comparisons.

Normalisation and magnitude.

- `NormaliseF32(v)` - scale `v` in place to unit length. A zero vector is left unchanged.
- `NormF32(v)` - the L2 (Euclidean) magnitude of `v`.

Low-level float64 vector primitives, each SIMD-accelerated on the same terms.

- `AddF64(dst, a, b)` - element-wise sum.
- `DotF64(a, b)` - dot product.
- `SumF64(a)` - sum of elements.
- `ScaleF64(a, k)` - scale in place by a scalar.

## SIMD and fallbacks

The build-tag layout selects a kernel at compile time:

- **amd64** - AVX2 assembly (8-wide), with a runtime CPU check that falls back to SSE
  assembly (4-wide) on machines without AVX2.
- **arm64** - NEON assembly (4-wide), part of the base arm64 ISA.
- **everything else** - a pure Go implementation.
- **`safe` build tag and `js/wasm`** - a pure Go implementation, for environments where
  assembly is unwanted or unavailable.

Every path is exercised against the same cross-verification tests, so the fallbacks stay
numerically consistent with the assembly.

## Generated assembly

The `.s` files in this repository are generated, not written by hand. The handler
descriptions live in `./asm`, the amd64 and arm64 adapters emit them, and `./cmd/asmgen`
drives generation.

```sh
make generate           # rewrite the .s files
make generate-validate  # fail if the committed .s files are stale (run this in CI)
```

Because generation is deterministic and byte-exact, the committed assembly is golden-tested:
CI regenerates it in memory and diffs it line by line. See
[`piko.sh/asmgen`](https://piko.sh/asmgen) for how the generator works.

## Development

```sh
make test        # run the test suite
make test-race   # run it under the race detector
make crossarch   # cross-compile for arm64
```

Run `make help` for the full list of targets.
