# vectormaths

Vector similarity, normalisation and operations on integer and floating-point slices
for Go. SIMD kernels run on amd64, arm64 and js/wasm, with Go fallbacks.

Module `piko.sh/vectormaths`. Go 1.27. Apache-2.0.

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

	// Choose a metric.
	fmt.Println(vectormaths.ComputeSimilarity(a, b, vectormaths.Cosine))

	// Call a metric directly.
	fmt.Println(vectormaths.CosineSimilarity(a, b))
	fmt.Println(vectormaths.DotProductSimilarity(a, b))

	// Use a checked form to detect invalid input.
	if similarity, err := vectormaths.CosineSimilarityChecked(a, b); err == nil {
		fmt.Println(similarity)
	}

	// Normalise in place, then compare with a single dot product.
	vectormaths.NormaliseF32(a)
	vectormaths.NormaliseF32(b)
	fmt.Println(vectormaths.DotProductSimilarity(a, b))
}
```

## What it provides

Similarity between two `[]float32` vectors. Mismatched-length or empty inputs return `0`
rather than panicking, and `ComputeSimilarity` treats an unknown metric as `Cosine`. Each
function has a `...Checked` form that returns an error wrapping `ErrLengthMismatch`,
`ErrEmptyVector`, `ErrZeroMagnitude` or `ErrUnknownMetric` instead, and `Metric.Valid`
reports whether a metric is supported.

- `ComputeSimilarity(a, b, metric)` - dispatch by `Metric`, choosing `Cosine`,
  `Euclidean` or `DotProduct`.
- `CosineSimilarity(a, b)` - cosine similarity, clamped to `[-1, 1]`.
- `EuclideanSimilarity(a, b)` - Euclidean distance mapped to a similarity score in
  `[0, 1]`.
- `DotProductSimilarity(a, b)` - the raw dot product.
- `EuclidSqF32(a, b)` - squared Euclidean distance for comparisons that do not need the
  square root.

Normalisation and magnitude.

- `NormaliseF32(v)` - scale `v` in place to unit length. A zero vector is left unchanged.
- `NormF32(v)` - the L2 (Euclidean) magnitude of `v`. `NormF32Checked` reports an empty
  vector as `ErrEmptyVector`.

### Float64 operations

`AddF64` and `DotF64` require slices of equal length and panic with an error wrapping
`ErrLengthMismatch` otherwise. `AddF64Checked` and `DotF64Checked` return that error
instead.

- `AddF64(dst, a, b)` - element-wise sum.
- `DotF64(a, b)` - dot product.
- `SumF64(a)` - sum of elements.
- `ScaleF64(a, k)` - scale in place by a scalar.

### Fast and consistent results

Similarity, distance, norm, normalisation and `DotF64` results can differ slightly
between CPUs.
Use their `Consistent` forms when you need the same bits across CPUs, architectures and
builds. They are slower than the default forms.

```go
score := vectormaths.CosineSimilarityConsistent(a, b)
```

## Integer and float slice operations

These functions work on plain slices of `int8` to `int64`, `uint8` to `uint64`,
`float32` and `float64`. Names follow a verb and a type suffix, such as `AddI32`,
`MinU16`, `ShrScalarI64` or `CmpLtF32`.

```go
a := []int32{1, 2, 3}
b := []int32{4, 5, 6}
dst := make([]int32, len(a))
vectormaths.AddI32(dst, a, b)
// dst is []int32{5, 7, 9}.
```

- **Element-wise** - `Add`, `Sub`, `Mul`, `And`, `Or`, `Xor`, `AndNot`, `Min`, `Max`,
  `Shl`, `Shr`, `Div`, `Rem` and the six compares, each with a vector-scalar form such as
  `AddScalarI8`, plus `ScalarSub` (`k - a[i]`). Floats add `Div` and `ScalarDiv`.
- **Unary** - `Neg`, `Not`, `Abs`, `Popcount`, and for floats `Neg`, `Abs`, `Sqrt`,
  `Floor`, `Ceil`, `Trunc` and `Round`. `Round` rounds halves away from zero, as
  `math.Round` does.
- **Select, ramp and fill** - `SelectI32` picks by a mask, `RampI16` writes
  `start + i*step`, and `FillF64` writes one value everywhere.
- **Reductions** - `Sum`, `Product`, `AndReduce`, `OrReduce`, `XorReduce`, `MinReduce` and
  `MaxReduce`, plus the mask reductions `CountTrue`, `AnyTrue`, `AllTrue` and `FirstTrue`.
- **Scans** - `PrefixSum`, `PrefixXor`, `PrefixMin` and `PrefixMax`, each with a carry in
  and out.
- **Conversions** - `Convert` matches Go's own conversion on the running platform, and
  `ConvertSaturate` clamps to the destination range.
- **Memory** - `Gather`, `Scatter`, `ScatterMasked`, `LoadStrided`, `StoreStrided`,
  `StoreStridedMasked`, and `TranslateBytes` for charset translation or gamma tables.

Integer arithmetic wraps as in Go, and shifts follow Go's rules. Element-wise float
operations follow Go's floating-point semantics. `Min` and `Max` follow Go's builtins
for NaNs and signed zeros.

Float `Sum` and `Product` give the same bits across CPUs, architectures and builds. Their
results can differ from a sequential loop.

Functions that can fault, such as division by zero, a negative shift count or an index
out of range, return the first faulting index and leave that element and later elements
unwritten.

Element-wise functions may reuse an input slice as `dst`. Partial overlap is not
supported. The destination of `Gather`, `Scatter` and the strided functions must not
overlap their other slices.

Wrapping arithmetic uses signed names such as `AddI32`, since the result bits are the
same for signed and unsigned values of the same width.

## SIMD and fallbacks

Available implementations depend on the architecture and build tags.

- **amd64** - SSE and AVX2 kernels selected using runtime CPU checks. The AVX2 float64
  dot product and float32 squared distance also require FMA.
- **arm64** - NEON assembly, part of the base arm64 ISA.
- **js/wasm** - WebAssembly SIMD128 assembly. Build with the `nosimd` tag for hosts
  without SIMD128.
- **everything else** - a pure Go implementation.
- **`safe` build tag, and js/wasm with `nosimd`** - a pure Go implementation, for
  environments where assembly or SIMD128 is unwanted or unavailable.

## Development

The assembly files and `zlanes_*.go` wrappers are generated.

```sh
make generate           # regenerate assembly and Go wrappers
make generate-validate  # check that generated files are up to date
make test               # run the test suite
```

Run `make help` for all development commands.
