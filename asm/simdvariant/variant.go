// Copyright 2026 PolitePixels Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// This project stands against fascism, authoritarianism, and all forms of
// oppression. We built this to empower people, not to enable those who would
// strip others of their rights and dignity.

package simdvariant

import (
	"errors"
	"strconv"

	"piko.sh/asmgen"
)

// Variant identifies one SIMD instruction-set variant of a kernel.
type Variant uint8

const (
	// SSE is the amd64 SSE/SSE2 variant, available on every amd64 CPU.
	SSE Variant = iota

	// AVX2 is the amd64 AVX2 variant, selected at run time when the CPU supports it.
	AVX2

	// NEON is the arm64 Advanced SIMD variant.
	NEON

	// SIMD128 is the WebAssembly 128-bit SIMD variant.
	SIMD128

	// variantCount sizes the name table and bounds valid variants.
	variantCount
)

const (
	// vectorBytes is the width of a 128-bit vector register in bytes.
	vectorBytes = 16

	// avx2VectorBytes is the width of an AVX2 YMM register in bytes.
	avx2VectorBytes = 32
)

var (
	// ErrUnknownVariant is recorded when an adapter is asked to emit a kernel for a variant
	// it does not implement.
	ErrUnknownVariant = errors.New("simdvariant: unsupported SIMD variant")

	// variantNames maps each variant to its display name.
	variantNames = [variantCount]string{
		SSE:     "SSE",
		AVX2:    "AVX2",
		NEON:    "NEON",
		SIMD128: "SIMD128",
	}
)

// String returns the variant's name, or a numeric form for an out-of-range value.
//
// Returns string such as "AVX2" or "Variant(9)".
func (v Variant) String() string {
	if v < variantCount {
		return variantNames[v]
	}
	return "Variant(" + strconv.Itoa(int(v)) + ")"
}

// VectorBytes returns the width of one vector register of the variant, in bytes.
//
// Returns int which is 32 for AVX2 and 16 for every other variant.
func (v Variant) VectorBytes() int {
	if v == AVX2 {
		return avx2VectorBytes
	}
	return vectorBytes
}

// Unsupported records that an adapter cannot emit an operation for a SIMD variant.
//
// Takes emitter (*asmgen.Emitter) which receives the failure.
// Takes operation (string) which names the kernel being emitted.
// Takes variant (Variant) which is the variant that was requested.
func Unsupported(emitter *asmgen.Emitter, operation string, variant Variant) {
	emitter.Fail("%w: %s for %s", ErrUnknownVariant, variant, operation)
}
