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

package asm

import (
	"piko.sh/asmgen"

	vectormaths_amd64 "piko.sh/vectormaths/asm/asmgen_arch_amd64"
	vectormaths_arm64 "piko.sh/vectormaths/asm/asmgen_arch_arm64"
	vectormaths_wasm "piko.sh/vectormaths/asm/asmgen_arch_wasm"
	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

var (
	_ VectormathsArchitecturePort = (*vectormaths_amd64.VectormathsAMD64Arch)(nil)

	_ VectormathsArchitecturePort = (*vectormaths_arm64.VectormathsARM64Arch)(nil)

	_ VectormathsArchitecturePort = (*vectormaths_wasm.VectormathsWASMArch)(nil)
)

// VectormathsArchitecturePort extends the core ArchitecturePort with SIMD vectormaths
// operations for dot product and euclidean distance.
type VectormathsArchitecturePort interface {
	asmgen.ArchitecturePort

	// EmitDotProduct emits the dot product assembly function body for the given SIMD
	// variant.
	//
	// Takes emitter (*asmgen.Emitter) which receives the generated instructions.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	EmitDotProduct(emitter *asmgen.Emitter, variant simdvariant.Variant)

	// EmitEuclideanDistanceSquared emits the squared Euclidean distance assembly function
	// body for the given SIMD variant.
	//
	// Takes emitter (*asmgen.Emitter) which receives the generated instructions.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	EmitEuclideanDistanceSquared(emitter *asmgen.Emitter, variant simdvariant.Variant)

	// EmitNormalise emits the in-place normalisation assembly function body for the given
	// SIMD variant.
	//
	// Takes emitter (*asmgen.Emitter) which receives the generated instructions.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	EmitNormalise(emitter *asmgen.Emitter, variant simdvariant.Variant)

	// EmitAdd emits the float64 pointwise add assembly function body for the given SIMD
	// variant.
	//
	// Takes emitter (*asmgen.Emitter) which receives the generated instructions.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	EmitAdd(emitter *asmgen.Emitter, variant simdvariant.Variant)

	// EmitDotF64 emits the float64 dot product assembly function body for the given SIMD
	// variant.
	//
	// Takes emitter (*asmgen.Emitter) which receives the generated instructions.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	EmitDotF64(emitter *asmgen.Emitter, variant simdvariant.Variant)

	// EmitScaleF64 emits the in-place float64 vector-by-scalar multiply assembly function
	// body for the given SIMD variant.
	//
	// Takes emitter (*asmgen.Emitter) which receives the generated instructions.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	EmitScaleF64(emitter *asmgen.Emitter, variant simdvariant.Variant)

	// EmitDotPartialsF64 emits the body that folds the rounded product a[i]*b[i] into
	// partials[i%16] for the given SIMD variant.
	//
	// Takes emitter (*asmgen.Emitter) which receives the generated instructions.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	EmitDotPartialsF64(emitter *asmgen.Emitter, variant simdvariant.Variant)

	// SupportsKernel reports whether the adapter emits a parametric kernel for a variant.
	//
	// Takes spec (kernel.Spec) which identifies the kernel.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	//
	// Returns bool which is true when EmitKernel produces a body.
	SupportsKernel(spec kernel.Spec, variant simdvariant.Variant) bool

	// KernelGuard returns the Go condition checked before running the kernel.
	//
	// Takes spec (kernel.Spec) which identifies the kernel.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	//
	// Returns string which is a Go boolean expression or "".
	KernelGuard(spec kernel.Spec, variant simdvariant.Variant) string

	// EmitKernel emits the body of a parametric kernel.
	//
	// Takes emitter (*asmgen.Emitter) which receives the generated instructions.
	// Takes spec (kernel.Spec) which identifies the kernel.
	// Takes variant (simdvariant.Variant) which selects the instruction set.
	EmitKernel(emitter *asmgen.Emitter, spec kernel.Spec, variant simdvariant.Variant)
}
