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

	"piko.sh/vectormaths/asm/simdvariant"
)

const (
	// dotPartialsF64Frame is the ABI0 frame of func(partials, a, b []float64).
	dotPartialsF64Frame = "$0-72"
)

// dotPartialsF64Handlers returns the handler definitions for the kernels that fold
// rounded float64 products into the 16 partial results of SumF64.
//
// Returns []asmgen.HandlerDefinition[VectormathsArchitecturePort] containing all
// supported variants.
func dotPartialsF64Handlers() []asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return []asmgen.HandlerDefinition[VectormathsArchitecturePort]{
		dotPartialsF64Handler("dotPartialsF64SSE", "using SSE2", asmgen.ArchitectureAMD64, simdvariant.SSE),
		dotPartialsF64Handler("dotPartialsF64AVX2", "using AVX2, without FMA", asmgen.ArchitectureAMD64, simdvariant.AVX2),
		dotPartialsF64Handler("dotPartialsF64", "using NEON, without FMA", asmgen.ArchitectureARM64, simdvariant.NEON),
		dotPartialsF64Handler("dotPartialsF64", "using wasm SIMD128", asmgen.ArchitectureWASM, simdvariant.SIMD128),
	}
}

// dotPartialsF64Handler returns the handler definition for one ordered product kernel.
//
// Takes name (string) which is the Go symbol the kernel defines.
// Takes instructions (string) which names the instruction set in the comment.
// Takes architecture (asmgen.Architecture) which is the only target.
// Takes variant (simdvariant.Variant) which selects the instruction set.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] with a $0-72 NOSPLIT
// frame.
func dotPartialsF64Handler(
	name string,
	instructions string,
	architecture asmgen.Architecture,
	variant simdvariant.Variant,
) asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return asmgen.HandlerDefinition[VectormathsArchitecturePort]{
		CommentFunction: nil,
		Name:            name,
		Comment:         name + " folds a[i]*b[i], rounded, into partials[i%16] for whole runs of 16, " + instructions + ".",
		FrameSize:       dotPartialsF64Frame,
		Flags:           flagNoSplit,
		ArchFlags:       nil,
		ArchFrameSize:   nil,
		Architectures:   []asmgen.Architecture{architecture},
		Emit: func(emitter *asmgen.Emitter, port VectormathsArchitecturePort) {
			port.EmitDotPartialsF64(emitter, variant)
		},
	}
}
