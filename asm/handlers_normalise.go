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

// normaliseHandlers returns the handler definitions for the SIMD vector normalisation
// functions.
//
// Returns []asmgen.HandlerDefinition[VectormathsArchitecturePort] containing all
// supported variants.
func normaliseHandlers() []asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return []asmgen.HandlerDefinition[VectormathsArchitecturePort]{
		handlerNormaliseF32SSE(),
		handlerNormaliseF32AVX2(),
		handlerNormaliseF32NEON(),
		handlerNormaliseF32WASM(),
	}
}

// handlerNormaliseF32SSE returns the handler definition for the SSE in-place
// normalisation function.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting amd64 with a
// $0-28 NOSPLIT frame.
func handlerNormaliseF32SSE() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return asmgen.HandlerDefinition[VectormathsArchitecturePort]{
		Name:          "normaliseF32SSE",
		Comment:       "normaliseF32SSE scales normal-range v to unit length and returns its sum of squares.",
		Architectures: []asmgen.Architecture{asmgen.ArchitectureAMD64},
		FrameSize:     "$0-28", Flags: "NOSPLIT",
		Emit: func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitNormalise(emitter, simdvariant.SSE)
		},
	}
}

// handlerNormaliseF32AVX2 returns the handler definition for the AVX2 in-place
// normalisation function.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting amd64 with a
// $0-28 NOSPLIT frame.
func handlerNormaliseF32AVX2() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return asmgen.HandlerDefinition[VectormathsArchitecturePort]{
		Name:          "normaliseF32AVX2",
		Comment:       "normaliseF32AVX2 scales normal-range v to unit length and returns its sum of squares.",
		Architectures: []asmgen.Architecture{asmgen.ArchitectureAMD64},
		FrameSize:     "$0-28", Flags: "NOSPLIT",
		Emit: func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitNormalise(emitter, simdvariant.AVX2)
		},
	}
}

// handlerNormaliseF32NEON returns the handler definition for the NEON in-place
// normalisation function.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting arm64 with a
// $0-28 NOSPLIT frame.
func handlerNormaliseF32NEON() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return asmgen.HandlerDefinition[VectormathsArchitecturePort]{
		Name:          "normaliseF32",
		Comment:       "normaliseF32 scales normal-range v to unit length and returns its sum of squares.",
		Architectures: []asmgen.Architecture{asmgen.ArchitectureARM64},
		FrameSize:     "$0-28", Flags: "NOSPLIT",
		Emit: func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitNormalise(emitter, simdvariant.NEON)
		},
	}
}
