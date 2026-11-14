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
	// flagNoSplit marks a kernel as a leaf that needs no stack-bound check.
	flagNoSplit = "NOSPLIT"
)

// wasmHandler builds the wasm-only handler definition for one kernel.
//
// Takes name (string) which is the Go symbol the kernel defines.
// Takes comment (string) which is placed above the TEXT directive.
// Takes frameSize (string) which is the ABI0 frame, such as "$0-56".
// Takes emit (func(...)) which calls the port method for the kernel.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting wasm only.
func wasmHandler(
	name string,
	comment string,
	frameSize string,
	emit func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort),
) asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return asmgen.HandlerDefinition[VectormathsArchitecturePort]{
		CommentFunction: nil,
		Emit:            emit,
		Name:            name,
		Comment:         comment,
		FrameSize:       frameSize,
		Flags:           flagNoSplit,
		ArchFlags:       nil,
		ArchFrameSize:   nil,
		Architectures:   []asmgen.Architecture{asmgen.ArchitectureWASM},
	}
}

// handlerDotF32WASM returns the wasm SIMD128 float32 dot product handler.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting wasm.
func handlerDotF32WASM() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return wasmHandler("dotF32", "dotF32 computes sum(a[i]*b[i]) for f32 vectors using wasm SIMD128.", "$0-52",
		func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitDotProduct(emitter, simdvariant.SIMD128)
		})
}

// handlerEuclidSqF32WASM returns the wasm SIMD128 squared Euclidean distance handler.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting wasm.
func handlerEuclidSqF32WASM() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return wasmHandler("euclidSqF32Kern",
		"euclidSqF32Kern computes sum((a[i]-b[i])^2) for f32 vectors using wasm SIMD128.", "$0-52",
		func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitEuclideanDistanceSquared(emitter, simdvariant.SIMD128)
		})
}

// handlerNormaliseF32WASM returns the wasm SIMD128 in-place normalisation handler.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting wasm.
func handlerNormaliseF32WASM() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return wasmHandler("normaliseF32", "normaliseF32 scales an f32 vector to unit length using wasm SIMD128.", "$0-24",
		func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitNormalise(emitter, simdvariant.SIMD128)
		})
}

// handlerSumF64WASM returns the wasm SIMD128 float64 sum handler.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting wasm.
func handlerSumF64WASM() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return wasmHandler("sumF64Kern", "sumF64Kern computes sum(a[i]) for f64 vectors using wasm SIMD128.", "$0-32",
		func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitSum(emitter, simdvariant.SIMD128)
		})
}

// handlerAddF64WASM returns the wasm SIMD128 float64 element-wise add handler.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting wasm.
func handlerAddF64WASM() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return wasmHandler("addF64Kern", "addF64Kern computes dst[i] = a[i] + b[i] for f64 vectors using wasm SIMD128.", "$0-72",
		func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitAdd(emitter, simdvariant.SIMD128)
		})
}

// handlerDotF64WASM returns the wasm SIMD128 float64 dot product handler.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting wasm.
func handlerDotF64WASM() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return wasmHandler("dotF64Kern", "dotF64Kern computes sum(a[i]*b[i]) for f64 vectors using wasm SIMD128.", "$0-56",
		func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitDotF64(emitter, simdvariant.SIMD128)
		})
}

// handlerScaleF64WASM returns the wasm SIMD128 float64 in-place scale handler.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] targeting wasm.
func handlerScaleF64WASM() asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	return wasmHandler("scaleF64Kern", "scaleF64Kern computes a[i] *= k for f64 vectors using wasm SIMD128.", "$0-32",
		func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			architecture.EmitScaleF64(emitter, simdvariant.SIMD128)
		})
}
