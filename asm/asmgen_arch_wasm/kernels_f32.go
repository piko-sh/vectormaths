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

package asmgen_arch_wasm

import (
	"piko.sh/asmgen"
	core "piko.sh/asmgen/asmgen_arch_wasm"
	"piko.sh/asmgen/asmwasm"

	"piko.sh/vectormaths/asm/simdvariant"
)

// EmitDotProduct emits dotF32 for the SIMD128 variant.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes variant (simdvariant.Variant) which must be SIMD128. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsWASMArch) EmitDotProduct(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.SIMD128 {
		simdvariant.Unsupported(e, "EmitDotProduct", variant)
		return
	}
	signature, ok := kernelSignature(e, pairArguments, float32Result)
	if !ok {
		return
	}
	body := core.NewBody(e)
	emitPairSetup(body, signature)
	emitFloatReduction(body, secondPointer, func() {
		body.Op(asmwasm.F32x4Mul)
	}, func() {
		body.Op(asmwasm.F32Mul)
	})
	body.StoreResult(signature, slotResult, func() { body.Op(asmwasm.Get, floatTotal) })
	body.Return()
}

// EmitEuclideanDistanceSquared emits euclidSqF32Kern for the SIMD128 variant.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes variant (simdvariant.Variant) which must be SIMD128. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsWASMArch) EmitEuclideanDistanceSquared(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.SIMD128 {
		simdvariant.Unsupported(e, "EmitEuclideanDistanceSquared", variant)
		return
	}
	signature, ok := kernelSignature(e, pairArguments, float32Result)
	if !ok {
		return
	}
	body := core.NewBody(e)
	emitPairSetup(body, signature)
	emitFloatReduction(body, secondPointer, func() {
		body.Op(asmwasm.F32x4Sub)
		body.Op(asmwasm.Set, laneScratch)
		body.Op(asmwasm.Get, laneScratch)
		body.Op(asmwasm.Get, laneScratch)
		body.Op(asmwasm.F32x4Mul)
	}, func() {
		body.Op(asmwasm.F32Sub)
		body.Op(asmwasm.Set, floatScratch)
		body.Op(asmwasm.Get, floatScratch)
		body.Op(asmwasm.Get, floatScratch)
		body.Op(asmwasm.F32Mul)
	})
	body.StoreResult(signature, slotResult, func() { body.Op(asmwasm.Get, floatTotal) })
	body.Return()
}

// EmitNormalise emits normaliseF32 for the SIMD128 variant.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes variant (simdvariant.Variant) which must be SIMD128. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsWASMArch) EmitNormalise(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.SIMD128 {
		simdvariant.Unsupported(e, "EmitNormalise", variant)
		return
	}
	signature, ok := kernelSignature(e, normaliseArguments, nil)
	if !ok {
		return
	}
	body := core.NewBody(e)
	setFromArgument(body, signature, "v_base", savedBase)
	setFromArgument(body, signature, "v_len", savedLength)
	emitRestartPass(body, firstPointer)
	emitFloatReduction(body, firstPointer, func() {
		body.Op(asmwasm.F32x4Mul)
	}, func() {
		body.Op(asmwasm.F32Mul)
	})
	body.Op(asmwasm.Get, floatTotal)
	body.Op(asmwasm.F32Const, "$(0.0)")
	body.Op(asmwasm.F32Ne)
	body.If("", func() { emitNormaliseScale(body) })
	body.Return()
}

// emitNormaliseScale computes the reciprocal norm from floatTotal and multiplies every
// element of v by it.
//
// Takes body (*core.Body) which receives the instructions.
func emitNormaliseScale(body *core.Body) {
	body.Op(asmwasm.F64Const, "$(1.0)")
	body.Op(asmwasm.Get, floatTotal)
	body.Op(asmwasm.F64PromoteF32)
	body.Op(asmwasm.F64Sqrt)
	body.Op(asmwasm.F64Div)
	body.Op(asmwasm.F32DemoteF64)
	body.Op(asmwasm.Set, floatScratch)
	body.Op(asmwasm.Get, floatScratch)
	body.Op(asmwasm.F32x4Splat)
	body.Op(asmwasm.Set, laneScratch)
	emitRestartPass(body, firstPointer)
	pointers := []string{firstPointer}
	countedLoop(body, floatLanes, vectorBytes, pointers, func() {
		loadPointer(body, firstPointer)
		loadVector(body, firstPointer)
		body.Op(asmwasm.Get, laneScratch)
		body.Op(asmwasm.F32x4Mul)
		body.Op(asmwasm.V128Store, zeroImmediate, zeroImmediate)
	})
	countedLoop(body, 1, floatBytes, pointers, func() {
		loadPointer(body, firstPointer)
		loadScalar(body, asmwasm.F32Load, firstPointer)
		body.Op(asmwasm.Get, floatScratch)
		body.Op(asmwasm.F32Mul)
		body.Op(asmwasm.F32Store, zeroImmediate)
	})
}

// emitRestartPass points a cursor back at the saved base and restores the saved length.
//
// Takes body (*core.Body) which receives the instructions.
// Takes pointer (string) which is the R local to reset.
func emitRestartPass(body *core.Body, pointer string) {
	body.Op(asmwasm.Get, savedBase)
	body.Op(asmwasm.Set, pointer)
	body.Op(asmwasm.Get, savedLength)
	body.Op(asmwasm.Set, remaining)
}

// emitFloatReduction sums combined float32 values in lane order, then the scalar tail.
//
// Takes body (*core.Body) which receives the instructions.
// Takes second (string) which is the cursor for the second operand. Pass firstPointer to
// combine each element with itself.
// Takes combineVector (func()) which turns two v128 operands into one v128 of terms.
// Takes combineScalar (func()) which turns two f32 operands into one f32 term.
func emitFloatReduction(body *core.Body, second string, combineVector func(), combineScalar func()) {
	pointers := []string{firstPointer}
	if second != firstPointer {
		pointers = append(pointers, second)
	}
	clearLaneSums(body, asmwasm.F32x4Splat, asmwasm.F32Const)
	countedLoop(body, floatLanes, vectorBytes, pointers, func() {
		body.Op(asmwasm.Get, laneSums)
		loadVector(body, firstPointer)
		loadVector(body, second)
		combineVector()
		body.Op(asmwasm.F32x4Add)
		body.Op(asmwasm.Set, laneSums)
	})
	addLanes(body, asmwasm.F32x4ExtractLane, asmwasm.F32Add, floatLanes)
	body.Op(asmwasm.Set, floatTotal)
	countedLoop(body, 1, floatBytes, pointers, func() {
		body.Op(asmwasm.Get, floatTotal)
		loadScalar(body, asmwasm.F32Load, firstPointer)
		loadScalar(body, asmwasm.F32Load, second)
		combineScalar()
		body.Op(asmwasm.F32Add)
		body.Op(asmwasm.Set, floatTotal)
	})
}
