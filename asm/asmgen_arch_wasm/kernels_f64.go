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

var (
	// addArguments are the arguments of func(dst, a, b []float64).
	addArguments = []asmgen.Parameter{
		{Name: "dst", Kind: asmgen.ParameterSlice},
		{Name: "a", Kind: asmgen.ParameterSlice},
		{Name: "b", Kind: asmgen.ParameterSlice},
	}

	// scaleArguments are the arguments of func(a []float64, k float64).
	scaleArguments = []asmgen.Parameter{{Name: "a", Kind: asmgen.ParameterSlice}, {Name: "k", Kind: asmgen.ParameterFloat64}}
)

// EmitDotF64 emits dotF64Kern for the SIMD128 variant.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes variant (simdvariant.Variant) which must be SIMD128. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsWASMArch) EmitDotF64(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.SIMD128 {
		simdvariant.Unsupported(e, "EmitDotF64", variant)
		return
	}
	signature, ok := kernelSignature(e, pairArguments, float64Result)
	if !ok {
		return
	}
	body := core.NewBody(e)
	emitPairSetup(body, signature)
	emitLaneReduction(body, float64Reduction, secondPointer, func() {
		body.Op(asmwasm.F64x2Mul)
	}, func() {
		body.Op(asmwasm.F64Mul)
	})
	body.StoreResult(signature, slotResult, func() { body.Op(asmwasm.Get, doubleTotal) })
	body.Return()
}

// EmitAdd emits addF64Kern for the SIMD128 variant.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes variant (simdvariant.Variant) which must be SIMD128. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsWASMArch) EmitAdd(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.SIMD128 {
		simdvariant.Unsupported(e, "EmitAdd", variant)
		return
	}
	signature, ok := kernelSignature(e, addArguments, nil)
	if !ok {
		return
	}
	body := core.NewBody(e)
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotABase, secondPointer)
	setFromArgument(body, signature, slotBBase, thirdPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	pointers := []string{firstPointer, secondPointer, thirdPointer}
	body.CountedLoop("vectors", remaining, doubleLanes, vectorBytes, pointers, func() {
		body.LoadPointer(firstPointer)
		body.LoadAt(asmwasm.V128Load, secondPointer, 0)
		body.LoadAt(asmwasm.V128Load, thirdPointer, 0)
		body.Op(asmwasm.F64x2Add)
		body.Op(asmwasm.V128Store, zeroImmediate, zeroImmediate)
	})
	body.CountedLoop("scalars", remaining, 1, doubleBytes, pointers, func() {
		body.LoadPointer(firstPointer)
		body.LoadAt(asmwasm.F64Load, secondPointer, 0)
		body.LoadAt(asmwasm.F64Load, thirdPointer, 0)
		body.Op(asmwasm.F64Add)
		body.Op(asmwasm.F64Store, zeroImmediate)
	})
	body.Return()
}

// EmitScaleF64 emits scaleF64Kern for the SIMD128 variant.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes variant (simdvariant.Variant) which must be SIMD128. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsWASMArch) EmitScaleF64(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.SIMD128 {
		simdvariant.Unsupported(e, "EmitScaleF64", variant)
		return
	}
	signature, ok := kernelSignature(e, scaleArguments, nil)
	if !ok {
		return
	}
	body := core.NewBody(e)
	setFromArgument(body, signature, slotABase, firstPointer)
	setFromArgument(body, signature, slotALength, remaining)
	setFromArgument(body, signature, "k", doubleScratch)
	body.Op(asmwasm.Get, doubleScratch)
	body.Op(asmwasm.F64x2Splat)
	body.Op(asmwasm.Set, laneScratch)
	pointers := []string{firstPointer}
	body.CountedLoop("vectors", remaining, doubleLanes, vectorBytes, pointers, func() {
		body.LoadPointer(firstPointer)
		body.LoadAt(asmwasm.V128Load, firstPointer, 0)
		body.Op(asmwasm.Get, laneScratch)
		body.Op(asmwasm.F64x2Mul)
		body.Op(asmwasm.V128Store, zeroImmediate, zeroImmediate)
	})
	body.CountedLoop("scalars", remaining, 1, doubleBytes, pointers, func() {
		body.LoadPointer(firstPointer)
		body.LoadAt(asmwasm.F64Load, firstPointer, 0)
		body.Op(asmwasm.Get, doubleScratch)
		body.Op(asmwasm.F64Mul)
		body.Op(asmwasm.F64Store, zeroImmediate)
	})
	body.Return()
}
