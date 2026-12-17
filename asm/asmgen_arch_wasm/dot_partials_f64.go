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

const (
	// dotPartialsCount is the number of partial results SumF64 keeps, which is also the
	// number of elements one iteration of the ordered product kernel consumes.
	dotPartialsCount = 16

	// dotPartialsVectors is the number of v128 locals holding the partial results.
	dotPartialsVectors = dotPartialsCount / doubleLanes
)

var (
	// dotPartialsArguments are the arguments of func(partials, a, b []float64).
	dotPartialsArguments = []asmgen.Parameter{
		{Name: "partials", Kind: asmgen.ParameterSlice},
		{Name: "a", Kind: asmgen.ParameterSlice},
		{Name: "b", Kind: asmgen.ParameterSlice},
	}
)

// EmitDotPartialsF64 emits dotPartialsF64, which folds a[i]*b[i] into partials[i%16] for
// len(a) rounded down to a multiple of 16.
//
// Each product is rounded by its own F64x2Mul before the F64x2Add. Every partial result
// is the first operand of its add and a is the first operand of its multiply.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes variant (simdvariant.Variant) which must be SIMD128. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsWASMArch) EmitDotPartialsF64(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.SIMD128 {
		simdvariant.Unsupported(e, "EmitDotPartialsF64", variant)
		return
	}
	signature, ok := kernelSignature(e, dotPartialsArguments, nil)
	if !ok {
		return
	}
	body := core.NewBody(e)
	setFromArgument(body, signature, slotPartialsBase, firstPointer)
	setFromArgument(body, signature, slotABase, secondPointer)
	setFromArgument(body, signature, slotALength, remaining)
	setFromArgument(body, signature, slotBBase, thirdPointer)
	for index := range dotPartialsVectors {
		body.LoadAt(asmwasm.V128Load, firstPointer, index*vectorBytes)
		body.Op(asmwasm.Set, vectorLocal(firstPartialVector+index))
	}
	pointers := []string{secondPointer, thirdPointer}
	body.CountedLoop("runs", remaining, dotPartialsCount, dotPartialsCount*doubleBytes, pointers, func() {
		for index := range dotPartialsVectors {
			body.Op(asmwasm.Get, vectorLocal(firstPartialVector+index))
			body.LoadAt(asmwasm.V128Load, secondPointer, index*vectorBytes)
			body.LoadAt(asmwasm.V128Load, thirdPointer, index*vectorBytes)
			body.Op(asmwasm.F64x2Mul)
			body.Op(asmwasm.F64x2Add)
			body.Op(asmwasm.Set, vectorLocal(firstPartialVector+index))
		}
	})
	for index := range dotPartialsVectors {
		body.LoadPointer(firstPointer)
		body.Op(asmwasm.Get, vectorLocal(firstPartialVector+index))
		body.Op(asmwasm.V128Store, zeroImmediate, core.Immediate(index*vectorBytes))
	}
	body.Return()
}
