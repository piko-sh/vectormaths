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
	// floatTotal is the f32 local holding a float32 total.
	floatTotal = "F0"

	// floatScratch is the f32 local for float32 intermediates.
	floatScratch = "F1"

	// doubleTotal is the f64 local holding a float64 total.
	doubleTotal = "F16"

	// savedLength keeps a slice length for a second pass.
	savedLength = "R5"

	// floatBytes is the size of one float32.
	floatBytes = 4

	// smallestNormalF32 is the smallest positive normal float32, 0x1p-126.
	smallestNormalF32 = "$(1.1754943508222875e-38)"

	// largestF32 is the largest finite float32.
	largestF32 = "$(3.4028234663852886e+38)"
)

var (
	// pairArguments are the arguments of func(a, b []T).
	pairArguments = []asmgen.Parameter{{Name: "a", Kind: asmgen.ParameterSlice}, {Name: "b", Kind: asmgen.ParameterSlice}}

	// normaliseArguments are the arguments of func(v []float32).
	normaliseArguments = []asmgen.Parameter{{Name: "v", Kind: asmgen.ParameterSlice}}

	// float64Result is the single float64 result of a reduction.
	float64Result = []asmgen.Parameter{{Name: slotResult, Kind: asmgen.ParameterFloat64}}

	// float32Result is the single float32 result of a reduction.
	float32Result = []asmgen.Parameter{{Name: slotResult, Kind: asmgen.ParameterFloat32}}

	// float32Reduction is the shape of a float32 reduction.
	float32Reduction = reductionShape{
		zero:         asmwasm.F32Const,
		splat:        asmwasm.F32x4Splat,
		vectorAdd:    asmwasm.F32x4Add,
		extract:      asmwasm.F32x4ExtractLane,
		scalarAdd:    asmwasm.F32Add,
		scalarLoad:   asmwasm.F32Load,
		total:        floatTotal,
		lanes:        floatLanes,
		elementBytes: floatBytes,
	}

	// float64Reduction is the shape of a float64 reduction.
	float64Reduction = reductionShape{
		zero:         asmwasm.F64Const,
		splat:        asmwasm.F64x2Splat,
		vectorAdd:    asmwasm.F64x2Add,
		extract:      asmwasm.F64x2ExtractLane,
		scalarAdd:    asmwasm.F64Add,
		scalarLoad:   asmwasm.F64Load,
		total:        doubleTotal,
		lanes:        doubleLanes,
		elementBytes: doubleBytes,
	}
)

// reductionShape names the instructions and sizes of a lane-ordered reduction of one
// float width.
type reductionShape struct {
	// zero is the scalar constant mnemonic used to clear the lane sums.
	zero string

	// splat is the mnemonic that broadcasts a scalar to every lane.
	splat string

	// vectorAdd is the lane-wise add.
	vectorAdd string

	// extract is the mnemonic that pushes one lane.
	extract string

	// scalarAdd is the scalar add.
	scalarAdd string

	// scalarLoad is the scalar load.
	scalarLoad string

	// total is the scalar local that receives the result.
	total string

	// lanes is the number of lanes in a v128.
	lanes int

	// elementBytes is the size of one element.
	elementBytes int
}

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
	emitLaneReduction(body, float32Reduction, secondPointer, func() {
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
	emitLaneReduction(body, float32Reduction, secondPointer, func() {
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
// The kernel returns the float32 sum of squares and scales v only when that sum is a
// normal finite float32, so the caller can recompute the other cases more precisely.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes variant (simdvariant.Variant) which must be SIMD128. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsWASMArch) EmitNormalise(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.SIMD128 {
		simdvariant.Unsupported(e, "EmitNormalise", variant)
		return
	}
	signature, ok := kernelSignature(e, normaliseArguments, float32Result)
	if !ok {
		return
	}
	body := core.NewBody(e)
	setFromArgument(body, signature, "v_base", savedBase)
	setFromArgument(body, signature, "v_len", savedLength)
	emitRestartPass(body, firstPointer)
	emitLaneReduction(body, float32Reduction, firstPointer, func() {
		body.Op(asmwasm.F32x4Mul)
	}, func() {
		body.Op(asmwasm.F32Mul)
	})
	body.StoreResult(signature, slotResult, func() { body.Op(asmwasm.Get, floatTotal) })
	body.Op(asmwasm.Get, floatTotal)
	body.Op(asmwasm.F32Const, smallestNormalF32)
	body.Op(asmwasm.F32Ge)
	body.Op(asmwasm.Get, floatTotal)
	body.Op(asmwasm.F32Const, largestF32)
	body.Op(asmwasm.F32Le)
	body.Op(asmwasm.I32And)
	body.If("", func() { emitNormaliseScale(body) })
	body.Return()
}

// emitPairSetup loads the bases of a and b and the length of a.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
func emitPairSetup(body *core.Body, signature asmgen.Signature) {
	setFromArgument(body, signature, slotABase, firstPointer)
	setFromArgument(body, signature, slotBBase, secondPointer)
	setFromArgument(body, signature, slotALength, remaining)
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
	body.CountedLoop("scale_vectors", remaining, floatLanes, vectorBytes, pointers, func() {
		body.LoadPointer(firstPointer)
		body.LoadAt(asmwasm.V128Load, firstPointer, 0)
		body.Op(asmwasm.Get, laneScratch)
		body.Op(asmwasm.F32x4Mul)
		body.Op(asmwasm.V128Store, zeroImmediate, zeroImmediate)
	})
	body.CountedLoop("scale_scalars", remaining, 1, floatBytes, pointers, func() {
		body.LoadPointer(firstPointer)
		body.LoadAt(asmwasm.F32Load, firstPointer, 0)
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

// emitLaneReduction sums combined values lane by lane, adds the lanes in lane order, then
// adds the remaining elements one by one into shape.total.
//
// Takes body (*core.Body) which receives the instructions.
// Takes shape (reductionShape) which selects the float width.
// Takes second (string) which is the cursor for the second operand. Pass firstPointer to
// combine each element with itself.
// Takes combineVector (func()) which turns two v128 operands into one v128 of terms.
// Takes combineScalar (func()) which turns two scalar operands into one scalar term.
func emitLaneReduction(body *core.Body, shape reductionShape, second string, combineVector func(), combineScalar func()) {
	pointers := []string{firstPointer}
	if second != firstPointer {
		pointers = append(pointers, second)
	}
	body.Op(shape.zero, "$(0.0)")
	body.Op(shape.splat)
	body.Op(asmwasm.Set, laneSums)
	body.CountedLoop("sum_vectors", remaining, shape.lanes, vectorBytes, pointers, func() {
		body.Op(asmwasm.Get, laneSums)
		body.LoadAt(asmwasm.V128Load, firstPointer, 0)
		body.LoadAt(asmwasm.V128Load, second, 0)
		combineVector()
		body.Op(shape.vectorAdd)
		body.Op(asmwasm.Set, laneSums)
	})
	for lane := range shape.lanes {
		body.Op(asmwasm.Get, laneSums)
		body.Op(shape.extract, zeroImmediate, core.Immediate(lane))
		if lane > 0 {
			body.Op(shape.scalarAdd)
		}
	}
	body.Op(asmwasm.Set, shape.total)
	body.CountedLoop("sum_scalars", remaining, 1, shape.elementBytes, pointers, func() {
		body.Op(asmwasm.Get, shape.total)
		body.LoadAt(shape.scalarLoad, firstPointer, 0)
		body.LoadAt(shape.scalarLoad, second, 0)
		combineScalar()
		body.Op(shape.scalarAdd)
		body.Op(asmwasm.Set, shape.total)
	})
}
