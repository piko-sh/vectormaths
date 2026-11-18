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

package kernel

const (
	// convertPairCapacity is the number of pairs ConvertPairs returns.
	convertPairCapacity = 25

	// MinimumStride is the smallest stride with a Deinterleave kernel.
	MinimumStride = 2

	// MaximumStride is the largest stride with a Deinterleave kernel.
	MaximumStride = 4
)

var (
	// wrappingOps are the integer operations shared by signed and unsigned lanes.
	wrappingOps = []Op{OpAdd, OpSub, OpMul, OpAnd, OpOr, OpXor, OpAndNot}

	// orderedOps are the integer operations that depend on signedness.
	orderedOps = []Op{OpMin, OpMax, OpCmpEq, OpCmpNe, OpCmpLt, OpCmpLe, OpCmpGt, OpCmpGe}

	// floatBinaryOps are the float element-wise binary operations.
	floatBinaryOps = []Op{OpAdd, OpSub, OpMul, OpDiv, OpMin, OpMax, OpCmpEq, OpCmpNe, OpCmpLt, OpCmpLe, OpCmpGt, OpCmpGe}

	// integerReduceOps are the integer reductions.
	integerReduceOps = []Op{OpAdd, OpMul, OpAnd, OpOr, OpXor, OpMin, OpMax}

	// FloatUnaryOps are the float element-wise unary operations.
	FloatUnaryOps = []Op{OpNeg, OpAbs, OpSqrt, OpFloor, OpCeil, OpTrunc, OpRound}

	// floatReduceOps are the float reductions.
	floatReduceOps = []Op{OpAdd, OpMul, OpMin, OpMax}
)

// ConvertPair is one source and destination lane pair with a conversion kernel.
type ConvertPair struct {
	// From is the source lane.
	From Lane

	// To is the destination lane.
	To Lane
}

// ConvertPairs returns the conversions that have kernels.
//
// Returns []ConvertPair in a stable order.
func ConvertPairs() []ConvertPair {
	pairs := make([]ConvertPair, 0, convertPairCapacity)
	for _, from := range []Lane{I8, U8, I16, U16, I32, U32} {
		for _, to := range SignedLanes {
			if to.Bytes() > from.Bytes() {
				pairs = append(pairs, ConvertPair{From: from, To: to})
			}
		}
	}
	for _, from := range []Lane{I16, I32, I64} {
		for _, to := range SignedLanes {
			if to.Bytes() < from.Bytes() {
				pairs = append(pairs, ConvertPair{From: from, To: to})
			}
		}
	}
	return append(pairs,
		ConvertPair{From: I32, To: F32}, ConvertPair{From: U32, To: F32},
		ConvertPair{From: I32, To: F64}, ConvertPair{From: U32, To: F64},
		ConvertPair{From: F32, To: F64}, ConvertPair{From: F64, To: F32},
		ConvertPair{From: F32, To: I32},
	)
}

// SaturatePairs returns the saturating conversions that have kernels.
//
// Returns []ConvertPair in a stable order.
func SaturatePairs() []ConvertPair {
	sources := []Lane{I16, U16, I32, U32}
	pairs := make([]ConvertPair, 0, 2*len(sources))
	for _, from := range sources {
		half := from.Signed().Narrower()
		pairs = append(pairs, ConvertPair{From: from, To: half}, ConvertPair{From: from, To: half.Unsigned()})
	}
	return pairs
}

// Catalogue returns every kernel the generator tries to emit.
//
// Returns []Spec in a stable order.
func Catalogue() []Spec {
	specs := append(append(elementwiseSpecs(), reductionSpecs()...), memorySpecs()...)
	filtered := specs[:0]
	for _, spec := range specs {
		if !handWritten(spec) {
			filtered = append(filtered, spec)
		}
	}
	return filtered
}

// lanesOf returns one spec per lane for a shape and operation.
//
// Takes shape (Shape) which is the kernel shape.
// Takes op (Op) which is the operation.
// Takes lanes (...Lane) which are the element types.
//
// Returns []Spec in lane order.
func lanesOf(shape Shape, op Op, lanes ...Lane) []Spec {
	specs := make([]Spec, 0, len(lanes))
	for _, lane := range lanes {
		specs = append(specs, Spec{Shape: shape, Op: op, Lane: lane, From: lane, Stride: 0})
	}
	return specs
}

// elementwiseSpecs returns the element-wise kernels.
//
// Returns []Spec in a stable order.
func elementwiseSpecs() []Spec {
	var specs []Spec
	for _, shape := range []Shape{Binary, BinaryScalar} {
		for _, op := range wrappingOps {
			specs = append(specs, lanesOf(shape, op, SignedLanes...)...)
		}
		for _, op := range orderedOps {
			specs = append(specs, lanesOf(shape, op, IntegerLanes...)...)
		}
		for _, op := range floatBinaryOps {
			specs = append(specs, lanesOf(shape, op, FloatLanes...)...)
		}
	}
	specs = append(specs, lanesOf(ScalarBinary, OpSub, SignedLanes...)...)
	specs = append(specs, lanesOf(ScalarBinary, OpSub, FloatLanes...)...)
	specs = append(specs, lanesOf(ScalarBinary, OpDiv, FloatLanes...)...)
	for _, op := range []Op{OpNeg, OpNot, OpAbs, OpPopcount} {
		specs = append(specs, lanesOf(Unary, op, SignedLanes...)...)
	}
	for _, op := range FloatUnaryOps {
		specs = append(specs, lanesOf(Unary, op, FloatLanes...)...)
	}
	specs = append(specs, lanesOf(ShiftScalar, OpShl, SignedLanes...)...)
	specs = append(specs, lanesOf(ShiftScalar, OpShr, IntegerLanes...)...)
	specs = append(specs, lanesOf(Select, OpNone, SignedLanes...)...)
	specs = append(specs, lanesOf(Fill, OpNone, SignedLanes...)...)
	specs = append(specs, lanesOf(Fill, OpNone, FloatLanes...)...)
	return append(specs, lanesOf(Ramp, OpAdd, SignedLanes...)...)
}

// reductionSpecs returns the reductions and the mask searches.
//
// Returns []Spec in a stable order.
func reductionSpecs() []Spec {
	var specs []Spec
	for _, op := range integerReduceOps {
		lanes := SignedLanes
		if op == OpMin || op == OpMax {
			lanes = IntegerLanes
		}
		specs = append(specs, lanesOf(Reduce, op, lanes...)...)
	}
	for _, op := range floatReduceOps {
		specs = append(specs, lanesOf(Reduce, op, FloatLanes...)...)
	}
	specs = append(specs, lanesOf(FirstNonZero, OpNone, U8)...)
	specs = append(specs, lanesOf(FirstZero, OpNone, SignedLanes...)...)
	return append(specs, lanesOf(CountZero, OpNone, SignedLanes...)...)
}

// memorySpecs returns the conversion, translation, deinterleave and gather kernels.
//
// Returns []Spec in a stable order.
func memorySpecs() []Spec {
	var specs []Spec
	for _, pair := range ConvertPairs() {
		specs = append(specs, Spec{Shape: Convert, Op: OpNone, Lane: pair.To, From: pair.From, Stride: 0})
	}
	for _, pair := range SaturatePairs() {
		specs = append(specs, Spec{Shape: ConvertSaturate, Op: OpNone, Lane: pair.To, From: pair.From, Stride: 0})
	}
	specs = append(specs, lanesOf(Translate, OpNone, U8)...)
	for _, lane := range SignedLanes {
		for stride := MinimumStride; stride <= MaximumStride; stride++ {
			specs = append(specs, Spec{Shape: Deinterleave, Op: OpNone, Lane: lane, From: lane, Stride: stride})
		}
	}
	for _, element := range []Lane{I32, I64} {
		for _, index := range []Lane{I32, I64} {
			specs = append(specs, Spec{Shape: Gather, Op: OpNone, Lane: element, From: index, Stride: 0})
		}
	}
	return specs
}

// handWritten reports whether a hand-written kernel already covers a spec.
//
// Takes spec (Spec) which is a candidate kernel.
//
// Returns bool which is true for the float64 vector add.
func handWritten(spec Spec) bool {
	return spec.Shape == Binary && spec.Op == OpAdd && spec.Lane == F64
}
