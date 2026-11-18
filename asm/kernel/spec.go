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

import (
	"strconv"
	"strings"

	"piko.sh/asmgen"

	"piko.sh/vectormaths/asm/simdvariant"
)

const (
	// destinationName is the name of the destination slice argument.
	destinationName = "dst"

	// firstName is the name of the first operand slice argument.
	firstName = "a"

	// sourceName is the name of the source slice argument of conversions.
	sourceName = "src"

	// destinationPrefix starts a Go parameter list with a typed dst.
	destinationPrefix = "dst "

	// separator separates Go parameters.
	separator = ", "

	// ReductionBytes is the fixed width in bytes of partial results for float sums and
	// products.
	ReductionBytes = 128
)

// Op is the lane operation a kernel applies.
type Op uint8

const (
	// OpNone marks shapes that apply no lane operation, such as Fill.
	OpNone Op = iota

	// OpAdd adds lanes, wrapping for integers.
	OpAdd

	// OpSub subtracts lanes, wrapping for integers.
	OpSub

	// OpMul multiplies lanes, keeping the low half for integers.
	OpMul

	// OpDiv divides float lanes.
	OpDiv

	// OpAnd is bitwise AND.
	OpAnd

	// OpOr is bitwise OR.
	OpOr

	// OpXor is bitwise exclusive OR.
	OpXor

	// OpAndNot is a &^ b.
	OpAndNot

	// OpMin is the lane minimum with Go's builtin min semantics.
	OpMin

	// OpMax is the lane maximum with Go's builtin max semantics.
	OpMax

	// OpCmpEq gives all-ones lanes where a == b.
	OpCmpEq

	// OpCmpNe gives all-ones lanes where a != b.
	OpCmpNe

	// OpCmpLt gives all-ones lanes where a < b.
	OpCmpLt

	// OpCmpLe gives all-ones lanes where a <= b.
	OpCmpLe

	// OpCmpGt gives all-ones lanes where a > b.
	OpCmpGt

	// OpCmpGe gives all-ones lanes where a >= b.
	OpCmpGe

	// OpNeg negates lanes, wrapping for integers.
	OpNeg

	// OpNot inverts every bit.
	OpNot

	// OpAbs takes the absolute value, wrapping for integers.
	OpAbs

	// OpPopcount counts the set bits of each lane.
	OpPopcount

	// OpSqrt takes the float square root.
	OpSqrt

	// OpShl shifts left.
	OpShl

	// OpShr shifts right, arithmetically for signed lanes.
	OpShr

	// OpFloor rounds float lanes toward negative infinity.
	OpFloor

	// OpCeil rounds float lanes toward positive infinity.
	OpCeil

	// OpTrunc rounds float lanes toward zero.
	OpTrunc

	// OpRound rounds float lanes to the nearest integer, with halves away from zero as Go's
	// math.Round does.
	OpRound

	// opCount sizes the operation tables.
	opCount
)

// Shape is how a kernel walks its arguments.
type Shape uint8

const (
	// Binary writes dst[i] = a[i] op b[i].
	Binary Shape = iota

	// BinaryScalar writes dst[i] = a[i] op k.
	BinaryScalar

	// ScalarBinary writes dst[i] = k op a[i].
	ScalarBinary

	// Unary writes dst[i] = op a[i].
	Unary

	// ShiftScalar is func(dst, a []T, k uint64) with k below the lane width.
	ShiftScalar

	// Select writes a[i] to dst[i] when mask[i] is non-zero, and b[i] otherwise.
	Select

	// Fill writes k into every element of dst.
	Fill

	// Ramp continues from dst's seeded first vector using dst[i] = dst[i-lanes] + k.
	Ramp

	// Reduce folds every vector of a into the single-vector accumulator acc.
	Reduce

	// FirstNonZero returns the byte offset of the first vector with a non-zero byte, or the
	// whole-vector byte count when none is found.
	FirstNonZero

	// FirstZero returns the element index of the first vector with a zero lane, or the
	// whole-vector element count when none is found.
	FirstZero

	// CountZero counts zero lanes in whole vectors.
	CountZero

	// Convert writes dst[i] = D(src[i]) with wrapping narrowing.
	Convert

	// ConvertSaturate writes src[i] clamped to D's range into dst[i].
	ConvertSaturate

	// Translate writes dst[i] = lut[src[i]] with a 256-byte table.
	Translate

	// Deinterleave writes dst[i] = src[i*Stride], requiring Stride source elements per
	// output.
	Deinterleave

	// Gather writes dst[i] = src[idx[i]] until a vector holds an index outside src,
	// returning the number of elements gathered.
	Gather
)

var (
	// opNames are the lower-case kernel name stems of each operation.
	opNames = [opCount]string{
		OpNone: "", OpAdd: "add", OpSub: "sub", OpMul: "mul", OpDiv: "div",
		OpAnd: "and", OpOr: "or", OpXor: "xor", OpAndNot: "andNot",
		OpMin: "min", OpMax: "max",
		OpCmpEq: "cmpEq", OpCmpNe: "cmpNe", OpCmpLt: "cmpLt", OpCmpLe: "cmpLe", OpCmpGt: "cmpGt", OpCmpGe: "cmpGe",
		OpNeg: "neg", OpNot: "not", OpAbs: "abs", OpPopcount: "popcount", OpSqrt: "sqrt",
		OpShl: "shl", OpShr: "shr",
		OpFloor: "floor", OpCeil: "ceil", OpTrunc: "trunc", OpRound: "round",
	}
)

// Name returns the lower-case stem of the operation, such as "cmpLt".
//
// Returns string which is the stem.
func (o Op) Name() string { return opNames[o] }

// Title returns the stem with an upper-case first letter, such as "CmpLt".
//
// Returns string which is the title-cased stem.
func (o Op) Title() string {
	name := opNames[o]
	if name == "" {
		return ""
	}
	return strings.ToUpper(name[:1]) + name[1:]
}

// IsCompare reports whether the operation is a lane compare producing a mask.
//
// Returns bool which is true for OpCmpEq to OpCmpGe.
func (o Op) IsCompare() bool { return o >= OpCmpEq && o <= OpCmpGe }

// Spec identifies one kernel.
type Spec struct {
	// Shape is how the kernel walks its arguments.
	Shape Shape

	// Op is the lane operation, OpNone for shapes without one.
	Op Op

	// Lane is the element type, the destination type for conversions.
	Lane Lane

	// From is the source element type of a conversion, and is unused otherwise.
	From Lane

	// Stride is the element distance of a Deinterleave, or zero otherwise.
	Stride int
}

// Name returns the Go name stem of the kernel, without the variant suffix.
//
// Returns string such as "addI32", "addScalarI32" or "convertI8ToI32".
func (s Spec) Name() string {
	suffix := s.Lane.Suffix()
	switch s.Shape {
	case BinaryScalar, ShiftScalar:
		return s.Op.Name() + "Scalar" + suffix
	case ScalarBinary:
		return "scalar" + s.Op.Title() + suffix
	case Select:
		return "select" + suffix
	case Fill:
		return "fill" + suffix
	case Ramp:
		return "ramp" + suffix
	case Reduce:
		return s.Op.Name() + "Reduce" + suffix
	case FirstNonZero:
		return "firstNonZeroBytes"
	case FirstZero:
		return "firstZero" + suffix
	case CountZero:
		return "countZero" + suffix
	case Convert:
		return "convert" + s.From.Suffix() + "To" + suffix
	case ConvertSaturate:
		return "saturate" + s.From.Suffix() + "To" + suffix
	case Translate:
		return "translateBytes"
	case Gather:
		return "gather" + suffix + "By" + s.From.Suffix()
	case Deinterleave:
		return "deinterleave" + suffix + "By" + strconv.Itoa(s.Stride)
	default:
		return s.Op.Name() + suffix
	}
}

// Symbol returns the assembly symbol of the kernel for one variant.
//
// Takes variant (simdvariant.Variant) which selects the instruction set.
//
// Returns string such as "addI32AVX2".
func (s Spec) Symbol(variant simdvariant.Variant) string {
	return s.Name() + variant.String()
}

// DestinationLane returns the element type of the kernel's dst slice.
//
// Returns Lane which is the signed integer lane for float compares and Lane otherwise.
func (s Spec) DestinationLane() Lane {
	if s.Op.IsCompare() && s.Lane.IsFloat() {
		return s.Lane.Signed()
	}
	return s.Lane
}

// SourceLane returns the element type of the kernel's input slices.
//
// Returns Lane which is From for conversions and Lane otherwise.
func (s Spec) SourceLane() Lane {
	if s.Shape == Gather {
		return s.Lane
	}
	if s.Shape == Convert || s.Shape == ConvertSaturate {
		return s.From
	}
	return s.Lane
}

// OrderedPartials reports whether the kernel is a float sum or product, whose partial
// results must be the same on every variant because float addition and multiplication are
// not associative.
//
// Returns bool which is true for float Reduce kernels of OpAdd and OpMul.
func (s Spec) OrderedPartials() bool {
	return s.Shape == Reduce && s.Lane.IsFloat() && (s.Op == OpAdd || s.Op == OpMul)
}

// Accumulators returns the number of vectors of partial results the kernel keeps.
//
// Takes variant (simdvariant.Variant) which selects the vector width.
//
// Returns int which is ReductionBytes over the vector width for OrderedPartials kernels
// and 1 otherwise.
func (s Spec) Accumulators(variant simdvariant.Variant) int {
	if s.OrderedPartials() {
		return ReductionBytes / variant.VectorBytes()
	}
	return 1
}

// Unit returns the element count of the narrower type in one vector, or of the partial
// results of an OrderedPartials kernel.
//
// Takes variant (simdvariant.Variant) which selects the vector width.
//
// Returns int which is the element count per step.
func (s Spec) Unit(variant simdvariant.Variant) int {
	if s.OrderedPartials() {
		return ReductionBytes / s.Lane.Bytes()
	}
	width := min(s.SourceLane().Bytes(), s.DestinationLane().Bytes())
	switch s.Shape {
	case FirstNonZero, Translate:
		width = 1
	case Gather:
		width = max(s.Lane.Bytes(), s.From.Bytes())
	default:
	}
	return variant.VectorBytes() / width
}

// HasResult reports whether the kernel returns an int.
//
// Returns bool which is true for the search, count and gather shapes and checked
// conversions.
func (s Spec) HasResult() bool {
	return s.Shape == FirstNonZero || s.Shape == FirstZero || s.Shape == CountZero || s.Shape == Gather || s.Checked()
}

// Checked reports whether a float-to-integer kernel stops before an out-of-range or NaN
// vector.
//
// Returns bool which is true for float-to-integer conversions.
func (s Spec) Checked() bool {
	return s.Shape == Convert && s.From.IsFloat() && !s.Lane.IsFloat()
}

// Arguments returns the kernel's ABI0 arguments.
//
// Returns []asmgen.Parameter in declaration order.
func (s Spec) Arguments() []asmgen.Parameter {
	slice := func(name string) asmgen.Parameter { return asmgen.Parameter{Name: name, Kind: asmgen.ParameterSlice} }
	scalar := asmgen.Parameter{Name: "k", Kind: s.scalarKind()}
	destination, first, source := slice(destinationName), slice(firstName), slice(sourceName)
	switch s.Shape {
	case Binary:
		return []asmgen.Parameter{destination, first, slice("b")}
	case BinaryScalar, ScalarBinary, ShiftScalar:
		return []asmgen.Parameter{destination, first, scalar}
	case Unary:
		return []asmgen.Parameter{destination, first}
	case Select:
		return []asmgen.Parameter{destination, slice("mask"), first, slice("b")}
	case Fill, Ramp:
		return []asmgen.Parameter{destination, scalar}
	case Reduce:
		return []asmgen.Parameter{slice("acc"), first}
	case FirstNonZero, FirstZero, CountZero:
		return []asmgen.Parameter{first}
	case Translate:
		return []asmgen.Parameter{destination, source, {Name: "lut", Kind: asmgen.ParameterWord}}
	case Gather:
		return []asmgen.Parameter{destination, source, slice("idx")}
	default:
		return []asmgen.Parameter{destination, source}
	}
}

// Results returns the kernel's ABI0 results.
//
// Returns []asmgen.Parameter which is a single int for the search and count shapes and
// nil otherwise.
func (s Spec) Results() []asmgen.Parameter {
	if s.HasResult() {
		return []asmgen.Parameter{{Name: "ret", Kind: asmgen.ParameterWord}}
	}
	return nil
}

// GoParameters returns the Go parameter list of the kernel declaration.
//
// Returns string such as "dst, a, b []int32".
func (s Spec) GoParameters() string {
	element := "[]" + s.Lane.GoType()
	destination := "[]" + s.DestinationLane().GoType()
	scalar := separator + "k " + s.ScalarGoType()
	switch s.Shape {
	case Binary:
		if destination != element {
			return destinationPrefix + destination + ", a, b " + element
		}
		return "dst, a, b " + element
	case BinaryScalar, ScalarBinary:
		if destination != element {
			return destinationPrefix + destination + ", a " + element + scalar
		}
		return "dst, a " + element + scalar
	case ShiftScalar:
		return "dst, a " + element + scalar
	case Unary:
		return "dst, a " + element
	case Select:
		return "dst, mask, a, b " + element
	case Fill, Ramp:
		return destinationPrefix + element + scalar
	case Reduce:
		return "acc, a " + element
	case FirstNonZero:
		return "a []byte"
	case FirstZero, CountZero:
		return "a " + element
	case Translate:
		return "dst, src []byte, lut *[256]byte"
	case Gather:
		return "dst, src " + element + ", idx []" + s.From.GoType()
	default:
		return destinationPrefix + destination + ", src []" + s.From.GoType()
	}
}

// ScalarGoType returns the Go type of the kernel's k argument.
//
// Returns string which is float32 or float64 for float lanes and uint64 otherwise.
func (s Spec) ScalarGoType() string {
	if s.Lane.IsFloat() && s.Shape != ShiftScalar {
		return s.Lane.GoType()
	}
	return "uint64"
}

// scalarKind returns the ABI0 kind of the k argument.
//
// Returns asmgen.ParameterKind matching ScalarGoType.
func (s Spec) scalarKind() asmgen.ParameterKind {
	switch s.ScalarGoType() {
	case "float32":
		return asmgen.ParameterFloat32
	case "float64":
		return asmgen.ParameterFloat64
	default:
		return asmgen.ParameterWord
	}
}
