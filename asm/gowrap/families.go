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

package gowrap

import (
	"fmt"
	"strings"

	"piko.sh/vectormaths/asm/kernel"
)

const (
	// lengthNote is the doc paragraph of functions that check slice lengths.
	lengthNote = "A length mismatch causes a panic with an error wrapping ErrLengthMismatch."

	// aliasNote describes the permitted overlap of a destination with its inputs.
	aliasNote = "It may be an input slice, but must not partially overlap one."

	// floatMinMaxNote describes Go's builtin min and max semantics for floats.
	floatMinMaxNote = "Any NaN gives NaN, and -0 is below +0."

	// floatCompareNote describes IEEE compares.
	floatCompareNote = "A NaN compares false with everything except not-equal, which is true."

	// destinationName is the name of the destination slice parameter.
	destinationName = "dst"

	// operandName is the name of the first operand slice parameter.
	operandName = "a"

	// operandDoc describes a single operand slice.
	operandDoc = "is the operand slice"

	// space separates the parts of a doc formula.
	space = " "

	// scalarInfix marks the vector-scalar functions, as in AddScalarI32.
	scalarInfix = "Scalar"

	// partialsNote describes the fixed order of the float sums and products.
	partialsNote = "Element i is %s into partial result i mod %d, the partial results are combined in order, " +
		"and the elements after the last whole run of %d follow one by one. Every architecture and instruction " +
		"set uses this order, so the result is the same everywhere, but it can differ from a sequential loop in " +
		"the last bits."
)

var (
	// wrappingOps are the integer operations shared by signed and unsigned data.
	wrappingOps = []kernel.Op{kernel.OpAdd, kernel.OpSub, kernel.OpMul, kernel.OpAnd, kernel.OpOr, kernel.OpXor, kernel.OpAndNot}

	// compareOps are the lane compares.
	compareOps = []kernel.Op{kernel.OpCmpEq, kernel.OpCmpNe, kernel.OpCmpLt, kernel.OpCmpLe, kernel.OpCmpGt, kernel.OpCmpGe}

	// floatArithmeticOps are the float element-wise operations with a float result.
	floatArithmeticOps = []kernel.Op{kernel.OpAdd, kernel.OpSub, kernel.OpMul, kernel.OpDiv, kernel.OpMin, kernel.OpMax}
)

// elementwise builds an element-wise function around a kernel.
//
// Takes spec (kernel.Spec) which is the kernel and its lane.
// Takes name (string) which is the exported name.
// Takes summary (string) which is the first doc paragraph.
// Takes parameters ([]parameter) which are the Go parameters.
// Takes reference (string) which is the reference function.
// Takes notes (...string) which are extra doc paragraphs.
//
// Returns function which runs the kernel over whole vectors and the reference on the
// tail.
func elementwise(spec kernel.Spec, name string, summary string, parameters []parameter, reference string, notes ...string) function {
	var slices []string
	scalar := ""
	for _, each := range parameters {
		if each.goType[0] == '[' {
			slices = append(slices, each.name)
			continue
		}
		scalar = each.name
	}
	lengths := make([][2]string, 0, len(slices)-1)
	for _, other := range slices[1:] {
		lengths = append(lengths, [2]string{slices[0], other})
	}
	allNotes := notes
	if len(lengths) > 0 {
		allNotes = append([]string{lengthNote, aliasNote}, notes...)
	}
	return function{
		name: name, summary: summary, notes: allNotes, parameters: parameters,
		result: "", resultDocs: nil, lengths: lengths, reference: reference,
		family: familyElementwise, spec: spec, lane: spec.Lane, slices: slices, scalar: scalar, op: spec.Op,
	}
}

// destination is the dst parameter of a lane.
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns parameter which describes dst.
func destination(lane kernel.Lane) parameter {
	return parameter{name: destinationName, goType: sliceType(lane), doc: "receives the result"}
}

// operands returns the a and b parameters of a lane.
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns []parameter which describe a and b.
func operands(lane kernel.Lane) []parameter {
	return []parameter{
		{name: operandName, goType: sliceType(lane), doc: "is the first operand slice"},
		{name: "b", goType: sliceType(lane), doc: "is the second operand slice"},
	}
}

// binaryText describes a binary operation on two operands.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is the element type.
// Takes left (string) which is the first operand text.
// Takes right (string) which is the second operand text.
//
// Returns string which is the summary tail after the function name.
func binaryText(op kernel.Op, lane kernel.Lane, left string, right string) string {
	switch {
	case op.IsCompare():
		return "writes all ones to dst[i] where " + left + space + op.Operator() + space + right + ", and zero elsewhere."
	case op == kernel.OpMin || op == kernel.OpMax:
		return "writes dst[i] = " + op.Name() + "(" + left + ", " + right + ") for every element."
	case lane.IsFloat():
		return "writes dst[i] = " + left + space + op.Operator() + space + right + " for every element."
	default:
		return "writes dst[i] = " + left + space + op.Operator() + space + right + " for every element."
	}
}

// opNotes returns the extra doc paragraphs of an operation on a lane.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns []string which may be empty.
func opNotes(op kernel.Op, lane kernel.Lane) []string {
	switch {
	case lane.IsFloat() && (op == kernel.OpMin || op == kernel.OpMax):
		return []string{floatMinMaxNote}
	case lane.IsFloat() && op.IsCompare():
		return []string{floatCompareNote}
	default:
		return nil
	}
}

// binaryOpsFor returns the vector-vector operations of a lane.
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns []kernel.Op in output order.
func binaryOpsFor(lane kernel.Lane) []kernel.Op {
	switch {
	case lane.IsFloat():
		return append(append([]kernel.Op{}, floatArithmeticOps...), compareOps...)
	case lane.IsUnsigned():
		return append([]kernel.Op{kernel.OpMin, kernel.OpMax}, compareOps...)
	default:
		return append(append(append([]kernel.Op{}, wrappingOps...), kernel.OpMin, kernel.OpMax), compareOps...)
	}
}

var (
	// allLanes are the lanes in output order.
	allLanes = []kernel.Lane{kernel.I8, kernel.I16, kernel.I32, kernel.I64, kernel.U8, kernel.U16, kernel.U32, kernel.U64, kernel.F32, kernel.F64}
)

// referenceName returns the reference function of an operation and shape.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is the element type.
// Takes suffix (string) which is "" or scalarInfix.
//
// Returns string such as "refAddScalar".
func referenceName(op kernel.Op, lane kernel.Lane, suffix string) string {
	if op == kernel.OpDiv && lane.IsFloat() {
		return "refDivFloat" + suffix
	}
	return "ref" + op.Title() + suffix
}

// binaryFunctions returns the vector-vector element-wise functions.
//
// Returns []function for every lane and operation.
func binaryFunctions() []function {
	var list []function
	for _, lane := range allLanes {
		for _, op := range binaryOpsFor(lane) {
			spec := kernel.Spec{Shape: kernel.Binary, Op: op, Lane: lane, From: lane, Stride: 0}
			name := op.Title() + lane.Suffix()
			parameters := append([]parameter{destination(spec.DestinationLane())}, operands(lane)...)
			list = append(list, elementwise(spec, name, name+" "+binaryText(op, lane, "a[i]", "b[i]"),
				parameters, referenceName(op, lane, ""), opNotes(op, lane)...))
		}
	}
	return list
}

// scalarFunctions returns the vector-scalar element-wise functions.
//
// Returns []function for every lane and operation.
func scalarFunctions() []function {
	var list []function
	for _, lane := range allLanes {
		scalar := parameter{name: "k", goType: lane.GoType(), doc: "is the scalar operand"}
		source := parameter{name: operandName, goType: sliceType(lane), doc: operandDoc}
		for _, op := range binaryOpsFor(lane) {
			spec := kernel.Spec{Shape: kernel.BinaryScalar, Op: op, Lane: lane, From: lane, Stride: 0}
			name := op.Title() + scalarInfix + lane.Suffix()
			parameters := []parameter{destination(spec.DestinationLane()), source, scalar}
			list = append(list, elementwise(spec, name, name+" "+binaryText(op, lane, "a[i]", "k"),
				parameters, referenceName(op, lane, scalarInfix), opNotes(op, lane)...))
		}
		reversed := []kernel.Op{kernel.OpSub}
		switch {
		case lane.IsFloat():
			reversed = append(reversed, kernel.OpDiv)
		case lane.IsUnsigned():
			reversed = nil
		}
		for _, op := range reversed {
			spec := kernel.Spec{Shape: kernel.ScalarBinary, Op: op, Lane: lane, From: lane, Stride: 0}
			name := scalarInfix + op.Title() + lane.Suffix()
			parameters := []parameter{destination(lane), source, scalar}
			list = append(list, elementwise(spec, name, name+" "+binaryText(op, lane, "k", "a[i]"),
				parameters, "refScalar"+op.Title()+map[bool]string{true: "Float", false: ""}[op == kernel.OpDiv], opNotes(op, lane)...))
		}
	}
	return list
}

// unaryFunctions returns the unary element-wise functions.
//
// Returns []function for every lane and operation.
func unaryFunctions() []function {
	var list []function
	for _, lane := range allLanes {
		if lane.IsUnsigned() {
			continue
		}
		ops := []kernel.Op{kernel.OpNeg, kernel.OpNot, kernel.OpAbs, kernel.OpPopcount}
		if lane.IsFloat() {
			ops = kernel.FloatUnaryOps
		}
		for _, op := range ops {
			spec := kernel.Spec{Shape: kernel.Unary, Op: op, Lane: lane, From: lane, Stride: 0}
			name := op.Title() + lane.Suffix()
			reference := "ref" + op.Title()
			if lane.IsFloat() && op != kernel.OpNeg {
				reference += lane.Suffix()
			}
			parameters := []parameter{destination(lane), {name: operandName, goType: sliceType(lane), doc: operandDoc}}
			list = append(list, elementwise(spec, name, name+" "+unarySummary(op)+".", parameters, reference, unaryNotes(op, lane)...))
		}
	}
	return list
}

// unarySummary returns the summary tail of a unary operation after the function name.
//
// Takes op (kernel.Op) which is a unary operation.
//
// Returns string which describes the effect on every element.
func unarySummary(op kernel.Op) string {
	switch op {
	case kernel.OpNeg:
		return "writes dst[i] = -a[i] for every element"
	case kernel.OpNot:
		return "writes dst[i] = ^a[i] for every element"
	case kernel.OpAbs:
		return "writes the absolute value of a[i] to dst[i] for every element"
	case kernel.OpPopcount:
		return "writes the number of set bits of a[i] to dst[i] for every element"
	case kernel.OpSqrt:
		return "writes the square root of a[i] to dst[i] for every element"
	case kernel.OpFloor:
		return "writes a[i] rounded toward negative infinity to dst[i] for every element"
	case kernel.OpCeil:
		return "writes a[i] rounded toward positive infinity to dst[i] for every element"
	case kernel.OpTrunc:
		return "writes a[i] rounded toward zero to dst[i] for every element"
	case kernel.OpRound:
		return "writes a[i] rounded to the nearest integer to dst[i] for every element"
	default:
		return "writes " + op.Name() + "(a[i]) to dst[i] for every element"
	}
}

// unaryNotes returns the extra doc paragraphs of a unary operation on a lane.
//
// Takes op (kernel.Op) which is a unary operation.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns []string which may be empty.
func unaryNotes(op kernel.Op, lane kernel.Lane) []string {
	switch {
	case lane.IsFloat() && op == kernel.OpNeg:
		return []string{"It flips the sign bit, so it also negates zeros and NaNs."}
	case op == kernel.OpRound:
		return []string{"Halves round away from zero, as math.Round does. Zeros keep their sign, and NaNs and infinities are unchanged."}
	case op == kernel.OpFloor || op == kernel.OpCeil || op == kernel.OpTrunc:
		return []string{"Zeros keep their sign, and NaNs and infinities are unchanged."}
	case !lane.IsFloat() && (op == kernel.OpNeg || op == kernel.OpAbs):
		return []string{"Integers wrap, so the minimum value stays the same."}
	default:
		return nil
	}
}

// shiftFunctions returns the vector-count and scalar-count shift functions.
//
// Returns []function for every integer lane.
func shiftFunctions() []function {
	list := make([]function, 0, 4*len(kernel.IntegerLanes))
	for _, lane := range kernel.IntegerLanes {
		for _, op := range []kernel.Op{kernel.OpShl, kernel.OpShr} {
			list = append(list, shiftPair(lane, op)...)
		}
	}
	return list
}

// shiftPair returns the vector-count and scalar-count forms of one shift.
//
// Takes lane (kernel.Lane) which is the integer element type.
// Takes op (kernel.Op) which is OpShl or OpShr.
//
// Returns []function which holds both forms.
func shiftPair(lane kernel.Lane, op kernel.Op) []function {
	direction := "left"
	fill := "Counts of the lane width or more give zero."
	if op == kernel.OpShr {
		direction = "right"
		if !lane.IsUnsigned() {
			direction = "right arithmetically"
			fill = "Counts of the lane width or more fill every bit with the sign bit."
		}
	}
	name := op.Title() + lane.Suffix()
	fault := "Unsigned counts never fault, so the result is always len(dst)."
	if !lane.IsUnsigned() {
		fault = "Processing stops before the first negative count."
	}
	vectorCount := function{
		name:    name,
		summary: name + " writes dst[i] = a[i] shifted " + direction + " by counts[i] for every element.",
		notes:   []string{lengthNote, aliasNote, fill, fault},
		parameters: []parameter{
			destination(lane),
			{name: operandName, goType: sliceType(lane), doc: operandDoc},
			{name: "counts", goType: sliceType(lane), doc: "holds the shift count of each element"},
		},
		result:     "int",
		resultDocs: []string{"Returns int which is the index of the first faulting element, or len(dst) when none faults."},
		lengths:    [][2]string{{destinationName, operandName}, {destinationName, "counts"}},
		reference:  "ref" + op.Title(),
		family:     familyGoOnly,
		spec:       kernel.Spec{Shape: kernel.ShiftScalar, Op: op, Lane: lane, From: lane, Stride: 0},
		lane:       lane,
		slices:     []string{destinationName, operandName, "counts"},
		scalar:     "",
		op:         op,
	}
	scalarName := op.Title() + scalarInfix + lane.Suffix()
	kernelLane := lane
	if op == kernel.OpShl {
		kernelLane = lane.Signed()
	}
	spec := kernel.Spec{Shape: kernel.ShiftScalar, Op: op, Lane: kernelLane, From: kernelLane, Stride: 0}
	scalarFunction := elementwise(spec, scalarName,
		scalarName+" writes dst[i] = a[i] shifted "+direction+" by k for every element.",
		[]parameter{
			destination(lane),
			{name: operandName, goType: sliceType(lane), doc: operandDoc},
			{name: "k", goType: "uint", doc: "is the shift count"},
		}, "ref"+op.Title()+scalarInfix, fill)
	scalarFunction.family = familyShiftScalar
	scalarFunction.lane = lane
	return []function{vectorCount, scalarFunction}
}

// divisionFunctions returns the integer division and remainder functions.
//
// Returns []function for every integer lane.
func divisionFunctions() []function {
	list := make([]function, 0, 4*len(kernel.IntegerLanes))
	for _, lane := range kernel.IntegerLanes {
		for _, op := range []string{"Div", "Rem"} {
			word := map[string]string{"Div": "a[i] / b[i]", "Rem": "a[i] % b[i]"}[op]
			wrap := []string{}
			if !lane.IsUnsigned() {
				wrap = []string{map[string]string{
					"Div": "The minimum value divided by -1 wraps to the minimum value, as in Go.",
					"Rem": "The minimum value modulo -1 is 0, as in Go.",
				}[op]}
			}
			name := op + lane.Suffix()
			list = append(list, function{
				name:    name,
				summary: name + " writes dst[i] = " + word + " for every element.",
				notes:   append([]string{lengthNote, aliasNote, "Processing stops before the first zero divisor."}, wrap...),
				parameters: append([]parameter{destination(lane)}, []parameter{
					{name: operandName, goType: sliceType(lane), doc: "is the dividend slice"},
					{name: "b", goType: sliceType(lane), doc: "is the divisor slice"},
				}...),
				result:     "int",
				resultDocs: []string{"Returns int which is the index of the first zero divisor, or len(dst) when there is none."},
				lengths:    [][2]string{{destinationName, operandName}, {destinationName, "b"}},
				reference:  "ref" + op,
				family:     familyGoOnly,
				spec:       kernel.Spec{Shape: kernel.Binary, Op: kernel.OpDiv, Lane: lane, From: lane, Stride: 0},
				lane:       lane,
				slices:     []string{destinationName, operandName, "b"},
				scalar:     "",
				op:         kernel.OpDiv,
			})
			scalarName := op + scalarInfix + lane.Suffix()
			list = append(list, function{
				name:    scalarName,
				summary: scalarName + " writes dst[i] = " + map[string]string{"Div": "a[i] / k", "Rem": "a[i] % k"}[op] + " for every element.",
				notes:   append([]string{lengthNote, aliasNote, "A zero divisor causes a panic, as in Go."}, wrap...),
				parameters: []parameter{
					destination(lane),
					{name: operandName, goType: sliceType(lane), doc: "is the dividend slice"},
					{name: "k", goType: lane.GoType(), doc: "is the non-zero divisor"},
				},
				result:     "",
				resultDocs: nil,
				lengths:    [][2]string{{destinationName, operandName}},
				reference:  "ref" + op + scalarInfix,
				family:     familyGoOnly,
				spec:       kernel.Spec{Shape: kernel.BinaryScalar, Op: kernel.OpDiv, Lane: lane, From: lane, Stride: 0},
				lane:       lane,
				slices:     []string{destinationName, operandName},
				scalar:     "k",
				op:         kernel.OpDiv,
			})
		}
	}
	return list
}

// fillFunctions returns the select, ramp and fill functions.
//
// Returns []function for the signed integer and float lanes.
func fillFunctions() []function {
	list := make([]function, 0, 2*len(kernel.SignedLanes)+len(kernel.SignedLanes)+len(kernel.FloatLanes))
	for _, lane := range kernel.SignedLanes {
		spec := kernel.Spec{Shape: kernel.Select, Op: kernel.OpNone, Lane: lane, From: lane, Stride: 0}
		name := "Select" + lane.Suffix()
		list = append(list, elementwise(spec, name, name+" writes dst[i] = a[i] where mask[i] is non-zero and b[i] elsewhere.",
			[]parameter{
				destination(lane),
				{name: "mask", goType: sliceType(lane), doc: "picks a where an element is non-zero"},
				{name: operandName, goType: sliceType(lane), doc: "is the slice picked where mask is non-zero"},
				{name: "b", goType: sliceType(lane), doc: "is the slice picked where mask is zero"},
			}, "refSelect"))
		rampName := "Ramp" + lane.Suffix()
		list = append(list, function{
			name:    rampName,
			summary: rampName + " writes dst[i] = start + i*step for every element, wrapping on overflow.",
			notes:   nil,
			parameters: []parameter{
				destination(lane),
				{name: "start", goType: lane.GoType(), doc: "is the first value"},
				{name: "step", goType: lane.GoType(), doc: "is the difference between neighbours"},
			},
			result: "", resultDocs: nil, lengths: nil, reference: "refRamp", family: familyRamp,
			spec: kernel.Spec{Shape: kernel.Ramp, Op: kernel.OpAdd, Lane: lane, From: lane, Stride: 0},
			lane: lane, slices: []string{destinationName}, scalar: "", op: kernel.OpAdd,
		})
	}
	for _, lane := range append(append([]kernel.Lane{}, kernel.SignedLanes...), kernel.FloatLanes...) {
		spec := kernel.Spec{Shape: kernel.Fill, Op: kernel.OpNone, Lane: lane, From: lane, Stride: 0}
		name := "Fill" + lane.Suffix()
		list = append(list, elementwise(spec, name, name+" writes v to every element of dst.",
			[]parameter{destination(lane), {name: "v", goType: lane.GoType(), doc: "is the value to write"}}, "refFill"))
	}
	return list
}

// reduction describes one reduction family.
type reduction struct {
	// prefix starts the function name, such as "Sum".
	prefix string

	// word describes the reduction result.
	word string

	// op is the folding operation.
	op kernel.Op
}

var (
	// integerReductions are the reductions of integer lanes.
	integerReductions = []reduction{
		{op: kernel.OpAdd, prefix: "Sum", word: "the sum of a, wrapping on overflow, or 0 when a is empty"},
		{op: kernel.OpMul, prefix: "Product", word: "the product of a, wrapping on overflow, or 1 when a is empty"},
		{op: kernel.OpAnd, prefix: "AndReduce", word: "the bitwise AND of a, or all ones when a is empty"},
		{op: kernel.OpOr, prefix: "OrReduce", word: "the bitwise OR of a, or 0 when a is empty"},
		{op: kernel.OpXor, prefix: "XorReduce", word: "the bitwise exclusive OR of a, or 0 when a is empty"},
		{op: kernel.OpMin, prefix: "MinReduce", word: "the smallest element of a"},
		{op: kernel.OpMax, prefix: "MaxReduce", word: "the largest element of a"},
	}

	// floatReductions are the reductions of float lanes.
	floatReductions = []reduction{
		{op: kernel.OpAdd, prefix: "Sum", word: "the sum of a, or 0 when a is empty"},
		{op: kernel.OpMul, prefix: "Product", word: "the product of a, or 1 when a is empty"},
		{op: kernel.OpMin, prefix: "MinReduce", word: "the smallest element of a"},
		{op: kernel.OpMax, prefix: "MaxReduce", word: "the largest element of a"},
	}
)

// reduceFunctions returns the reductions.
//
// Returns []function for every lane.
func reduceFunctions() []function {
	list := make([]function, 0, len(integerReductions)*len(allLanes))
	for _, lane := range allLanes {
		reductions := integerReductions
		if lane.IsFloat() {
			reductions = floatReductions
		}
		for _, each := range reductions {
			list = append(list, reduceFunction(lane, each))
		}
	}
	return list
}

// reduceFunction builds one reduction.
//
// Takes lane (kernel.Lane) which is the element type.
// Takes each (reduction) which is the reduction family.
//
// Returns function which describes the reduction.
func reduceFunction(lane kernel.Lane, each reduction) function {
	ordered := each.op == kernel.OpMin || each.op == kernel.OpMax
	kernelLane := lane
	if !lane.IsFloat() && !ordered {
		kernelLane = lane.Signed()
	}
	name := each.prefix + lane.Suffix()
	result := lane.GoType()
	resultDocs := []string{"Returns " + lane.GoType() + " which is " + each.word + "."}
	if ordered {
		result = "(" + lane.GoType() + ", bool)"
		resultDocs = []string{
			"Returns " + lane.GoType() + " which is " + each.word + ", or 0 when a is empty.",
			"Returns bool which is false when a is empty.",
		}
	}
	var notes []string
	switch {
	case lane.IsFloat() && ordered:
		notes = []string{floatMinMaxNote}
	case lane.IsFloat() && each.op == kernel.OpMul:
		notes = []string{partialsText(lane, "multiplied")}
	case lane.IsFloat():
		notes = []string{partialsText(lane, "added")}
	}
	summary, _, _ := strings.Cut(each.word, ",")
	return function{
		name:       name,
		summary:    name + " returns " + summary + ".",
		notes:      notes,
		parameters: []parameter{{name: operandName, goType: sliceType(lane), doc: operandDoc}},
		result:     result,
		resultDocs: resultDocs,
		lengths:    nil,
		reference:  "refReduce" + each.op.Title(),
		family:     familyReduce,
		spec:       kernel.Spec{Shape: kernel.Reduce, Op: each.op, Lane: kernelLane, From: kernelLane, Stride: 0},
		lane:       lane,
		slices:     []string{operandName},
		scalar:     "",
		op:         each.op,
	}
}

// partialsText returns the order note of a float sum or product.
//
// Takes lane (kernel.Lane) which is F32 or F64.
// Takes verb (string) which is "added" or "multiplied".
//
// Returns string which is the doc paragraph.
func partialsText(lane kernel.Lane, verb string) string {
	partials := kernel.ReductionBytes / lane.Bytes()
	return fmt.Sprintf(partialsNote, verb, partials, partials)
}

// scanStem returns the name stem and the doc formula of a prefix scan.
//
// Takes op (kernel.Op) which is OpAdd, OpXor, OpMin or OpMax.
//
// Returns stem (string) which is the name stem, such as "Sum".
// Returns effect (string) which is the scan formula.
func scanStem(op kernel.Op) (stem string, effect string) {
	switch op {
	case kernel.OpXor:
		return "Xor", "carry ^ a[0] ^ ... ^ a[i]"
	case kernel.OpMin:
		return "Min", "min(carry, a[0], ..., a[i])"
	case kernel.OpMax:
		return "Max", "max(carry, a[0], ..., a[i])"
	default:
		return "Sum", "carry + a[0] + ... + a[i]"
	}
}

// scanFunctions returns the inclusive prefix scans.
//
// Returns []function for every lane.
func scanFunctions() []function {
	list := make([]function, 0, 4*len(allLanes))
	for _, lane := range allLanes {
		ops := []kernel.Op{kernel.OpAdd, kernel.OpXor, kernel.OpMin, kernel.OpMax}
		if lane.IsFloat() {
			ops = []kernel.Op{kernel.OpAdd}
		}
		for _, op := range ops {
			stem, effect := scanStem(op)
			name := "Prefix" + stem + lane.Suffix()
			notes := []string{lengthNote, aliasNote}
			if lane.IsFloat() {
				notes = append(notes, "The sums run in strict sequential order, so the result matches a plain loop exactly.")
			} else if op == kernel.OpAdd {
				notes = append(notes, "Sums wrap on overflow.")
			}
			list = append(list, function{
				name:    name,
				summary: name + " writes the inclusive scan dst[i] = " + effect + ".",
				notes:   notes,
				parameters: []parameter{
					destination(lane),
					{name: operandName, goType: sliceType(lane), doc: operandDoc},
					{name: "carry", goType: lane.GoType(), doc: "is the running value carried in from earlier data"},
				},
				result:     lane.GoType(),
				resultDocs: []string{"Returns " + lane.GoType() + " which is the last element written, or carry when a is empty."},
				lengths:    [][2]string{{destinationName, operandName}},
				reference:  "refPrefix" + stem,
				family:     familyGoOnly,
				spec:       kernel.Spec{Shape: kernel.Reduce, Op: op, Lane: lane, From: lane, Stride: 0},
				lane:       lane,
				slices:     []string{destinationName, operandName},
				scalar:     "carry",
				op:         op,
			})
		}
	}
	return list
}
