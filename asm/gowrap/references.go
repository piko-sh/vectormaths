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
	"strings"

	"piko.sh/vectormaths/asm/kernel"
)

const (
	// typePrefix starts a single type parameter list.
	typePrefix = "T "

	// numberType is the type parameter list of loops over any element type.
	numberType = typePrefix + "Number"

	// integerType is the type parameter list of loops over integer elements.
	integerType = typePrefix + "Integer"

	// floatType is the type parameter list of loops over float elements.
	floatType = typePrefix + "Float"

	// signedType is the type parameter list of loops over signed integer elements.
	signedType = typePrefix + "Signed"

	// faultResult is the result type of loops that return the index of the first fault.
	faultResult = "int"

	// resliceOperand reslices the single operand to len(dst) for bounds-check elimination.
	resliceOperand = "a = a[:len(dst)]"

	// binaryReferenceCount is the number of loops binaryReferences returns.
	binaryReferenceCount = 18

	// orderReferenceCount is the number of loops orderReferences returns.
	orderReferenceCount = 16

	// unaryReferenceCount is the number of loops unaryReferences returns.
	unaryReferenceCount = 27

	// foldReferenceCount is the number of loops foldReferences returns.
	foldReferenceCount = 13
)

var (
	// roundingFunctions are the math package functions behind the float rounding loops.
	roundingFunctions = []struct {
		function string
		effect   string
		op       kernel.Op
	}{
		{op: kernel.OpFloor, function: "math.Floor", effect: "rounds every element toward negative infinity."},
		{op: kernel.OpCeil, function: "math.Ceil", effect: "rounds every element toward positive infinity."},
		{op: kernel.OpTrunc, function: "math.Trunc", effect: "rounds every element toward zero."},
		{op: kernel.OpRound, function: "math.Round", effect: "rounds every element to the nearest integer, with halves away from zero."},
	}

	// reductionStatements are the type parameters and fold statement of each reduction.
	reductionStatements = []struct {
		typeParameters string
		statement      string
		op             kernel.Op
	}{
		{op: kernel.OpAdd, typeParameters: numberType, statement: "acc += value"},
		{op: kernel.OpMul, typeParameters: numberType, statement: "acc *= value"},
		{op: kernel.OpAnd, typeParameters: integerType, statement: "acc &= value"},
		{op: kernel.OpOr, typeParameters: integerType, statement: "acc |= value"},
		{op: kernel.OpXor, typeParameters: integerType, statement: "acc ^= value"},
		{op: kernel.OpMin, typeParameters: numberType, statement: "acc = min(acc, value)"},
		{op: kernel.OpMax, typeParameters: numberType, statement: "acc = max(acc, value)"},
	}
)

// reference is one generic pure-Go reference loop.
type reference struct {
	// name is the function name.
	name string

	// typeParameters is the type parameter list without brackets.
	typeParameters string

	// parameters is the Go parameter list.
	parameters string

	// result is the result type, or "".
	result string

	// doc is the one-line doc comment after the name.
	doc string

	// body is the function body.
	body string
}

// elementLoop renders the body of an element-wise reference loop.
//
// Takes reslice (string) which reslices the inputs to len(dst) for bounds-check
// elimination, or "".
// Takes statement (string) which is the per-element statement.
//
// Returns string which is the body.
func elementLoop(reslice string, statement string) string {
	var builder strings.Builder
	if reslice != "" {
		builder.WriteString("\t" + reslice + "\n")
	}
	builder.WriteString("\tfor i := range dst {\n\t\t" + statement + "\n\t}\n")
	return builder.String()
}

// faultLoop renders the body of an element-wise reference loop that stops at a fault.
//
// Takes reslice (string) which reslices the inputs to len(dst).
// Takes fault (string) which is the condition that stops the loop at index i.
// Takes statement (string) which is the per-element statement.
//
// Returns string which is the body.
func faultLoop(reslice string, fault string, statement string) string {
	return "\t" + reslice + "\n\tfor i := range dst {\n\t\tif " + fault + " {\n\t\t\treturn i\n\t\t}\n\t\t" +
		statement + "\n\t}\n\treturn len(dst)\n"
}

// references returns every reference loop in output order.
//
// Returns []reference which the reference file renders.
func references() []reference {
	list := binaryReferences()
	list = append(list, orderReferences()...)
	list = append(list, unaryReferences()...)
	return append(list, foldReferences()...)
}

// binaryReferences returns the arithmetic and bitwise reference loops.
//
// Returns []reference in output order.
func binaryReferences() []reference {
	list := make([]reference, 0, binaryReferenceCount)
	for _, op := range []kernel.Op{kernel.OpAdd, kernel.OpSub, kernel.OpMul, kernel.OpAnd, kernel.OpOr, kernel.OpXor, kernel.OpAndNot} {
		symbol := op.Operator()
		list = append(list,
			reference{result: "", name: "ref" + op.Title(), typeParameters: binaryTypeParameters(op), parameters: "dst, a, b []T",
				doc:  "writes dst[i] = a[i] " + symbol + " b[i].",
				body: elementLoop("a, b = a[:len(dst)], b[:len(dst)]", "dst[i] = a[i] "+symbol+" b[i]")},
			reference{result: "", name: "ref" + op.Title() + "Scalar", typeParameters: binaryTypeParameters(op), parameters: "dst, a []T, k T",
				doc: "writes dst[i] = a[i] " + symbol + " k.", body: elementLoop(resliceOperand, "dst[i] = a[i] "+symbol+" k")})
	}
	list = append(list,
		reference{result: "", name: "refDivFloat", typeParameters: floatType, parameters: "dst, a, b []T", doc: "writes dst[i] = a[i] / b[i].",
			body: elementLoop("a, b = a[:len(dst)], b[:len(dst)]", "dst[i] = a[i] / b[i]")},
		reference{result: "", name: "refDivFloatScalar", typeParameters: floatType, parameters: "dst, a []T, k T", doc: "writes dst[i] = a[i] / k.",
			body: elementLoop(resliceOperand, "dst[i] = a[i] / k")},
		reference{result: "", name: "refScalarSub", typeParameters: numberType, parameters: "dst, a []T, k T", doc: "writes dst[i] = k - a[i].",
			body: elementLoop(resliceOperand, "dst[i] = k - a[i]")},
		reference{result: "", name: "refScalarDivFloat", typeParameters: floatType, parameters: "dst, a []T, k T", doc: "writes dst[i] = k / a[i].",
			body: elementLoop(resliceOperand, "dst[i] = k / a[i]")},
	)
	return list
}

// orderReferences returns the minimum, maximum and compare reference loops.
//
// Returns []reference in output order.
func orderReferences() []reference {
	list := make([]reference, 0, orderReferenceCount)
	for _, op := range []kernel.Op{kernel.OpMin, kernel.OpMax} {
		list = append(list,
			reference{result: "", name: "ref" + op.Title(), typeParameters: numberType, parameters: "dst, a, b []T",
				doc:  "writes dst[i] = " + op.Name() + "(a[i], b[i]) with Go's builtin semantics.",
				body: elementLoop("a, b = a[:len(dst)], b[:len(dst)]", "dst[i] = "+op.Name()+"(a[i], b[i])")},
			reference{result: "", name: "ref" + op.Title() + "Scalar", typeParameters: numberType, parameters: "dst, a []T, k T",
				doc:  "writes dst[i] = " + op.Name() + "(a[i], k) with Go's builtin semantics.",
				body: elementLoop(resliceOperand, "dst[i] = "+op.Name()+"(a[i], k)")})
	}
	for _, op := range compareOps {
		symbol := op.Operator()
		list = append(list,
			reference{result: "", name: "ref" + op.Title(), typeParameters: "T Number, M Integer", parameters: "dst []M, a, b []T",
				doc:  "writes all ones to dst[i] where a[i] " + symbol + " b[i] and zero elsewhere.",
				body: elementLoop("a, b = a[:len(dst)], b[:len(dst)]", "value := M(0)\n\t\tif a[i] "+symbol+" b[i] {\n\t\t\tvalue = ^M(0)\n\t\t}\n\t\tdst[i] = value")},
			reference{result: "", name: "ref" + op.Title() + "Scalar", typeParameters: "T Number, M Integer", parameters: "dst []M, a []T, k T",
				doc:  "writes all ones to dst[i] where a[i] " + symbol + " k and zero elsewhere.",
				body: elementLoop(resliceOperand, "value := M(0)\n\t\tif a[i] "+symbol+" k {\n\t\t\tvalue = ^M(0)\n\t\t}\n\t\tdst[i] = value")})
	}
	return list
}

// unaryReferences returns the unary reference loops followed by faultingReferences.
//
// Returns []reference in output order.
func unaryReferences() []reference {
	list := make([]reference, 0, unaryReferenceCount)
	list = append(list,
		reference{result: "", name: "refNeg", typeParameters: numberType, parameters: "dst, a []T", doc: "writes dst[i] = -a[i].",
			body: elementLoop(resliceOperand, "dst[i] = -a[i]")},
		reference{result: "", name: "refNot", typeParameters: integerType, parameters: "dst, a []T", doc: "writes dst[i] = ^a[i].",
			body: elementLoop(resliceOperand, "dst[i] = ^a[i]")},
		reference{result: "", name: "refAbs", typeParameters: signedType, parameters: "dst, a []T", doc: "writes the wrapping absolute value of a[i] to dst[i].",
			body: elementLoop(resliceOperand, "value := a[i]\n\t\tif value < 0 {\n\t\t\tvalue = -value\n\t\t}\n\t\tdst[i] = value")},
		reference{result: "", name: "refPopcount", typeParameters: integerType, parameters: "dst, a []T", doc: "writes the number of set bits of a[i] to dst[i].",
			body: "\ta = a[:len(dst)]\n\tmask := ^uint64(0) >> (64 - laneBits[T]())\n" +
				"\tfor i := range dst {\n\t\tdst[i] = T(bits.OnesCount64(uint64(a[i]) & mask))\n\t}\n"},
		reference{typeParameters: "", result: "", name: "refAbsF32", parameters: "dst, a []float32", doc: "clears the sign bit of every element.",
			body: elementLoop(resliceOperand, "dst[i] = math.Float32frombits(math.Float32bits(a[i]) &^ (1 << 31))")},
		reference{typeParameters: "", result: "", name: "refAbsF64", parameters: "dst, a []float64", doc: "clears the sign bit of every element.",
			body: elementLoop(resliceOperand, "dst[i] = math.Abs(a[i])")},
		reference{typeParameters: "", result: "", name: "refSqrtF32", parameters: "dst, a []float32", doc: "writes the correctly rounded square root of every element.",
			body: elementLoop(resliceOperand, "dst[i] = float32(math.Sqrt(float64(a[i])))")},
		reference{typeParameters: "", result: "", name: "refSqrtF64", parameters: "dst, a []float64", doc: "writes the square root of every element.",
			body: elementLoop(resliceOperand, "dst[i] = math.Sqrt(a[i])")},
	)
	for _, lane := range kernel.FloatLanes {
		for _, rounding := range roundingFunctions {
			statement := "dst[i] = " + rounding.function + "(a[i])"
			if lane == kernel.F32 {
				statement = "dst[i] = float32(" + rounding.function + "(float64(a[i])))"
			}
			list = append(list, reference{typeParameters: "", result: "", name: "ref" + rounding.op.Title() + lane.Suffix(), parameters: "dst, a []" + lane.GoType(),
				doc: rounding.effect, body: elementLoop(resliceOperand, statement)})
		}
	}
	return append(list, faultingReferences()...)
}

// faultingReferences returns the shift, division, select, ramp and fill reference loops.
//
// Returns []reference in output order.
func faultingReferences() []reference {
	return []reference{
		{name: "refShl", typeParameters: integerType, parameters: "dst, a, counts []T", result: faultResult,
			doc:  "writes dst[i] = a[i] << counts[i] and stops at the first negative count.",
			body: faultLoop("a, counts = a[:len(dst)], counts[:len(dst)]", "counts[i] < 0", "dst[i] = a[i] << counts[i]")},
		{name: "refShr", typeParameters: integerType, parameters: "dst, a, counts []T", result: faultResult,
			doc:  "writes dst[i] = a[i] >> counts[i] and stops at the first negative count.",
			body: faultLoop("a, counts = a[:len(dst)], counts[:len(dst)]", "counts[i] < 0", "dst[i] = a[i] >> counts[i]")},
		{result: "", name: "refShlScalar", typeParameters: integerType, parameters: "dst, a []T, k uint", doc: "writes dst[i] = a[i] << k.",
			body: elementLoop(resliceOperand, "dst[i] = a[i] << k")},
		{result: "", name: "refShrScalar", typeParameters: integerType, parameters: "dst, a []T, k uint", doc: "writes dst[i] = a[i] >> k.",
			body: elementLoop(resliceOperand, "dst[i] = a[i] >> k")},
		{name: "refDiv", typeParameters: integerType, parameters: "dst, a, b []T", result: faultResult,
			doc:  "writes dst[i] = a[i] / b[i] and stops at the first zero divisor.",
			body: faultLoop("a, b = a[:len(dst)], b[:len(dst)]", "b[i] == 0", "dst[i] = a[i] / b[i]")},
		{name: "refRem", typeParameters: integerType, parameters: "dst, a, b []T", result: faultResult,
			doc:  "writes dst[i] = a[i] % b[i] and stops at the first zero divisor.",
			body: faultLoop("a, b = a[:len(dst)], b[:len(dst)]", "b[i] == 0", "dst[i] = a[i] % b[i]")},
		{result: "", name: "refDivScalar", typeParameters: integerType, parameters: "dst, a []T, k T", doc: "writes dst[i] = a[i] / k.",
			body: elementLoop(resliceOperand, "dst[i] = a[i] / k")},
		{result: "", name: "refRemScalar", typeParameters: integerType, parameters: "dst, a []T, k T", doc: "writes dst[i] = a[i] % k.",
			body: elementLoop(resliceOperand, "dst[i] = a[i] % k")},
		{result: "", name: "refSelect", typeParameters: integerType, parameters: "dst, mask, a, b []T",
			doc: "writes a[i] where mask[i] is non-zero and b[i] elsewhere.",
			body: elementLoop("mask, a, b = mask[:len(dst)], a[:len(dst)], b[:len(dst)]",
				"value := b[i]\n\t\tif mask[i] != 0 {\n\t\t\tvalue = a[i]\n\t\t}\n\t\tdst[i] = value")},
		{result: "", name: "refRamp", typeParameters: integerType, parameters: "dst []T, start, step T", doc: "writes dst[i] = start + i*step.",
			body: "\tvalue := start\n\tfor i := range dst {\n\t\tdst[i] = value\n\t\tvalue += step\n\t}\n"},
		{result: "", name: "refFill", typeParameters: numberType, parameters: "dst []T, v T", doc: "writes v to every element.",
			body: elementLoop("", "dst[i] = v")},
	}
}

// foldReferences returns the reduction and scan reference loops.
//
// Returns []reference in output order.
func foldReferences() []reference {
	list := make([]reference, 0, foldReferenceCount)
	for _, each := range reductionStatements {
		list = append(list, reference{name: "refReduce" + each.op.Title(), typeParameters: each.typeParameters, parameters: "acc T, a []T", result: "T",
			doc:  "folds every element of a into acc in order.",
			body: "\tfor _, value := range a {\n\t\t" + each.statement + "\n\t}\n\treturn acc\n"})
	}
	for _, op := range []kernel.Op{kernel.OpAdd, kernel.OpMul} {
		symbol := op.Operator()
		list = append(list, reference{result: "", name: "refPartial" + op.Title(), typeParameters: floatType, parameters: "partials, a []T",
			doc: "folds element i of a into partials[i%len(partials)], for a whose length is a multiple of len(partials).",
			body: "\tfor len(partials) > 0 && len(a) >= len(partials) {\n\t\tfor i := range partials {\n\t\t\tpartials[i] " + symbol +
				"= a[i]\n\t\t}\n\t\ta = a[len(partials):]\n\t}\n"})
	}
	scan := map[string][2]string{
		"Sum": {numberType, "carry += a[i]"}, "Xor": {integerType, "carry ^= a[i]"},
		"Min": {numberType, "carry = min(carry, a[i])"}, "Max": {numberType, "carry = max(carry, a[i])"},
	}
	for _, stem := range []string{"Sum", "Xor", "Min", "Max"} {
		list = append(list, reference{name: "refPrefix" + stem, typeParameters: scan[stem][0], parameters: "dst, a []T, carry T", result: "T",
			doc:  "writes the inclusive scan of a seeded with carry and returns the last value.",
			body: "\ta = a[:len(dst)]\n\tfor i := range dst {\n\t\t" + scan[stem][1] + "\n\t\tdst[i] = carry\n\t}\n\treturn carry\n"})
	}
	return list
}

// binaryTypeParameters returns the type parameter list of a binary reference loop.
//
// Takes op (kernel.Op) which is an arithmetic or bitwise operation.
//
// Returns string which allows any number for arithmetic and integers for bitwise
// operations.
func binaryTypeParameters(op kernel.Op) string {
	switch op {
	case kernel.OpAdd, kernel.OpSub, kernel.OpMul:
		return numberType
	default:
		return integerType
	}
}

// renderReferences renders the reference file body after the package clause.
//
// Returns string which holds every reference loop.
func renderReferences() string {
	var builder strings.Builder
	builder.WriteString("import (\n\t\"math\"\n\t\"math/bits\"\n)\n")
	for _, each := range references() {
		builder.WriteString("\n" + wrapComment(each.name+" "+each.doc))
		builder.WriteString("func " + each.name)
		if each.typeParameters != "" {
			builder.WriteString("[" + each.typeParameters + "]")
		}
		builder.WriteString("(" + each.parameters + ")")
		if each.result != "" {
			builder.WriteString(" " + each.result)
		}
		builder.WriteString(" {\n" + each.body + "}\n")
	}
	return builder.String()
}
