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
)

const (
	// assignment starts every element formula.
	assignment = "dst[i] = "

	// commentWidth leaves room for the assembly comment prefix.
	commentWidth = 87

	// space separates the parts of a formula.
	space = " "
)

var (
	// operatorSymbols are the Go operators of the binary operations.
	operatorSymbols = [opCount]string{
		OpAdd: "+", OpSub: "-", OpMul: "*", OpDiv: "/", OpAnd: "&", OpOr: "|", OpXor: "^", OpAndNot: "&^",
		OpCmpEq: "==", OpCmpNe: "!=", OpCmpLt: "<", OpCmpLe: "<=", OpCmpGt: ">", OpCmpGe: ">=",
		OpShl: "<<", OpShr: ">>",
	}
)

// Operator returns the Go operator of a binary operation, or "" when it has none.
//
// Returns string such as "+" or "&^".
func (o Op) Operator() string { return operatorSymbols[o] }

// Formula returns the per-element effect of the kernel as Go-like text.
//
// Returns string such as "dst[i] = a[i] + b[i]".
func (s Spec) Formula() string {
	switch s.Shape {
	case Binary:
		return binaryFormula(s.Op, "a[i]", "b[i]")
	case BinaryScalar:
		return binaryFormula(s.Op, "a[i]", "k")
	case ScalarBinary:
		return binaryFormula(s.Op, "k", "a[i]")
	case Unary:
		return assignment + s.Op.Name() + "(a[i])"
	case ShiftScalar:
		return assignment + "a[i] " + s.Op.Operator() + " k"
	case Select:
		return "writes a[i] where mask[i] is non-zero, and b[i] elsewhere"
	case Fill:
		return "dst[i] = k"
	case Ramp:
		return "dst[i] = dst[i-lanes] + k"
	case Reduce:
		return "acc = " + s.Op.Name() + "(acc, a)"
	case FirstNonZero:
		return "finds the first vector with a non-zero byte"
	case FirstZero:
		return "finds the first vector with a zero lane"
	case CountZero:
		return "counts the zero lanes"
	case Convert:
		return assignment + s.Lane.GoType() + "(src[i])"
	case ConvertSaturate:
		return "dst[i] = clamp(src[i])"
	case Gather:
		return "dst[i] = src[idx[i]]"
	case Deinterleave:
		return "dst[i] = src[i*" + strconv.Itoa(s.Stride) + "]"
	default:
		return "dst[i] = lut[src[i]]"
	}
}

// Comment returns the assembly comment placed above the kernel's TEXT directive.
//
// Takes symbol (string) which is the kernel symbol.
// Takes instructionSet (string) which names the variant, such as "AVX2".
//
// Returns string which is one sentence.
func (s Spec) Comment(symbol string, instructionSet string) string {
	var builder strings.Builder
	builder.WriteString(symbol)
	builder.WriteString(space)
	formula := s.Formula()
	if strings.HasPrefix(formula, "dst") || strings.HasPrefix(formula, "acc") {
		builder.WriteString("computes ")
	}
	builder.WriteString(formula)
	builder.WriteString(" for whole vectors of ")
	builder.WriteString(s.SourceLane().GoType())
	builder.WriteString(" using ")
	builder.WriteString(instructionSet)
	builder.WriteString(".")
	comment := builder.String()
	if len(comment) > commentWidth {
		comment = strings.Replace(comment, " for whole vectors of ", "\nfor whole vectors of ", 1)
	}
	return comment
}

// binaryFormula renders a binary operation on two operand texts.
//
// Takes op (Op) which is the operation.
// Takes left (string) which is the first operand.
// Takes right (string) which is the second operand.
//
// Returns string such as "dst[i] = min(a[i], k)".
func binaryFormula(op Op, left string, right string) string {
	if symbol := op.Operator(); symbol != "" {
		if op.IsCompare() {
			return "writes all ones where " + left + space + symbol + space + right + ", and zero elsewhere"
		}
		return assignment + left + space + symbol + space + right
	}
	return assignment + op.Name() + "(" + left + ", " + right + ")"
}

// DeinterleaveTable returns the byte shuffle for one source vector of a Deinterleave
// step.
//
// Bytes not supplied by this vector are 0x80, which byte shuffles turn into zero.
//
// Takes part (int) which is the index of the source vector within the step.
//
// Returns [VectorBytes]byte which holds the source byte of each destination byte.
func (s Spec) DeinterleaveTable(part int) [VectorBytes]byte {
	var table [VectorBytes]byte
	size := s.Lane.Bytes()
	for index := range table {
		element, offset := index/size, index%size
		position := element*s.Stride*size + offset - part*VectorBytes
		table[index] = NoLane
		if position >= 0 && position < VectorBytes {
			table[index] = byte(position)
		}
	}
	return table
}
