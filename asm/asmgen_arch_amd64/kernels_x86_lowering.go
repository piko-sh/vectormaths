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

package asmgen_arch_amd64

import (
	"strings"

	"piko.sh/vectormaths/asm/kernel"
)

// lowerBinary returns the SSE and AVX2 lowering of a binary lane operation, or nil.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns *lowering which emits op(a, b), or nil when x86 has no good sequence.
func lowerBinary(op kernel.Op, lane kernel.Lane) *lowering {
	if lane.IsFloat() {
		return lowerFloatBinary(op, lane)
	}
	switch op {
	case kernel.OpAdd, kernel.OpSub:
		stem := strings.ToUpper(op.Name())
		return both("", func(x x86, r registers) string { x.intOp(stem, lane, r.b, r.a); return r.a })
	case kernel.OpMul:
		switch lane.Bytes() {
		case 2:
			return both("", func(x x86, r registers) string { x.op("PMULLW", "VPMULLW", r.b, r.a); return r.a })
		case 4:
			return both(guardSSE41, func(x x86, r registers) string { x.op("PMULLD", "VPMULLD", r.b, r.a); return r.a })
		}
		return nil
	case kernel.OpAnd:
		return both("", func(x x86, r registers) string { x.op("PAND", "VPAND", r.b, r.a); return r.a })
	case kernel.OpOr:
		return both("", func(x x86, r registers) string { x.op("POR", "VPOR", r.b, r.a); return r.a })
	case kernel.OpXor:
		return both("", func(x x86, r registers) string { x.op("PXOR", "VPXOR", r.b, r.a); return r.a })
	case kernel.OpAndNot:
		return both("", func(x x86, r registers) string { x.op("PANDN", "VPANDN", r.a, r.b); return r.b })
	case kernel.OpMin, kernel.OpMax:
		return lowerIntegerMinMax(op, lane)
	default:
		if op.IsCompare() {
			return lowerIntegerCompare(op, lane)
		}
		return nil
	}
}

// lowerIntegerMinMax returns the lowering of an integer minimum or maximum.
//
// Takes op (kernel.Op) which is OpMin or OpMax.
// Takes lane (kernel.Lane) which is the integer element type.
//
// Returns *lowering which emits the result, or nil.
func lowerIntegerMinMax(op kernel.Op, lane kernel.Lane) *lowering {
	stem := "MIN"
	if op == kernel.OpMax {
		stem = "MAX"
	}
	if lane.Is64() {
		var constants []constant
		if lane.IsUnsigned() {
			constants = []constant{constSign}
		}
		return avxOnly(func(x x86, r registers) string {
			left, right := r.a, r.b
			if lane.IsUnsigned() {
				x.move(r.a, r.t)
				x.op("PXOR", "VPXOR", r.constants[constSign], r.t)
				x.move(r.b, r.u)
				x.op("PXOR", "VPXOR", r.constants[constSign], r.u)
				left, right = r.t, r.u
			} else {
				x.move(r.a, r.t)
				left = r.t
			}
			inst(x.e, "VPCMPGTQ", right+", "+left+", "+r.t)
			if op == kernel.OpMin {
				inst(x.e, "VPBLENDVB", r.t+", "+r.b+", "+r.a+", "+r.a)
				return r.a
			}
			inst(x.e, "VPBLENDVB", r.t+", "+r.a+", "+r.b+", "+r.b)
			return r.b
		}, constants...)
	}
	signedness := "S"
	if lane.IsUnsigned() {
		signedness = "U"
	}
	_, letter := integerSuffix(lane)
	mnemonic := "P" + stem + signedness + letter
	guard := guardSSE41
	if mnemonic == "PMINUB" || mnemonic == "PMAXUB" || mnemonic == "PMINSW" || mnemonic == "PMAXSW" {
		guard = ""
	}
	return both(guard, func(x x86, r registers) string { x.op(mnemonic, "V"+mnemonic, r.b, r.a); return r.a })
}

// lowerIntegerCompare returns the lowering of an integer compare.
//
// Unsigned order compares flip the sign bits and use the signed greater-than.
//
// Takes op (kernel.Op) which is a compare.
// Takes lane (kernel.Lane) which is the integer element type.
//
// Returns *lowering which emits the mask.
func lowerIntegerCompare(op kernel.Op, lane kernel.Lane) *lowering {
	equalGuard, greaterGuard := "", ""
	if lane.Is64() {
		equalGuard, greaterGuard = guardSSE41, guardSSE42
	}
	invert := op == kernel.OpCmpNe || op == kernel.OpCmpLe || op == kernel.OpCmpGe
	constants := []constant{}
	if invert {
		constants = append(constants, constOnes)
	}
	finish := func(x x86, r registers, result string) string {
		if invert {
			x.op("PXOR", "VPXOR", r.constants[constOnes], result)
		}
		return result
	}
	if op == kernel.OpCmpEq || op == kernel.OpCmpNe {
		return both(equalGuard, func(x x86, r registers) string {
			x.intOp("CMPEQ", lane, r.b, r.a)
			return finish(x, r, r.a)
		}, constants...)
	}
	if lane.IsUnsigned() {
		constants = append(constants, constSign)
	}
	swap := op == kernel.OpCmpLt || op == kernel.OpCmpGe
	return both(greaterGuard, func(x x86, r registers) string {
		if lane.IsUnsigned() {
			x.op("PXOR", "VPXOR", r.constants[constSign], r.a)
			x.op("PXOR", "VPXOR", r.constants[constSign], r.b)
		}
		if swap {
			x.intOp("CMPGT", lane, r.a, r.b)
			return finish(x, r, r.b)
		}
		x.intOp("CMPGT", lane, r.b, r.a)
		return finish(x, r, r.a)
	}, constants...)
}

// lowerFloatBinary returns the lowering of a float binary operation.
//
// Minimum and maximum combine both operand orders so that NaNs propagate and -0 sorts
// below +0, as Go's builtins require.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is F32 or F64.
//
// Returns *lowering which emits the result, or nil.
func lowerFloatBinary(op kernel.Op, lane kernel.Lane) *lowering {
	suffix := floatSuffix(lane)
	switch op {
	case kernel.OpAdd, kernel.OpSub, kernel.OpMul, kernel.OpDiv:
		stem := strings.ToUpper(op.Name())
		return both("", func(x x86, r registers) string { x.floatOp(stem, lane, r.b, r.a); return r.a })
	case kernel.OpMin:
		return both("", func(x x86, r registers) string {
			x.move(r.a, r.t)
			x.floatOp("MIN", lane, r.b, r.t)
			x.floatOp("MIN", lane, r.a, r.b)
			x.op("OR"+suffix, "VOR"+suffix, r.t, r.b)
			return r.b
		})
	case kernel.OpMax:
		return both("", func(x x86, r registers) string {
			x.move(r.a, r.t)
			x.floatOp("MAX", lane, r.b, r.t)
			x.move(r.a, r.u)
			x.floatCompare(lane, cmpUnordered, r.b, r.u)
			x.floatOp("MAX", lane, r.a, r.b)
			x.op("AND"+suffix, "VAND"+suffix, r.t, r.b)
			x.op("OR"+suffix, "VOR"+suffix, r.u, r.b)
			return r.b
		})
	default:
	}
	predicate, ok := comparePredicate(op)
	if !ok {
		return nil
	}
	if op == kernel.OpCmpGt || op == kernel.OpCmpGe {
		return both("", func(x x86, r registers) string { x.floatCompare(lane, predicate, r.a, r.b); return r.b })
	}
	return both("", func(x x86, r registers) string { x.floatCompare(lane, predicate, r.b, r.a); return r.a })
}

// comparePredicate returns the CMPPS predicate of a float compare.
//
// Greater-than compares use the less-than predicates with the operands swapped.
//
// Takes op (kernel.Op) which is the operation.
//
// Returns int which is the predicate immediate.
// Returns bool which is false when op is not a compare.
func comparePredicate(op kernel.Op) (int, bool) {
	switch op {
	case kernel.OpCmpEq:
		return cmpEqual, true
	case kernel.OpCmpNe:
		return cmpNotEqual, true
	case kernel.OpCmpLt, kernel.OpCmpGt:
		return cmpLess, true
	case kernel.OpCmpLe, kernel.OpCmpGe:
		return cmpLessOrEqual, true
	default:
		return 0, false
	}
}

// lowerUnary returns the lowering of a unary lane operation, or nil.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns *lowering which emits op(a), or nil.
func lowerUnary(op kernel.Op, lane kernel.Lane) *lowering {
	if lane.IsFloat() {
		return lowerFloatUnary(op, lane)
	}
	switch {
	case op == kernel.OpNot:
		return both("", func(x x86, r registers) string { x.op("PXOR", "VPXOR", r.constants[constOnes], r.a); return r.a }, constOnes)
	case op == kernel.OpNeg:
		return both("", func(x x86, r registers) string {
			x.move(r.constants[constZero], r.t)
			x.intOp("SUB", lane, r.a, r.t)
			return r.t
		}, constZero)
	case op == kernel.OpAbs && lane.Is64():
		return both(guardSSE42, func(x x86, r registers) string {
			x.move(r.constants[constZero], r.t)
			x.intOp("CMPGT", lane, r.a, r.t)
			x.op("PXOR", "VPXOR", r.t, r.a)
			x.intOp("SUB", lane, r.t, r.a)
			return r.a
		}, constZero)
	case op == kernel.OpAbs:
		_, letter := integerSuffix(lane)
		return both(guardSSSE3, func(x x86, r registers) string {
			if x.avx {
				inst(x.e, "VPABS"+letter, r.a+", "+r.a)
			} else {
				inst(x.e, "PABS"+letter, r.a+", "+r.a)
			}
			return r.a
		})
	default:
		return nil
	}
}

// lowerFloatUnary returns the lowering of a float unary operation.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is F32 or F64.
//
// Returns *lowering which emits op(a), or nil.
func lowerFloatUnary(op kernel.Op, lane kernel.Lane) *lowering {
	suffix := floatSuffix(lane)
	switch op {
	case kernel.OpNeg:
		return both("", func(x x86, r registers) string {
			x.op("XOR"+suffix, "VXOR"+suffix, r.constants[constSign], r.a)
			return r.a
		}, constSign)
	case kernel.OpAbs:
		return both("", func(x x86, r registers) string {
			x.op("AND"+suffix, "VAND"+suffix, r.constants[constAbs], r.a)
			return r.a
		}, constAbs)
	case kernel.OpSqrt:
		return both("", func(x x86, r registers) string {
			if x.avx {
				inst(x.e, "VSQRT"+suffix, r.a+", "+r.a)
			} else {
				inst(x.e, "SQRT"+suffix, r.a+", "+r.a)
			}
			return r.a
		})
	case kernel.OpFloor, kernel.OpCeil, kernel.OpTrunc:
		mode := roundTowardZero
		switch op {
		case kernel.OpFloor:
			mode = roundDown
		case kernel.OpCeil:
			mode = roundUp
		default:
		}
		return both(guardSSE41, func(x x86, r registers) string { x.round(lane, mode, r.a, r.a); return r.a })
	case kernel.OpRound:
		return lowerRound(lane)
	default:
		return nil
	}
}

// lowerRound rounds to the nearest integer with halves away from zero, as math.Round
// does.
//
// Signed zeros, NaNs and infinities are preserved.
//
// Takes lane (kernel.Lane) which is F32 or F64.
//
// Returns *lowering which emits the rounded lanes.
func lowerRound(lane kernel.Lane) *lowering {
	suffix := floatSuffix(lane)
	bitwise := func(x x86, stem string, src string, dst string) { x.op(stem+suffix, "V"+stem+suffix, src, dst) }
	return both(guardSSE41, func(x x86, r registers) string {
		x.round(lane, roundTowardZero, r.a, r.t)
		x.move(r.a, r.b)
		x.floatOp("SUB", lane, r.t, r.b)
		bitwise(x, "AND", r.constants[constAbs], r.b)
		x.floatCompare(lane, cmpNotLess, r.constants[constHalf], r.b)
		bitwise(x, "AND", r.constants[constOne], r.b)
		bitwise(x, "AND", r.constants[constSign], r.a)
		bitwise(x, "OR", r.a, r.b)
		x.floatOp("ADD", lane, r.b, r.t)
		return r.t
	}, constAbs, constSign, constHalf, constOne)
}

// lowerShift returns the lowering of a shift by a count below the lane width held in the
// low bits of a register.
//
// Takes op (kernel.Op) which is OpShl or OpShr.
// Takes lane (kernel.Lane) which is the integer element type.
//
// Returns *lowering which emits the shifted lanes.
func lowerShift(op kernel.Op, lane kernel.Lane) *lowering {
	arithmetic := op == kernel.OpShr && !lane.IsUnsigned()
	stem := "SLL"
	switch {
	case arithmetic:
		stem = "SRA"
	case op == kernel.OpShr:
		stem = "SRL"
	}
	shift := func(x x86, r registers, stem string, laneForSuffix kernel.Lane, target string) {
		sse, avx := integerSuffix(laneForSuffix)
		if x.avx {
			inst(x.e, "VP"+stem+avx, r.constants[constCount]+", "+target+", "+target)
			return
		}
		inst(x.e, "P"+stem+sse, r.constants[constCount]+", "+target)
	}
	switch {
	case lane.Bytes() == 1 && arithmetic:
		return both("", func(x x86, r registers) string {
			x.op("PXOR", "VPXOR", r.constants[constSign], r.a)
			shift(x, r, "SRL", kernel.I16, r.a)
			x.op("PAND", "VPAND", r.constants[constByteKeep], r.a)
			x.intOp("SUB", lane, r.constants[constByteSignShifted], r.a)
			return r.a
		}, constCount, constSign, constByteKeep, constByteSignShifted)
	case lane.Bytes() == 1:
		return both("", func(x x86, r registers) string {
			shift(x, r, stem, kernel.I16, r.a)
			x.op("PAND", "VPAND", r.constants[constByteKeep], r.a)
			return r.a
		}, constCount, constByteKeep)
	case lane.Is64() && arithmetic:
		return both(guardSSE42, func(x x86, r registers) string {
			x.move(r.constants[constZero], r.t)
			x.intOp("CMPGT", lane, r.a, r.t)
			x.op("PXOR", "VPXOR", r.t, r.a)
			shift(x, r, "SRL", lane, r.a)
			x.op("PXOR", "VPXOR", r.t, r.a)
			return r.a
		}, constCount, constZero)
	default:
		return both("", func(x x86, r registers) string { shift(x, r, stem, lane, r.a); return r.a }, constCount)
	}
}
