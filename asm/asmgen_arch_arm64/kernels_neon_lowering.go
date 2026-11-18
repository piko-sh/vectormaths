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

package asmgen_arch_arm64

import (
	"strconv"

	"piko.sh/asmgen"

	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

const (
	// neonVectorBytes is the width of a NEON vector register.
	neonVectorBytes = 16

	// neonUnroll is how many vectors the main loop handles per iteration.
	neonUnroll = 2

	// scalarRegister is the general register holding the k argument.
	scalarRegister = "R5"

	// scratchRegister is a general register for lane extracts.
	scratchRegister = "R6"

	// countRegister accumulates a zero count.
	countRegister = "R10"

	// signVector holds the sign bit of every float lane, for rounding.
	signVector = "V25"

	// halfVector holds 0.5 in every float lane, for rounding.
	halfVector = "V26"

	// oneVector holds 1.0 in every float lane, for rounding.
	oneVector = "V27"

	// zeroVector holds zero in every lane.
	zeroVector = "V28"

	// scalarVector holds the splatted k argument.
	scalarVector = "V29"

	// accumulatorVector holds a reduction's running vector.
	accumulatorVector = "V31"
)

// neonLowering emits a lane operation on registers named without arrangement and returns
// the register holding the result.
type neonLowering func(n neon, a string, b string, t string) string

// neon emits NEON instructions for one lane arrangement.
type neon struct {
	// e receives the instructions.
	e *asmgen.Emitter

	// lane is the element type.
	lane kernel.Lane
}

// arrangement returns the full-register arrangement of a lane, such as "S4".
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns string which is B16, H8, S4 or D2.
func arrangement(lane kernel.Lane) string {
	return map[int]string{1: "B16", 2: "H8", 4: "S4", 8: "D2"}[lane.Bytes()]
}

// halfArrangement returns the lower-half arrangement of a lane, such as "S2".
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns string which is B8, H4, S2 or D1.
func halfArrangement(lane kernel.Lane) string {
	return map[int]string{1: "B8", 2: "H4", 4: "S2", 8: "D1"}[lane.Bytes()]
}

// v returns a register with the lane's arrangement.
//
// Takes register (string) which is a V register name.
//
// Returns string such as "V3.S4".
func (n neon) v(register string) string { return register + "." + arrangement(n.lane) }

// bytes returns a register with the B16 arrangement.
//
// Takes register (string) which is a V register name.
//
// Returns string such as "V3.B16".
func bytes(register string) string { return register + ".B16" }

// three emits "mnemonic m, n, d", which sets d = n op m.
//
// Takes mnemonic (string) which is the instruction.
// Takes m (string) which is the second input register.
// Takes source (string) which is the first input register.
// Takes d (string) which is the destination register.
func (n neon) three(mnemonic string, m string, source string, d string) {
	inst5(n.e, mnemonic, n.v(m)+", "+n.v(source)+", "+n.v(d))
}

// threeBytes emits a bitwise instruction on B16 arrangements.
//
// Takes mnemonic (string) which is the instruction.
// Takes m (string) which is the second input register.
// Takes source (string) which is the first input register.
// Takes d (string) which is the destination register.
func (n neon) threeBytes(mnemonic string, m string, source string, d string) {
	inst5(n.e, mnemonic, bytes(m)+", "+bytes(source)+", "+bytes(d))
}

// two emits "mnemonic src, dst" with the lane's arrangement.
//
// Takes mnemonic (string) which is the instruction.
// Takes source (string) which is the input register.
// Takes d (string) which is the destination register.
func (n neon) two(mnemonic string, source string, d string) {
	inst5(n.e, mnemonic, n.v(source)+", "+n.v(d))
}

// immediate emits "mnemonic $shift, src, dst" with the given arrangement.
//
// Takes mnemonic (string) which is the instruction.
// Takes shift (int) which is the immediate.
// Takes lanes (string) which is the arrangement.
// Takes source (string) which is the input register.
// Takes d (string) which is the destination register.
func (n neon) immediate(mnemonic string, shift int, lanes string, source string, d string) {
	inst5(n.e, mnemonic, "$"+strconv.Itoa(shift)+", "+source+"."+lanes+", "+d+"."+lanes)
}

// signedPrefix returns "U" for unsigned lanes and "S" otherwise.
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns string which is the NEON signedness letter.
func signedPrefix(lane kernel.Lane) string {
	if lane.IsUnsigned() {
		return "U"
	}
	return "S"
}

// lowerNEONBinary returns the NEON lowering of a binary lane operation, or nil.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns neonLowering which emits op(a, b), or nil.
func lowerNEONBinary(op kernel.Op, lane kernel.Lane) neonLowering {
	simple := func(mnemonic string) neonLowering {
		return func(n neon, a string, b string, _ string) string { n.three(mnemonic, b, a, a); return a }
	}
	bitwise := func(mnemonic string) neonLowering {
		return func(n neon, a string, b string, _ string) string { n.threeBytes(mnemonic, b, a, a); return a }
	}
	float := lane.IsFloat()
	switch op {
	case kernel.OpAdd:
		return simple(map[bool]string{true: "VFADD", false: "VADD"}[float])
	case kernel.OpSub:
		return simple(map[bool]string{true: "VFSUB", false: "VSUB"}[float])
	case kernel.OpMul:
		if float {
			return simple("VFMUL")
		}
		if lane.Bytes() == 8 {
			return nil
		}
		return simple("VMUL")
	case kernel.OpDiv:
		if !float {
			return nil
		}
		return simple("VFDIV")
	case kernel.OpAnd:
		return bitwise("VAND")
	case kernel.OpOr:
		return bitwise("VORR")
	case kernel.OpXor:
		return bitwise("VEOR")
	case kernel.OpAndNot:
		return bitwise("VBIC")
	case kernel.OpMin, kernel.OpMax:
		return lowerNEONMinMax(op, lane)
	default:
		if op.IsCompare() {
			return lowerNEONCompare(op, lane)
		}
		return nil
	}
}

// lowerNEONMinMax returns the lowering of a lane minimum or maximum. 64-bit integers
// select through a compare because NEON has no 64-bit integer min or max.
//
// Takes op (kernel.Op) which is OpMin or OpMax.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns neonLowering which emits the result.
func lowerNEONMinMax(op kernel.Op, lane kernel.Lane) neonLowering {
	stem := "MIN"
	if op == kernel.OpMax {
		stem = "MAX"
	}
	if lane.IsFloat() {
		return func(n neon, a string, b string, _ string) string { n.three("VF"+stem, b, a, a); return a }
	}
	if lane.Bytes() < 8 {
		mnemonic := "V" + signedPrefix(lane) + stem
		return func(n neon, a string, b string, _ string) string { n.three(mnemonic, b, a, a); return a }
	}
	greater := "VCMGT"
	if lane.IsUnsigned() {
		greater = "VCMHI"
	}
	return func(n neon, a string, b string, t string) string {
		n.three(greater, b, a, t)
		if op == kernel.OpMin {
			n.threeBytes("VBSL", a, b, t)
		} else {
			n.threeBytes("VBSL", b, a, t)
		}
		return t
	}
}

// lowerNEONCompare returns the lowering of a lane compare producing an all-ones mask.
//
// Takes op (kernel.Op) which is a compare.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns neonLowering which emits the mask.
func lowerNEONCompare(op kernel.Op, lane kernel.Lane) neonLowering {
	prefix := "VCM"
	greater, greaterOrEqual := "GT", "GE"
	switch {
	case lane.IsFloat():
		prefix = "VFCM"
	case lane.IsUnsigned():
		greater, greaterOrEqual = "HI", "HS"
	}
	switch op {
	case kernel.OpCmpEq:
		return func(n neon, a string, b string, _ string) string { n.three(prefix+"EQ", b, a, a); return a }
	case kernel.OpCmpNe:
		return func(n neon, a string, b string, _ string) string {
			n.three(prefix+"EQ", b, a, a)
			inst5(n.e, "VNOT", bytes(a)+", "+bytes(a))
			return a
		}
	case kernel.OpCmpGt:
		return func(n neon, a string, b string, _ string) string { n.three(prefix+greater, b, a, a); return a }
	case kernel.OpCmpGe:
		return func(n neon, a string, b string, _ string) string { n.three(prefix+greaterOrEqual, b, a, a); return a }
	case kernel.OpCmpLt:
		return func(n neon, a string, b string, _ string) string { n.three(prefix+greater, a, b, b); return b }
	default:
		return func(n neon, a string, b string, _ string) string { n.three(prefix+greaterOrEqual, a, b, b); return b }
	}
}

// lowerNEONUnary returns the NEON lowering of a unary lane operation, or nil.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns neonLowering which emits op(a), or nil.
func lowerNEONUnary(op kernel.Op, lane kernel.Lane) neonLowering {
	single := func(mnemonic string) neonLowering {
		return func(n neon, a string, _ string, _ string) string { n.two(mnemonic, a, a); return a }
	}
	float := lane.IsFloat()
	switch op {
	case kernel.OpNeg:
		return single(map[bool]string{true: "VFNEG", false: "VNEG"}[float])
	case kernel.OpAbs:
		return single(map[bool]string{true: "VFABS", false: "VABS"}[float])
	case kernel.OpSqrt, kernel.OpFloor, kernel.OpCeil, kernel.OpTrunc:
		if !float {
			return nil
		}
		return single(roundingMnemonic(op))
	case kernel.OpRound:
		if !float {
			return nil
		}
		return lowerNEONRound
	case kernel.OpNot:
		return func(n neon, a string, _ string, _ string) string {
			inst5(n.e, "VNOT", bytes(a)+", "+bytes(a))
			return a
		}
	case kernel.OpPopcount:
		if float {
			return nil
		}
		return lowerNEONPopcount(lane)
	default:
		return nil
	}
}

// roundingMnemonic returns the NEON instruction of a square root or a directed rounding.
//
// Takes op (kernel.Op) which is OpSqrt, OpFloor, OpCeil or OpTrunc.
//
// Returns string which is the vector mnemonic.
func roundingMnemonic(op kernel.Op) string {
	switch op {
	case kernel.OpFloor:
		return "VFRINTM"
	case kernel.OpCeil:
		return "VFRINTP"
	case kernel.OpTrunc:
		return "VFRINTZ"
	default:
		return "VFSQRT"
	}
}

// lowerNEONRound rounds to the nearest integer with halves away from zero, as math.Round
// does.
//
// Signed zeros, NaNs and infinities are preserved.
//
// The unary kernel must fill signVector, halfVector and oneVector first.
//
// Takes n (neon) which emits the instructions.
// Takes a (string) which holds the input and is clobbered.
// Takes b (string) which is a scratch register.
// Takes t (string) which receives the result.
//
// Returns string which is t.
func lowerNEONRound(n neon, a string, b string, t string) string {
	n.two("VFRINTZ", a, t)
	n.three("VFSUB", t, a, b)
	n.two("VFABS", b, b)
	n.three("VFCMGE", halfVector, b, b)
	n.threeBytes("VAND", oneVector, b, b)
	n.threeBytes("VAND", signVector, a, a)
	n.threeBytes("VORR", a, b, b)
	n.three("VFADD", b, t, t)
	return t
}

// lowerNEONPopcount counts set bits in each lane.
//
// Takes lane (kernel.Lane) which is the integer element type.
//
// Returns neonLowering which emits the per-lane bit counts.
func lowerNEONPopcount(lane kernel.Lane) neonLowering {
	return func(n neon, a string, _ string, t string) string {
		inst5(n.e, "VCNT", bytes(a)+", "+bytes(a))
		for _, wider := range []kernel.Lane{kernel.I16, kernel.I32, kernel.I64} {
			if wider.Bytes() > lane.Bytes() {
				break
			}
			half := wider.Bits() / 2
			lanes := arrangement(wider)
			n.immediate("VUSHR", half, lanes, a, t)
			inst5(n.e, "VADD", t+"."+lanes+", "+a+"."+lanes+", "+a+"."+lanes)
			n.immediate("VSHL", half, lanes, a, a)
			n.immediate("VUSHR", half, lanes, a, a)
		}
		return a
	}
}

// SupportsKernel reports whether the adapter emits a kernel for a variant.
//
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes variant (simdvariant.Variant) which selects the instruction set.
//
// Returns bool which is true when EmitKernel produces a body.
func (*VectormathsARM64Arch) SupportsKernel(spec kernel.Spec, variant simdvariant.Variant) bool {
	if variant != simdvariant.NEON {
		return false
	}
	switch spec.Shape {
	case kernel.Binary, kernel.BinaryScalar, kernel.ScalarBinary, kernel.Reduce:
		return lowerNEONBinary(spec.Op, spec.Lane) != nil
	case kernel.Unary:
		return lowerNEONUnary(spec.Op, spec.Lane) != nil
	case kernel.Gather:
		return false
	default:
		return true
	}
}

// KernelGuard returns the Go condition that must hold before the kernel runs.
//
// Takes _ (kernel.Spec) which is ignored.
// Takes _ (simdvariant.Variant) which is ignored.
//
// Returns string which is always empty.
func (*VectormathsARM64Arch) KernelGuard(kernel.Spec, simdvariant.Variant) string {
	return ""
}
