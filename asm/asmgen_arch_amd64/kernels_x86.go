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
	"strconv"

	"piko.sh/asmgen"

	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

const (
	// guardSSSE3 is the Go condition for SSSE3 kernels.
	guardSSSE3 = "hasSSSE3"

	// guardSSE41 is the Go condition for SSE4.1 kernels.
	guardSSE41 = "hasSSE41"

	// guardSSE42 is the Go condition for SSE4.2 kernels.
	guardSSE42 = "hasSSE42"

	// guardPOPCNT is the Go condition for kernels that count bits with POPCNT.
	guardPOPCNT = "hasPOPCNT"

	// kernelUnroll is how many vectors the main loop handles per iteration.
	kernelUnroll = 2

	// registersPerStep is how many vector registers each unrolled step owns.
	registersPerStep = 4

	// firstAccumulator is the number of the first register holding reduction partials.
	firstAccumulator = 7

	// cmpEqual is the CMPPS predicate for ordered equality.
	cmpEqual = 0

	// cmpLess is the CMPPS predicate for ordered less-than.
	cmpLess = 1

	// cmpLessOrEqual is the CMPPS predicate for ordered less-or-equal.
	cmpLessOrEqual = 2

	// cmpUnordered is the CMPPS predicate that is true when either input is NaN.
	cmpUnordered = 3

	// cmpNotEqual is the CMPPS predicate for unordered not-equal.
	cmpNotEqual = 4

	// cmpNotLess is the CMPPS predicate that is true unless the first input is below the
	// second, so it is also true when either input is NaN.
	cmpNotLess = 5

	// roundDown is the ROUNDPS immediate that rounds toward negative infinity.
	roundDown = 1

	// roundUp is the ROUNDPS immediate that rounds toward positive infinity.
	roundUp = 2

	// roundTowardZero is the ROUNDPS immediate that truncates.
	roundTowardZero = 3

	// roundingHalf is the fraction from which Round moves away from zero.
	roundingHalf = 0.5
)

// constant is a value a kernel keeps in a register for its whole loop.
type constant uint8

const (
	// constOnes is every bit set.
	constOnes constant = iota

	// constZero is every bit clear.
	constZero

	// constSign is the sign bit of each lane.
	constSign

	// constAbs is every bit of each lane except the sign bit.
	constAbs

	// constScalar is the kernel's k argument splatted to every lane.
	constScalar

	// constCount is the k argument in the low 64 bits, as a shift count.
	constCount

	// constByteKeep is the per-byte mask that cleans up a byte shift done in 16-bit lanes.
	constByteKeep

	// constByteSignShifted is 0x80 >> k in every byte, for arithmetic byte shifts.
	constByteSignShifted

	// constHalf is 0.5 in every float lane, for rounding.
	constHalf

	// constOne is 1.0 in every float lane, for rounding.
	constOne

	// constantCount sizes the register table.
	constantCount
)

var (
	// constantRegisters are the register numbers of the constants, above the step registers.
	//
	// The rounding constants share registers with the byte-shift constants, which no float
	// kernel uses.
	constantRegisters = [constantCount]int{
		constOnes: 8, constZero: 9, constSign: 10, constAbs: 11, constScalar: 12, constCount: 13,
		constByteKeep: 14, constByteSignShifted: 15, constHalf: 14, constOne: 15,
	}
)

// x86 emits SSE or AVX2 instructions over registers of the variant's width.
type x86 struct {
	// e receives the instructions.
	e *asmgen.Emitter

	// avx selects the VEX three-operand forms on YMM registers.
	avx bool
}

// reg returns the name of vector register n at the variant's width.
//
// Takes n (int) which is the register number.
//
// Returns string such as "X3" or "Y3".
func (x x86) reg(n int) string {
	if x.avx {
		return "Y" + strconv.Itoa(n)
	}
	return "X" + strconv.Itoa(n)
}

// xmm returns the 128-bit name of vector register n.
//
// Takes n (int) which is the register number.
//
// Returns string such as "X3".
func xmm(n int) string { return "X" + strconv.Itoa(n) }

// op emits dst = dst op src as "sse src, dst" or "avx src, dst, dst".
//
// Takes sse (string) which is the SSE mnemonic.
// Takes avx (string) which is the VEX mnemonic.
// Takes src (string) which is the source register.
// Takes dst (string) which is the destination and first input.
func (x x86) op(sse string, avx string, src string, dst string) {
	if x.avx {
		inst(x.e, avx, src+", "+dst+", "+dst)
		return
	}
	inst(x.e, sse, src+", "+dst)
}

// move copies a vector register.
//
// Takes src (string) which is the source register.
// Takes dst (string) which is the destination register.
func (x x86) move(src string, dst string) {
	if src == dst {
		return
	}
	if x.avx {
		inst(x.e, "VMOVDQU", src+", "+dst)
		return
	}
	inst(x.e, "MOVO", src+", "+dst)
}

// load loads a vector from memory.
//
// Takes memory (string) which is the address operand.
// Takes dst (string) which is the destination register.
func (x x86) load(memory string, dst string) {
	if x.avx {
		inst(x.e, "VMOVDQU", memory+", "+dst)
		return
	}
	inst(x.e, "MOVOU", memory+", "+dst)
}

// store stores a vector to memory.
//
// Takes src (string) which is the source register.
// Takes memory (string) which is the address operand.
func (x x86) store(src string, memory string) {
	if x.avx {
		inst(x.e, "VMOVDQU", src+", "+memory)
		return
	}
	inst(x.e, "MOVOU", src+", "+memory)
}

// integerSuffix returns the SSE and AVX lane letters of an integer lane.
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns sse (string) which is the SSE letter B, W, L or Q.
// Returns avx (string) which is the AVX letter B, W, D or Q.
func integerSuffix(lane kernel.Lane) (sse string, avx string) {
	switch lane.Bytes() {
	case 1:
		return "B", "B"
	case 2:
		return "W", "W"
	case 4:
		return "L", "D"
	default:
		return "Q", "Q"
	}
}

// intOp emits dst = dst op src for an integer instruction stem such as "ADD".
//
// Takes stem (string) which is the instruction stem.
// Takes lane (kernel.Lane) which sets the lane letter.
// Takes src (string) which is the source register.
// Takes dst (string) which is the destination register.
func (x x86) intOp(stem string, lane kernel.Lane, src string, dst string) {
	sse, avx := integerSuffix(lane)
	x.op("P"+stem+sse, "VP"+stem+avx, src, dst)
}

// floatSuffix returns the packed-float suffix of a float lane.
//
// Takes lane (kernel.Lane) which is F32 or F64.
//
// Returns string which is "PS" or "PD".
func floatSuffix(lane kernel.Lane) string {
	if lane == kernel.F64 {
		return "PD"
	}
	return "PS"
}

// floatOp emits dst = dst op src for a float instruction stem such as "ADD".
//
// Takes stem (string) which is the instruction stem.
// Takes lane (kernel.Lane) which is F32 or F64.
// Takes src (string) which is the source register.
// Takes dst (string) which is the destination register.
func (x x86) floatOp(stem string, lane kernel.Lane, src string, dst string) {
	suffix := floatSuffix(lane)
	x.op(stem+suffix, "V"+stem+suffix, src, dst)
}

// floatCompare emits dst = dst <predicate> src as an all-ones mask.
//
// Takes lane (kernel.Lane) which is F32 or F64.
// Takes predicate (int) which is the CMPPS immediate.
// Takes src (string) which is the second input register.
// Takes dst (string) which is the first input and destination register.
func (x x86) floatCompare(lane kernel.Lane, predicate int, src string, dst string) {
	suffix := floatSuffix(lane)
	if x.avx {
		inst(x.e, "VCMP"+suffix, "$"+strconv.Itoa(predicate)+", "+src+", "+dst+", "+dst)
		return
	}
	inst(x.e, "CMP"+suffix, src+", "+dst+", $"+strconv.Itoa(predicate))
}

// round emits dst = src rounded with a ROUNDPS or ROUNDPD mode immediate.
//
// Takes lane (kernel.Lane) which is F32 or F64.
// Takes mode (int) which is roundDown, roundUp or roundTowardZero.
// Takes src (string) which is the input register.
// Takes dst (string) which is the destination register.
func (x x86) round(lane kernel.Lane, mode int, src string, dst string) {
	mnemonic := "ROUND" + floatSuffix(lane)
	if x.avx {
		mnemonic = "V" + mnemonic
	}
	inst(x.e, mnemonic, "$"+strconv.Itoa(mode)+", "+src+", "+dst)
}

// registers are the vector registers one unrolled step owns, plus the constants.
type registers struct {
	// constants maps each constant to its register.
	constants [constantCount]string

	// a holds the first operand and often the result.
	a string

	// b holds the second operand.
	b string

	// t is a scratch register.
	t string

	// u is a second scratch register.
	u string
}

// lowering emits a lane operation and returns the register holding the result.
type lowering struct {
	// emit emits the operation and may clobber a, b, t and u.
	emit func(x x86, r registers) string

	// guard is the Go condition the SSE variant needs, or "" for SSE2.
	guard string

	// constants are the registers the prologue must fill.
	constants []constant

	// sse marks lowerings the SSE variant supports.
	sse bool

	// avx marks lowerings the AVX2 variant supports.
	avx bool
}

// both returns a lowering both variants support.
//
// Takes guard (string) which is the SSE guard.
// Takes emit (func(x86, registers) string) which emits the operation.
// Takes constants (...constant) which the prologue fills.
//
// Returns *lowering which is the lowering.
func both(guard string, emit func(x x86, r registers) string, constants ...constant) *lowering {
	return &lowering{emit: emit, guard: guard, constants: constants, sse: true, avx: true}
}

// avxOnly returns a lowering only the AVX2 variant supports.
//
// Takes emit (func(x86, registers) string) which emits the operation.
// Takes constants (...constant) which the prologue fills.
//
// Returns *lowering which is the lowering.
func avxOnly(emit func(x x86, r registers) string, constants ...constant) *lowering {
	return &lowering{emit: emit, guard: "", constants: constants, sse: false, avx: true}
}

// supports reports whether the lowering runs on a variant.
//
// Takes variant (simdvariant.Variant) which is SSE or AVX2.
//
// Returns bool which is true when the variant can emit it.
func (l *lowering) supports(variant simdvariant.Variant) bool {
	if l == nil {
		return false
	}
	if variant == simdvariant.AVX2 {
		return l.avx
	}
	return l.sse
}
