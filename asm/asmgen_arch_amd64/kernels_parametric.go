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
	"math"
	"strconv"
	"strings"

	"piko.sh/asmgen"

	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

// cursor is a pointer register and the bytes it advances per kernel step.
type cursor struct {
	// register is the general register holding the address.
	register string

	// bytes is the advance per step.
	bytes int
}

// SupportsKernel reports whether the adapter emits a kernel for a variant.
//
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes variant (simdvariant.Variant) which selects the instruction set.
//
// Returns bool which is true when EmitKernel produces a body.
func (*VectormathsAMD64Arch) SupportsKernel(spec kernel.Spec, variant simdvariant.Variant) bool {
	if variant != simdvariant.SSE && variant != simdvariant.AVX2 {
		return false
	}
	_, ok := planKernel(spec, variant)
	return ok
}

// KernelGuard returns the Go condition that must hold before the kernel runs.
//
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes variant (simdvariant.Variant) which selects the instruction set.
//
// Returns string which is a Go boolean expression, or "" when none is needed beyond the
// AVX2 check the dispatcher adds itself.
func (*VectormathsAMD64Arch) KernelGuard(spec kernel.Spec, variant simdvariant.Variant) string {
	if variant == simdvariant.AVX2 {
		return ""
	}
	guard, _ := planKernel(spec, variant)
	return guard
}

// EmitKernel emits the body of one parametric kernel.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes variant (simdvariant.Variant) which selects the instruction set.
func (a *VectormathsAMD64Arch) EmitKernel(e *asmgen.Emitter, spec kernel.Spec, variant simdvariant.Variant) {
	if !a.SupportsKernel(spec, variant) {
		simdvariant.Unsupported(e, "EmitKernel "+spec.Name(), variant)
		return
	}
	signature, err := asmgen.NewSignature(spec.Arguments(), spec.Results())
	if err != nil {
		e.Fail("laying out kernel frame: %w", err)
		return
	}
	k := kernelEmitter{x: x86{e: e, avx: variant == simdvariant.AVX2}, signature: signature, spec: spec, variant: variant}
	switch spec.Shape {
	case kernel.Binary, kernel.BinaryScalar, kernel.ScalarBinary:
		k.binary(lowerBinary(spec.Op, spec.Lane))
	case kernel.Unary:
		k.unary(lowerUnary(spec.Op, spec.Lane))
	case kernel.ShiftScalar:
		k.unary(lowerShift(spec.Op, spec.Lane))
	case kernel.Select:
		k.selectLanes()
	case kernel.Fill:
		k.fill()
	case kernel.Ramp:
		k.ramp()
	case kernel.Reduce:
		k.reduce(lowerBinary(spec.Op, spec.Lane))
	case kernel.FirstNonZero, kernel.FirstZero, kernel.CountZero:
		k.search()
	case kernel.Convert, kernel.ConvertSaturate:
		k.convert()
	case kernel.Translate:
		k.translate()
	case kernel.Gather:
		k.gather()
	case kernel.Deinterleave:
		k.deinterleave()
	}
	k.finish()
}

// planKernel decides whether a variant can emit a kernel and which SSE guard it needs.
//
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes variant (simdvariant.Variant) which is SSE or AVX2.
//
// Returns string which is the SSE guard, or "".
// Returns bool which is true when the kernel can be emitted.
func planKernel(spec kernel.Spec, variant simdvariant.Variant) (string, bool) {
	avx := variant == simdvariant.AVX2
	fromLowering := func(l *lowering) (string, bool) {
		if !l.supports(variant) {
			return "", false
		}
		return l.guard, true
	}
	switch spec.Shape {
	case kernel.Binary, kernel.BinaryScalar, kernel.ScalarBinary, kernel.Reduce:
		return fromLowering(lowerBinary(spec.Op, spec.Lane))
	case kernel.Unary:
		return fromLowering(lowerUnary(spec.Op, spec.Lane))
	case kernel.ShiftScalar:
		return fromLowering(lowerShift(spec.Op, spec.Lane))
	case kernel.Select, kernel.FirstZero:
		return equalityGuard(spec.Lane), true
	case kernel.Fill, kernel.Ramp, kernel.FirstNonZero:
		return "", true
	case kernel.CountZero:
		if spec.Lane.Is64() {
			return guardPOPCNT + " && " + guardSSE41, true
		}
		return guardPOPCNT, true
	default:
		return planMemory(spec, avx)
	}
}

// equalityGuard returns the SSE guard of a lane equality compare.
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns string which is the SSE4.1 guard for 64-bit lanes and "" otherwise.
func equalityGuard(lane kernel.Lane) string {
	if lane.Is64() {
		return guardSSE41
	}
	return ""
}

// planMemory decides whether a variant can emit a conversion, translation, deinterleave
// or gather kernel and which SSE guard it needs.
//
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes avx (bool) which selects the AVX2 variant.
//
// Returns string which is the SSE guard, or "".
// Returns bool which is true when the kernel can be emitted.
func planMemory(spec kernel.Spec, avx bool) (string, bool) {
	switch spec.Shape {
	case kernel.Translate:
		return guardSSSE3, true
	case kernel.Gather:
		return "", avx
	case kernel.Deinterleave:
		return guardSSSE3, !avx
	case kernel.Convert:
		return planConvert(spec, avx)
	case kernel.ConvertSaturate:
		if avx {
			return "", false
		}
		if spec.From.IsUnsigned() || (spec.From.Signed() == kernel.I32 && spec.Lane.IsUnsigned()) {
			return guardSSE41, true
		}
		return "", true
	default:
		return "", false
	}
}

// planConvert decides whether a conversion has an x86 kernel.
//
// Takes spec (kernel.Spec) which is a Convert kernel.
// Takes avx (bool) which selects the AVX2 variant.
//
// Returns string which is the SSE guard, or "".
// Returns bool which is true when the kernel can be emitted.
func planConvert(spec kernel.Spec, avx bool) (string, bool) {
	from, to := spec.From, spec.Lane
	switch {
	case spec.Checked():
		return "", true
	case to.IsFloat() || from.IsFloat():
		if from == kernel.U32 {
			return "", false
		}
		if avx && to == kernel.F32 && from == kernel.F64 {
			return "", false
		}
		return "", true
	case to.Bytes() > from.Bytes():
		return guardSSE41, true
	default:
		return "", !avx
	}
}

// kernelEmitter emits one x86 kernel body.
type kernelEmitter struct {
	// x emits instructions at the variant's width.
	x x86

	// signature is the kernel frame.
	signature asmgen.Signature

	// spec identifies the kernel.
	spec kernel.Spec

	// variant is SSE or AVX2.
	variant simdvariant.Variant
}

// argument returns the frame operand of an argument slot.
//
// Takes name (string) which is the slot name.
//
// Returns string such as "dst_base+0(FP)".
func (k kernelEmitter) argument(name string) string {
	slot, err := k.signature.Slot(name)
	if err != nil {
		k.x.e.Fail("kernel slot: %w", err)
		return name
	}
	return slot.Operand()
}

// vectorBytes returns the width of one vector of the variant.
//
// Returns int which is 16 or 32.
func (k kernelEmitter) vectorBytes() int { return k.variant.VectorBytes() }

// stepRegisters returns the registers of one unrolled step.
//
// Takes step (int) which is the step index.
// Takes constants ([constantCount]string) which are the constant registers.
//
// Returns registers which name the step's registers.
func (k kernelEmitter) stepRegisters(step int, constants [constantCount]string) registers {
	base := step * registersPerStep
	return registers{
		constants: constants,
		a:         k.x.reg(base),
		b:         k.x.reg(base + 1),
		t:         k.x.reg(base + 2),
		u:         k.x.reg(base + 3),
	}
}

// constantRegisterNames returns the register names of every constant at the variant's
// width, except for the shift count, which always uses its XMM name.
//
// Returns [constantCount]string which maps each constant to a register.
func (k kernelEmitter) constantRegisterNames() [constantCount]string {
	var names [constantCount]string
	for index, number := range constantRegisters {
		names[index] = k.x.reg(number)
	}
	names[constCount] = xmm(constantRegisters[constCount])
	return names
}

// broadcastAX splats the low bits of AX into every lane of a register.
//
// Takes bytes (int) which is the lane width.
// Takes number (int) which is the destination register number.
func (k kernelEmitter) broadcastAX(bytes int, number int) {
	x, target := k.x, xmm(number)
	inst(x.e, "MOVQ", "AX, "+target)
	if x.avx {
		letter := map[int]string{1: "B", 2: "W", 4: "D", 8: "Q"}[bytes]
		inst(x.e, "VPBROADCAST"+letter, target+", "+x.reg(number))
		return
	}
	switch bytes {
	case 1:
		inst(x.e, "PUNPCKLBW", target+", "+target)
		inst(x.e, "PUNPCKLWL", target+", "+target)
		inst(x.e, "PSHUFD", "$0, "+target+", "+target)
	case 2:
		inst(x.e, "PUNPCKLWL", target+", "+target)
		inst(x.e, "PSHUFD", "$0, "+target+", "+target)
	case 4:
		inst(x.e, "PSHUFD", "$0, "+target+", "+target)
	default:
		inst(x.e, "PUNPCKLQDQ", target+", "+target)
	}
}

// splatImmediate fills every lane of a register with an immediate.
//
// Takes value (uint64) which is the lane value.
// Takes bytes (int) which is the lane width.
// Takes number (int) which is the destination register number.
func (k kernelEmitter) splatImmediate(value uint64, bytes int, number int) {
	inst(k.x.e, "MOVQ", signedImmediate(value)+", AX")
	k.broadcastAX(bytes, number)
}

// fillConstants emits the prologue that fills the requested constant registers.
//
// The byte-shift constants use CX, so callers load their element count afterwards.
//
// Takes wanted ([]constant) which are the constants the lowering uses.
func (k kernelEmitter) fillConstants(wanted []constant) {
	x := k.x
	lane := k.spec.Lane
	bits := lane.Bits()
	for _, each := range wanted {
		number := constantRegisters[each]
		target := x.reg(number)
		switch each {
		case constOnes:
			if x.avx {
				inst(x.e, "VPCMPEQD", target+", "+target+", "+target)
			} else {
				inst(x.e, "PCMPEQL", target+", "+target)
			}
		case constZero:
			if x.avx {
				inst(x.e, "VPXOR", target+", "+target+", "+target)
			} else {
				inst(x.e, "PXOR", target+", "+target)
			}
		case constSign:
			k.splatImmediate(uint64(1)<<(bits-1), lane.Bytes(), number)
		case constAbs:
			k.splatImmediate(uint64(1)<<(bits-1)-1, lane.Bytes(), number)
		case constScalar:
			k.splatScalar(number)
		case constCount:
			inst(x.e, "MOVQ", k.argument("k")+", "+xmm(number))
		case constByteKeep:
			inst(x.e, "MOVQ", k.argument("k")+", CX")
			inst(x.e, "MOVL", "$255, AX")
			if k.spec.Op == kernel.OpShl {
				inst(x.e, "SHLL", "CX, AX")
			} else {
				inst(x.e, "SHRL", "CX, AX")
			}
			k.broadcastAX(1, number)
		case constHalf:
			k.splatImmediate(floatPattern(lane, roundingHalf), lane.Bytes(), number)
		case constOne:
			k.splatImmediate(floatPattern(lane, 1), lane.Bytes(), number)
		case constByteSignShifted:
			inst(x.e, "MOVQ", k.argument("k")+", CX")
			inst(x.e, "MOVL", "$128, AX")
			inst(x.e, "SHRL", "CX, AX")
			k.broadcastAX(1, number)
		default:
		}
	}
}

// splatScalar fills a register with the k argument in every lane.
//
// Takes number (int) which is the destination register number.
func (k kernelEmitter) splatScalar(number int) {
	x, lane := k.x, k.spec.Lane
	target := x.reg(number)
	switch {
	case lane == kernel.F32 && x.avx:
		inst(x.e, "VBROADCASTSS", k.argument("k")+", "+target)
	case lane == kernel.F32:
		inst(x.e, "MOVSS", k.argument("k")+", "+target)
		inst(x.e, "SHUFPS", "$0, "+target+", "+target)
	case lane == kernel.F64 && x.avx:
		inst(x.e, "VBROADCASTSD", k.argument("k")+", "+target)
	case lane == kernel.F64:
		inst(x.e, "MOVSD", k.argument("k")+", "+target)
		inst(x.e, "PUNPCKLQDQ", target+", "+target)
	default:
		inst(x.e, "MOVQ", k.argument("k")+", AX")
		k.broadcastAX(lane.Bytes(), number)
	}
}

// loop emits a counted loop over whole kernel steps.
//
// CX counts the remaining elements.
//
// Takes unit (int) which is the element count of one step.
// Takes unroll (int) which is the main loop's step count.
// Takes cursors ([]cursor) which are the pointers to advance.
// Takes step (func(index int)) which emits one step.
func (k kernelEmitter) loop(unit int, unroll int, cursors []cursor, step func(index int)) {
	e := k.x.e
	counts := []int{unroll}
	if unroll > 1 {
		counts = append(counts, 1)
	}
	for _, count := range counts {
		label := "loop" + strconv.Itoa(count)
		next := "done"
		if count > 1 {
			next = "loop1"
		}
		e.Label(label)
		inst(e, "CMPQ", "CX, $"+strconv.Itoa(unit*count))
		inst(e, "JB", next)
		for index := range count {
			step(index)
		}
		for _, each := range cursors {
			inst(e, "ADDQ", "$"+strconv.Itoa(each.bytes*count)+", "+each.register)
		}
		inst(e, "SUBQ", "$"+strconv.Itoa(unit*count)+", CX")
		inst(e, "JMP", label)
	}
	e.Label("done")
}

// finish emits the epilogue.
func (k kernelEmitter) finish() {
	if k.x.avx {
		inst(k.x.e, "VZEROUPPER", "")
	}
	inst(k.x.e, "RET", "")
}

// memory returns an address operand at a byte offset from a register.
//
// Takes offset (int) which is the byte offset.
// Takes register (string) which is the base register.
//
// Returns string such as "32(SI)".
func memory(offset int, register string) string {
	return strconv.Itoa(offset) + "(" + register + ")"
}

// unit returns the element count of one vector of the kernel's lane.
//
// Returns int which is the lanes per vector.
func (k kernelEmitter) unit() int { return k.vectorBytes() / k.spec.Lane.Bytes() }

// binary emits dst = a op b, a op k or k op a.
//
// Takes l (*lowering) which is the lane operation.
func (k kernelEmitter) binary(l *lowering) {
	x := k.x
	inst(x.e, "MOVQ", k.argument("dst_base")+", DI")
	inst(x.e, "MOVQ", k.argument("dst_len")+", CX")
	inst(x.e, "MOVQ", k.argument("a_base")+", SI")
	constants := l.constants
	cursors := []cursor{{register: "DI", bytes: k.vectorBytes()}, {register: "SI", bytes: k.vectorBytes()}}
	if k.spec.Shape == kernel.Binary {
		inst(x.e, "MOVQ", k.argument("b_base")+", BX")
		cursors = append(cursors, cursor{register: "BX", bytes: k.vectorBytes()})
	} else {
		constants = append(append([]constant{}, constants...), constScalar)
	}
	k.fillConstants(constants)
	names := k.constantRegisterNames()
	k.loop(k.unit(), kernelUnroll, cursors, func(index int) {
		r := k.stepRegisters(index, names)
		offset := index * k.vectorBytes()
		switch k.spec.Shape {
		case kernel.Binary:
			x.load(memory(offset, "SI"), r.a)
			x.load(memory(offset, "BX"), r.b)
		case kernel.BinaryScalar:
			x.load(memory(offset, "SI"), r.a)
			x.move(names[constScalar], r.b)
		default:
			x.move(names[constScalar], r.a)
			x.load(memory(offset, "SI"), r.b)
		}
		x.store(l.emit(x, r), memory(offset, "DI"))
	})
}

// unary emits dst = op a, including scalar shifts.
//
// Takes l (*lowering) which is the lane operation.
func (k kernelEmitter) unary(l *lowering) {
	x := k.x
	inst(x.e, "MOVQ", k.argument("dst_base")+", DI")
	inst(x.e, "MOVQ", k.argument("a_base")+", SI")
	k.fillConstants(l.constants)
	inst(x.e, "MOVQ", k.argument("dst_len")+", CX")
	names := k.constantRegisterNames()
	cursors := []cursor{{register: "DI", bytes: k.vectorBytes()}, {register: "SI", bytes: k.vectorBytes()}}
	k.loop(k.unit(), kernelUnroll, cursors, func(index int) {
		r := k.stepRegisters(index, names)
		offset := index * k.vectorBytes()
		x.load(memory(offset, "SI"), r.a)
		x.store(l.emit(x, r), memory(offset, "DI"))
	})
}

// selectLanes emits a choice between a and b based on non-zero mask lanes.
func (k kernelEmitter) selectLanes() {
	x := k.x
	inst(x.e, "MOVQ", k.argument("dst_base")+", DI")
	inst(x.e, "MOVQ", k.argument("dst_len")+", CX")
	inst(x.e, "MOVQ", k.argument("mask_base")+", DX")
	inst(x.e, "MOVQ", k.argument("a_base")+", SI")
	inst(x.e, "MOVQ", k.argument("b_base")+", BX")
	k.fillConstants([]constant{constZero})
	names := k.constantRegisterNames()
	vector := k.vectorBytes()
	cursors := []cursor{{register: "DI", bytes: vector}, {register: "DX", bytes: vector}, {register: "SI", bytes: vector}, {register: "BX", bytes: vector}}
	k.loop(k.unit(), kernelUnroll, cursors, func(index int) {
		r := k.stepRegisters(index, names)
		offset := index * vector
		x.load(memory(offset, "DX"), r.a)
		x.load(memory(offset, "SI"), r.b)
		x.load(memory(offset, "BX"), r.t)
		x.intOp("CMPEQ", k.spec.Lane, names[constZero], r.a)
		if x.avx {
			inst(x.e, "VPBLENDVB", r.a+", "+r.t+", "+r.b+", "+r.u)
			x.store(r.u, memory(offset, "DI"))
			return
		}
		x.op("PAND", "", r.a, r.t)
		x.op("PANDN", "", r.b, r.a)
		x.op("POR", "", r.t, r.a)
		x.store(r.a, memory(offset, "DI"))
	})
}

// fill emits dst = k.
func (k kernelEmitter) fill() {
	x := k.x
	inst(x.e, "MOVQ", k.argument("dst_base")+", DI")
	inst(x.e, "MOVQ", k.argument("dst_len")+", CX")
	k.fillConstants([]constant{constScalar})
	names := k.constantRegisterNames()
	cursors := []cursor{{register: "DI", bytes: k.vectorBytes()}}
	k.loop(k.unit(), kernelUnroll, cursors, func(index int) {
		x.store(names[constScalar], memory(index*k.vectorBytes(), "DI"))
	})
}

// ramp continues an arithmetic sequence whose first vector is already in dst.
func (k kernelEmitter) ramp() {
	x := k.x
	inst(x.e, "MOVQ", k.argument("dst_base")+", DI")
	inst(x.e, "MOVQ", k.argument("dst_len")+", CX")
	k.fillConstants([]constant{constScalar})
	names := k.constantRegisterNames()
	current := x.reg(0)
	inst(x.e, "CMPQ", "CX, $"+strconv.Itoa(k.unit()))
	inst(x.e, "JB", "done")
	x.load(memory(0, "DI"), current)
	inst(x.e, "ADDQ", "$"+strconv.Itoa(k.vectorBytes())+", DI")
	inst(x.e, "SUBQ", "$"+strconv.Itoa(k.unit())+", CX")
	cursors := []cursor{{register: "DI", bytes: k.vectorBytes()}}
	k.loop(k.unit(), kernelUnroll, cursors, func(index int) {
		x.intOp("ADD", k.spec.Lane, names[constScalar], current)
		x.store(current, memory(index*k.vectorBytes(), "DI"))
	})
}

// reduce folds whole steps of a into the partial results held in acc.
//
// Float sums and products keep kernel.ReductionBytes of partial results so every variant
// combines the same elements in the same order.
//
// Takes l (*lowering) which is the lane operation.
func (k kernelEmitter) reduce(l *lowering) {
	x := k.x
	count := k.spec.Accumulators(k.variant)
	accumulators := make([]string, count)
	for index := range accumulators {
		accumulators[index] = x.reg(firstAccumulator + index)
	}
	inst(x.e, "MOVQ", k.argument("acc_base")+", DI")
	inst(x.e, "MOVQ", k.argument("a_base")+", SI")
	inst(x.e, "MOVQ", k.argument("a_len")+", CX")
	k.fillConstants(l.constants)
	names := k.constantRegisterNames()
	for index, accumulator := range accumulators {
		x.load(memory(index*k.vectorBytes(), "DI"), accumulator)
	}
	cursors := []cursor{{register: "SI", bytes: count * k.vectorBytes()}}
	k.loop(k.spec.Unit(k.variant), 1, cursors, func(int) {
		r := k.stepRegisters(0, names)
		for index, accumulator := range accumulators {
			x.move(accumulator, r.a)
			x.load(memory(index*k.vectorBytes(), "SI"), r.b)
			x.move(l.emit(x, r), accumulator)
		}
	})
	for index, accumulator := range accumulators {
		x.store(accumulator, memory(index*k.vectorBytes(), "DI"))
	}
}

// search emits the zero-search and zero-count kernels.
func (k kernelEmitter) search() {
	x, e, spec := k.x, k.x.e, k.spec
	inst(e, "MOVQ", k.argument("a_base")+", SI")
	inst(e, "MOVQ", k.argument("a_base")+", R9")
	inst(e, "MOVQ", k.argument("a_len")+", CX")
	inst(e, "XORQ", "R10, R10")
	k.fillConstants([]constant{constZero})
	names := k.constantRegisterNames()
	value := x.reg(0)
	mask := "PMOVMSKB"
	if x.avx {
		mask = "VPMOVMSKB"
	}
	cursors := []cursor{{register: "SI", bytes: k.vectorBytes()}}
	k.loop(k.unit(), 1, cursors, func(int) {
		x.load(memory(0, "SI"), value)
		switch spec.Shape {
		case kernel.FirstNonZero:
			if x.avx {
				inst(e, "VPTEST", value+", "+value)
				inst(e, "JNZ", "done")
				return
			}
			x.intOp("CMPEQ", spec.Lane, names[constZero], value)
			inst(e, mask, value+", AX")
			inst(e, "CMPL", "AX, $65535")
			inst(e, "JNE", "done")
		case kernel.FirstZero:
			x.intOp("CMPEQ", spec.Lane, names[constZero], value)
			if x.avx {
				inst(e, "VPTEST", value+", "+value)
				inst(e, "JNZ", "done")
				return
			}
			inst(e, mask, value+", AX")
			inst(e, "TESTL", "AX, AX")
			inst(e, "JNZ", "done")
		default:
			x.intOp("CMPEQ", spec.Lane, names[constZero], value)
			inst(e, mask, value+", AX")
			inst(e, "POPCNTL", "AX, AX")
			inst(e, "ADDQ", "AX, R10")
		}
	})
	result := k.argument("ret")
	shift := strconv.Itoa(map[int]int{1: 0, 2: 1, 4: 2, 8: 3}[spec.Lane.Bytes()])
	if spec.Shape == kernel.CountZero {
		inst(e, "SHRQ", "$"+shift+", R10")
		inst(e, "MOVQ", "R10, "+result)
		return
	}
	inst(e, "SUBQ", "R9, SI")
	inst(e, "SHRQ", "$"+shift+", SI")
	inst(e, "MOVQ", "SI, "+result)
}

// sizeLetter returns the PMOVSX/PMOVZX letter of a lane width.
//
// Takes bytes (int) which is the lane width.
//
// Returns string which is B, W, D or Q.
func sizeLetter(bytes int) string {
	return map[int]string{1: "B", 2: "W", 4: "D", 8: "Q"}[bytes]
}

// convert emits the conversion kernels.
func (k kernelEmitter) convert() {
	if k.spec.Checked() {
		k.checkedConvert()
		return
	}
	x, e, spec := k.x, k.x.e, k.spec
	from, to := spec.From, spec.Lane
	vector := k.vectorBytes()
	inst(e, "MOVQ", k.argument("dst_base")+", DI")
	inst(e, "MOVQ", k.argument("src_base")+", SI")
	inst(e, "MOVQ", k.argument("dst_len")+", CX")
	unit := vector / min(from.Bytes(), to.Bytes())
	cursors := []cursor{{register: "DI", bytes: unit * to.Bytes()}, {register: "SI", bytes: unit * from.Bytes()}}
	if spec.Shape == kernel.ConvertSaturate {
		k.saturateConstants()
	}
	k.loop(unit, 1, cursors, func(int) {
		switch {
		case to.Bytes() > from.Bytes():
			k.widenStep()
		case to.Bytes() < from.Bytes():
			k.narrowStep()
		default:
			value := x.reg(0)
			x.load(memory(0, "SI"), value)
			if x.avx {
				inst(e, "VCVTDQ2PS", value+", "+value)
			} else {
				inst(e, "CVTPL2PS", value+", "+value)
			}
			x.store(value, memory(0, "DI"))
		}
	})
}

// widenStep emits one widening step.
func (k kernelEmitter) widenStep() {
	x, e, spec := k.x, k.x.e, k.spec
	from, to := spec.From, spec.Lane
	vector := k.vectorBytes()
	outputs := to.Bytes() / from.Bytes()
	sourceBytes := vector / outputs
	mnemonic := ""
	switch {
	case to == kernel.F64 && from == kernel.F32:
		mnemonic = "CVTPS2PD"
	case to == kernel.F64:
		mnemonic = "CVTPL2PD"
	default:
		extension := "SX"
		if from.IsUnsigned() {
			extension = "ZX"
		}
		mnemonic = "PMOV" + extension + sizeLetter(from.Bytes()) + sizeLetter(to.Bytes())
	}
	if x.avx {
		mnemonic = "V" + strings.NewReplacer("CVTPL2PD", "CVTDQ2PD").Replace(mnemonic)
	}
	for output := range outputs {
		value := x.reg(output)
		inst(e, mnemonic, memory(output*sourceBytes, "SI")+", "+value)
		x.store(value, memory(output*vector, "DI"))
	}
}

// narrowStep emits one narrowing step on the SSE variant.
func (k kernelEmitter) narrowStep() {
	x, e, spec := k.x, k.x.e, k.spec
	count := spec.From.Bytes() / spec.Lane.Bytes()
	for index := range count {
		x.load(memory(index*16, "SI"), xmm(index))
	}
	current := spec.From
	for ; count > 1; count /= 2 {
		next := narrowerLane(current, spec.Lane)
		for pair := 0; pair < count; pair += 2 {
			low, high := xmm(pair), xmm(pair+1)
			k.packPair(current, next, low, high)
			if pair > 0 {
				inst(e, "MOVO", low+", "+xmm(pair/2))
			}
		}
		current = next
	}
	x.store(xmm(0), memory(0, "DI"))
}

// narrowerLane returns the lane half as wide as current on the way to to.
//
// Takes current (kernel.Lane) which is the current lane.
// Takes to (kernel.Lane) which is the destination lane.
//
// Returns kernel.Lane which is the next lane.
func narrowerLane(current kernel.Lane, to kernel.Lane) kernel.Lane {
	if to.IsFloat() || current.Bytes()/2 == to.Bytes() {
		return to
	}
	return map[int]kernel.Lane{8: kernel.I32, 4: kernel.I16}[current.Bytes()]
}

// packPair packs two vectors of current lanes into low as next lanes.
//
// Takes current (kernel.Lane) which is the source lane.
// Takes next (kernel.Lane) which is the destination lane.
// Takes low (string) which holds the first vector and receives the result.
// Takes high (string) which holds the second vector.
func (k kernelEmitter) packPair(current kernel.Lane, next kernel.Lane, low string, high string) {
	e := k.x.e
	if k.spec.Shape == kernel.ConvertSaturate {
		k.packSaturating(current, next, low, high)
		return
	}
	switch {
	case next.IsFloat():
		inst(e, "CVTPD2PS", low+", "+low)
		inst(e, "CVTPD2PS", high+", "+high)
		inst(e, "PUNPCKLQDQ", high+", "+low)
	case current.Bytes() == 8:
		inst(e, "PSHUFD", "$8, "+low+", "+low)
		inst(e, "PSHUFD", "$8, "+high+", "+high)
		inst(e, "PUNPCKLQDQ", high+", "+low)
	case current.Bytes() == 4:
		for _, value := range []string{low, high} {
			inst(e, "PSLLL", "$16, "+value)
			inst(e, "PSRAL", "$16, "+value)
		}
		inst(e, "PACKSSLW", high+", "+low)
	default:
		for _, value := range []string{low, high} {
			inst(e, "PSLLW", "$8, "+value)
			inst(e, "PSRAW", "$8, "+value)
		}
		inst(e, "PACKSSWB", high+", "+low)
	}
}

// saturateConstants fills the clamp limit of an unsigned saturating narrow.
func (k kernelEmitter) saturateConstants() {
	from, to := k.spec.From, k.spec.Lane
	if !from.IsUnsigned() {
		return
	}
	limit := uint64(1)<<to.Bits() - 1
	if !to.IsUnsigned() {
		limit >>= 1
	}
	k.splatImmediate(limit, from.Bytes(), constantRegisters[constScalar])
}

// packSaturating packs two vectors with saturation, clamping unsigned sources first.
//
// Takes current (kernel.Lane) which is the source lane.
// Takes next (kernel.Lane) which is the destination lane.
// Takes low (string) which holds the first vector and receives the result.
// Takes high (string) which holds the second vector.
func (k kernelEmitter) packSaturating(current kernel.Lane, next kernel.Lane, low string, high string) {
	e := k.x.e
	if current.IsUnsigned() {
		clamp := "PMINUW"
		if current.Bytes() == 4 {
			clamp = "PMINUD"
		}
		limit := xmm(constantRegisters[constScalar])
		inst(e, clamp, limit+", "+low)
		inst(e, clamp, limit+", "+high)
	}
	pack := map[bool]map[int]string{
		false: {2: "PACKSSWB", 4: "PACKSSLW"},
		true:  {2: "PACKUSWB", 4: "PACKUSDW"},
	}[next.IsUnsigned()][current.Bytes()]
	inst(e, pack, high+", "+low)
}

// translate emits the 256-byte table lookup with 16 byte shuffles per vector.
func (k kernelEmitter) translate() {
	x, e := k.x, k.x.e
	inst(e, "MOVQ", k.argument("dst_base")+", DI")
	inst(e, "MOVQ", k.argument("src_base")+", SI")
	inst(e, "MOVQ", k.argument("lut")+", R8")
	inst(e, "MOVQ", k.argument("dst_len")+", CX")
	sixteen, push := constantRegisters[constScalar], constantRegisters[constCount]
	k.splatImmediate(0x10, 1, sixteen)
	k.splatImmediate(0x70, 1, push)
	cursors := []cursor{{register: "DI", bytes: k.vectorBytes()}, {register: "SI", bytes: k.vectorBytes()}}
	k.loop(k.vectorBytes(), 1, cursors, func(int) {
		index, result, shifted, table := x.reg(0), x.reg(1), x.reg(2), x.reg(3)
		x.load(memory(0, "SI"), index)
		for chunk := range 16 {
			x.move(index, shifted)
			x.op("PADDUSB", "VPADDUSB", x.reg(push), shifted)
			if x.avx {
				inst(e, "VBROADCASTI128", memory(chunk*16, "R8")+", "+table)
			} else {
				x.load(memory(chunk*16, "R8"), table)
			}
			x.op("PSHUFB", "VPSHUFB", shifted, table)
			if chunk == 0 {
				x.move(table, result)
			} else {
				x.op("POR", "VPOR", table, result)
			}
			if chunk < 15 {
				x.op("PSUBB", "VPSUBB", x.reg(sixteen), index)
			}
		}
		x.store(result, memory(0, "DI"))
	})
}

// checkedConvert converts float32 vectors to int32 until a vector holds a NaN or a value
// outside the int32 range, and returns how many elements it converted.
func (k kernelEmitter) checkedConvert() {
	x, e := k.x, k.x.e
	inst(e, "MOVQ", k.argument("dst_base")+", DI")
	inst(e, "MOVQ", k.argument("dst_base")+", R9")
	inst(e, "MOVQ", k.argument("src_base")+", SI")
	inst(e, "MOVQ", k.argument("dst_len")+", CX")
	low, high := constantRegisters[constOnes], constantRegisters[constZero]
	k.splatImmediate(0xCF000000, 4, low)
	k.splatImmediate(0x4F000000, 4, high)
	value, aboveLow, belowHigh := x.reg(0), x.reg(1), x.reg(2)
	allLanes, mask := "$65535", "PMOVMSKB"
	if x.avx {
		allLanes, mask = "$-1", "VPMOVMSKB"
	}
	k.loop(k.unit(), 1, []cursor{{register: "DI", bytes: k.vectorBytes()}, {register: "SI", bytes: k.vectorBytes()}}, func(int) {
		x.load(memory(0, "SI"), value)
		x.move(x.reg(low), aboveLow)
		x.floatCompare(kernel.F32, cmpLessOrEqual, value, aboveLow)
		x.move(value, belowHigh)
		x.floatCompare(kernel.F32, cmpLess, x.reg(high), belowHigh)
		x.op("PAND", "VPAND", belowHigh, aboveLow)
		inst(e, mask, aboveLow+", AX")
		inst(e, "CMPL", "AX, "+allLanes)
		inst(e, "JNE", "done")
		if x.avx {
			inst(e, "VCVTTPS2DQ", value+", "+value)
		} else {
			inst(e, "CVTTPS2PL", value+", "+value)
		}
		x.store(value, memory(0, "DI"))
	})
	inst(e, "SUBQ", "R9, DI")
	inst(e, "SHRQ", "$2, DI")
	inst(e, "MOVQ", "DI, "+k.argument("ret"))
}

// gather emits an AVX2 gather that stops before a vector with an out-of-range index.
//
// The kernel returns the number of gathered elements so Go can locate the exact fault.
func (k kernelEmitter) gather() {
	x, e, spec := k.x, k.x.e, k.spec
	element, index := spec.Lane.Bytes(), spec.From.Bytes()
	unit := spec.Unit(k.variant)
	inst(e, "MOVQ", k.argument("dst_base")+", DI")
	inst(e, "MOVQ", k.argument("dst_base")+", R9")
	inst(e, "MOVQ", k.argument("src_base")+", SI")
	inst(e, "MOVQ", k.argument("idx_base")+", BX")
	inst(e, "MOVQ", k.argument("dst_len")+", CX")
	sign, limit := constantRegisters[constSign], constantRegisters[constScalar]
	k.splatImmediate(uint64(1)<<(index*8-1), index, sign)
	inst(e, "MOVQ", k.argument("src_len")+", AX")
	k.broadcastAX(index, limit)
	x.op("", "VPXOR", x.reg(sign), x.reg(limit))
	indexRegister := func(n int) string {
		if index*unit == 16 {
			return xmm(n)
		}
		return x.reg(n)
	}
	letter := map[int]string{4: "D", 8: "Q"}
	compare := "VPCMPGT" + letter[index]
	allLanes := "$-1"
	if index*unit == 16 {
		allLanes = "$65535"
	}
	gather := "VPGATHER" + letter[index] + letter[element]
	resultRegister := func(n int) string {
		if element*unit == 16 {
			return xmm(n)
		}
		return x.reg(n)
	}
	k.loop(unit, 1, []cursor{{register: "DI", bytes: unit * element}, {register: "BX", bytes: unit * index}}, func(int) {
		indices, biased, inRange := indexRegister(0), indexRegister(1), indexRegister(2)
		inst(e, "VMOVDQU", "(BX), "+indices)
		inst(e, "VPXOR", indexRegister(sign)+", "+indices+", "+biased)
		inst(e, compare, biased+", "+indexRegister(limit)+", "+inRange)
		inst(e, "VPMOVMSKB", inRange+", AX")
		inst(e, "CMPL", "AX, "+allLanes)
		inst(e, "JNE", "done")
		mask := resultRegister(3)
		inst(e, "VPCMPEQD", mask+", "+mask+", "+mask)
		inst(e, gather, mask+", (SI)("+indices+"*"+strconv.Itoa(element)+"), "+resultRegister(4))
		inst(e, "VMOVDQU", resultRegister(4)+", (DI)")
	})
	inst(e, "SUBQ", "R9, DI")
	inst(e, "SHRQ", "$"+strconv.Itoa(map[int]int{4: 2, 8: 3}[element])+", DI")
	inst(e, "MOVQ", "DI, "+k.argument("ret"))
}

// deinterleave emits the SSE load of every Stride-th element.
func (k kernelEmitter) deinterleave() {
	x, e, spec := k.x, k.x.e, k.spec
	inst(e, "MOVQ", k.argument("dst_base")+", DI")
	inst(e, "MOVQ", k.argument("src_base")+", SI")
	inst(e, "MOVQ", k.argument("dst_len")+", CX")
	for part := range spec.Stride {
		table := spec.DeinterleaveTable(part)
		var low, high uint64
		for index := 7; index >= 0; index-- {
			low = low<<8 | uint64(table[index])
			high = high<<8 | uint64(table[index+8])
		}
		target := xmm(8 + part)
		inst(e, "MOVQ", signedImmediate(low)+", AX")
		inst(e, "MOVQ", "AX, "+target)
		inst(e, "MOVQ", signedImmediate(high)+", AX")
		inst(e, "MOVQ", "AX, X12")
		inst(e, "PUNPCKLQDQ", "X12, "+target)
	}
	cursors := []cursor{{register: "DI", bytes: 16}, {register: "SI", bytes: 16 * spec.Stride}}
	k.loop(k.unit(), 1, cursors, func(int) {
		for part := range spec.Stride {
			value := xmm(part)
			x.load(memory(part*16, "SI"), value)
			inst(e, "PSHUFB", xmm(8+part)+", "+value)
			if part > 0 {
				inst(e, "POR", value+", X0")
			}
		}
		x.store(xmm(0), memory(0, "DI"))
	})
}

// signedImmediate formats a 64-bit pattern as the signed decimal immediate the assembler
// expects.
//
// Takes pattern (uint64) which is the bit pattern.
//
// Returns string such as "$-1" for all ones.
func signedImmediate(pattern uint64) string {
	if pattern > math.MaxInt64 {
		return "$-" + strconv.FormatUint(-pattern, 10)
	}
	return "$" + strconv.FormatUint(pattern, 10)
}

// floatPattern returns the bit pattern of a float constant in a float lane.
//
// Takes lane (kernel.Lane) which is F32 or F64.
// Takes value (float64) which is exactly representable in the lane.
//
// Returns uint64 which holds the lane's bits in its low bits.
func floatPattern(lane kernel.Lane, value float64) uint64 {
	if lane == kernel.F32 {
		return uint64(math.Float32bits(float32(value)))
	}
	return math.Float64bits(value)
}
