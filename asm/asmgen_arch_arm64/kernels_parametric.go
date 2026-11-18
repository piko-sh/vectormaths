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
	"math"
	"strconv"
	"strings"

	"piko.sh/asmgen"

	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

const (
	// tableGroups is the number of 64-byte groups in a 256-byte table.
	tableGroups = 4

	// tableGroupRegisters is the number of registers one table group fills.
	tableGroupRegisters = 4

	// tableFirstRegister is the number of the first register holding the table.
	tableFirstRegister = 16

	// roundingHalf is the fraction from which Round moves away from zero.
	roundingHalf = 0.5

	// firstPartialVector is the number of the first register holding the partial results of
	// a float sum or product.
	firstPartialVector = 16
)

// neonKernel emits one NEON kernel body.
type neonKernel struct {
	// n emits lane instructions.
	n neon

	// signature is the kernel frame.
	signature asmgen.Signature

	// spec identifies the kernel.
	spec kernel.Spec
}

// EmitKernel emits the body of one parametric kernel.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes variant (simdvariant.Variant) which must be NEON.
func (a *VectormathsARM64Arch) EmitKernel(e *asmgen.Emitter, spec kernel.Spec, variant simdvariant.Variant) {
	if !a.SupportsKernel(spec, variant) {
		simdvariant.Unsupported(e, "EmitKernel "+spec.Name(), variant)
		return
	}
	signature, err := asmgen.NewSignature(spec.Arguments(), spec.Results())
	if err != nil {
		e.Fail("laying out kernel frame: %w", err)
		return
	}
	k := neonKernel{n: neon{e: e, lane: spec.Lane}, signature: signature, spec: spec}
	switch spec.Shape {
	case kernel.Binary, kernel.BinaryScalar, kernel.ScalarBinary:
		k.binary(lowerNEONBinary(spec.Op, spec.Lane))
	case kernel.Unary:
		k.unary(lowerNEONUnary(spec.Op, spec.Lane))
	case kernel.ShiftScalar:
		k.shift()
	case kernel.Select:
		k.selectLanes()
	case kernel.Fill:
		k.fill()
	case kernel.Ramp:
		k.ramp()
	case kernel.Reduce:
		k.reduce(lowerNEONBinary(spec.Op, spec.Lane))
	case kernel.FirstNonZero, kernel.FirstZero, kernel.CountZero:
		k.search()
	case kernel.Convert, kernel.ConvertSaturate:
		k.convert()
	case kernel.Translate:
		k.translate()
	case kernel.Deinterleave:
		k.deinterleave()
	default:
	}
	inst5(e, "RET", "")
}

// argument returns the frame operand of an argument slot.
//
// Takes name (string) which is the slot name.
//
// Returns string such as "dst_base+0(FP)".
func (k neonKernel) argument(name string) string {
	slot, err := k.signature.Slot(name)
	if err != nil {
		k.n.e.Fail("kernel slot: %w", err)
		return name
	}
	return slot.Operand()
}

// load moves an argument slot into a general register.
//
// Takes name (string) which is the slot name.
// Takes register (string) which is the destination.
func (k neonKernel) load(name string, register string) {
	inst5(k.n.e, "MOVD", k.argument(name)+", "+register)
}

// loadVector loads one vector and advances the pointer.
//
// Takes pointer (string) which is the general register holding the address.
// Takes register (string) which is the destination V register.
func (k neonKernel) loadVector(pointer string, register string) {
	inst5(k.n.e, "VLD1.P", strconv.Itoa(neonVectorBytes)+"("+pointer+"), ["+bytes(register)+"]")
}

// storeVector stores one vector and advances the pointer.
//
// Takes register (string) which is the source V register.
// Takes pointer (string) which is the general register holding the address.
func (k neonKernel) storeVector(register string, pointer string) {
	inst5(k.n.e, "VST1.P", "["+bytes(register)+"], "+strconv.Itoa(neonVectorBytes)+"("+pointer+")")
}

// unit returns the lanes of one vector of the kernel's lane.
//
// Returns int which is the lanes per vector.
func (k neonKernel) unit() int { return neonVectorBytes / k.spec.Lane.Bytes() }

// splatScalar loads the k argument into a general register and splats it.
//
// Takes into (string) which is the destination V register.
func (k neonKernel) splatScalar(into string) {
	if k.spec.Lane == kernel.F32 {
		inst5(k.n.e, "MOVWU", k.argument("k")+", "+scalarRegister)
	} else {
		k.load("k", scalarRegister)
	}
	inst5(k.n.e, "VDUP", scalarRegister+", "+k.n.v(into))
}

// clearZero fills the zero vector.
func (k neonKernel) clearZero() {
	k.n.threeBytes("VEOR", zeroVector, zeroVector, zeroVector)
}

// loop emits a counted loop over whole kernel steps.
//
// R3 counts the remaining elements. Each step advances the pointers.
//
// Takes unit (int) which is the element count of one step.
// Takes unroll (int) which is the main loop's step count.
// Takes step (func(index int)) which emits one step.
func (k neonKernel) loop(unit int, unroll int, step func(index int)) {
	e := k.n.e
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
		inst5(e, "CMP", "$"+strconv.Itoa(unit*count)+", R3")
		inst5(e, "BLO", next)
		for index := range count {
			step(index)
		}
		inst5(e, "SUB", "$"+strconv.Itoa(unit*count)+", R3")
		inst5(e, "B", label)
	}
	e.Label("done")
}

// stepRegister returns register offset of step index.
//
// Takes index (int) which is the unrolled step.
// Takes offset (int) which is the register within the step.
//
// Returns string such as "V5".
func stepRegister(index int, offset int) string {
	return "V" + strconv.Itoa(index*4+offset)
}

// binary emits dst = a op b, a op k or k op a.
//
// Takes lower (neonLowering) which is the lane operation.
func (k neonKernel) binary(lower neonLowering) {
	k.load("dst_base", "R0")
	k.load("dst_len", "R3")
	k.load("a_base", "R1")
	if k.spec.Shape == kernel.Binary {
		k.load("b_base", "R2")
	} else {
		k.splatScalar(scalarVector)
	}
	k.loop(k.unit(), neonUnroll, func(index int) {
		a, b, t := stepRegister(index, 0), stepRegister(index, 1), stepRegister(index, 2)
		switch k.spec.Shape {
		case kernel.Binary:
			k.loadVector("R1", a)
			k.loadVector("R2", b)
		case kernel.BinaryScalar:
			k.loadVector("R1", a)
			inst5(k.n.e, "VMOV", bytes(scalarVector)+", "+bytes(b))
		default:
			inst5(k.n.e, "VMOV", bytes(scalarVector)+", "+bytes(a))
			k.loadVector("R1", b)
		}
		k.storeVector(lower(k.n, a, b, t), "R0")
	})
}

// unary emits dst = op a.
//
// Takes lower (neonLowering) which is the lane operation.
func (k neonKernel) unary(lower neonLowering) {
	k.load("dst_base", "R0")
	k.load("dst_len", "R3")
	k.load("a_base", "R1")
	if k.spec.Op == kernel.OpRound {
		k.fillRoundingConstants()
	}
	k.loop(k.unit(), neonUnroll, func(index int) {
		a, b, t := stepRegister(index, 0), stepRegister(index, 1), stepRegister(index, 2)
		k.loadVector("R1", a)
		k.storeVector(lower(k.n, a, b, t), "R0")
	})
}

// fillRoundingConstants fills the sign, half and one vectors of a float lane.
func (k neonKernel) fillRoundingConstants() {
	lane := k.spec.Lane
	constants := []struct {
		register string
		value    uint64
	}{
		{register: signVector, value: uint64(1) << (lane.Bits() - 1)},
		{register: halfVector, value: floatPattern(lane, roundingHalf)},
		{register: oneVector, value: floatPattern(lane, 1)},
	}
	for _, constant := range constants {
		inst5(k.n.e, "MOVD", signedImmediate(constant.value)+", "+scratchRegister)
		inst5(k.n.e, "VDUP", scratchRegister+", "+k.n.v(constant.register))
	}
}

// shift emits a shift by k, below the lane width, as a register shift by a splatted
// count.
//
// Right shifts negate the count.
func (k neonKernel) shift() {
	k.load("dst_base", "R0")
	k.load("dst_len", "R3")
	k.load("a_base", "R1")
	k.splatScalar(scalarVector)
	mnemonic := "VUSHL"
	if k.spec.Op == kernel.OpShr {
		k.n.two("VNEG", scalarVector, scalarVector)
		mnemonic = "V" + signedPrefix(k.spec.Lane) + "SHL"
	}
	k.loop(k.unit(), neonUnroll, func(index int) {
		a := stepRegister(index, 0)
		k.loadVector("R1", a)
		k.n.three(mnemonic, scalarVector, a, a)
		k.storeVector(a, "R0")
	})
}

// selectLanes emits a choice between a and b based on non-zero mask lanes.
func (k neonKernel) selectLanes() {
	k.load("dst_base", "R0")
	k.load("dst_len", "R3")
	k.load("mask_base", "R4")
	k.load("a_base", "R1")
	k.load("b_base", "R2")
	k.clearZero()
	k.loop(k.unit(), neonUnroll, func(index int) {
		mask, a, b := stepRegister(index, 0), stepRegister(index, 1), stepRegister(index, 2)
		k.loadVector("R4", mask)
		k.loadVector("R1", a)
		k.loadVector("R2", b)
		k.n.three("VCMEQ", zeroVector, mask, mask)
		k.n.threeBytes("VBSL", a, b, mask)
		k.storeVector(mask, "R0")
	})
}

// fill emits dst = k.
func (k neonKernel) fill() {
	k.load("dst_base", "R0")
	k.load("dst_len", "R3")
	k.splatScalar(scalarVector)
	k.loop(k.unit(), neonUnroll, func(int) { k.storeVector(scalarVector, "R0") })
}

// ramp continues an arithmetic sequence whose first vector is already in dst.
func (k neonKernel) ramp() {
	e := k.n.e
	k.load("dst_base", "R0")
	k.load("dst_len", "R3")
	k.splatScalar(scalarVector)
	inst5(e, "CMP", "$"+strconv.Itoa(k.unit())+", R3")
	inst5(e, "BLO", "done")
	k.loadVector("R0", "V0")
	inst5(e, "SUB", "$"+strconv.Itoa(k.unit())+", R3")
	k.loop(k.unit(), neonUnroll, func(int) {
		k.n.three("VADD", scalarVector, "V0", "V0")
		k.storeVector("V0", "R0")
	})
}

// reduce folds whole steps of a into the partial results held in acc.
//
// Float sums and products keep kernel.ReductionBytes of partial results so every variant
// combines the same elements in the same order.
//
// Takes lower (neonLowering) which is the lane operation.
func (k neonKernel) reduce(lower neonLowering) {
	e := k.n.e
	accumulators := []string{accumulatorVector}
	if count := k.spec.Accumulators(simdvariant.NEON); count > 1 {
		accumulators = make([]string, count)
		for index := range accumulators {
			accumulators[index] = "V" + strconv.Itoa(firstPartialVector+index)
		}
	}
	k.load("acc_base", "R0")
	k.load("a_base", "R1")
	k.load("a_len", "R3")
	inst5(e, "MOVD", "R0, R2")
	for _, accumulator := range accumulators {
		k.loadVector("R2", accumulator)
	}
	k.loop(k.spec.Unit(simdvariant.NEON), 1, func(int) {
		for _, accumulator := range accumulators {
			inst5(e, "VMOV", bytes(accumulator)+", "+bytes("V0"))
			k.loadVector("R1", "V1")
			result := lower(k.n, "V0", "V1", "V2")
			inst5(e, "VMOV", bytes(result)+", "+bytes(accumulator))
		}
	})
	for _, accumulator := range accumulators {
		k.storeVector(accumulator, "R0")
	}
}

// search emits the zero-search and zero-count kernels.
func (k neonKernel) search() {
	e, spec := k.n.e, k.spec
	k.load("a_base", "R1")
	k.load("a_base", "R9")
	k.load("a_len", "R3")
	inst5(e, "MOVD", "ZR, "+countRegister)
	k.clearZero()
	shift := map[int]int{1: 0, 2: 1, 4: 2, 8: 3}[spec.Lane.Bytes()]
	e.Label("loop1")
	inst5(e, "CMP", "$"+strconv.Itoa(k.unit())+", R3")
	inst5(e, "BLO", "done")
	inst5(e, "VLD1", "(R1), ["+bytes("V0")+"]")
	switch spec.Shape {
	case kernel.FirstNonZero:
		inst5(e, "VUMAXV", bytes("V0")+", V1")
		inst5(e, "VMOV", "V1.B[0], "+scratchRegister)
		inst5(e, "CBNZ", scratchRegister+", done")
	case kernel.FirstZero:
		k.n.three("VCMEQ", zeroVector, "V0", "V0")
		inst5(e, "VUMAXV", bytes("V0")+", V1")
		inst5(e, "VMOV", "V1.B[0], "+scratchRegister)
		inst5(e, "CBNZ", scratchRegister+", done")
	default:
		k.n.three("VCMEQ", zeroVector, "V0", "V0")
		inst5(e, "VCNT", bytes("V0")+", "+bytes("V0"))
		inst5(e, "VUADDLV", bytes("V0")+", V1")
		inst5(e, "VMOV", "V1.H[0], "+scratchRegister)
		inst5(e, "ADD", scratchRegister+", "+countRegister+", "+countRegister)
	}
	inst5(e, "ADD", "$"+strconv.Itoa(neonVectorBytes)+", R1")
	inst5(e, "SUB", "$"+strconv.Itoa(k.unit())+", R3")
	inst5(e, "B", "loop1")
	e.Label("done")
	if spec.Shape == kernel.CountZero {
		inst5(e, "LSR", "$"+strconv.Itoa(3+shift)+", "+countRegister)
		inst5(e, "MOVD", countRegister+", "+k.argument("ret"))
		return
	}
	inst5(e, "SUB", "R9, R1, R1")
	if shift > 0 {
		inst5(e, "LSR", "$"+strconv.Itoa(shift)+", R1")
	}
	inst5(e, "MOVD", "R1, "+k.argument("ret"))
}

// convert emits the conversion kernels.
func (k neonKernel) convert() {
	if k.spec.Checked() {
		k.checkedConvert()
		return
	}
	e, spec := k.n.e, k.spec
	from, to := spec.From, spec.Lane
	k.load("dst_base", "R0")
	k.load("src_base", "R1")
	k.load("dst_len", "R3")
	if spec.Shape == kernel.ConvertSaturate && from.IsUnsigned() && !to.IsUnsigned() {
		limit := uint64(1)<<(to.Bits()-1) - 1
		inst5(e, "MOVD", "$"+strconv.FormatUint(limit, 10)+", "+scalarRegister)
		inst5(e, "VDUP", scalarRegister+", "+scalarVector+"."+arrangement(from))
	}
	unit := neonVectorBytes / min(from.Bytes(), to.Bytes())
	k.loop(unit, 1, func(int) {
		switch {
		case to.Bytes() > from.Bytes():
			k.loadVector("R1", "V1")
			k.widen(1, from, to)
		case to.Bytes() < from.Bytes():
			k.narrow()
		default:
			k.loadVector("R1", "V1")
			mnemonic := "VSCVTF"
			if from.IsUnsigned() {
				mnemonic = "VUCVTF"
			}
			inst5(e, mnemonic, "V1.S4, V1.S4")
			k.storeVector("V1", "R0")
		}
	})
}

// widen splits the vector in V<level> into halves of twice the width, recursing until the
// destination width, and stores every finished vector in lane order.
//
// Takes level (int) which is the register number of the current vector.
// Takes current (kernel.Lane) which is its lane and selects the extension's signedness.
// Takes to (kernel.Lane) which is the destination lane.
func (k neonKernel) widen(level int, current kernel.Lane, to kernel.Lane) {
	source := "V" + strconv.Itoa(level)
	target := "V" + strconv.Itoa(level+1)
	wider := current.Signed().Wider()
	if current.IsUnsigned() {
		wider = wider.Unsigned()
	}
	for _, high := range []bool{false, true} {
		k.widenHalf(source, target, current, to, high)
		if to.IsFloat() || wider.Bytes() == to.Bytes() {
			k.storeVector(target, "R0")
			continue
		}
		k.widen(level+1, wider, to)
	}
}

// widenHalf widens one half of source into target, converting to float64 when the
// destination is a float.
//
// Takes source (string) which holds the vector to widen.
// Takes target (string) which receives the wider half.
// Takes current (kernel.Lane) which is the lane of source.
// Takes to (kernel.Lane) which is the destination lane.
// Takes high (bool) which selects the high half.
func (k neonKernel) widenHalf(source string, target string, current kernel.Lane, to kernel.Lane, high bool) {
	e := k.n.e
	if current == kernel.F32 {
		if high {
			inst5(e, "VFCVTL2", source+".S4, "+target+".D2")
		} else {
			inst5(e, "VFCVTL", source+".S2, "+target+".D2")
		}
		return
	}
	wider := current.Signed().Wider()
	mnemonic := "V" + signedPrefix(current) + "XTL"
	sourceLanes := halfArrangement(current)
	if high {
		mnemonic += "2"
		sourceLanes = arrangement(current)
	}
	inst5(e, mnemonic, source+"."+sourceLanes+", "+target+"."+arrangement(wider))
	if to.IsFloat() {
		convert := "VSCVTF"
		if current.IsUnsigned() {
			convert = "VUCVTF"
		}
		inst5(e, convert, target+".D2, "+target+".D2")
	}
}

// narrow loads the source vectors of one step and narrows them pairwise into one
// destination vector.
func (k neonKernel) narrow() {
	spec := k.spec
	count := spec.From.Bytes() / spec.Lane.Bytes()
	bank := func(level int, index int) string { return "V" + strconv.Itoa(1+8*level+index) }
	for index := range count {
		k.loadVector("R1", bank(0, index))
	}
	current := spec.From
	level := 0
	for ; count > 1; count /= 2 {
		next := spec.Lane
		if !spec.Lane.IsFloat() && current.Signed().Narrower() != spec.Lane.Signed() {
			next = current.Signed().Narrower()
		}
		for pair := 0; pair < count; pair += 2 {
			k.narrowPair(current, next, bank(level, pair), bank(level, pair+1), bank(level+1, pair/2))
		}
		current = next
		level++
	}
	k.storeVector(bank(level, 0), "R0")
}

// narrowPair narrows two vectors into the low and high halves of out.
//
// Takes current (kernel.Lane) which is the source lane.
// Takes next (kernel.Lane) which is the destination lane.
// Takes low (string) which holds the first vector.
// Takes high (string) which holds the second vector.
// Takes out (string) which receives the result.
func (k neonKernel) narrowPair(current kernel.Lane, next kernel.Lane, low string, high string, out string) {
	e := k.n.e
	mnemonic := "VXTN"
	switch {
	case next.IsFloat():
		mnemonic = "VFCVTN"
	case k.spec.Shape != kernel.ConvertSaturate:
	case current.IsUnsigned() && next.IsUnsigned():
		mnemonic = "VUQXTN"
	case current.IsUnsigned():
		for _, value := range []string{low, high} {
			inst5(e, "VUMIN", scalarVector+"."+arrangement(current)+", "+value+"."+arrangement(current)+", "+value+"."+arrangement(current))
		}
	case next.IsUnsigned():
		mnemonic = "VSQXTUN"
	default:
		mnemonic = "VSQXTN"
	}
	inst5(e, mnemonic, low+"."+arrangement(current)+", "+out+"."+halfArrangement(next))
	inst5(e, mnemonic+"2", high+"."+arrangement(current)+", "+out+"."+arrangement(next))
}

// translate emits a 256-byte table lookup.
func (k neonKernel) translate() {
	e := k.n.e
	k.load("dst_base", "R0")
	k.load("src_base", "R1")
	k.load("lut", "R2")
	k.load("dst_len", "R3")
	for group := range tableGroups {
		inst5(e, "VLD1.P", "64(R2), "+tableList(group))
	}
	inst5(e, "MOVD", "$64, "+scalarRegister)
	inst5(e, "VDUP", scalarRegister+", "+bytes("V4"))
	k.loop(neonVectorBytes, 1, func(int) {
		k.loadVector("R1", "V0")
		for group := range tableGroups {
			table := tableList(group)
			mnemonic := "VTBX"
			if group == 0 {
				mnemonic = "VTBL"
			} else {
				k.n.threeBytes("VSUB", "V4", "V0", "V0")
			}
			inst5(e, mnemonic, bytes("V0")+", "+table+", "+bytes("V1"))
		}
		k.storeVector("V1", "R0")
	})
}

// checkedConvert converts float32 vectors to int32 until a vector holds a NaN or a value
// outside the int32 range, and returns how many elements it converted.
func (k neonKernel) checkedConvert() {
	e := k.n.e
	k.load("dst_base", "R0")
	k.load("dst_base", "R9")
	k.load("src_base", "R1")
	k.load("dst_len", "R3")
	inst5(e, "MOVD", "$3472883712, "+scalarRegister)
	inst5(e, "VDUP", scalarRegister+", "+zeroVector+".S4")
	inst5(e, "MOVD", "$1325400064, "+scalarRegister)
	inst5(e, "VDUP", scalarRegister+", "+scalarVector+".S4")
	e.Label("loop1")
	inst5(e, "CMP", "$4, R3")
	inst5(e, "BLO", "done")
	inst5(e, "VLD1", "(R1), ["+bytes("V0")+"]")
	inst5(e, "VFCMGE", zeroVector+".S4, V0.S4, V1.S4")
	inst5(e, "VFCMGT", "V0.S4, "+scalarVector+".S4, V2.S4")
	k.n.threeBytes("VAND", "V2", "V1", "V1")
	inst5(e, "VUMINV", bytes("V1")+", V3")
	inst5(e, "VMOV", "V3.B[0], "+scratchRegister)
	inst5(e, "CBZ", scratchRegister+", done")
	inst5(e, "VFCVTZS", "V0.S4, V0.S4")
	inst5(e, "VST1", "["+bytes("V0")+"], (R0)")
	inst5(e, "ADD", "$16, R0")
	inst5(e, "ADD", "$16, R1")
	inst5(e, "SUB", "$4, R3")
	inst5(e, "B", "loop1")
	e.Label("done")
	inst5(e, "SUB", "R9, R0, R0")
	inst5(e, "LSR", "$2, R0")
	inst5(e, "MOVD", "R0, "+k.argument("ret"))
}

// deinterleave loads every Stride-th element with VLD2, VLD3 or VLD4.
func (k neonKernel) deinterleave() {
	e, spec := k.n.e, k.spec
	k.load("dst_base", "R0")
	k.load("src_base", "R1")
	k.load("dst_len", "R3")
	parts := make([]string, spec.Stride)
	for index := range parts {
		parts[index] = k.n.v("V" + strconv.Itoa(index))
	}
	registers := strings.Join(parts, ", ")
	k.loop(k.unit(), 1, func(int) {
		inst5(e, "VLD"+strconv.Itoa(spec.Stride)+".P", strconv.Itoa(neonVectorBytes*spec.Stride)+"(R1), ["+registers+"]")
		k.storeVector("V0", "R0")
	})
}

// tableList returns the register list of one 64-byte group of the translation table,
// which lives in V16 to V31.
//
// Takes group (int) which is the group index, 0 to 3.
//
// Returns string such as "[V16.B16, V17.B16, V18.B16, V19.B16]".
func tableList(group int) string {
	parts := make([]string, tableGroupRegisters)
	for index := range parts {
		parts[index] = bytes("V" + strconv.Itoa(tableFirstRegister+group*tableGroupRegisters+index))
	}
	return "[" + strings.Join(parts, ", ") + "]"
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
