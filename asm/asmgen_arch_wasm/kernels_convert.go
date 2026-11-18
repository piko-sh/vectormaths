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

package asmgen_arch_wasm

import (
	"strconv"

	"piko.sh/asmgen"
	core "piko.sh/asmgen/asmgen_arch_wasm"
	"piko.sh/asmgen/asmwasm"

	"piko.sh/vectormaths/asm/kernel"
)

const (
	// lutPointer is the i64 local holding the address of a 256-byte translation table.
	lutPointer = "R2"

	// tableChunks is the number of 16-byte swizzle tables in a 256-byte table.
	tableChunks = 16
)

var (
	// highHalfToLow moves bytes 8 to 15 into bytes 0 to 7 and zeroes the rest.
	highHalfToLow = [kernel.VectorBytes]byte{8, 9, 10, 11, 12, 13, 14, 15, noLane, noLane, noLane, noLane, noLane, noLane, noLane, noLane}

	// lowHalfToHigh moves bytes 0 to 7 into bytes 8 to 15 and zeroes the rest.
	lowHalfToHigh = [kernel.VectorBytes]byte{noLane, noLane, noLane, noLane, noLane, noLane, noLane, noLane, 0, 1, 2, 3, 4, 5, 6, 7}

	// lowWordsToLow gathers the low 32 bits of each 64-bit lane into bytes 0 to 7.
	lowWordsToLow = [kernel.VectorBytes]byte{0, 1, 2, 3, 8, 9, 10, 11, noLane, noLane, noLane, noLane, noLane, noLane, noLane, noLane}

	// lowWordsToHigh gathers the low 32 bits of each 64-bit lane into bytes 8 to 15.
	lowWordsToHigh = [kernel.VectorBytes]byte{noLane, noLane, noLane, noLane, noLane, noLane, noLane, noLane, 0, 1, 2, 3, 8, 9, 10, 11}
)

// vectorLocal returns the name of the v128 local with the given index.
//
// Takes index (int) which is between 0 and 15.
//
// Returns string such as "V3".
func vectorLocal(index int) string {
	return "V" + strconv.Itoa(index)
}

// pushSwizzled pushes a value with its bytes rearranged by a constant index table.
//
// Takes body (*core.Body) which receives the instructions.
// Takes value (operand) which pushes the vector to rearrange.
// Takes table ([kernel.VectorBytes]byte) which holds the source byte of each lane, or
// 0x80 for zero.
func pushSwizzled(body *core.Body, value operand, table [kernel.VectorBytes]byte) {
	value()
	low, high := byteTable(table)
	pushConstant(body, low, high)
	body.Op(asmwasm.I8x16Swizzle)
}

// pushSplatConstant pushes a vector with every lane of the lane's width set to value.
//
// Takes body (*core.Body) which receives the instructions.
// Takes lane (kernel.Lane) which sets the lane width.
// Takes value (uint64) which is the lane value.
func pushSplatConstant(body *core.Body, lane kernel.Lane, value uint64) {
	half := value
	for range kernel.I64.Bytes()/lane.Bytes() - 1 {
		half = half<<lane.Bits() | value
	}
	pushConstant(body, half, half)
}

// emitConvertKernel converts whole vectors of src into dst.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitConvertKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	if spec.Checked() {
		emitCheckedConvert(body, signature)
		return
	}
	from, to := spec.From, spec.Lane
	unit := vectorBytes / min(from.Bytes(), to.Bytes())
	sourceStep, destinationStep := unit*from.Bytes(), unit*to.Bytes()
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotSourceBase, secondPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	cursors := []cursor{{local: firstPointer, bytes: destinationStep}, {local: secondPointer, bytes: sourceStep}}
	stepLoop(body, unit, cursors, func(index int) {
		sourceOffset, destinationOffset := index*sourceStep, index*destinationStep
		switch {
		case to.Bytes() > from.Bytes():
			loadAt(body, secondPointer, sourceOffset)
			body.Op(asmwasm.Set, vectorLocal(1))
			written := 0
			widenTree(body, 1, from, from, to, func(value operand) {
				storeAt(body, firstPointer, destinationOffset+written*vectorBytes, value)
				written++
			})
		case to.Bytes() < from.Bytes():
			emitNarrowStep(body, spec, sourceOffset, destinationOffset)
		default:
			mnemonic := asmwasm.F32x4ConvertI32x4S
			if from.IsUnsigned() {
				mnemonic = asmwasm.F32x4ConvertI32x4U
			}
			storeAt(body, firstPointer, destinationOffset, func() {
				loadAt(body, secondPointer, sourceOffset)
				body.Op(mnemonic)
			})
		}
	})
}

// widenTree widens a vector recursively and emits the resulting vectors in lane order.
//
// Takes body (*core.Body) which receives the instructions.
// Takes level (int) which is the index of the local holding the current vector.
// Takes source (kernel.Lane) which is the original source lane, whose signedness picks
// sign or zero extension.
// Takes current (kernel.Lane) which is the lane width of the vector in the local.
// Takes to (kernel.Lane) which is the destination lane.
// Takes emit (func(value operand)) which stores one finished vector.
func widenTree(body *core.Body, level int, source kernel.Lane, current kernel.Lane, to kernel.Lane, emit func(value operand)) {
	value := local(body, vectorLocal(level))
	halves := widenHalves(body, value, source, current, to)
	next := widerLane(current, to)
	for _, half := range halves {
		if next.Bytes() == to.Bytes() {
			emit(half)
			continue
		}
		half()
		body.Op(asmwasm.Set, vectorLocal(level+1))
		widenTree(body, level+1, source, next, to, emit)
	}
}

// widerLane returns the lane twice as wide as current on the way to to.
//
// Takes current (kernel.Lane) which is the current lane.
// Takes to (kernel.Lane) which is the destination lane.
//
// Returns kernel.Lane which is the next lane, or to itself for a float destination.
func widerLane(current kernel.Lane, to kernel.Lane) kernel.Lane {
	if to.IsFloat() {
		return to
	}
	return current.Signed().Wider()
}

// widenHalves returns operands pushing the low and high halves of value widened one step.
//
// Takes body (*core.Body) which receives the instructions.
// Takes value (operand) which pushes the vector to widen.
// Takes source (kernel.Lane) which picks sign or zero extension.
// Takes current (kernel.Lane) which is the lane of value.
// Takes to (kernel.Lane) which is the destination lane.
//
// Returns []operand which push the low then the high half.
func widenHalves(body *core.Body, value operand, source kernel.Lane, current kernel.Lane, to kernel.Lane) []operand {
	if to.IsFloat() {
		mnemonic := asmwasm.F64x2PromoteLowF32x4
		switch current {
		case kernel.I32:
			mnemonic = asmwasm.F64x2ConvertLowI32x4S
		case kernel.U32:
			mnemonic = asmwasm.F64x2ConvertLowI32x4U
		default:
		}
		return []operand{
			func() { value(); body.Op(mnemonic) },
			func() { pushSwizzled(body, value, highHalfToLow); body.Op(mnemonic) },
		}
	}
	next := widerLane(current, to)
	stem := lanePrefix(next) + "Extend"
	tail := lanePrefix(current) + signSuffix(source)
	return []operand{
		func() { value(); body.Op(stem + "Low" + tail) },
		func() { value(); body.Op(stem + "High" + tail) },
	}
}

// emitNarrowStep loads the source vectors of one step and narrows them pairwise into one
// destination vector.
//
// Takes body (*core.Body) which receives the instructions.
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes sourceOffset (int) which is the byte offset of the step in src.
// Takes destinationOffset (int) which is the byte offset of the step in dst.
func emitNarrowStep(body *core.Body, spec kernel.Spec, sourceOffset int, destinationOffset int) {
	ratio := spec.From.Bytes() / spec.Lane.Bytes()
	for index := range ratio {
		loadAt(body, secondPointer, sourceOffset+index*vectorBytes)
		body.Op(asmwasm.Set, vectorLocal(index+1))
	}
	current := spec.From
	for count := ratio; count > 1; count /= 2 {
		next := narrowerLane(current, spec.Lane)
		for pair := 0; pair < count; pair += 2 {
			low, high := local(body, vectorLocal(pair+1)), local(body, vectorLocal(pair+2))
			narrowPair(body, spec, current, next, low, high)
			body.Op(asmwasm.Set, vectorLocal(pair/2+1))
		}
		current = next
	}
	storeAt(body, firstPointer, destinationOffset, func() { body.Op(asmwasm.Get, vectorLocal(1)) })
}

// narrowerLane returns the lane half as wide as current on the way to to.
//
// Takes current (kernel.Lane) which is the current lane.
// Takes to (kernel.Lane) which is the destination lane.
//
// Returns kernel.Lane which is the next lane.
func narrowerLane(current kernel.Lane, to kernel.Lane) kernel.Lane {
	if to.IsFloat() {
		return to
	}
	if current.Signed().Narrower() == to.Signed() {
		return to
	}
	return current.Signed().Narrower()
}

// narrowPair pushes the narrowing of two vectors into one, low lanes from low.
//
// Takes body (*core.Body) which receives the instructions.
// Takes spec (kernel.Spec) which picks wrapping or saturating narrowing.
// Takes current (kernel.Lane) which is the lane of the inputs.
// Takes next (kernel.Lane) which is the lane of the result.
// Takes low (operand) which pushes the first vector.
// Takes high (operand) which pushes the second vector.
func narrowPair(body *core.Body, spec kernel.Spec, current kernel.Lane, next kernel.Lane, low operand, high operand) {
	if spec.Shape == kernel.ConvertSaturate {
		narrowSaturating(body, current, next, low, high)
		return
	}
	switch {
	case next.IsFloat():
		low()
		body.Op(asmwasm.F32x4DemoteF64x2Zero)
		pushSwizzled(body, func() { high(); body.Op(asmwasm.F32x4DemoteF64x2Zero) }, lowHalfToHigh)
		body.Op(asmwasm.V128Or)
	case current.Is64():
		pushSwizzled(body, low, lowWordsToLow)
		pushSwizzled(body, high, lowWordsToHigh)
		body.Op(asmwasm.V128Or)
	default:
		keep := uint64(1)<<next.Bits() - 1
		for _, value := range []operand{low, high} {
			value()
			pushSplatConstant(body, current, keep)
			body.Op(asmwasm.V128And)
		}
		body.Op(lanePrefix(next) + "Narrow" + lanePrefix(current) + "U")
	}
}

// narrowSaturating pushes the saturating narrowing of two vectors.
//
// An unsigned source is first clamped to the destination maximum, so the signed narrow
// then sees only non-negative values.
//
// Takes body (*core.Body) which receives the instructions.
// Takes current (kernel.Lane) which is the source lane.
// Takes next (kernel.Lane) which is the destination lane.
// Takes low (operand) which pushes the first vector.
// Takes high (operand) which pushes the second vector.
func narrowSaturating(body *core.Body, current kernel.Lane, next kernel.Lane, low operand, high operand) {
	for _, value := range []operand{low, high} {
		value()
		if current.IsUnsigned() {
			limit := uint64(1)<<next.Bits() - 1
			if !next.IsUnsigned() {
				limit >>= 1
			}
			pushSplatConstant(body, current, limit)
			body.Op(lanePrefix(current) + "MinU")
		}
	}
	body.Op(lanePrefix(next) + "Narrow" + lanePrefix(current) + signSuffix(next))
}

// emitTranslateKernel maps every byte of src through a 256-byte table.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
func emitTranslateKernel(body *core.Body, signature asmgen.Signature) {
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotSourceBase, secondPointer)
	setFromArgument(body, signature, "lut", lutPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	body.Op(asmwasm.I32Const, core.Immediate(tableChunks))
	body.Op(asmwasm.I8x16Splat)
	body.Op(asmwasm.Set, stepVector)
	cursors := []cursor{{local: firstPointer, bytes: vectorBytes}, {local: secondPointer, bytes: vectorBytes}}
	stepLoop(body, vectorBytes, cursors, func(index int) {
		offset := index * vectorBytes
		loadAt(body, secondPointer, offset)
		body.Op(asmwasm.Set, firstOperand)
		for chunk := range tableChunks {
			if chunk > 0 {
				body.Op(asmwasm.Get, firstOperand)
				body.Op(asmwasm.Get, stepVector)
				body.Op(asmwasm.I8x16Sub)
				body.Op(asmwasm.Set, firstOperand)
				body.Op(asmwasm.Get, thirdOperand)
			}
			loadAt(body, lutPointer, chunk*vectorBytes)
			body.Op(asmwasm.Get, firstOperand)
			body.Op(asmwasm.I8x16Swizzle)
			if chunk > 0 {
				body.Op(asmwasm.V128Or)
			}
			body.Op(asmwasm.Set, thirdOperand)
		}
		storeAt(body, firstPointer, offset, func() { body.Op(asmwasm.Get, thirdOperand) })
	})
}

// emitCheckedConvert converts float32 vectors to int32 until a vector holds a NaN or a
// value outside the int32 range, and returns how many elements it converted.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
func emitCheckedConvert(body *core.Body, signature asmgen.Signature) {
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotDestinationBase, savedBase)
	setFromArgument(body, signature, slotSourceBase, secondPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	body.Op(asmwasm.F32Const, "$(-2147483648.0)")
	body.Op(asmwasm.F32x4Splat)
	body.Op(asmwasm.Set, stepVector)
	body.Op(asmwasm.F32Const, "$(2147483648.0)")
	body.Op(asmwasm.F32x4Splat)
	body.Op(asmwasm.Set, scratchVector)
	pointers := []string{firstPointer, secondPointer}
	body.CountedLoop("convert", remaining, floatLanes, vectorBytes, pointers, func() {
		loadAt(body, secondPointer, 0)
		body.Op(asmwasm.Set, firstOperand)
		body.Op(asmwasm.Get, firstOperand)
		body.Op(asmwasm.Get, stepVector)
		body.Op(asmwasm.F32x4Ge)
		body.Op(asmwasm.Get, firstOperand)
		body.Op(asmwasm.Get, scratchVector)
		body.Op(asmwasm.F32x4Lt)
		body.Op(asmwasm.V128And)
		body.Op(asmwasm.I32x4AllTrue)
		body.Op(asmwasm.I32Eqz)
		body.BrIf("convert")
		storeAt(body, firstPointer, 0, func() {
			body.Op(asmwasm.Get, firstOperand)
			body.Op(asmwasm.I32x4TruncSatF32x4S)
		})
	})
	body.StoreResult(signature, slotResult, func() {
		body.Op(asmwasm.Get, firstPointer)
		body.Op(asmwasm.Get, savedBase)
		body.Op(asmwasm.I64Sub)
		body.Op(asmwasm.I64Const, core.Immediate(log2(kernel.F32.Bytes())))
		body.Op(asmwasm.I64ShrU)
	})
}

// emitDeinterleaveKernel loads every Stride-th element.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitDeinterleaveKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotSourceBase, secondPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	cursors := []cursor{{local: firstPointer, bytes: vectorBytes}, {local: secondPointer, bytes: vectorBytes * spec.Stride}}
	stepLoop(body, vectorBytes/spec.Lane.Bytes(), cursors, func(index int) {
		storeAt(body, firstPointer, index*vectorBytes, func() {
			for part := range spec.Stride {
				pushSwizzled(body, func() { loadAt(body, secondPointer, (index*spec.Stride+part)*vectorBytes) }, spec.DeinterleaveTable(part))
				if part > 0 {
					body.Op(asmwasm.V128Or)
				}
			}
		})
	})
}
