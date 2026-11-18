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
	"math"
	"strconv"
	"strings"

	"piko.sh/asmgen"
	core "piko.sh/asmgen/asmgen_arch_wasm"
	"piko.sh/asmgen/asmwasm"

	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

const (
	// maskPointer is the i64 local holding the cursor into a Select mask.
	maskPointer = "R4"

	// scalarLocal is the i64 local holding an integer k argument or a running count.
	scalarLocal = "R5"

	// firstOperand is the v128 local holding the first operand of a lane operation.
	firstOperand = "V1"

	// secondOperand is the v128 local holding the second operand or a splatted scalar.
	secondOperand = "V2"

	// thirdOperand is the v128 local holding the third operand of a Select.
	thirdOperand = "V3"

	// scratchVector is a v128 local lane operations may use for intermediates.
	scratchVector = "V4"

	// stepVector is the v128 local holding a constant used every step.
	stepVector = "V5"

	// firstPartialVector is the number of the first v128 local holding the partial results
	// of a float sum or product.
	firstPartialVector = 8

	// roundingHalf is the fraction from which Round moves away from zero.
	roundingHalf = 0.5

	// kernelUnroll is how many vectors the main loop of an element-wise kernel handles per
	// iteration before a one-vector loop takes the rest.
	kernelUnroll = 4

	// signBit64 is the i64 sign bit written as a signed immediate.
	signBit64 = "$-9223372036854775808"

	// noLane is a swizzle index that selects zero.
	noLane = kernel.NoLane

	// lowWordMask keeps the low 32 bits of a 64-bit lane.
	lowWordMask = 0x00000000FFFFFFFF

	// halfVectorBytes is the width of half a v128.
	halfVectorBytes = kernel.VectorBytes / 2

	// slotDestinationBase names the base word of argument dst.
	slotDestinationBase = "dst_base"

	// slotDestinationLength names the length word of argument dst.
	slotDestinationLength = "dst_len"

	// slotSourceBase names the base word of argument src.
	slotSourceBase = "src_base"
)

// operand pushes one v128 value.
type operand func()

// binaryLowering pushes op(a, b) for two operands.
type binaryLowering func(body *core.Body, a operand, b operand)

// unaryLowering pushes op(a) for one operand.
type unaryLowering func(body *core.Body, a operand)

// cursor is a pointer local and the bytes it advances per kernel step.
type cursor struct {
	// local is the R local holding the address.
	local string

	// bytes is the advance per step.
	bytes int
}

// SupportsKernel reports whether the adapter emits a kernel for a variant.
//
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes variant (simdvariant.Variant) which selects the instruction set.
//
// Returns bool which is true when EmitKernel produces a body.
func (*VectormathsWASMArch) SupportsKernel(spec kernel.Spec, variant simdvariant.Variant) bool {
	if variant != simdvariant.SIMD128 {
		return false
	}
	switch spec.Shape {
	case kernel.Binary, kernel.BinaryScalar, kernel.ScalarBinary, kernel.Reduce:
		return lowerBinary(spec.Op, spec.Lane) != nil
	case kernel.Unary:
		return lowerUnary(spec.Op, spec.Lane) != nil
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
func (*VectormathsWASMArch) KernelGuard(kernel.Spec, simdvariant.Variant) string {
	return ""
}

// EmitKernel emits the body of one parametric kernel.
//
// Takes e (*asmgen.Emitter) which receives the body.
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes variant (simdvariant.Variant) which must be SIMD128 and supported for spec.
func (a *VectormathsWASMArch) EmitKernel(e *asmgen.Emitter, spec kernel.Spec, variant simdvariant.Variant) {
	if !a.SupportsKernel(spec, variant) {
		simdvariant.Unsupported(e, "EmitKernel "+spec.Name(), variant)
		return
	}
	signature, ok := kernelSignature(e, spec.Arguments(), spec.Results())
	if !ok {
		return
	}
	body := core.NewBody(e)
	switch spec.Shape {
	case kernel.Binary, kernel.BinaryScalar, kernel.ScalarBinary:
		emitBinaryKernel(body, signature, spec)
	case kernel.Unary:
		emitUnaryKernel(body, signature, spec)
	case kernel.ShiftScalar:
		emitShiftKernel(body, signature, spec)
	case kernel.Select:
		emitSelectKernel(body, signature, spec)
	case kernel.Fill:
		emitFillKernel(body, signature, spec)
	case kernel.Ramp:
		emitRampKernel(body, signature, spec)
	case kernel.Reduce:
		emitReduceKernel(body, signature, spec)
	case kernel.FirstNonZero, kernel.FirstZero:
		emitSearchKernel(body, signature, spec)
	case kernel.CountZero:
		emitCountZeroKernel(body, signature, spec)
	case kernel.Convert, kernel.ConvertSaturate:
		emitConvertKernel(body, signature, spec)
	case kernel.Translate:
		emitTranslateKernel(body, signature)
	case kernel.Deinterleave:
		emitDeinterleaveKernel(body, signature, spec)
	default:
	}
	body.Return()
}

// lanePrefix returns the wasm shape prefix of a lane, such as "I32x4".
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns string which is the mnemonic prefix.
func lanePrefix(lane kernel.Lane) string {
	switch lane {
	case kernel.F32:
		return "F32x4"
	case kernel.F64:
		return "F64x2"
	case kernel.I8, kernel.U8:
		return "I8x16"
	case kernel.I16, kernel.U16:
		return "I16x8"
	case kernel.I32, kernel.U32:
		return "I32x4"
	default:
		return "I64x2"
	}
}

// signSuffix returns "U" for unsigned lanes and "S" otherwise.
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns string which is the signedness suffix of wasm integer mnemonics.
func signSuffix(lane kernel.Lane) string {
	if lane.IsUnsigned() {
		return "U"
	}
	return "S"
}

// plain lowers to a single instruction applied to the operands in order.
//
// Takes mnemonic (string) which is the instruction.
//
// Returns binaryLowering which pushes both operands then the instruction.
func plain(mnemonic string) binaryLowering {
	return func(body *core.Body, a operand, b operand) {
		a()
		b()
		body.Op(mnemonic)
	}
}

// lowerBinary returns the lowering of a binary lane operation, or nil when SIMD128 has no
// good sequence for it.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns binaryLowering which pushes op(a, b), or nil.
func lowerBinary(op kernel.Op, lane kernel.Lane) binaryLowering {
	prefix := lanePrefix(lane)
	switch op {
	case kernel.OpAdd:
		return plain(prefix + "Add")
	case kernel.OpSub:
		return plain(prefix + "Sub")
	case kernel.OpMul:
		if lane.Bytes() == 1 {
			return nil
		}
		return plain(prefix + "Mul")
	case kernel.OpDiv:
		if !lane.IsFloat() {
			return nil
		}
		return plain(prefix + "Div")
	case kernel.OpAnd:
		return plain(asmwasm.V128And)
	case kernel.OpOr:
		return plain(asmwasm.V128Or)
	case kernel.OpXor:
		return plain(asmwasm.V128Xor)
	case kernel.OpAndNot:
		return plain(asmwasm.V128Andnot)
	case kernel.OpMin, kernel.OpMax:
		return lowerMinMax(op, lane)
	default:
		if op.IsCompare() {
			return lowerCompare(op, lane)
		}
		return nil
	}
}

// lowerMinMax returns the lowering of a lane minimum or maximum.
//
// Takes op (kernel.Op) which is OpMin or OpMax.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns binaryLowering which pushes the result.
func lowerMinMax(op kernel.Op, lane kernel.Lane) binaryLowering {
	prefix := lanePrefix(lane)
	name := "Min"
	if op == kernel.OpMax {
		name = "Max"
	}
	switch {
	case lane.IsFloat():
		return plain(prefix + name)
	case !lane.Is64():
		return plain(prefix + name + signSuffix(lane))
	}
	pick := lowerCompare(kernel.OpCmpLt, lane)
	if op == kernel.OpMax {
		pick = lowerCompare(kernel.OpCmpGt, lane)
	}
	return func(body *core.Body, a operand, b operand) {
		a()
		b()
		pick(body, a, b)
		body.Op(asmwasm.V128Bitselect)
	}
}

// lowerCompare returns the lowering of a lane compare producing an all-ones mask. 64-bit
// unsigned order compares flip the sign bits and use the signed compare.
//
// Takes op (kernel.Op) which is a compare.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns binaryLowering which pushes the mask.
func lowerCompare(op kernel.Op, lane kernel.Lane) binaryLowering {
	prefix := lanePrefix(lane)
	name := strings.TrimPrefix(op.Title(), "Cmp")
	if lane.IsFloat() || op == kernel.OpCmpEq || op == kernel.OpCmpNe {
		return plain(prefix + name)
	}
	if !lane.Is64() || !lane.IsUnsigned() {
		return plain(prefix + name + signSuffix(lane))
	}
	signed := plain(prefix + name + "S")
	return func(body *core.Body, a operand, b operand) {
		signed(body, flipSign(body, a), flipSign(body, b))
	}
}

// flipSign wraps an operand so it pushes the value with each 64-bit sign bit inverted.
//
// Takes body (*core.Body) which receives the instructions.
// Takes value (operand) which pushes the original value.
//
// Returns operand which pushes the flipped value.
func flipSign(body *core.Body, value operand) operand {
	return func() {
		value()
		body.Op(asmwasm.V128Const, signBit64, signBit64)
		body.Op(asmwasm.V128Xor)
	}
}

// lowerUnary returns the lowering of a unary lane operation, or nil when unsupported.
//
// Takes op (kernel.Op) which is the operation.
// Takes lane (kernel.Lane) which is the element type.
//
// Returns unaryLowering which pushes op(a), or nil.
func lowerUnary(op kernel.Op, lane kernel.Lane) unaryLowering {
	prefix := lanePrefix(lane)
	single := func(mnemonic string) unaryLowering {
		return func(body *core.Body, a operand) {
			a()
			body.Op(mnemonic)
		}
	}
	switch op {
	case kernel.OpNeg:
		return single(prefix + "Neg")
	case kernel.OpAbs:
		return single(prefix + "Abs")
	case kernel.OpNot:
		return single(asmwasm.V128Not)
	case kernel.OpSqrt, kernel.OpFloor, kernel.OpCeil, kernel.OpTrunc:
		if !lane.IsFloat() {
			return nil
		}
		return single(prefix + op.Title())
	case kernel.OpRound:
		if !lane.IsFloat() {
			return nil
		}
		return lowerRound(lane)
	case kernel.OpPopcount:
		if lane.IsFloat() {
			return nil
		}
		return lowerPopcount(lane)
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
// Returns unaryLowering which pushes the rounded lanes.
func lowerRound(lane kernel.Lane) unaryLowering {
	prefix := lanePrefix(lane)
	bits := lane.Bits()
	sign := uint64(1) << (bits - 1)
	half, one := math.Float64bits(roundingHalf), math.Float64bits(1)
	if lane == kernel.F32 {
		half, one = uint64(math.Float32bits(roundingHalf)), uint64(math.Float32bits(1))
	}
	splat := func(body *core.Body, pattern uint64) {
		repeated := pattern
		if lane == kernel.F32 {
			repeated = pattern | pattern<<kernel.I32.Bits()
		}
		pushConstant(body, repeated, repeated)
	}
	return func(body *core.Body, a operand) {
		a()
		body.Op(asmwasm.Set, scratchVector)
		body.Op(asmwasm.Get, scratchVector)
		body.Op(prefix + "Trunc")
		body.Op(asmwasm.Set, thirdOperand)
		body.Op(asmwasm.Get, thirdOperand)
		body.Op(asmwasm.Get, scratchVector)
		body.Op(asmwasm.Get, thirdOperand)
		body.Op(prefix + "Sub")
		body.Op(prefix + "Abs")
		splat(body, half)
		body.Op(prefix + "Ge")
		splat(body, one)
		body.Op(asmwasm.V128And)
		body.Op(asmwasm.Get, scratchVector)
		splat(body, sign)
		body.Op(asmwasm.V128And)
		body.Op(asmwasm.V128Or)
		body.Op(prefix + "Add")
	}
}

// lowerPopcount counts bits per byte and widens the counts to the lane width by adding
// adjacent pairs.
//
// Takes lane (kernel.Lane) which is the integer element type.
//
// Returns unaryLowering which pushes the per-lane bit counts.
func lowerPopcount(lane kernel.Lane) unaryLowering {
	return func(body *core.Body, a operand) {
		a()
		width := lane.Signed()
		body.Op(asmwasm.I8x16Popcnt)
		if width != kernel.I8 {
			body.Op(asmwasm.I16x8ExtaddPairwiseI8x16U)
		}
		if width == kernel.I32 || width == kernel.I64 {
			body.Op(asmwasm.I32x4ExtaddPairwiseI16x8U)
		}
		if width == kernel.I64 {
			body.Op(asmwasm.Set, scratchVector)
			body.Op(asmwasm.Get, scratchVector)
			pushConstant(body, lowWordMask, lowWordMask)
			body.Op(asmwasm.V128And)
			body.Op(asmwasm.Get, scratchVector)
			body.Op(asmwasm.I32Const, core.Immediate(kernel.I32.Bits()))
			body.Op(asmwasm.I64x2ShrU)
			body.Op(asmwasm.I64x2Add)
		}
	}
}

// pushConstant pushes a v128 constant from its low and high 64-bit halves.
//
// Takes body (*core.Body) which receives the instruction.
// Takes low (uint64) which is bytes 0 to 7, little-endian.
// Takes high (uint64) which is bytes 8 to 15, little-endian.
func pushConstant(body *core.Body, low uint64, high uint64) {
	body.Op(asmwasm.V128Const, signedImmediate(low), signedImmediate(high))
}

// signedImmediate formats a 64-bit pattern as the signed decimal immediate the wasm
// assembler expects.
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

// byteTable packs 16 byte values into the two halves of a v128 constant.
//
// Takes values ([kernel.VectorBytes]byte) which are the bytes in lane order.
//
// Returns low (uint64) which is bytes 0 to 7.
// Returns high (uint64) which is bytes 8 to 15.
func byteTable(values [kernel.VectorBytes]byte) (low uint64, high uint64) {
	for index := halfVectorBytes - 1; index >= 0; index-- {
		low = low<<kernel.BitsPerByte | uint64(values[index])
		high = high<<kernel.BitsPerByte | uint64(values[index+halfVectorBytes])
	}
	return low, high
}

// local returns an operand that pushes a local.
//
// Takes body (*core.Body) which receives the instruction.
// Takes name (string) which is the local.
//
// Returns operand which pushes it.
func local(body *core.Body, name string) operand {
	return func() { body.Op(asmwasm.Get, name) }
}

// loadAt pushes the v128 at a byte offset from a pointer local.
//
// Takes body (*core.Body) which receives the instructions.
// Takes pointer (string) which is the R local.
// Takes offset (int) which is the byte offset.
func loadAt(body *core.Body, pointer string, offset int) {
	body.LoadAt(asmwasm.V128Load, pointer, offset)
}

// storeAt stores the v128 pushed by value at a byte offset from a pointer local.
//
// Takes body (*core.Body) which receives the instructions.
// Takes pointer (string) which is the R local.
// Takes offset (int) which is the byte offset.
// Takes value (func()) which pushes the vector.
func storeAt(body *core.Body, pointer string, offset int, value func()) {
	body.LoadPointer(pointer)
	value()
	body.Op(asmwasm.V128Store, zeroImmediate, core.Immediate(offset))
}

// stepLoop emits loops over whole kernel steps.
//
// remaining counts the elements left.
//
// Takes body (*core.Body) which receives the instructions.
// Takes unit (int) which is the number of elements one step consumes.
// Takes cursors ([]cursor) which are the pointers to advance.
// Takes step (func(index int)) which emits one step. The index is the step within the
// iteration, so pointer offsets are index times the cursor's bytes.
func stepLoop(body *core.Body, unit int, cursors []cursor, step func(index int)) {
	for _, unroll := range []int{kernelUnroll, 1} {
		body.CountedLoop("steps"+strconv.Itoa(unroll), remaining, unit*unroll, 0, nil, func() {
			for index := range unroll {
				step(index)
			}
			for _, each := range cursors {
				body.Step(each.local, each.bytes*unroll)
			}
		})
	}
}

// splatScalar loads the k argument and splats it into a local.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes lane (kernel.Lane) which is the element type.
// Takes into (string) which is the v128 local to set.
func splatScalar(body *core.Body, signature asmgen.Signature, lane kernel.Lane, into string) {
	body.LoadArgument(signature, "k")
	if !lane.IsFloat() && !lane.Is64() {
		body.Op(asmwasm.I32WrapI64)
	}
	body.Op(lanePrefix(lane) + "Splat")
	body.Op(asmwasm.Set, into)
}

// emitBinaryKernel emits dst = a op b, a op k or k op a over whole vectors.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitBinaryKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	lower := lowerBinary(spec.Op, spec.Lane)
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotABase, secondPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	cursors := []cursor{{local: firstPointer, bytes: vectorBytes}, {local: secondPointer, bytes: vectorBytes}}
	if spec.Shape == kernel.Binary {
		setFromArgument(body, signature, slotBBase, thirdPointer)
		cursors = append(cursors, cursor{local: thirdPointer, bytes: vectorBytes})
	} else {
		splatScalar(body, signature, spec.Lane, secondOperand)
	}
	stepLoop(body, vectorBytes/spec.Lane.Bytes(), cursors, func(index int) {
		offset := index * vectorBytes
		loadAt(body, secondPointer, offset)
		body.Op(asmwasm.Set, firstOperand)
		if spec.Shape == kernel.Binary {
			loadAt(body, thirdPointer, offset)
			body.Op(asmwasm.Set, secondOperand)
		}
		left, right := local(body, firstOperand), local(body, secondOperand)
		if spec.Shape == kernel.ScalarBinary {
			left, right = right, left
		}
		storeAt(body, firstPointer, offset, func() { lower(body, left, right) })
	})
}

// emitUnaryKernel emits dst = op a over whole vectors.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitUnaryKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	lower := lowerUnary(spec.Op, spec.Lane)
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotABase, secondPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	cursors := []cursor{{local: firstPointer, bytes: vectorBytes}, {local: secondPointer, bytes: vectorBytes}}
	stepLoop(body, vectorBytes/spec.Lane.Bytes(), cursors, func(index int) {
		offset := index * vectorBytes
		loadAt(body, secondPointer, offset)
		body.Op(asmwasm.Set, firstOperand)
		storeAt(body, firstPointer, offset, func() { lower(body, local(body, firstOperand)) })
	})
}

// emitShiftKernel emits dst = a << k or a >> k over whole vectors, with k below the lane
// width.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitShiftKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	mnemonic := lanePrefix(spec.Lane) + "Shl"
	if spec.Op == kernel.OpShr {
		mnemonic = lanePrefix(spec.Lane) + "Shr" + signSuffix(spec.Lane)
	}
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotABase, secondPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	setFromArgument(body, signature, "k", scalarLocal)
	cursors := []cursor{{local: firstPointer, bytes: vectorBytes}, {local: secondPointer, bytes: vectorBytes}}
	stepLoop(body, vectorBytes/spec.Lane.Bytes(), cursors, func(index int) {
		offset := index * vectorBytes
		storeAt(body, firstPointer, offset, func() {
			loadAt(body, secondPointer, offset)
			body.Op(asmwasm.Get, scalarLocal)
			body.Op(asmwasm.I32WrapI64)
			body.Op(mnemonic)
		})
	})
}

// emitSelectKernel selects between a and b based on non-zero mask lanes.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitSelectKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, "mask_base", maskPointer)
	setFromArgument(body, signature, slotABase, secondPointer)
	setFromArgument(body, signature, slotBBase, thirdPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	cursors := []cursor{
		{local: firstPointer, bytes: vectorBytes}, {local: maskPointer, bytes: vectorBytes},
		{local: secondPointer, bytes: vectorBytes}, {local: thirdPointer, bytes: vectorBytes},
	}
	stepLoop(body, vectorBytes/spec.Lane.Bytes(), cursors, func(index int) {
		offset := index * vectorBytes
		storeAt(body, firstPointer, offset, func() {
			loadAt(body, thirdPointer, offset)
			loadAt(body, secondPointer, offset)
			loadAt(body, maskPointer, offset)
			pushConstant(body, 0, 0)
			body.Op(lanePrefix(spec.Lane) + "Eq")
			body.Op(asmwasm.V128Bitselect)
		})
	})
}

// emitFillKernel emits dst = k over whole vectors.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitFillKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	splatScalar(body, signature, spec.Lane, secondOperand)
	cursors := []cursor{{local: firstPointer, bytes: vectorBytes}}
	stepLoop(body, vectorBytes/spec.Lane.Bytes(), cursors, func(index int) {
		storeAt(body, firstPointer, index*vectorBytes, func() { body.Op(asmwasm.Get, secondOperand) })
	})
}

// emitRampKernel continues an arithmetic sequence from the first vector already in dst.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitRampKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	unit := vectorBytes / spec.Lane.Bytes()
	add := lanePrefix(spec.Lane) + "Add"
	setFromArgument(body, signature, slotDestinationBase, firstPointer)
	setFromArgument(body, signature, slotDestinationLength, remaining)
	splatScalar(body, signature, spec.Lane, secondOperand)
	body.Block("short", func() {
		body.Op(asmwasm.Get, remaining)
		body.Op(asmwasm.I64Const, core.Immediate(unit))
		body.Op(asmwasm.I64LtU)
		body.BrIf("short")
		loadAt(body, firstPointer, 0)
		body.Op(asmwasm.Set, firstOperand)
		body.Step(firstPointer, vectorBytes)
		body.Step(remaining, -unit)
		cursors := []cursor{{local: firstPointer, bytes: vectorBytes}}
		stepLoop(body, unit, cursors, func(index int) {
			body.Op(asmwasm.Get, firstOperand)
			body.Op(asmwasm.Get, secondOperand)
			body.Op(add)
			body.Op(asmwasm.Set, firstOperand)
			storeAt(body, firstPointer, index*vectorBytes, func() { body.Op(asmwasm.Get, firstOperand) })
		})
	})
}

// emitReduceKernel folds whole steps of a into the partial results held in acc.
//
// Float sums and products keep kernel.ReductionBytes of partial results so every variant
// combines the same elements in the same order.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitReduceKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	lower := lowerBinary(spec.Op, spec.Lane)
	accumulators := []string{laneSums}
	if count := spec.Accumulators(simdvariant.SIMD128); count > 1 {
		accumulators = make([]string, count)
		for index := range accumulators {
			accumulators[index] = "V" + strconv.Itoa(firstPartialVector+index)
		}
	}
	setFromArgument(body, signature, "acc_base", firstPointer)
	setFromArgument(body, signature, slotABase, secondPointer)
	setFromArgument(body, signature, slotALength, remaining)
	for index, accumulator := range accumulators {
		loadAt(body, firstPointer, index*vectorBytes)
		body.Op(asmwasm.Set, accumulator)
	}
	cursors := []cursor{{local: secondPointer, bytes: len(accumulators) * vectorBytes}}
	stepLoop(body, spec.Unit(simdvariant.SIMD128), cursors, func(index int) {
		for part, accumulator := range accumulators {
			loadAt(body, secondPointer, (index*len(accumulators)+part)*vectorBytes)
			body.Op(asmwasm.Set, firstOperand)
			lower(body, local(body, accumulator), local(body, firstOperand))
			body.Op(asmwasm.Set, accumulator)
		}
	})
	for index, accumulator := range accumulators {
		storeAt(body, firstPointer, index*vectorBytes, func() { body.Op(asmwasm.Get, accumulator) })
	}
}

// pushFound tests for a non-zero byte for FirstNonZero or a zero lane for FirstZero.
//
// Takes body (*core.Body) which receives the instructions.
// Takes spec (kernel.Spec) which identifies the kernel.
func pushFound(body *core.Body, spec kernel.Spec) {
	if spec.Shape == kernel.FirstNonZero {
		body.Op(asmwasm.V128AnyTrue)
		return
	}
	body.Op(lanePrefix(spec.Lane) + "AllTrue")
	body.Op(asmwasm.I32Eqz)
}

// emitSearchKernel returns the element index of the first vector holding a wanted lane,
// or the whole-vector element count.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitSearchKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	unit := vectorBytes / spec.Lane.Bytes()
	setFromArgument(body, signature, slotABase, secondPointer)
	setFromArgument(body, signature, slotABase, savedBase)
	setFromArgument(body, signature, slotALength, remaining)
	for _, unroll := range []int{kernelUnroll, 1} {
		label := "search" + strconv.Itoa(unroll)
		body.CountedLoop(label, remaining, unit*unroll, vectorBytes*unroll, []string{secondPointer}, func() {
			for index := range unroll {
				loadAt(body, secondPointer, index*vectorBytes)
				pushFound(body, spec)
				if index > 0 {
					body.Op(asmwasm.I32Or)
				}
			}
			body.BrIf(label)
		})
	}
	body.StoreResult(signature, slotResult, func() {
		body.Op(asmwasm.Get, secondPointer)
		body.Op(asmwasm.Get, savedBase)
		body.Op(asmwasm.I64Sub)
		if shift := spec.Lane.Bytes(); shift > 1 {
			body.Op(asmwasm.I64Const, core.Immediate(log2(shift)))
			body.Op(asmwasm.I64ShrU)
		}
	})
}

// emitCountZeroKernel counts the zero lanes of the whole vectors of a.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes spec (kernel.Spec) which identifies the kernel.
func emitCountZeroKernel(body *core.Body, signature asmgen.Signature, spec kernel.Spec) {
	prefix := lanePrefix(spec.Lane)
	setFromArgument(body, signature, slotABase, secondPointer)
	setFromArgument(body, signature, slotALength, remaining)
	body.Op(asmwasm.I64Const, zeroImmediate)
	body.Op(asmwasm.Set, scalarLocal)
	cursors := []cursor{{local: secondPointer, bytes: vectorBytes}}
	stepLoop(body, vectorBytes/spec.Lane.Bytes(), cursors, func(index int) {
		body.Op(asmwasm.Get, scalarLocal)
		loadAt(body, secondPointer, index*vectorBytes)
		pushConstant(body, 0, 0)
		body.Op(prefix + "Eq")
		body.Op(prefix + "Bitmask")
		body.Op(asmwasm.I32Popcnt)
		body.Op(asmwasm.I64ExtendI32U)
		body.Op(asmwasm.I64Add)
		body.Op(asmwasm.Set, scalarLocal)
	})
	body.StoreResult(signature, slotResult, func() { body.Op(asmwasm.Get, scalarLocal) })
}

// log2 returns the base-two logarithm of a power of two.
//
// Takes value (int) which is a power of two.
//
// Returns int which is its exponent.
func log2(value int) int {
	exponent := 0
	for value > 1 {
		value >>= 1
		exponent++
	}
	return exponent
}
