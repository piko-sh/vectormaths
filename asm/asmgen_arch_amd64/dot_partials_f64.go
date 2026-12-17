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
	"piko.sh/asmgen/asmamd64"

	"piko.sh/vectormaths/asm/simdvariant"
)

const (
	// dotPartialsCount is the number of partial results SumF64 keeps, which is also the
	// number of elements one iteration of the ordered product kernels consumes.
	dotPartialsCount = 16

	// dotPartialsBytes is the size in bytes of the 16 float64 partial results.
	dotPartialsBytes = dotPartialsCount * 8
)

// EmitDotPartialsF64 implements VectormathsArchitecturePort.
//
// Each product is rounded by its own multiply before the add, so no fused multiply-add is
// used. Every partial result is the first source of its add and a is the first source of
// its multiply, as in mulF64 and addPartialsF64.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes variant (simdvariant.Variant) which must be SSE or AVX2. Any other variant
// records simdvariant.ErrUnknownVariant.
func (*VectormathsAMD64Arch) EmitDotPartialsF64(e *asmgen.Emitter, variant simdvariant.Variant) {
	switch variant {
	case simdvariant.SSE:
		emitDotPartialsF64(e, dotPartialsSSE)
	case simdvariant.AVX2:
		emitDotPartialsF64(e, dotPartialsAVX2)
	default:
		simdvariant.Unsupported(e, "EmitDotPartialsF64", variant)
	}
}

// dotPartialsVariant names the instructions and registers of one ordered product kernel.
type dotPartialsVariant struct {
	// load is the unaligned vector load and store.
	load string

	// multiply is the packed double multiply.
	multiply string

	// add is the packed double add.
	add string

	// accumulators hold the partial results, in order.
	accumulators []string

	// scratch holds the products and factors of one iteration.
	scratch []string

	// vex is true for the three-operand AVX forms, which also need VZEROUPPER.
	vex bool
}

var (
	// dotPartialsSSE keeps the 16 partial results in eight XMM registers of two lanes.
	dotPartialsSSE = dotPartialsVariant{
		load:         asmamd64.OperationMoveUnalignedPackedDoubles,
		multiply:     asmamd64.OperationMultiplyPackedDoubles,
		add:          asmamd64.OperationAddPackedDoubles,
		accumulators: []string{"X8", "X9", "X10", "X11", "X12", "X13", "X14", "X15"},
		scratch:      []string{"X0", "X1", "X2", "X3", "X4", "X5", "X6", "X7"},
		vex:          false,
	}

	// dotPartialsAVX2 keeps the 16 partial results in four YMM registers of four lanes.
	dotPartialsAVX2 = dotPartialsVariant{
		load:         asmamd64.OperationVexMoveUnalignedPackedDoubles,
		multiply:     asmamd64.OperationVexMultiplyPackedDoubles,
		add:          asmamd64.OperationVexAddPackedDoubles,
		accumulators: []string{"Y4", "Y5", "Y6", "Y7"},
		scratch:      []string{"Y0", "Y1", "Y2", "Y3"},
		vex:          true,
	}
)

// emitDotPartialsF64 emits func(partials, a, b []float64), which folds a[i]*b[i] into
// partials[i%16] for len(a) rounded down to a multiple of 16.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly.
// Takes variant (dotPartialsVariant) which selects the instructions.
func emitDotPartialsF64(e *asmgen.Emitter, variant dotPartialsVariant) {
	width := dotPartialsBytes / len(variant.accumulators)
	inst(e, asmamd64.OperationMove64Bits, "partials_base+0(FP), DI")
	inst(e, asmamd64.OperationMove64Bits, "a_base+24(FP), SI")
	inst(e, asmamd64.OperationMove64Bits, "a_len+32(FP), CX")
	inst(e, asmamd64.OperationMove64Bits, "b_base+48(FP), DX")
	for index, accumulator := range variant.accumulators {
		inst(e, variant.load, memory(index*width, "DI")+", "+accumulator)
	}
	e.Label("loop")
	inst(e, asmamd64.OperationCompare64Bits, "CX, $"+strconv.Itoa(dotPartialsCount))
	inst(e, asmamd64.OperationJumpIfBelow, "done")
	if variant.vex {
		emitDotPartialsVexBody(e, variant, width)
	} else {
		emitDotPartialsLegacyBody(e, variant, width)
	}
	inst(e, asmamd64.OperationAdd64Bits, "$"+strconv.Itoa(dotPartialsBytes)+", SI")
	inst(e, asmamd64.OperationAdd64Bits, "$"+strconv.Itoa(dotPartialsBytes)+", DX")
	inst(e, asmamd64.OperationSubtract64Bits, "$"+strconv.Itoa(dotPartialsCount)+", CX")
	inst(e, asmamd64.OperationJump, "loop")
	e.Label("done")
	for index, accumulator := range variant.accumulators {
		inst(e, variant.load, accumulator+", "+memory(index*width, "DI"))
	}
	if variant.vex {
		inst(e, asmamd64.OperationVexZeroUpper, "")
	}
	inst(e, asmamd64.OperationReturn, "")
}

// emitDotPartialsVexBody emits one iteration of the AVX kernel: four loads of a, four
// multiplies by b from memory, then four adds.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly.
// Takes variant (dotPartialsVariant) which selects the registers.
// Takes width (int) which is the size in bytes of one register.
func emitDotPartialsVexBody(e *asmgen.Emitter, variant dotPartialsVariant, width int) {
	for index, product := range variant.scratch {
		inst(e, variant.load, memory(index*width, "SI")+", "+product)
	}
	for index, product := range variant.scratch {
		inst(e, variant.multiply, memory(index*width, "DX")+", "+product+", "+product)
	}
	for index, product := range variant.scratch {
		accumulator := variant.accumulators[index]
		inst(e, variant.add, product+", "+accumulator+", "+accumulator)
	}
}

// emitDotPartialsLegacyBody emits one iteration of the SSE kernel. The two-operand MULPD
// needs aligned memory, so b is loaded into a register first; the eight slots take turns
// over four pairs of scratch registers.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly.
// Takes variant (dotPartialsVariant) which selects the registers.
// Takes width (int) which is the size in bytes of one register.
func emitDotPartialsLegacyBody(e *asmgen.Emitter, variant dotPartialsVariant, width int) {
	for index, accumulator := range variant.accumulators {
		pair := (2 * index) % len(variant.scratch)
		product, factor := variant.scratch[pair], variant.scratch[pair+1]
		inst(e, variant.load, memory(index*width, "SI")+", "+product)
		inst(e, variant.load, memory(index*width, "DX")+", "+factor)
		inst(e, variant.multiply, factor+", "+product)
		inst(e, variant.add, product+", "+accumulator)
	}
}
