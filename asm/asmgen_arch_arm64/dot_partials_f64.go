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
	"strings"

	"piko.sh/asmgen"
	"piko.sh/asmgen/asmarm64"

	"piko.sh/vectormaths/asm/simdvariant"
)

const (
	// dotPartialsCount is the number of partial results SumF64 keeps, which is also the
	// number of elements one iteration of the ordered product kernel consumes.
	dotPartialsCount = 16

	// dotPartialsGroupBytes is the size in bytes of four vector registers.
	dotPartialsGroupBytes = 64
)

var (
	// dotPartialsAccumulators holds the 16 partial results, two lanes each, in order.
	dotPartialsAccumulators = []int{16, 17, 18, 19, 20, 21, 22, 23}

	// dotPartialsFirst holds eight vectors of a.
	dotPartialsFirst = []int{0, 1, 2, 3, 4, 5, 6, 7}

	// dotPartialsSecond holds eight vectors of b.
	dotPartialsSecond = []int{24, 25, 26, 27, 28, 29, 30, 31}
)

// EmitDotPartialsF64 emits func(partials, a, b []float64), which folds a[i]*b[i] into
// partials[i%16] for len(a) rounded down to a multiple of 16.
//
// Each product is rounded by its own VFMUL before the VFADD, so no fused multiply-add is
// used. Every partial result is the first source of its add and a is the first source of
// its multiply, as in mulF64 and addPartialsF64.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes variant (simdvariant.Variant) which must be NEON. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsARM64Arch) EmitDotPartialsF64(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.NEON {
		simdvariant.Unsupported(e, "EmitDotPartialsF64", variant)
		return
	}
	inst5(e, asmarm64.OperationMove64Bits, "partials_base+0(FP), R0")
	inst5(e, asmarm64.OperationMove64Bits, "a_base+24(FP), R1")
	inst5(e, asmarm64.OperationMove64Bits, "a_len+32(FP), R3")
	inst5(e, asmarm64.OperationMove64Bits, "b_base+48(FP), R2")
	inst5(e, asmarm64.OperationMove64Bits, "R0, R4")
	emitDotPartialsGroups(e, "VLD1.P", "R4", dotPartialsAccumulators, true)
	e.Label("loop")
	inst5(e, asmarm64.OperationCompare, "$"+strconv.Itoa(dotPartialsCount)+", R3")
	inst5(e, asmarm64.OperationBranchIfLower, "done")
	emitDotPartialsGroups(e, "VLD1.P", "R1", dotPartialsFirst, true)
	emitDotPartialsGroups(e, "VLD1.P", "R2", dotPartialsSecond, true)
	for index, first := range dotPartialsFirst {
		product := doubles(first)
		inst5(e, asmarm64.OperationVectorFloatMultiply, doubles(dotPartialsSecond[index])+", "+product+", "+product)
	}
	for index, first := range dotPartialsFirst {
		accumulator := doubles(dotPartialsAccumulators[index])
		inst5(e, asmarm64.OperationVectorFloatAdd, doubles(first)+", "+accumulator+", "+accumulator)
	}
	inst5(e, asmarm64.OperationSubtract, "$"+strconv.Itoa(dotPartialsCount)+", R3")
	inst5(e, asmarm64.OperationBranch, "loop")
	e.Label("done")
	inst5(e, asmarm64.OperationMove64Bits, "R0, R4")
	emitDotPartialsGroups(e, "VST1.P", "R4", dotPartialsAccumulators, false)
	inst5(e, asmarm64.OperationReturn, "")
}

// emitDotPartialsGroups loads or stores eight consecutive vector registers as two groups
// of four, advancing the pointer past them.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes mnemonic (string) which is VLD1.P or VST1.P.
// Takes pointer (string) which is the address register.
// Takes registers ([]int) which are the eight register numbers, in memory order.
// Takes load (bool) which puts the address first, as loads take it.
func emitDotPartialsGroups(e *asmgen.Emitter, mnemonic string, pointer string, registers []int, load bool) {
	for start := 0; start < len(registers); start += 4 {
		names := make([]string, 0, 4)
		for _, register := range registers[start : start+4] {
			names = append(names, doubles(register))
		}
		list := "[" + strings.Join(names, ", ") + "]"
		address := strconv.Itoa(dotPartialsGroupBytes) + "(" + pointer + ")"
		if load {
			inst5(e, mnemonic, address+", "+list)
			continue
		}
		inst5(e, mnemonic, list+", "+address)
	}
}

// doubles names a vector register viewed as two float64 lanes.
//
// Takes register (int) which is the register number.
//
// Returns string which is the operand, such as V3.D2.
func doubles(register int) string {
	return "V" + strconv.Itoa(register) + ".D2"
}
