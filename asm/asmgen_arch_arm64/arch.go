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
	"errors"
	"fmt"
	"strconv"
	"strings"

	"piko.sh/asmgen"
	"piko.sh/asmgen/asmarm64"
	core "piko.sh/asmgen/asmgen_arch_arm64"

	"piko.sh/vectormaths/asm/simdvariant"
	"piko.sh/vectormaths/asm/unrolled"
)

const (
	// maxVectorRegister is the highest NEON V register index.
	maxVectorRegister = 31

	// defaultColumnWidth is the standard mnemonic column width for ARM64 Plan 9 assembly.
	defaultColumnWidth = 5

	// smallestNormalF32Bits is the bit pattern of the smallest positive normal float32.
	smallestNormalF32Bits = "$0x00800000"

	// normalF32RangeWidth is the number of bit patterns from the smallest positive normal
	// float32 to the largest finite one, inclusive.
	normalF32RangeWidth = "$0x7F000000"
)

var (
	// ErrInvalidRegister is recorded when a generator helper is given a name that is not a
	// NEON V register, or a slot with no working register.
	ErrInvalidRegister = errors.New("vectormaths arm64: invalid NEON register")
)

// VectormathsARM64Arch extends the core ARM64Arch with SIMD vectormaths operations for
// dot product and euclidean distance.
type VectormathsARM64Arch struct {
	core.ARM64Arch
}

// New creates a new vectormaths-specific ARM64 architecture adapter.
//
// Returns *VectormathsARM64Arch ready for use.
func New() *VectormathsARM64Arch {
	return &VectormathsARM64Arch{ARM64Arch: core.ARM64Arch{}}
}

// EmitAdd emits the float64 pointwise add function body for the given variant.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes variant (simdvariant.Variant) which must be NEON. Any other variant records
// simdvariant.ErrUnknownVariant.
func (v *VectormathsARM64Arch) EmitAdd(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.NEON {
		simdvariant.Unsupported(e, "EmitAdd", variant)
		return
	}
	v.emitAddF64NEON(e)
}

// EmitDotF64 emits the NEON float64 dot product function body.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes variant (simdvariant.Variant) which must be NEON. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsARM64Arch) EmitDotF64(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.NEON {
		simdvariant.Unsupported(e, "EmitDotF64", variant)
		return
	}
	accumulators := []string{"V0", "V4", "V5", "V6", "V7", "V8", "V9", "V10"}
	unrolled.EmitUnrolledReduction(e, unrolled.UnrolledReductionSpec{
		LabelPrefix:        "dotf64",
		NarrowerTailLabel:  "_tail2",
		Accumulators:       accumulators,
		LanesPerAcc:        2,
		BytesPerElement:    8,
		BlanksBetweenSlots: true,
		EmitPrologue: func(e *asmgen.Emitter, unrollWidth int, narrowerTailFullLabel string) {
			dotF64NEONPrologue(e, accumulators, unrollWidth, narrowerTailFullLabel)
		},
		EmitOneAccumBody: dotF64NEONAccumBody,
		EmitLoopFooter:   dotF64NEONLoopFooter,
		EmitFold:         dotF64NEONFold,
		EmitNarrowerLoop: dotF64NEONNarrowerLoop,
		EmitScalarTail:   dotF64NEONScalarTail,
		EmitReduceAndReturn: func(e *asmgen.Emitter) {
			dotF64NEONReduceAndReturn(e)
		},
	})
}

// EmitScaleF64 emits the NEON in-place float64 vector-by-scalar multiply function body.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes variant (simdvariant.Variant) which must be NEON. Any other variant records
// simdvariant.ErrUnknownVariant.
func (*VectormathsARM64Arch) EmitScaleF64(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.NEON {
		simdvariant.Unsupported(e, "EmitScaleF64", variant)
		return
	}
	unrolled.EmitUnrolledPointwise(e, unrolled.UnrolledPointwiseSpec{
		LabelPrefix:            "scalef64neon",
		FirstNarrowerTailLabel: "_tail2",
		UnrollFactor:           4,
		LanesPerSlot:           2,
		BytesPerElement:        8,
		BlanksBetweenSlots:     true,
		EmitPrologue:           scaleF64NEONPrologue,
		EmitOneSlotBody:        scaleF64NEONSlotBody,
		EmitLoopFooter:         scaleF64NEONLoopFooter,
		NarrowerTails:          []func(e *asmgen.Emitter){scaleF64NEONNarrowerTail2},
		EmitScalarTail:         scaleF64NEONScalarTail,
		EmitReturn:             scaleF64NEONReturn,
	})
}

// EmitDotProduct emits the NEON dot product function body. 8-way unrolled across
// V0/V4-V10 to break the VFMLA dependency chain.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes variant (simdvariant.Variant) which must be NEON. Any other variant records
// simdvariant.ErrUnknownVariant.
func (v *VectormathsARM64Arch) EmitDotProduct(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.NEON {
		simdvariant.Unsupported(e, "EmitDotProduct", variant)
		return
	}
	accumulators := []string{"V0", "V4", "V5", "V6", "V7", "V8", "V9", "V10"}
	unrolled.EmitUnrolledReduction(e, unrolled.UnrolledReductionSpec{
		LabelPrefix:        "dot",
		NarrowerTailLabel:  "_tail4",
		Accumulators:       accumulators,
		LanesPerAcc:        4,
		BytesPerElement:    4,
		BlanksBetweenSlots: true,
		EmitPrologue: func(e *asmgen.Emitter, unrollWidth int, narrowerTailFullLabel string) {
			dotF32NEONPrologue(e, accumulators, unrollWidth, narrowerTailFullLabel)
		},
		EmitOneAccumBody: dotF32NEONAccumBody,
		EmitLoopFooter: func(e *asmgen.Emitter, byteStride int) {
			dotF32NEONLoopFooter(e, byteStride, "dot")
		},
		EmitFold:         foldF32NEON,
		EmitNarrowerLoop: dotF32NEONNarrowerLoop,
		EmitScalarTail:   dotF32NEONScalarTail,
		EmitReduceAndReturn: func(e *asmgen.Emitter) {
			v.dotF32NEONReduceAndReturn(e)
		},
	})
}

// EmitNormalise emits the NEON in-place L2 normalisation function body.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes variant (simdvariant.Variant) which must be NEON. Any other variant records
// simdvariant.ErrUnknownVariant.
func (v *VectormathsARM64Arch) EmitNormalise(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.NEON {
		simdvariant.Unsupported(e, "EmitNormalise", variant)
		return
	}

	v.emitNormaliseSumOfSquares(e)
	v.emitNormaliseZeroCheckAndReciprocalSqrt(e)
	v.emitNormaliseWriteBack(e)
}

// EmitEuclideanDistanceSquared emits the NEON squared Euclidean distance function body.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes variant (simdvariant.Variant) which must be NEON. Any other variant records
// simdvariant.ErrUnknownVariant.
func (v *VectormathsARM64Arch) EmitEuclideanDistanceSquared(e *asmgen.Emitter, variant simdvariant.Variant) {
	if variant != simdvariant.NEON {
		simdvariant.Unsupported(e, "EmitEuclideanDistanceSquared", variant)
		return
	}
	accumulators := []string{"V0", "V4", "V5", "V6", "V7", "V8", "V9", "V10"}
	unrolled.EmitUnrolledReduction(e, unrolled.UnrolledReductionSpec{
		LabelPrefix:        "euclid",
		NarrowerTailLabel:  "_tail4",
		Accumulators:       accumulators,
		LanesPerAcc:        4,
		BytesPerElement:    4,
		BlanksBetweenSlots: true,
		EmitPrologue: func(e *asmgen.Emitter, unrollWidth int, narrowerTailFullLabel string) {
			dotF32NEONPrologue(e, accumulators, unrollWidth, narrowerTailFullLabel)
		},
		EmitOneAccumBody: func(e *asmgen.Emitter, accumulator string, _ int, slotIndex int) {
			euclidF32NEONAccumBody(e, accumulator, slotIndex)
		},
		EmitLoopFooter: func(e *asmgen.Emitter, byteStride int) {
			dotF32NEONLoopFooter(e, byteStride, "euclid")
		},
		EmitFold:         foldF32NEON,
		EmitNarrowerLoop: euclidF32NEONNarrowerLoop,
		EmitScalarTail:   euclidF32NEONScalarTail,
		EmitReduceAndReturn: func(e *asmgen.Emitter) {
			v.euclidF32NEONReduceAndReturn(e)
		},
	})
}

// emitAddF64NEON emits the complete NEON pointwise add.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func (*VectormathsARM64Arch) emitAddF64NEON(e *asmgen.Emitter) {
	unrolled.EmitUnrolledPointwise(e, unrolled.UnrolledPointwiseSpec{
		LabelPrefix:            "addf64neon",
		FirstNarrowerTailLabel: "_tail2",
		UnrollFactor:           1,
		LanesPerSlot:           8,
		BytesPerElement:        8,
		BlanksBetweenSlots:     false,
		EmitPrologue:           addF64NEONPrologue,
		EmitOneSlotBody:        addF64NEONSlotBody,
		EmitLoopFooter:         addF64NEONLoopFooter,
		NarrowerTails: []func(e *asmgen.Emitter){
			addF64NEONNarrowerTail2,
		},
		EmitScalarTail: addF64NEONScalarTail,
		EmitReturn:     addF64NEONReturn,
	})
}

// dotF32NEONReduceAndReturn emits the horizontal reduce and return for the NEON float32
// dot product kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func (v *VectormathsARM64Arch) dotF32NEONReduceAndReturn(e *asmgen.Emitter) {
	e.Label("dot_reduce")
	v.emitNEONHorizontalReduce(e)
	e.Blank()
	inst5(e, asmarm64.OperationFloatAddScalarSingle, "F3, F0, F0")
	e.Blank()
	inst5(e, asmarm64.OperationFloatMove32Bits, "F0, ret+48(FP)")
	e.Instruction(asmarm64.OperationReturn)
}

// euclidF32NEONReduceAndReturn emits the horizontal reduce and return for the NEON
// float32 squared Euclidean distance kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func (v *VectormathsARM64Arch) euclidF32NEONReduceAndReturn(e *asmgen.Emitter) {
	e.Label("euclid_reduce")
	v.emitNEONHorizontalReduce(e)
	e.Blank()
	inst5(e, asmarm64.OperationFloatAddScalarSingle, "F3, F0, F0")
	e.Blank()
	inst5(e, asmarm64.OperationFloatMove32Bits, "F0, ret+48(FP)")
	e.Instruction(asmarm64.OperationReturn)
}

// emitNEONHorizontalReduce sums the four float32 lanes of V0.S4 into F0.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func (*VectormathsARM64Arch) emitNEONHorizontalReduce(e *asmgen.Emitter) {
	inst5(e, asmarm64.OperationVectorFloatAddPairwise, "V0.S4, V0.S4, V0.S4")
	inst5(e, asmarm64.OperationVectorFloatAddPairwise, "V0.S4, V0.S4, V0.S4")
}

// emitNormaliseSumOfSquares emits the NEON sum-of-squares step.
//
// The vector comes from the ABI0 arguments. R0, R2, V0, V1 and V3/F3 are scratch
// registers. The sum is left in F0.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func (v *VectormathsARM64Arch) emitNormaliseSumOfSquares(e *asmgen.Emitter) {
	inst5(e, asmarm64.OperationMove64Bits, "v_base+0(FP), R0")
	inst5(e, asmarm64.OperationMove64Bits, "v_len+8(FP), R2")
	e.Blank()
	inst5(e, asmarm64.OperationVectorExclusiveOr, "V0.B16, V0.B16, V0.B16")
	inst5(e, asmarm64.OperationVectorExclusiveOr, "V3.B16, V3.B16, V3.B16")
	e.Blank()
	inst5(e, asmarm64.OperationCompare, "$4, R2")
	inst5(e, asmarm64.OperationBranchIfLessSigned, "norm_tail")
	e.Blank()
	e.Label("norm_loop4")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R0), [V1.S4]")
	inst5(e, asmarm64.OperationVectorFusedMultiplyAdd, "V1.S4, V1.S4, V0.S4")
	inst5(e, asmarm64.OperationAdd, "$16, R0")
	inst5(e, asmarm64.OperationSubtract, "$4, R2")
	inst5(e, asmarm64.OperationCompare, "$4, R2")
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, "norm_loop4")
	e.Blank()
	e.Label("norm_tail")
	inst5(e, asmarm64.OperationCompareAndBranchIfZero, "R2, norm_reduce")
	e.Blank()
	e.Label("norm_tail_loop")
	inst5(e, asmarm64.OperationFloatMove32Bits, "(R0), F1")
	inst5(e, asmarm64.OperationFloatMultiplyAddScalarSingle, "F1, F3, F1, F3")
	inst5(e, asmarm64.OperationAdd, "$4, R0")
	inst5(e, asmarm64.OperationSubtract, "$1, R2")
	inst5(e, asmarm64.OperationCompareAndBranchIfNotZero, "R2, norm_tail_loop")
	e.Blank()

	e.Label("norm_reduce")
	v.emitNEONHorizontalReduce(e)
	e.Blank()
	inst5(e, asmarm64.OperationFloatAddScalarSingle, "F3, F0, F0")
	e.Blank()
}

// emitNormaliseZeroCheckAndReciprocalSqrt emits the range check and reciprocal norm.
//
// The sum of squares in F0 is stored as the result. A zero, subnormal, infinite or NaN
// sum jumps to norm_done and leaves the vector unchanged. Otherwise the reciprocal norm
// is broadcast in V1.S4.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func (*VectormathsARM64Arch) emitNormaliseZeroCheckAndReciprocalSqrt(e *asmgen.Emitter) {
	inst5(e, asmarm64.OperationFloatMove32Bits, "F0, ret+24(FP)")
	inst5(e, asmarm64.OperationFloatMove32Bits, "F0, R3")
	inst5(e, asmarm64.OperationSubtract, smallestNormalF32Bits+", R3, R3")
	inst5(e, asmarm64.OperationCompare, normalF32RangeWidth+", R3")
	inst5(e, asmarm64.OperationBranchIfHigherOrSame, "norm_done")
	inst5(e, asmarm64.OperationFloatSquareRootScalarSingle, "F0, F0")
	inst5(e, asmarm64.OperationFloatMove32Bits, "$1.0, F1")
	inst5(e, asmarm64.OperationFloatDivideScalarSingle, "F0, F1, F1")
	inst5(e, asmarm64.OperationVectorDuplicate, "V1.S[0], V1.S4")
	e.Blank()
}

// emitNormaliseWriteBack scales the vector in place by the reciprocal norm in V1.S4.
//
// The vector base and length come from the ABI0 arguments. R0, R2 and V2/F2 are scratch
// registers.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func (*VectormathsARM64Arch) emitNormaliseWriteBack(e *asmgen.Emitter) {
	inst5(e, asmarm64.OperationMove64Bits, "v_base+0(FP), R0")
	inst5(e, asmarm64.OperationMove64Bits, "v_len+8(FP), R2")
	inst5(e, asmarm64.OperationCompare, "$4, R2")
	inst5(e, asmarm64.OperationBranchIfLessSigned, "norm_write_tail")
	e.Blank()
	e.Label("norm_write_loop4")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R0), [V2.S4]")
	inst5(e, asmarm64.OperationVectorFloatMultiply, "V1.S4, V2.S4, V2.S4")
	inst5(e, asmarm64.OperationVectorStoreSingle, "[V2.S4], (R0)")
	inst5(e, asmarm64.OperationAdd, "$16, R0")
	inst5(e, asmarm64.OperationSubtract, "$4, R2")
	inst5(e, asmarm64.OperationCompare, "$4, R2")
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, "norm_write_loop4")
	e.Blank()
	e.Label("norm_write_tail")
	inst5(e, asmarm64.OperationCompareAndBranchIfZero, "R2, norm_done")
	e.Blank()
	e.Label("norm_write_tail_loop")
	inst5(e, asmarm64.OperationFloatMove32Bits, "(R0), F2")
	inst5(e, asmarm64.OperationFloatMultiplyScalarSingle, "F1, F2, F2")
	inst5(e, asmarm64.OperationFloatMove32Bits, "F2, (R0)")
	inst5(e, asmarm64.OperationAdd, "$4, R0")
	inst5(e, asmarm64.OperationSubtract, "$1, R2")
	inst5(e, asmarm64.OperationCompareAndBranchIfNotZero, "R2, norm_write_tail_loop")
	e.Blank()
	e.Label("norm_done")
	e.Instruction(asmarm64.OperationReturn)
}

// inst emits a tab-indented instruction with mnemonic padded to the given column width.
//
// Takes e (*asmgen.Emitter) which receives the formatted instruction line.
// Takes mnemonic (string) which is the assembly mnemonic to emit.
// Takes operands (string) which is the operand string to append after padding.
// Takes pad (int) which is the target column width for mnemonic alignment.
func inst(e *asmgen.Emitter, mnemonic, operands string, pad int) {
	e.Columned(pad, mnemonic, operands)
}

// inst5 emits with 5-column padding (the default for arm64).
//
// Takes e (*asmgen.Emitter) which receives the formatted instruction line.
// Takes mnemonic (string) which is the assembly mnemonic to emit.
// Takes operands (string) which is the operand string to append after padding.
func inst5(e *asmgen.Emitter, mnemonic, operands string) {
	inst(e, mnemonic, operands, defaultColumnWidth)
}

// addF64NEONPrologue emits the prologue for the NEON float64 pointwise add kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes unrollWidth (int) which is the per-iteration lane count guarding loop entry.
// Takes firstTail (string) which is the branch target for short inputs.
func addF64NEONPrologue(e *asmgen.Emitter, unrollWidth int, firstTail string) {
	inst5(e, asmarm64.OperationMove64Bits, "dst_base+0(FP), R0")
	inst5(e, asmarm64.OperationMove64Bits, "dst_len+8(FP), R3")
	inst5(e, asmarm64.OperationMove64Bits, "a_base+24(FP), R1")
	inst5(e, asmarm64.OperationMove64Bits, "b_base+48(FP), R2")
	e.Blank()
	inst5(e, asmarm64.OperationCompare, fmt.Sprintf("$%d, R3", unrollWidth))
	inst5(e, asmarm64.OperationBranchIfLessSigned, firstTail)
}

// addF64NEONSlotBody emits one slot of the NEON float64 pointwise add body.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func addF64NEONSlotBody(e *asmgen.Emitter, _ int) {
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R1), [V0.D2, V1.D2, V2.D2, V3.D2]")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R2), [V4.D2, V5.D2, V6.D2, V7.D2]")
	for i := range uint8(4) {
		inst5(e, asmarm64.OperationVectorFloatAdd, neonThreeSame("D2", i, i, i+4))
	}
	inst5(e, asmarm64.OperationVectorStoreSingle, "[V0.D2, V1.D2, V2.D2, V3.D2], (R0)")
}

// addF64NEONLoopFooter emits the main-loop footer for the NEON float64 pointwise add
// kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes byteStride (int) which is the per-iteration byte stride used to advance pointers.
func addF64NEONLoopFooter(e *asmgen.Emitter, byteStride int) {
	unrollWidth := byteStride / 8
	inst5(e, asmarm64.OperationAdd, fmt.Sprintf("$%d, R1", byteStride))
	inst5(e, asmarm64.OperationAdd, fmt.Sprintf("$%d, R2", byteStride))
	inst5(e, asmarm64.OperationAdd, fmt.Sprintf("$%d, R0", byteStride))
	inst5(e, asmarm64.OperationSubtract, fmt.Sprintf("$%d, R3", unrollWidth))
	inst5(e, asmarm64.OperationCompare, fmt.Sprintf("$%d, R3", unrollWidth))
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, fmt.Sprintf("addf64neon_loop%d", unrollWidth))
}

// addF64NEONNarrowerTail2 emits the 2-wide narrower tail loop for the NEON float64
// pointwise add kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func addF64NEONNarrowerTail2(e *asmgen.Emitter) {
	e.Label("addf64neon_tail2")
	inst5(e, asmarm64.OperationCompare, "$2, R3")
	inst5(e, asmarm64.OperationBranchIfLessSigned, "addf64neon_tail")
	e.Blank()
	e.Label("addf64neon_loop2")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R1), [V0.D2]")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R2), [V1.D2]")
	inst5(e, asmarm64.OperationVectorFloatAdd, neonThreeSame("D2", 0, 0, 1))
	inst5(e, asmarm64.OperationVectorStoreSingle, "[V0.D2], (R0)")
	inst5(e, asmarm64.OperationAdd, "$16, R1")
	inst5(e, asmarm64.OperationAdd, "$16, R2")
	inst5(e, asmarm64.OperationAdd, "$16, R0")
	inst5(e, asmarm64.OperationSubtract, "$2, R3")
	inst5(e, asmarm64.OperationCompare, "$2, R3")
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, "addf64neon_loop2")
	e.Blank()
}

// addF64NEONScalarTail emits the scalar drain loop for the NEON float64 pointwise add
// kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func addF64NEONScalarTail(e *asmgen.Emitter) {
	e.Label("addf64neon_tail")
	inst5(e, asmarm64.OperationCompareAndBranchIfZero, "R3, addf64neon_done")
	e.Blank()
	e.Label("addf64neon_tail_loop")
	inst5(e, asmarm64.OperationFloatMove64Bits, "(R1), F0")
	inst5(e, asmarm64.OperationFloatMove64Bits, "(R2), F1")
	inst5(e, asmarm64.OperationFloatAddScalarDouble, "F1, F0, F0")
	inst5(e, asmarm64.OperationFloatMove64Bits, "F0, (R0)")
	inst5(e, asmarm64.OperationAdd, "$8, R1")
	inst5(e, asmarm64.OperationAdd, "$8, R2")
	inst5(e, asmarm64.OperationAdd, "$8, R0")
	inst5(e, asmarm64.OperationSubtract, "$1, R3")
	inst5(e, asmarm64.OperationCompareAndBranchIfNotZero, "R3, addf64neon_tail_loop")
	e.Blank()
}

// addF64NEONReturn emits the return label and RET for the NEON float64 pointwise add
// kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func addF64NEONReturn(e *asmgen.Emitter) {
	e.Label("addf64neon_done")
	e.Instruction(asmarm64.OperationReturn)
}

// dotF32NEONPrologue emits the prologue used by both the dot product and the squared
// Euclidean distance NEON kernels.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes accumulators ([]string) which lists the NEON accumulator registers to zero.
// Takes unrollWidth (int) which is the per-iteration lane count guarding loop entry.
// Takes narrowerTailFullLabel (string) which is the branch target for short inputs.
func dotF32NEONPrologue(e *asmgen.Emitter, accumulators []string, unrollWidth int, narrowerTailFullLabel string) {
	inst5(e, asmarm64.OperationMove64Bits, "a_base+0(FP), R0")
	inst5(e, asmarm64.OperationMove64Bits, "a_len+8(FP), R2")
	inst5(e, asmarm64.OperationMove64Bits, "b_base+24(FP), R1")
	e.Blank()
	for _, accumulator := range accumulators {
		inst5(e, asmarm64.OperationVectorExclusiveOr, fmt.Sprintf("%s.B16, %s.B16, %s.B16", accumulator, accumulator, accumulator))
	}
	inst5(e, asmarm64.OperationVectorExclusiveOr, "V3.B16, V3.B16, V3.B16")
	e.Blank()
	inst5(e, asmarm64.OperationCompare, fmt.Sprintf("$%d, R2", unrollWidth))
	inst5(e, asmarm64.OperationBranchIfLessSigned, narrowerTailFullLabel)
}

// dotF32NEONAccumBody emits one slot of the NEON float32 dot product body.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes accumulator (string) which is the NEON accumulator register receiving this slot's
// FMLA.
// Takes slotIndex (int) which gates an inline pointer-advance for slots after the first.
func dotF32NEONAccumBody(e *asmgen.Emitter, accumulator string, _ int, slotIndex int) {
	if slotIndex > 0 {
		inst5(e, asmarm64.OperationAdd, "$16, R0")
		inst5(e, asmarm64.OperationAdd, "$16, R1")
	}
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R0), [V1.S4]")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R1), [V2.S4]")
	inst5(e, asmarm64.OperationVectorFusedMultiplyAdd, fmt.Sprintf("V1.S4, V2.S4, %s.S4", accumulator))
}

// dotF32NEONLoopFooter emits the main-loop footer shared by the dot product and squared
// Euclidean distance NEON kernels. labelPrefix selects which kernel-specific loop label
// to branch to.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes byteStride (int) which is the per-iteration byte stride.
// Takes labelPrefix (string) which selects the kernel loop label to branch back to.
func dotF32NEONLoopFooter(e *asmgen.Emitter, byteStride int, labelPrefix string) {
	unrollWidth := byteStride / 4
	inst5(e, asmarm64.OperationAdd, "$16, R0")
	inst5(e, asmarm64.OperationAdd, "$16, R1")
	inst5(e, asmarm64.OperationSubtract, fmt.Sprintf("$%d, R2", unrollWidth))
	inst5(e, asmarm64.OperationCompare, fmt.Sprintf("$%d, R2", unrollWidth))
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, fmt.Sprintf("%s_loop%d", labelPrefix, unrollWidth))
}

// foldF32NEON folds the float32 accumulators into accumulators[0] with FADD.4S.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes accumulators ([]string) which is the accumulator list. The remaining accumulators
// are folded into accumulators[0].
func foldF32NEON(e *asmgen.Emitter, accumulators []string) {
	for _, accumulator := range accumulators[1:] {
		source, ok := vectorRegisterIndex(e, accumulator)
		if !ok {
			continue
		}
		inst5(e, asmarm64.OperationVectorFloatAdd, neonThreeSame("S4", 0, 0, source))
	}
}

// dotF32NEONNarrowerLoop emits the 4-wide narrower tail loop for the NEON float32 dot
// product kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func dotF32NEONNarrowerLoop(e *asmgen.Emitter) {
	e.Label("dot_tail4")
	inst5(e, asmarm64.OperationCompare, "$4, R2")
	inst5(e, asmarm64.OperationBranchIfLessSigned, "dot_tail")
	e.Blank()
	e.Label("dot_loop4")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R0), [V1.S4]")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R1), [V2.S4]")
	inst5(e, asmarm64.OperationVectorFusedMultiplyAdd, "V1.S4, V2.S4, V0.S4")
	inst5(e, asmarm64.OperationAdd, "$16, R0")
	inst5(e, asmarm64.OperationAdd, "$16, R1")
	inst5(e, asmarm64.OperationSubtract, "$4, R2")
	inst5(e, asmarm64.OperationCompare, "$4, R2")
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, "dot_loop4")
	e.Blank()
}

// dotF32NEONScalarTail emits the scalar drain loop for the NEON float32 dot product
// kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func dotF32NEONScalarTail(e *asmgen.Emitter) {
	e.Label("dot_tail")
	inst5(e, asmarm64.OperationCompareAndBranchIfZero, "R2, dot_reduce")
	e.Blank()
	e.Label("dot_tail_loop")
	inst(e, asmarm64.OperationFloatMove32Bits, "(R0), F1", 6)
	inst(e, asmarm64.OperationFloatMove32Bits, "(R1), F2", 6)
	inst(e, asmarm64.OperationFloatMultiplyAddScalarSingle, "F1, F3, F2, F3", 6)
	inst(e, asmarm64.OperationAdd, "$4, R0", 6)
	inst(e, asmarm64.OperationAdd, "$4, R1", 6)
	inst(e, asmarm64.OperationSubtract, "$1, R2", 6)
	inst(e, asmarm64.OperationCompareAndBranchIfNotZero, "R2, dot_tail_loop", 6)
	e.Blank()
}

// euclidF32NEONAccumBody emits one slot of the NEON float32 squared Euclidean distance
// main loop body.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes accumulator (string) which is the NEON accumulator register receiving this slot's
// FMLA.
// Takes slotIndex (int) which gates an inline pointer-advance for slots after the first.
func euclidF32NEONAccumBody(e *asmgen.Emitter, accumulator string, slotIndex int) {
	if slotIndex > 0 {
		inst5(e, asmarm64.OperationAdd, "$16, R0")
		inst5(e, asmarm64.OperationAdd, "$16, R1")
	}
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R0), [V1.S4]")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R1), [V2.S4]")
	inst5(e, asmarm64.OperationVectorFloatSubtract, "V2.S4, V1.S4, V1.S4")
	inst5(e, asmarm64.OperationVectorFusedMultiplyAdd, fmt.Sprintf("V1.S4, V1.S4, %s.S4", accumulator))
}

// euclidF32NEONNarrowerLoop emits the 4-wide narrower tail loop for the NEON float32
// squared Euclidean distance kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func euclidF32NEONNarrowerLoop(e *asmgen.Emitter) {
	e.Label("euclid_tail4")
	inst(e, asmarm64.OperationCompare, "$4, R2", 4)
	inst(e, asmarm64.OperationBranchIfLessSigned, "euclid_tail", 4)
	e.Blank()
	e.Label("euclid_loop4")
	inst(e, asmarm64.OperationVectorLoadSingle, "(R0), [V1.S4]", 4)
	inst(e, asmarm64.OperationVectorLoadSingle, "(R1), [V2.S4]", 4)
	inst(e, asmarm64.OperationVectorFloatSubtract, "V2.S4, V1.S4, V1.S4", 4)
	inst(e, asmarm64.OperationVectorFusedMultiplyAdd, "V1.S4, V1.S4, V0.S4", 4)
	inst(e, asmarm64.OperationAdd, "$16, R0", 4)
	inst(e, asmarm64.OperationAdd, "$16, R1", 4)
	inst(e, asmarm64.OperationSubtract, "$4, R2", 4)
	inst(e, asmarm64.OperationCompare, "$4, R2", 4)
	inst(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, "euclid_loop4", 4)
	e.Blank()
}

// euclidF32NEONScalarTail emits the scalar drain loop for the NEON float32 squared
// Euclidean distance kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func euclidF32NEONScalarTail(e *asmgen.Emitter) {
	e.Label("euclid_tail")
	inst(e, asmarm64.OperationCompareAndBranchIfZero, "R2, euclid_reduce", 4)
	e.Blank()
	e.Label("euclid_tail_loop")
	inst(e, asmarm64.OperationFloatMove32Bits, "(R0), F1", 6)
	inst(e, asmarm64.OperationFloatMove32Bits, "(R1), F2", 6)
	inst(e, asmarm64.OperationFloatSubtractScalarSingle, "F2, F1, F1", 6)
	inst(e, asmarm64.OperationFloatMultiplyAddScalarSingle, "F1, F3, F1, F3", 6)
	inst(e, asmarm64.OperationAdd, "$4, R0", 4)
	inst(e, asmarm64.OperationAdd, "$4, R1", 4)
	inst(e, asmarm64.OperationSubtract, "$1, R2", 4)
	inst(e, asmarm64.OperationCompareAndBranchIfNotZero, "R2, euclid_tail_loop", 4)
	e.Blank()
}

// neonThreeSame returns NEON operands in Plan 9 order.
//
// The order is secondSource, firstSource, destination.
//
// Takes arrangement (string) which is the Plan 9 lane arrangement, such as S4 or D2.
// Takes destination (uint8) which is the destination NEON register index.
// Takes firstSource (uint8) which is the first source NEON register index.
// Takes secondSource (uint8) which is the second source NEON register index.
//
// Returns string which is the operand list in Plan 9 order.
func neonThreeSame(arrangement string, destination, firstSource, secondSource uint8) string {
	return fmt.Sprintf("V%d.%s, V%d.%s, V%d.%s", secondSource, arrangement, firstSource, arrangement, destination, arrangement)
}

// dotF64NEONPrologue emits the prologue for the NEON float64 dot product kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes accumulators ([]string) which lists the NEON accumulator registers to zero.
// Takes unrollWidth (int) which is the per-iteration lane count guarding loop entry.
// Takes narrowerTailFullLabel (string) which is the branch target for short inputs.
func dotF64NEONPrologue(e *asmgen.Emitter, accumulators []string, unrollWidth int, narrowerTailFullLabel string) {
	inst5(e, asmarm64.OperationMove64Bits, "a_base+0(FP), R0")
	inst5(e, asmarm64.OperationMove64Bits, "a_len+8(FP), R2")
	inst5(e, asmarm64.OperationMove64Bits, "b_base+24(FP), R1")
	e.Blank()
	for _, accumulator := range accumulators {
		inst5(e, asmarm64.OperationVectorExclusiveOr, fmt.Sprintf("%s.B16, %s.B16, %s.B16", accumulator, accumulator, accumulator))
	}
	inst5(e, asmarm64.OperationVectorExclusiveOr, "V3.B16, V3.B16, V3.B16")
	e.Blank()
	inst5(e, asmarm64.OperationCompare, fmt.Sprintf("$%d, R2", unrollWidth))
	inst5(e, asmarm64.OperationBranchIfLessSigned, narrowerTailFullLabel)
}

// dotF64NEONAccumBody emits one slot of the NEON float64 dot product body.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes accumulator (string) which is the NEON accumulator register receiving this slot's
// FMLA.
// Takes slotIndex (int) which gates an inline pointer-advance for slots after the first.
func dotF64NEONAccumBody(e *asmgen.Emitter, accumulator string, _ int, slotIndex int) {
	if slotIndex > 0 {
		inst5(e, asmarm64.OperationAdd, "$16, R0")
		inst5(e, asmarm64.OperationAdd, "$16, R1")
	}
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R0), [V1.D2]")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R1), [V2.D2]")
	destination, ok := vectorRegisterIndex(e, accumulator)
	if !ok {
		return
	}
	inst5(e, asmarm64.OperationVectorFusedMultiplyAdd, neonThreeSame("D2", destination, 1, 2))
}

// dotF64NEONLoopFooter emits the main-loop footer for the NEON float64 dot product
// kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes byteStride (int) which is the per-iteration byte stride.
func dotF64NEONLoopFooter(e *asmgen.Emitter, byteStride int) {
	unrollWidth := byteStride / 8
	inst5(e, asmarm64.OperationAdd, "$16, R0")
	inst5(e, asmarm64.OperationAdd, "$16, R1")
	inst5(e, asmarm64.OperationSubtract, fmt.Sprintf("$%d, R2", unrollWidth))
	inst5(e, asmarm64.OperationCompare, fmt.Sprintf("$%d, R2", unrollWidth))
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, fmt.Sprintf("dotf64_loop%d", unrollWidth))
}

// dotF64NEONFold folds the NEON float64 dot product accumulators into accumulators[0] via
// VFADD.2D instructions.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes accumulators ([]string) which is the accumulator list. The remaining accumulators
// are folded into accumulators[0].
func dotF64NEONFold(e *asmgen.Emitter, accumulators []string) {
	for _, accumulator := range accumulators[1:] {
		source, ok := vectorRegisterIndex(e, accumulator)
		if !ok {
			continue
		}
		inst5(e, asmarm64.OperationVectorFloatAdd, neonThreeSame("D2", 0, 0, source))
	}
}

// dotF64NEONNarrowerLoop emits the 2-wide narrower tail loop for the NEON float64 dot
// product kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func dotF64NEONNarrowerLoop(e *asmgen.Emitter) {
	e.Label("dotf64_tail2")
	inst5(e, asmarm64.OperationCompare, "$2, R2")
	inst5(e, asmarm64.OperationBranchIfLessSigned, "dotf64_tail")
	e.Blank()
	e.Label("dotf64_loop2")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R0), [V1.D2]")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R1), [V2.D2]")
	inst5(e, asmarm64.OperationVectorFusedMultiplyAdd, neonThreeSame("D2", 0, 1, 2))
	inst5(e, asmarm64.OperationAdd, "$16, R0")
	inst5(e, asmarm64.OperationAdd, "$16, R1")
	inst5(e, asmarm64.OperationSubtract, "$2, R2")
	inst5(e, asmarm64.OperationCompare, "$2, R2")
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, "dotf64_loop2")
	e.Blank()
}

// dotF64NEONScalarTail emits the scalar drain loop for the NEON float64 dot product
// kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func dotF64NEONScalarTail(e *asmgen.Emitter) {
	e.Label("dotf64_tail")
	inst5(e, asmarm64.OperationCompareAndBranchIfZero, "R2, dotf64_reduce")
	e.Blank()
	e.Label("dotf64_tail_loop")
	inst5(e, asmarm64.OperationFloatMove64Bits, "(R0), F1")
	inst5(e, asmarm64.OperationFloatMove64Bits, "(R1), F2")
	inst5(e, asmarm64.OperationFloatMultiplyScalarDouble, "F1, F2, F1")
	inst5(e, asmarm64.OperationFloatAddScalarDouble, "F1, F3, F3")
	inst5(e, asmarm64.OperationAdd, "$8, R0")
	inst5(e, asmarm64.OperationAdd, "$8, R1")
	inst5(e, asmarm64.OperationSubtract, "$1, R2")
	inst5(e, asmarm64.OperationCompareAndBranchIfNotZero, "R2, dotf64_tail_loop")
	e.Blank()
}

// dotF64NEONReduceAndReturn emits the horizontal reduce, scalar tail merge, return-slot
// store, and final RET for the NEON float64 dot product kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func dotF64NEONReduceAndReturn(e *asmgen.Emitter) {
	e.Label("dotf64_reduce")
	inst5(e, asmarm64.OperationVectorFloatAddPairwise, neonThreeSame("D2", 0, 0, 0))
	inst5(e, asmarm64.OperationFloatAddScalarDouble, "F3, F0, F0")
	e.Blank()
	inst5(e, asmarm64.OperationFloatMove64Bits, "F0, ret+48(FP)")
	e.Instruction(asmarm64.OperationReturn)
}

// scaleF64NEONPrologue emits the prologue for the NEON float64 scale kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes unrollWidth (int) which is the per-iteration lane count guarding loop entry.
// Takes firstTail (string) which is the branch target for short inputs.
func scaleF64NEONPrologue(e *asmgen.Emitter, unrollWidth int, firstTail string) {
	inst5(e, asmarm64.OperationMove64Bits, "a_base+0(FP), R0")
	inst5(e, asmarm64.OperationMove64Bits, "a_len+8(FP), R2")
	inst5(e, asmarm64.OperationFloatMove64Bits, "k+24(FP), F7")
	inst5(e, asmarm64.OperationVectorDuplicate, "V7.D[0], V7.D2")
	e.Blank()
	inst5(e, asmarm64.OperationCompare, fmt.Sprintf("$%d, R2", unrollWidth))
	inst5(e, asmarm64.OperationBranchIfLessSigned, firstTail)
}

// scaleF64NEONSlotBody emits one body slot of the NEON in-place float64 scale main loop.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes offset (int) which is the slot's byte offset and selects the working register.
func scaleF64NEONSlotBody(e *asmgen.Emitter, offset int) {
	registers := []string{"V0", "V1", "V2", "V3"}
	slot := offset / 16
	if offset < 0 || slot >= len(registers) {
		e.Fail("%w: scale slot offset %d has no working register", ErrInvalidRegister, offset)
		return
	}
	register := registers[slot]
	inst5(e, asmarm64.OperationVectorLoadSingle, fmt.Sprintf("(R0), [%s.D2]", register))
	registerIndex, ok := vectorRegisterIndex(e, register)
	if !ok {
		return
	}
	inst5(e, asmarm64.OperationVectorFloatMultiply, neonThreeSame("D2", registerIndex, registerIndex, 7))
	inst5(e, asmarm64.OperationVectorStoreSingle, fmt.Sprintf("[%s.D2], (R0)", register))
	if offset+16 < 64 {
		inst5(e, asmarm64.OperationAdd, "$16, R0")
	}
}

// scaleF64NEONLoopFooter emits the NEON scale loop footer.
//
// Slot bodies advance R0 between slots. The footer advances it for the final slot,
// decrements R2 and branches back.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
// Takes byteStride (int) which is the per-iteration byte stride used to decrement R2.
func scaleF64NEONLoopFooter(e *asmgen.Emitter, byteStride int) {
	unrollWidth := byteStride / 8
	inst5(e, asmarm64.OperationAdd, "$16, R0")
	inst5(e, asmarm64.OperationSubtract, fmt.Sprintf("$%d, R2", unrollWidth))
	inst5(e, asmarm64.OperationCompare, fmt.Sprintf("$%d, R2", unrollWidth))
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, fmt.Sprintf("scalef64neon_loop%d", unrollWidth))
}

// scaleF64NEONNarrowerTail2 emits the 2-wide narrower tail loop for the NEON in-place
// float64 scale kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func scaleF64NEONNarrowerTail2(e *asmgen.Emitter) {
	e.Label("scalef64neon_tail2")
	inst5(e, asmarm64.OperationCompare, "$2, R2")
	inst5(e, asmarm64.OperationBranchIfLessSigned, "scalef64neon_tail")
	e.Blank()
	e.Label("scalef64neon_loop2")
	inst5(e, asmarm64.OperationVectorLoadSingle, "(R0), [V0.D2]")
	inst5(e, asmarm64.OperationVectorFloatMultiply, neonThreeSame("D2", 0, 0, 7))
	inst5(e, asmarm64.OperationVectorStoreSingle, "[V0.D2], (R0)")
	inst5(e, asmarm64.OperationAdd, "$16, R0")
	inst5(e, asmarm64.OperationSubtract, "$2, R2")
	inst5(e, asmarm64.OperationCompare, "$2, R2")
	inst5(e, asmarm64.OperationBranchIfGreaterOrEqualSigned, "scalef64neon_loop2")
	e.Blank()
}

// scaleF64NEONScalarTail emits the scalar drain loop for the NEON in-place float64 scale
// kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func scaleF64NEONScalarTail(e *asmgen.Emitter) {
	e.Label("scalef64neon_tail")
	inst5(e, asmarm64.OperationCompareAndBranchIfZero, "R2, scalef64neon_done")
	e.Blank()
	e.Label("scalef64neon_tail_loop")
	inst5(e, asmarm64.OperationFloatMove64Bits, "(R0), F0")
	inst5(e, asmarm64.OperationFloatMultiplyScalarDouble, "F7, F0, F0")
	inst5(e, asmarm64.OperationFloatMove64Bits, "F0, (R0)")
	inst5(e, asmarm64.OperationAdd, "$8, R0")
	inst5(e, asmarm64.OperationSubtract, "$1, R2")
	inst5(e, asmarm64.OperationCompareAndBranchIfNotZero, "R2, scalef64neon_tail_loop")
	e.Blank()
}

// scaleF64NEONReturn emits the done label and RET for the NEON in-place float64 scale
// kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly instructions.
func scaleF64NEONReturn(e *asmgen.Emitter) {
	e.Label("scalef64neon_done")
	e.Instruction(asmarm64.OperationReturn)
}

// vectorRegisterIndex parses a NEON register index, recording invalid names on the
// emitter.
//
// Takes e (*asmgen.Emitter) which receives any failure.
// Takes name (string) which is a NEON register name like "V0" or "V10".
//
// Returns uint8 which is the register index 0..31.
// Returns bool which is false when the name is invalid.
func vectorRegisterIndex(e *asmgen.Emitter, name string) (uint8, bool) {
	index, err := parseVectorRegister(name)
	if err != nil {
		e.Fail("%w", err)
		return 0, false
	}
	return index, true
}

// parseVectorRegister parses a "Vn" register name into its index.
//
// Takes name (string) which is a NEON register name like "V0" or "V10".
//
// Returns uint8 which is the register index 0..31.
// Returns error which wraps ErrInvalidRegister when the name is not V0 to V31.
func parseVectorRegister(name string) (uint8, error) {
	digits, ok := strings.CutPrefix(name, "V")
	if !ok || digits == "" {
		return 0, fmt.Errorf("%w: %q is not a V register", ErrInvalidRegister, name)
	}
	index, err := strconv.ParseUint(digits, 10, 8)
	if err != nil || index > maxVectorRegister {
		return 0, fmt.Errorf("%w: %q is not V0 to V31", ErrInvalidRegister, name)
	}
	return uint8(index), nil
}
