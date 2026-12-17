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

// Package unrolled orchestrates unrolled SIMD reduction and pointwise kernels.
package unrolled

import (
	"strconv"

	"piko.sh/asmgen"
)

// UnrolledReductionSpec describes a multi-accumulator SIMD reduction kernel.
type UnrolledReductionSpec struct {
	// EmitFold reduces Accumulators[1:] into Accumulators[0].
	EmitFold func(e *asmgen.Emitter, accumulators []string)

	// EmitPrologue emits argument loads, accumulator initialisation and the guard before the
	// main loop.
	//
	// It must initialise every accumulator, including the scalar tail accumulator. It
	// receives the unroll width and the full narrower-tail label.
	EmitPrologue func(e *asmgen.Emitter, unrollWidth int, narrowerTailFullLabel string)

	// EmitOneAccumBody emits one slot with its accumulator, byte offset and slot index.
	EmitOneAccumBody func(e *asmgen.Emitter, accumulator string, byteOffset int, slotIndex int)

	// EmitLoopFooter advances pointers, decrements the counter and branches back to the
	// loop.
	EmitLoopFooter func(e *asmgen.Emitter, byteStride int)

	// EmitNarrowerLoop emits the narrower SIMD tail and falls through to the scalar tail.
	//
	// It owns the label formed from LabelPrefix and NarrowerTailLabel.
	EmitNarrowerLoop func(e *asmgen.Emitter)

	// EmitScalarTail emits the scalar tail and falls through to the reduction.
	//
	// It owns the LabelPrefix+"_tail" label.
	EmitScalarTail func(e *asmgen.Emitter)

	// EmitReduceAndReturn folds the vector and scalar accumulators, stores the result and
	// returns.
	//
	// It owns the LabelPrefix+"_reduce" label and emits VZEROUPPER when required.
	EmitReduceAndReturn func(e *asmgen.Emitter)

	// LabelPrefix is the namespace for jump labels.
	LabelPrefix string

	// NarrowerTailLabel is appended to LabelPrefix to name the narrower SIMD tail.
	NarrowerTailLabel string

	// Accumulators lists the per-slot registers in output order and determines the unroll
	// factor.
	Accumulators []string

	// LanesPerAcc is the number of SIMD lanes each accumulator holds.
	LanesPerAcc int

	// BytesPerElement is the element size in bytes.
	BytesPerElement int

	// BlanksBetweenSlots inserts a blank line between body slots.
	BlanksBetweenSlots bool
}

// UnrolledPointwiseSpec describes a SIMD kernel that applies an operation to each
// element.
type UnrolledPointwiseSpec struct {
	// EmitPrologue emits argument loads and the guard before the main loop.
	EmitPrologue func(e *asmgen.Emitter, unrollWidth int, firstNarrowerTailFullLabel string)

	// EmitOneSlotBody emits one body slot at the given byte offset.
	EmitOneSlotBody func(e *asmgen.Emitter, byteOffset int)

	// EmitLoopFooter emits the per-iteration pointer advances, counter decrement,
	// comparison, and branch back.
	EmitLoopFooter func(e *asmgen.Emitter, byteStride int)

	// EmitScalarTail emits the final {LabelPrefix}_tail label and the one-element-at-a-time
	// drain.
	EmitScalarTail func(e *asmgen.Emitter)

	// EmitReturn emits the done label and returns, clearing upper vector lanes when
	// required.
	EmitReturn func(e *asmgen.Emitter)

	// LabelPrefix is the namespace for jump labels.
	LabelPrefix string

	// FirstNarrowerTailLabel is appended to LabelPrefix to name the widest tail.
	FirstNarrowerTailLabel string

	// NarrowerTails lists tail handlers in decreasing width.
	//
	// Each handler emits its own label. The first uses FirstNarrowerTailLabel, and the last
	// falls through to the scalar tail.
	NarrowerTails []func(e *asmgen.Emitter)

	// UnrollFactor is the number of body slots per main-loop iteration.
	UnrollFactor int

	// LanesPerSlot is the number of SIMD lanes processed by each slot.
	LanesPerSlot int

	// BytesPerElement is the element size in bytes.
	BytesPerElement int

	// BlanksBetweenSlots inserts a blank line between consecutive body slots in the main
	// loop.
	BlanksBetweenSlots bool
}

// EmitUnrolledReduction emits the shared loop layout for a SIMD reduction kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly.
// Takes spec (UnrolledReductionSpec) which describes the kernel.
func EmitUnrolledReduction(e *asmgen.Emitter, spec UnrolledReductionSpec) {
	unrollWidth := len(spec.Accumulators) * spec.LanesPerAcc
	byteStride := unrollWidth * spec.BytesPerElement
	laneBytes := spec.LanesPerAcc * spec.BytesPerElement
	narrowerTailFullLabel := spec.LabelPrefix + spec.NarrowerTailLabel

	spec.EmitPrologue(e, unrollWidth, narrowerTailFullLabel)
	e.Blank()
	e.Label(spec.LabelPrefix + "_loop" + strconv.Itoa(unrollWidth))
	for i, accumulator := range spec.Accumulators {
		spec.EmitOneAccumBody(e, accumulator, i*laneBytes, i)
		if spec.BlanksBetweenSlots {
			e.Blank()
		}
	}
	spec.EmitLoopFooter(e, byteStride)
	e.Blank()
	spec.EmitFold(e, spec.Accumulators)
	e.Blank()
	spec.EmitNarrowerLoop(e)
	spec.EmitScalarTail(e)
	spec.EmitReduceAndReturn(e)
}

// EmitUnrolledPointwise emits the shared loop layout for a pointwise SIMD kernel.
//
// Takes e (*asmgen.Emitter) which receives the generated assembly.
// Takes spec (UnrolledPointwiseSpec) which describes the kernel.
func EmitUnrolledPointwise(e *asmgen.Emitter, spec UnrolledPointwiseSpec) {
	unrollWidth := spec.UnrollFactor * spec.LanesPerSlot
	byteStride := unrollWidth * spec.BytesPerElement
	slotBytes := spec.LanesPerSlot * spec.BytesPerElement
	firstNarrowerTailFullLabel := spec.LabelPrefix + spec.FirstNarrowerTailLabel

	spec.EmitPrologue(e, unrollWidth, firstNarrowerTailFullLabel)
	e.Blank()
	e.Label(spec.LabelPrefix + "_loop" + strconv.Itoa(unrollWidth))
	for i := range spec.UnrollFactor {
		spec.EmitOneSlotBody(e, i*slotBytes)
		if spec.BlanksBetweenSlots {
			e.Blank()
		}
	}
	spec.EmitLoopFooter(e, byteStride)
	e.Blank()
	for _, narrowerTail := range spec.NarrowerTails {
		narrowerTail(e)
	}
	spec.EmitScalarTail(e)
	spec.EmitReturn(e)
}
