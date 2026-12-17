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
	"piko.sh/asmgen"
	core "piko.sh/asmgen/asmgen_arch_wasm"
	"piko.sh/asmgen/asmwasm"
)

const (
	// firstPointer is the i64 local holding the cursor into the first slice (dst or a).
	firstPointer = "R0"

	// secondPointer is the i64 local holding the cursor into the second slice.
	secondPointer = "R1"

	// thirdPointer is the i64 local holding the cursor into the third slice.
	thirdPointer = "R2"

	// remaining is the i64 local holding the number of elements left.
	remaining = "R3"

	// savedBase keeps a slice base for a second pass.
	savedBase = "R4"

	// laneSums is the v128 local holding the running lane results of a reduction.
	laneSums = "V0"

	// laneScratch is the v128 local for intermediate vectors and splatted scalars.
	laneScratch = "V1"

	// doubleScratch is the f64 local for float64 intermediates.
	doubleScratch = "F17"

	// zeroImmediate is the zero memory offset or lane index.
	zeroImmediate = "$0"

	// vectorBytes is the size of one v128.
	vectorBytes = 16

	// doubleBytes is the size of one float64.
	doubleBytes = 8

	// doubleLanes is the number of float64 lanes in a v128.
	doubleLanes = 2

	// floatLanes is the number of float32 lanes in a v128.
	floatLanes = 4

	// slotABase names the base word of argument a.
	slotABase = "a_base"

	// slotBBase names the base word of argument b.
	slotBBase = "b_base"

	// slotALength names the length word of argument a.
	slotALength = "a_len"

	// slotPartialsBase names the base word of argument partials.
	slotPartialsBase = "partials_base"

	// slotResult names the single result.
	slotResult = "ret"
)

// VectormathsWASMArch emits the vectormaths kernels as Go wasm assembly using SIMD128.
type VectormathsWASMArch struct {
	core.WasmArch
}

// New creates a new wasm vectormaths adapter.
//
// Returns *VectormathsWASMArch ready for use.
func New() *VectormathsWASMArch {
	return &VectormathsWASMArch{WasmArch: core.WasmArch{}}
}

// kernelSignature lays out a kernel's ABI0 frame and records errors on the emitter.
//
// Takes e (*asmgen.Emitter) which receives any failure.
// Takes arguments ([]asmgen.Parameter) which are the kernel's Go arguments.
// Takes results ([]asmgen.Parameter) which are the kernel's Go results.
//
// Returns asmgen.Signature which is the frame layout.
// Returns bool which is false when the layout is invalid.
func kernelSignature(e *asmgen.Emitter, arguments []asmgen.Parameter, results []asmgen.Parameter) (asmgen.Signature, bool) {
	signature, err := asmgen.NewSignature(arguments, results)
	if err != nil {
		e.Fail("laying out kernel frame: %w", err)
		return asmgen.Signature{}, false
	}
	return signature, true
}

// setFromArgument loads an argument slot into a local.
//
// Takes body (*core.Body) which receives the instructions.
// Takes signature (asmgen.Signature) which is the kernel frame.
// Takes slot (string) which is the argument slot name.
// Takes local (string) which is the destination local.
func setFromArgument(body *core.Body, signature asmgen.Signature, slot string, local string) {
	body.LoadArgument(signature, slot)
	body.Op(asmwasm.Set, local)
}
