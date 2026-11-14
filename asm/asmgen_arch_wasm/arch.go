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

	// savedLength keeps a slice length for a second pass.
	savedLength = "R5"

	// laneSums is the v128 local holding the running lane sums.
	laneSums = "V0"

	// laneScratch is the v128 local for intermediate vectors and splatted scalars.
	laneScratch = "V1"

	// floatTotal is the f32 local holding a float32 total.
	floatTotal = "F0"

	// floatScratch is the f32 local for float32 intermediates.
	floatScratch = "F1"

	// doubleTotal is the f64 local holding a float64 total.
	doubleTotal = "F16"

	// doubleScratch is the f64 local for float64 intermediates.
	doubleScratch = "F17"

	// zeroImmediate is the zero memory offset or lane index.
	zeroImmediate = "$0"

	// vectorBytes is the size of one v128.
	vectorBytes = 16

	// doubleBytes is the size of one float64.
	doubleBytes = 8

	// floatBytes is the size of one float32.
	floatBytes = 4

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

// immediate formats an integer as an immediate operand.
//
// Takes value (int) which is the immediate.
//
// Returns string such as "$16".
func immediate(value int) string {
	return "$" + strconv.Itoa(value)
}

// loadPointer pushes the i32 address held in an i64 pointer local.
//
// Takes body (*core.Body) which receives the instructions.
// Takes pointer (string) which is the R local holding the address.
func loadPointer(body *core.Body, pointer string) {
	body.Op(asmwasm.Get, pointer)
	body.Op(asmwasm.I32WrapI64)
}

// loadVector pushes the v128 at the address held in a pointer local.
//
// Takes body (*core.Body) which receives the instructions.
// Takes pointer (string) which is the R local holding the address.
func loadVector(body *core.Body, pointer string) {
	loadPointer(body, pointer)
	body.Op(asmwasm.V128Load, zeroImmediate)
}

// loadScalar pushes the scalar at the address held in a pointer local.
//
// Takes body (*core.Body) which receives the instructions.
// Takes mnemonic (string) which is F64Load or F32Load.
// Takes pointer (string) which is the R local holding the address.
func loadScalar(body *core.Body, mnemonic string, pointer string) {
	loadPointer(body, pointer)
	body.Op(mnemonic, zeroImmediate)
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

// stepLocal adds or subtracts an immediate to an i64 local.
//
// Takes body (*core.Body) which receives the instructions.
// Takes local (string) which is the R local to update.
// Takes operation (string) which is I64Add or I64Sub.
// Takes amount (int) which is the immediate.
func stepLocal(body *core.Body, local string, operation string, amount int) {
	body.Op(asmwasm.Get, local)
	body.Op(asmwasm.I64Const, immediate(amount))
	body.Op(operation)
	body.Op(asmwasm.Set, local)
}

// countedLoop runs step while at least `each` elements remain, advancing every pointer by
// stride bytes and the remaining count by `each` per iteration.
//
// Takes body (*core.Body) which receives the instructions.
// Takes each (int) which is the number of elements one iteration consumes.
// Takes stride (int) which is the number of bytes each pointer advances.
// Takes pointers ([]string) which are the R locals to advance.
// Takes step (func()) which emits one iteration's work.
func countedLoop(body *core.Body, each int, stride int, pointers []string, step func()) {
	body.Block("done", func() {
		body.Loop("next", func() {
			body.Op(asmwasm.Get, remaining)
			body.Op(asmwasm.I64Const, immediate(each))
			body.Op(asmwasm.I64LtU)
			body.BrIf("done")
			step()
			for _, pointer := range pointers {
				stepLocal(body, pointer, asmwasm.I64Add, stride)
			}
			stepLocal(body, remaining, asmwasm.I64Sub, each)
			body.Br("next")
		})
	})
}

// clearLaneSums zeroes the v128 lane sums.
//
// Takes body (*core.Body) which receives the instructions.
// Takes splat (string) which is F64x2Splat or F32x4Splat.
// Takes constant (string) which is F64Const or F32Const.
func clearLaneSums(body *core.Body, splat string, constant string) {
	body.Op(constant, "$(0.0)")
	body.Op(splat)
	body.Op(asmwasm.Set, laneSums)
}

// addLanes pushes the sum of every lane of laneSums, added in lane order.
//
// Takes body (*core.Body) which receives the instructions.
// Takes extract (string) which is F64x2ExtractLane or F32x4ExtractLane.
// Takes add (string) which is F64Add or F32Add.
// Takes lanes (int) which is the lane count.
func addLanes(body *core.Body, extract string, add string, lanes int) {
	for lane := range lanes {
		body.Op(asmwasm.Get, laneSums)
		body.Op(extract, zeroImmediate, immediate(lane))
		if lane > 0 {
			body.Op(add)
		}
	}
}
