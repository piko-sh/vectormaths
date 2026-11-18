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

package gowrap

import (
	"piko.sh/vectormaths/asm/kernel"
)

// family is how a function's per-architecture implementation is built.
type family uint8

const (
	// familyGoOnly functions call their reference loop directly on every build.
	familyGoOnly family = iota

	// familyElementwise functions run a kernel over the whole vectors of equal-length slices
	// and finish the tail with the reference loop.
	familyElementwise

	// familyShiftScalar functions handle counts of the lane width or more in Go, then run as
	// familyElementwise.
	familyShiftScalar

	// familyRamp functions write the first vector in Go and let the kernel continue it.
	familyRamp

	// familyReduce functions fold whole vectors into a one-vector accumulator, then fold the
	// accumulator and the tail in Go.
	familyReduce
)

// parameter is one Go parameter of a generated function.
type parameter struct {
	// name is the parameter name.
	name string

	// goType is the parameter type.
	goType string

	// doc completes "Takes name (type) which ...".
	doc string
}

// function is one generated public function.
type function struct {
	// name is the exported name, such as "AddI32".
	name string

	// summary is the first doc paragraph, starting with the name.
	summary string

	// result is the Go result list, or "" for none.
	result string

	// reference is the generic reference function the body or tail calls.
	reference string

	// scalar is the scalar parameter passed to the kernel, or "".
	scalar string

	// notes are further doc paragraphs.
	notes []string

	// parameters are the Go parameters in order.
	parameters []parameter

	// resultDocs are the "Returns ..." doc lines.
	resultDocs []string

	// lengths are the parameter pairs that must have equal lengths.
	lengths [][2]string

	// slices are the slice parameters that share the destination length, destination first.
	slices []string

	// spec is the kernel the implementation dispatches to, possibly with a different lane.
	spec kernel.Spec

	// family is how the implementation is built.
	family family

	// lane is the element type of the function.
	lane kernel.Lane

	// op is the operation of a reduction.
	op kernel.Op
}

// implementation returns the lower-case name of the per-architecture implementation.
//
// Returns string such as "addI32".
func (f function) implementation() string {
	return string(f.name[0]+'a'-'A') + f.name[1:]
}

var (
	// existingFunctions are the public functions the package already defines by hand.
	existingFunctions = map[string]bool{"AddF64": true}
)

// sliceType returns the Go slice type of a lane.
//
// Takes lane (kernel.Lane) which is the element type.
//
// Returns string such as "[]int32".
func sliceType(lane kernel.Lane) string {
	return "[]" + lane.GoType()
}

// functions returns every generated public function in output order.
//
// Returns []function which drives the API, dispatcher and test generators.
func functions() []function {
	groups := [][]function{
		binaryFunctions(), scalarFunctions(), unaryFunctions(), shiftFunctions(),
		divisionFunctions(), fillFunctions(), reduceFunctions(), scanFunctions(),
	}
	var filtered []function
	for _, group := range groups {
		for index := range group {
			if !existingFunctions[group[index].name] {
				filtered = append(filtered, group[index])
			}
		}
	}
	return filtered
}
