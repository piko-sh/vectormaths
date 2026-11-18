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

//go:build !safe && ((!(js && wasm) && (amd64 || arm64)) || (js && wasm && !nosimd))

package vectormaths

import (
	"runtime"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
)

func TestSimdConversionKernelsAreReached(t *testing.T) {
	t.Parallel()

	const length = 64
	testCases := []struct {
		missingOn map[string]bool
		name      string
		to        laneKind
		from      laneKind
		saturate  bool
	}{
		{name: "int8 to int16", to: laneI16, from: laneI8},
		{name: "uint8 to int32", to: laneI32, from: laneU8},
		{name: "uint16 to int64", to: laneI64, from: laneU16},
		{name: "int32 to int64", to: laneI64, from: laneI32},
		{name: "int16 to int8", to: laneI8, from: laneI16},
		{name: "int64 to int8", to: laneI8, from: laneI64},
		{name: "int64 to int32", to: laneI32, from: laneI64},
		{name: "int32 to float32", to: laneF32, from: laneI32},
		{name: "uint32 to float32", to: laneF32, from: laneU32, missingOn: map[string]bool{"amd64": true}},
		{name: "int32 to float64", to: laneF64, from: laneI32},
		{name: "float32 to float64", to: laneF64, from: laneF32},
		{name: "float64 to float32", to: laneF32, from: laneF64},
		{name: "float32 to int32", to: laneI32, from: laneF32},
		{name: "saturate int16 to uint8", to: laneU8, from: laneI16, saturate: true},
		{name: "saturate uint32 to int16", to: laneI16, from: laneU32, saturate: true},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			dst, src := make([]uint64, length), make([]uint64, length)
			convert := convertKernel
			if testCase.saturate {
				convert = saturateKernel
			}
			converted := convert(testCase.to, testCase.from, unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), length)
			if testCase.missingOn[runtime.GOARCH] {
				assert.Zero(t, converted)
				return
			}
			assert.Equal(t, length, converted)
		})
	}
}

func TestSimdDeinterleaveKernelsAreReached(t *testing.T) {
	t.Parallel()

	const length = 64
	for _, elementBytes := range []int{1, 2, 4, 8} {
		for stride := 2; stride <= 4; stride++ {
			src := make([]uint64, length*stride)
			dst := make([]uint64, length)
			copied := deinterleaveKernel(elementBytes, stride, unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), length)
			assert.Equal(t, length, copied, "element bytes %d stride %d", elementBytes, stride)
		}
	}
}
