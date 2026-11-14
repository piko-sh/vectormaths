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

//go:build !safe && !(js && wasm) && amd64

package vectormaths

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestAddF64DispatchesEveryPath(t *testing.T) {
	a, b := testVectorsF64()
	expected := make([]float64, len(a))
	for index := range a {
		expected[index] = a[index] + b[index]
	}
	for _, mode := range dispatchModes {
		t.Run(mode.name, func(t *testing.T) {
			if !mode.supported {
				t.Skip("CPU lacks AVX2")
			}
			forceDispatch(t, &hasAVX2F64, mode.avx2)
			dst := make([]float64, len(a))
			AddF64(dst, a, b)
			assert.InDeltaSlice(t, expected, dst, 1e-12)
		})
	}
}
