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
	"golang.org/x/sys/cpu"
)

var (
	dispatchModes = []struct {
		name      string
		avx2      bool
		supported bool
	}{
		{name: "SSE", avx2: false, supported: true},
		{name: "AVX2", avx2: true, supported: cpu.X86.HasAVX2},
	}
)

func forceDispatch(t *testing.T, flag *bool, enabled bool) {
	t.Helper()
	previous := *flag
	*flag = enabled
	t.Cleanup(func() { *flag = previous })
}

func testVectorsF32() ([]float32, []float32) {
	a := make([]float32, 37)
	b := make([]float32, 37)
	for index := range a {
		a[index] = float32(index%7) - 3
		b[index] = float32(index%5) + 0.5
	}
	return a, b
}

func TestDotF32DispatchesEveryPath(t *testing.T) {
	a, b := testVectorsF32()
	var expected float32
	for index := range a {
		expected += a[index] * b[index]
	}
	for _, mode := range dispatchModes {
		t.Run(mode.name, func(t *testing.T) {
			if !mode.supported {
				t.Skip("CPU lacks AVX2")
			}
			forceDispatch(t, &hasAVX2, mode.avx2)
			assert.InDelta(t, expected, dotF32(a, b), 1e-3)
		})
	}
}
