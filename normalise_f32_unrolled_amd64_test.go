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
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/require"
	"golang.org/x/sys/cpu"
)

var (
	normaliseF32KernelBoundaryDimsAMD64 = []int{
		0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31,
		127, 128, 129,
		1535, 1536, 1537,
	}
)

func TestNormaliseF32KernelBoundariesAMD64(t *testing.T) {
	t.Parallel()

	kernels := []struct {
		function  func(v []float32) float32
		name      string
		supported bool
	}{
		{function: normaliseF32SSE, name: "SSE", supported: true},
		{function: normaliseF32AVX2, name: "AVX2", supported: cpu.X86.HasAVX2},
	}

	for _, kernel := range kernels {
		t.Run(kernel.name, func(t *testing.T) {
			t.Parallel()
			if !kernel.supported {
				t.Skip("the CPU lacks the kernel's instruction set")
			}
			for _, length := range normaliseF32KernelBoundaryDimsAMD64 {
				t.Run(fmt.Sprintf("dim=%d", length), func(t *testing.T) {
					t.Parallel()
					rng := rand.New(rand.NewPCG(uint64(length)*0x9E3779B97F4A7C15+5, 0xCAFEF00DBEEFFACE))
					original := make([]float32, length)
					for index := range original {
						original[index] = rng.Float32()*2 - 1
					}
					want := make([]float32, length)
					copy(want, original)
					scalarNormaliseF32(want)
					got := make([]float32, length)
					copy(got, original)
					sum := kernel.function(got)
					wantSum := scalarDotF32(original, original)
					require.InDeltaf(t, wantSum, sum, 1e-5*math.Max(1, float64(wantSum)), "%s dim=%d: sum of squares", kernel.name, length)
					for index := range got {
						if want[index] == 0 {
							require.InDeltaf(t, 0, got[index], 1e-6, "%s dim=%d index=%d: got %v want ~0", kernel.name, length, index, got[index])
							continue
						}
						relErr := math.Abs(float64(got[index]-want[index])) / math.Abs(float64(want[index]))
						require.LessOrEqualf(t, relErr, 1e-4, "%s dim=%d index=%d: got %v want %v relErr=%v", kernel.name, length, index, got[index], want[index], relErr)
					}
				})
			}
		})
	}
}
