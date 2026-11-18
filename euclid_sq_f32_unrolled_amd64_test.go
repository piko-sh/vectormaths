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

func TestEuclidSqF32KernelBoundariesAMD64(t *testing.T) {
	t.Parallel()

	kernels := []struct {
		function  func(a, b []float32) float32
		name      string
		supported bool
	}{
		{function: euclidSqF32SSE, name: "SSE", supported: true},
		{function: euclidSqF32AVX2FMA, name: "AVX2+FMA", supported: cpu.X86.HasAVX2 && cpu.X86.HasFMA},
	}

	for _, kernel := range kernels {
		t.Run(kernel.name, func(t *testing.T) {
			t.Parallel()
			if !kernel.supported {
				t.Skip("the CPU lacks the kernel's instruction set")
			}
			for _, length := range euclidSqUnrolledBoundaryDims {
				t.Run(fmt.Sprintf("dim=%d", length), func(t *testing.T) {
					t.Parallel()
					rng := rand.New(rand.NewPCG(uint64(length)*0x9E3779B97F4A7C15+4, 0xCAFEF00DBEEFFACE))
					a := make([]float32, length)
					b := make([]float32, length)
					for index := range a {
						a[index] = rng.Float32()*2 - 1
						b[index] = rng.Float32()*2 - 1
					}
					want := scalarEuclidSqF32(a, b)
					got := kernel.function(a, b)
					tolerance := float32(math.Max(1e-4, math.Abs(float64(want))*1e-5))
					require.InDeltaf(t, want, got, float64(tolerance), "%s dim=%d: got %v want %v (tol %v)", kernel.name, length, got, want, tolerance)
				})
			}
		})
	}
}
