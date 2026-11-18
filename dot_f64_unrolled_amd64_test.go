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

func TestDotF64KernelBoundariesAMD64(t *testing.T) {
	t.Parallel()

	kernels := []struct {
		function  func(a, b []float64) float64
		name      string
		supported bool
	}{
		{function: dotF64SSE, name: "SSE", supported: true},
		{function: dotF64AVX2FMA, name: "AVX2+FMA", supported: cpu.X86.HasAVX2 && cpu.X86.HasFMA},
	}

	for _, kernel := range kernels {
		t.Run(kernel.name, func(t *testing.T) {
			t.Parallel()
			if !kernel.supported {
				t.Skip("the CPU lacks the kernel's instruction set")
			}
			for _, length := range dotF64UnrolledBoundaryDims {
				t.Run(fmt.Sprintf("dim=%d", length), func(t *testing.T) {
					t.Parallel()
					rng := rand.New(rand.NewPCG(uint64(length)*0x9E3779B97F4A7C15+3, 0xDEADBEEFCAFEBABE))
					a := make([]float64, length)
					b := make([]float64, length)
					for index := range a {
						a[index] = rng.Float64()*2 - 1
						b[index] = rng.Float64()*2 - 1
					}
					want := kahanDotF64(a, b)
					got := kernel.function(a, b)
					tolerance := math.Max(1e-9, math.Abs(want)*1e-12)
					require.InDeltaf(t, want, got, tolerance, "%s dim=%d: got %v want %v (diff=%g, tol=%g)", kernel.name, length, got, want, math.Abs(got-want), tolerance)
				})
			}
		})
	}
}
