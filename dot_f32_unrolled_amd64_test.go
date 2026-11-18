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
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/require"
	"golang.org/x/sys/cpu"
)

func TestDotF32KernelBoundariesAMD64(t *testing.T) {
	t.Parallel()

	kernels := []struct {
		function  func(a, b []float32) float32
		name      string
		supported bool
	}{
		{function: dotF32SSE, name: "SSE", supported: true},
		{function: dotF32AVX2, name: "AVX2", supported: cpu.X86.HasAVX2},
	}

	for _, kernel := range kernels {
		t.Run(kernel.name, func(t *testing.T) {
			t.Parallel()
			if !kernel.supported {
				t.Skip("the CPU lacks the kernel's instruction set")
			}
			for _, length := range productionDotBoundaryDims {
				t.Run(fmt.Sprintf("dim=%d", length), func(t *testing.T) {
					t.Parallel()
					rng := rand.New(rand.NewPCG(uint64(length)*0x9E3779B97F4A7C15+2, 0xCAFEF00DBEEFFACE))
					a := make([]float32, length)
					b := make([]float32, length)
					for index := range a {
						a[index] = rng.Float32()*2 - 1
						b[index] = rng.Float32()*2 - 1
					}
					want := scalarDotF32(a, b)
					got := kernel.function(a, b)
					tolerance := productionDotTolerance(a, b)
					require.InDeltaf(t, want, got, tolerance, "%s dim=%d: got %v want %v (tol %v)", kernel.name, length, got, want, tolerance)
				})
			}
		})
	}
}
