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
	"os"
	"testing"

	"github.com/stretchr/testify/require"
	"golang.org/x/sys/cpu"
)

var (
	dispatchModes = []dispatchMode{
		{name: "SSE", avx2: false, fma: false, supported: true},
		{name: "AVX2", avx2: true, fma: false, supported: cpu.X86.HasAVX2},
		{name: "AVX2+FMA", avx2: true, fma: true, supported: cpu.X86.HasAVX2 && cpu.X86.HasFMA},
	}
)

type dispatchMode struct {
	name      string
	avx2      bool
	fma       bool
	supported bool
}

func forceDispatch(t *testing.T, flag *bool, enabled bool) {
	t.Helper()
	previous := *flag
	*flag = enabled
	t.Cleanup(func() { *flag = previous })
}

func forceDispatchMode(t *testing.T, mode dispatchMode) {
	t.Helper()
	if !mode.supported {
		t.Skipf("the CPU cannot run the %s kernels", mode.name)
	}
	forceDispatch(t, &hasAVX2, mode.avx2)
	forceDispatch(t, &hasFMA, mode.fma)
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

func testVectorsF64() ([]float64, []float64) {
	a := make([]float64, 23)
	b := make([]float64, 23)
	for index := range a {
		a[index] = float64(index%7) - 3
		b[index] = float64(index%5) + 0.25
	}
	return a, b
}

func TestTheRequestedCPUModelIsTheOneRunning(t *testing.T) {
	switch model := os.Getenv("VECTORMATHS_EXPECT_CPU"); model {
	case "":
		t.Skip("no CPU model requested")
	case "avx2-nofma":
		require.True(t, cpu.X86.HasAVX2, "the AVX2 kernels must run on this model")
		require.False(t, cpu.X86.HasFMA, "this model must lack FMA")
		require.True(t, hasAVX2, "the AVX2 kernels must be selected without FMA")
		require.False(t, hasFMA, "the FMA kernels must not be selected")
	default:
		t.Fatalf("unknown CPU model %q", model)
	}
}
