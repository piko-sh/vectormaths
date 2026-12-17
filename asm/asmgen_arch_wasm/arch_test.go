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

package asmgen_arch_wasm_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"piko.sh/asmgen"

	vmasm "piko.sh/vectormaths/asm"
	vmwasm "piko.sh/vectormaths/asm/asmgen_arch_wasm"
	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

var (
	emitters = map[string]func(arch *vmwasm.VectormathsWASMArch, e *asmgen.Emitter, variant simdvariant.Variant){
		"dotF32":          (*vmwasm.VectormathsWASMArch).EmitDotProduct,
		"euclidSqF32Kern": (*vmwasm.VectormathsWASMArch).EmitEuclideanDistanceSquared,
		"normaliseF32":    (*vmwasm.VectormathsWASMArch).EmitNormalise,
		"addF64Kern":      (*vmwasm.VectormathsWASMArch).EmitAdd,
		"dotF64Kern":      (*vmwasm.VectormathsWASMArch).EmitDotF64,
		"scaleF64Kern":    (*vmwasm.VectormathsWASMArch).EmitScaleF64,
		"dotPartialsF64":  (*vmwasm.VectormathsWASMArch).EmitDotPartialsF64,
	}
)

func TestKernelsEmitOnlyForTheSIMD128Variant(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name    string
		variant simdvariant.Variant
		emits   bool
	}{
		{name: "SIMD128", variant: simdvariant.SIMD128, emits: true},
		{name: "NEON is rejected", variant: simdvariant.NEON, emits: false},
		{name: "AVX2 is rejected", variant: simdvariant.AVX2, emits: false},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			arch := vmwasm.New()
			for kernel, emit := range emitters {
				emitter := asmgen.NewEmitter()
				emit(arch, emitter, testCase.variant)
				assert.Equal(t, testCase.emits, emitter.Len() > 0, kernel)
				if !testCase.emits {
					require.ErrorIs(t, emitter.Err(), simdvariant.ErrUnknownVariant, kernel)
					continue
				}
				require.NoError(t, emitter.Err(), kernel)
				require.NoError(t, arch.ValidateHandler(t.Context(), kernel, emitter.String()), kernel)
				assert.True(t, strings.HasSuffix(emitter.String(), "\tRET\n"), kernel)
			}
		})
	}
}

func TestTheWasmKernelsMatchTheCommittedAssembly(t *testing.T) {
	t.Parallel()

	writer := asmgen.NewMemoryFileSystem()
	architectures := []vmasm.VectormathsArchitecturePort{vmwasm.New()}
	require.NoError(t, asmgen.GenerateFiles(t.Context(), writer, architectures, vmasm.FileGroups(), nil, nil))
	paths := writer.Paths()
	require.Len(t, paths, len(emitters)+len(vmasm.KernelFamilies()))
	for _, path := range paths {
		t.Run(path, func(t *testing.T) {
			t.Parallel()
			generated, _ := writer.File(path)
			committed, err := os.ReadFile(filepath.Join("..", "..", path))
			require.NoError(t, err)
			assert.Equal(t, afterBuildLine(string(committed)), afterBuildLine(string(generated)))
			assert.Contains(t, string(generated), "//go:build !safe && js && !nosimd && wasm\n")
		})
	}
}

func TestParametricKernelsValidate(t *testing.T) {
	t.Parallel()

	arch := vmwasm.New()
	emitted := 0
	for _, spec := range kernel.Catalogue() {
		if !arch.SupportsKernel(spec, simdvariant.SIMD128) {
			continue
		}
		emitted++
		emitter := asmgen.NewEmitter()
		arch.EmitKernel(emitter, spec, simdvariant.SIMD128)
		require.NoError(t, emitter.Err(), spec.Name())
		require.NoError(t, arch.ValidateHandler(t.Context(), spec.Name(), emitter.String()), spec.Name())
		assert.True(t, strings.HasSuffix(emitter.String(), "\tRET\n"), spec.Name())
	}
	assert.Greater(t, emitted, 300)
}

func TestParametricKernelsRejectOtherVariants(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name    string
		spec    kernel.Spec
		variant simdvariant.Variant
	}{
		{name: "AVX2 add", spec: kernel.Spec{Shape: kernel.Binary, Op: kernel.OpAdd, Lane: kernel.I32, From: kernel.I32}, variant: simdvariant.AVX2},
		{name: "byte multiply has no SIMD128 form", spec: kernel.Spec{Shape: kernel.Binary, Op: kernel.OpMul, Lane: kernel.I8, From: kernel.I8}, variant: simdvariant.SIMD128},
		{name: "integer square root", spec: kernel.Spec{Shape: kernel.Unary, Op: kernel.OpSqrt, Lane: kernel.I32, From: kernel.I32}, variant: simdvariant.SIMD128},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			arch := vmwasm.New()
			assert.False(t, arch.SupportsKernel(testCase.spec, testCase.variant))
			emitter := asmgen.NewEmitter()
			arch.EmitKernel(emitter, testCase.spec, testCase.variant)
			require.ErrorIs(t, emitter.Err(), simdvariant.ErrUnknownVariant)
		})
	}
}

func afterBuildLine(text string) string {
	_, rest, _ := strings.Cut(text, "//go:build")
	return rest
}
