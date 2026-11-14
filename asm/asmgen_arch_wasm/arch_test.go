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
	"piko.sh/vectormaths/asm/simdvariant"
)

var (
	emitters = map[string]func(arch *vmwasm.VectormathsWASMArch, e *asmgen.Emitter, variant simdvariant.Variant){
		"dotF32":          (*vmwasm.VectormathsWASMArch).EmitDotProduct,
		"euclidSqF32Kern": (*vmwasm.VectormathsWASMArch).EmitEuclideanDistanceSquared,
		"normaliseF32":    (*vmwasm.VectormathsWASMArch).EmitNormalise,
		"sumF64Kern":      (*vmwasm.VectormathsWASMArch).EmitSum,
		"addF64Kern":      (*vmwasm.VectormathsWASMArch).EmitAdd,
		"dotF64Kern":      (*vmwasm.VectormathsWASMArch).EmitDotF64,
		"scaleF64Kern":    (*vmwasm.VectormathsWASMArch).EmitScaleF64,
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
				require.NoError(t, arch.ValidateHandler(kernel, emitter.String()), kernel)
				assert.True(t, strings.HasSuffix(emitter.String(), "\tRET\n"), kernel)
			}
		})
	}
}

func TestTheWasmKernelsMatchTheCommittedAssembly(t *testing.T) {
	t.Parallel()

	writer := asmgen.NewMemoryFileSystem()
	architectures := []vmasm.VectormathsArchitecturePort{vmwasm.New()}
	require.NoError(t, asmgen.GenerateFiles(writer, architectures, vmasm.FileGroups(), nil, nil))
	paths := writer.Paths()
	require.Len(t, paths, len(emitters))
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

func afterBuildLine(text string) string {
	_, rest, _ := strings.Cut(text, "//go:build")
	return rest
}
