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

package asmgen_arch_arm64_test

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"piko.sh/asmgen"

	vmarm64 "piko.sh/vectormaths/asm/asmgen_arch_arm64"
	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

func TestParametricKernelsEmit(t *testing.T) {
	t.Parallel()

	arch := vmarm64.New()
	variants := []simdvariant.Variant{simdvariant.NEON}
	if simdvariant.NEON == simdvariant.SSE {
		variants = append(variants, simdvariant.AVX2)
	}
	emitted := 0
	for _, variant := range variants {
		for _, spec := range kernel.Catalogue() {
			if !arch.SupportsKernel(spec, variant) {
				continue
			}
			emitted++
			emitter := asmgen.NewEmitter()
			arch.EmitKernel(emitter, spec, variant)
			require.NoError(t, emitter.Err(), spec.Name())
			assert.Contains(t, emitter.String(), "\tRET\n", spec.Name())
		}
	}
	assert.Greater(t, emitted, 300)
}

func TestParametricKernelsRejectForeignVariants(t *testing.T) {
	t.Parallel()

	arch := vmarm64.New()
	spec := kernel.Spec{Shape: kernel.Binary, Op: kernel.OpAdd, Lane: kernel.I32, From: kernel.I32}
	assert.False(t, arch.SupportsKernel(spec, simdvariant.SIMD128))
	emitter := asmgen.NewEmitter()
	arch.EmitKernel(emitter, spec, simdvariant.SIMD128)
	require.ErrorIs(t, emitter.Err(), simdvariant.ErrUnknownVariant)
}
