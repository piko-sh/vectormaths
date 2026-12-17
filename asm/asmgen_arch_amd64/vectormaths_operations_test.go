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

package asmgen_arch_amd64

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"piko.sh/asmgen"

	"piko.sh/vectormaths/asm/simdvariant"
)

func emitToString(fn func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter)) string {
	emitter := asmgen.NewEmitter()
	arch := New()
	fn(arch, emitter)
	return emitter.String()
}

func TestEmitDotProductSSE(t *testing.T) {
	output := emitToString(func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter) {
		arch.EmitDotProduct(emitter, simdvariant.SSE)
	})

	assert.Contains(t, output, "XORPS")
	assert.Contains(t, output, "MOVUPS")
	assert.Contains(t, output, "MULPS")
	assert.Contains(t, output, "ADDPS")
	assert.Contains(t, output, "MOVHLPS")
	assert.Contains(t, output, "SHUFPS")
	assert.Contains(t, output, "RET")
}

func TestEmitDotProductAVX2(t *testing.T) {
	output := emitToString(func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter) {
		arch.EmitDotProduct(emitter, simdvariant.AVX2)
	})

	assert.Contains(t, output, "VMOVUPS")
	assert.Contains(t, output, "VMULPS")
	assert.Contains(t, output, "VADDPS")
	assert.Contains(t, output, "VEXTRACTF128")
	assert.Contains(t, output, "VZEROUPPER")
	assert.Contains(t, output, "RET")
}

func TestEmitEuclideanDistanceSquaredSSE(t *testing.T) {
	output := emitToString(func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter) {
		arch.EmitEuclideanDistanceSquared(emitter, simdvariant.SSE)
	})

	assert.Contains(t, output, "SUBPS")
	assert.Contains(t, output, "MULPS")
	assert.Contains(t, output, "RET")
}

func TestEmitEuclideanDistanceSquaredAVX2(t *testing.T) {
	output := emitToString(func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter) {
		arch.EmitEuclideanDistanceSquared(emitter, simdvariant.AVX2)
	})

	assert.Contains(t, output, "VSUBPS")
	assert.Contains(t, output, "VFMADD231PS")
	assert.Contains(t, output, "VZEROUPPER")
	assert.Contains(t, output, "RET")
}

func TestEmitNormaliseSSE(t *testing.T) {
	output := emitToString(func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter) {
		arch.EmitNormalise(emitter, simdvariant.SSE)
	})

	assert.Contains(t, output, "SQRTSS")
	assert.Contains(t, output, "DIVSS")
	assert.Contains(t, output, "SHUFPS")
	assert.Contains(t, output, "MULPS")
	assert.Contains(t, output, "RET")
}

func TestEmitNormaliseAVX2(t *testing.T) {
	output := emitToString(func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter) {
		arch.EmitNormalise(emitter, simdvariant.AVX2)
	})

	assert.Contains(t, output, "VSQRTSS")
	assert.Contains(t, output, "VDIVSS")
	assert.Contains(t, output, "VBROADCASTSS")
	assert.Contains(t, output, "VZEROUPPER")
	assert.Contains(t, output, "RET")
}

func TestEmitRecordsUnsupportedVariants(t *testing.T) {
	t.Parallel()

	emitters := map[string]func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter, variant simdvariant.Variant){
		"EmitDotProduct":               (*VectormathsAMD64Arch).EmitDotProduct,
		"EmitEuclideanDistanceSquared": (*VectormathsAMD64Arch).EmitEuclideanDistanceSquared,
		"EmitNormalise":                (*VectormathsAMD64Arch).EmitNormalise,
		"EmitAdd":                      (*VectormathsAMD64Arch).EmitAdd,
		"EmitDotF64":                   (*VectormathsAMD64Arch).EmitDotF64,
		"EmitScaleF64":                 (*VectormathsAMD64Arch).EmitScaleF64,
		"EmitDotPartialsF64":           (*VectormathsAMD64Arch).EmitDotPartialsF64,
	}
	for name, emit := range emitters {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			emitter := asmgen.NewEmitter()
			emit(New(), emitter, simdvariant.NEON)
			require.ErrorIs(t, emitter.Err(), simdvariant.ErrUnknownVariant)
			assert.Contains(t, emitter.Err().Error(), name)
			assert.Zero(t, emitter.Len(), "an unsupported variant must not emit a body")
		})
	}
}

func TestEveryKernelEmitsACompleteBody(t *testing.T) {
	t.Parallel()

	emitters := map[string]func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter, variant simdvariant.Variant){
		"EmitDotProduct":               (*VectormathsAMD64Arch).EmitDotProduct,
		"EmitEuclideanDistanceSquared": (*VectormathsAMD64Arch).EmitEuclideanDistanceSquared,
		"EmitNormalise":                (*VectormathsAMD64Arch).EmitNormalise,
		"EmitAdd":                      (*VectormathsAMD64Arch).EmitAdd,
		"EmitDotF64":                   (*VectormathsAMD64Arch).EmitDotF64,
		"EmitScaleF64":                 (*VectormathsAMD64Arch).EmitScaleF64,
		"EmitDotPartialsF64":           (*VectormathsAMD64Arch).EmitDotPartialsF64,
	}
	for _, variant := range []simdvariant.Variant{simdvariant.SSE, simdvariant.AVX2} {
		for name, emit := range emitters {
			t.Run(variant.String()+"/"+name, func(t *testing.T) {
				t.Parallel()
				emitter := asmgen.NewEmitter()
				emit(New(), emitter, variant)
				require.NoError(t, emitter.Err())
				assert.Contains(t, emitter.String(), "RET")
			})
		}
	}
}

func TestEmitDotPartialsF64RoundsEveryProduct(t *testing.T) {
	t.Parallel()

	for _, variant := range []simdvariant.Variant{simdvariant.SSE, simdvariant.AVX2} {
		output := emitToString(func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter) {
			arch.EmitDotPartialsF64(emitter, variant)
		})
		assert.NotContains(t, output, "FMADD", variant.String())
		assert.Contains(t, output, "MULPD", variant.String())
		assert.Contains(t, output, "ADDPD", variant.String())
	}
	avx := emitToString(func(arch *VectormathsAMD64Arch, emitter *asmgen.Emitter) {
		arch.EmitDotPartialsF64(emitter, simdvariant.AVX2)
	})
	assert.Contains(t, avx, "VMULPD  0(DX), Y0, Y0", "a is the first source of the multiply")
	assert.Contains(t, avx, "VADDPD  Y0, Y4, Y4", "the partial result is the first source of the add")
	assert.Contains(t, avx, "VZEROUPPER")
}
