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

package asmgen_arch_arm64

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"piko.sh/asmgen"

	"piko.sh/vectormaths/asm/simdvariant"
)

func emitToString(fn func(arch *VectormathsARM64Arch, emitter *asmgen.Emitter)) string {
	emitter := asmgen.NewEmitter()
	arch := New()
	fn(arch, emitter)
	return emitter.String()
}

func TestEmitDotProductNEON(t *testing.T) {
	output := emitToString(func(arch *VectormathsARM64Arch, emitter *asmgen.Emitter) {
		arch.EmitDotProduct(emitter, simdvariant.NEON)
	})

	assert.Contains(t, output, "VLD1")
	assert.Contains(t, output, "VFMLA")
	assert.Contains(t, output, "VFADDP V0.S4, V0.S4, V0.S4", "expected FADDP.4S")
	assert.Contains(t, output, "FMOVS")
	assert.Contains(t, output, "RET")
}

func TestEmitEuclideanDistanceSquaredNEON(t *testing.T) {
	output := emitToString(func(arch *VectormathsARM64Arch, emitter *asmgen.Emitter) {
		arch.EmitEuclideanDistanceSquared(emitter, simdvariant.NEON)
	})

	assert.Contains(t, output, "VLD1")
	assert.Contains(t, output, "VFSUB V2.S4, V1.S4, V1.S4", "expected FSUB V1.4S, V1.4S, V2.4S")
	assert.Contains(t, output, "VFMLA")
	assert.Contains(t, output, "RET")
}

func TestEmitNormaliseNEON(t *testing.T) {
	output := emitToString(func(arch *VectormathsARM64Arch, emitter *asmgen.Emitter) {
		arch.EmitNormalise(emitter, simdvariant.NEON)
	})

	assert.Contains(t, output, "FSQRTS")
	assert.Contains(t, output, "FMOVS $1.0")
	assert.Contains(t, output, "VDUP V1.S[0], V1.S4", "expected DUP V1.4S, V1.S[0]")
	assert.Contains(t, output, "VFMUL V1.S4, V2.S4, V2.S4", "expected FMUL V2.4S, V2.4S, V1.4S")
	assert.Contains(t, output, "RET")
}

func TestEmitDotF64NEON(t *testing.T) {
	output := emitToString(func(arch *VectormathsARM64Arch, emitter *asmgen.Emitter) {
		arch.EmitDotF64(emitter, simdvariant.NEON)
	})

	assert.Contains(t, output, "VLD1")
	assert.Contains(t, output, "VFMLA V2.D2, V1.D2, V0.D2", "expected FMLA V0.2D, V1.2D, V2.2D")
	assert.Contains(t, output, "VFMLA V2.D2, V1.D2, V4.D2", "expected FMLA V4.2D, V1.2D, V2.2D")
	assert.Contains(t, output, "VFADDP V0.D2, V0.D2, V0.D2", "expected FADDP.2D")
	assert.Contains(t, output, "FMOVD")
	assert.Contains(t, output, "RET")
}

func TestEmitScaleF64NEON(t *testing.T) {
	output := emitToString(func(arch *VectormathsARM64Arch, emitter *asmgen.Emitter) {
		arch.EmitScaleF64(emitter, simdvariant.NEON)
	})

	assert.Contains(t, output, "VLD1")
	assert.Contains(t, output, "VST1")
	assert.Contains(t, output, "VDUP V7.D[0], V7.D2", "expected DUP V7.2D, V7.D[0]")
	assert.Contains(t, output, "VFMUL V7.D2, V0.D2, V0.D2", "expected FMUL.2D for V0, V0, V7")
	assert.Contains(t, output, "RET")
}

func TestNEONThreeSame(t *testing.T) {
	t.Parallel()

	assert.Equal(t, "V2.D2, V1.D2, V0.D2", neonThreeSame("D2", 0, 1, 2), "FMLA V0.2D,V1.2D,V2.2D")
	assert.Equal(t, "V7.D2, V0.D2, V0.D2", neonThreeSame("D2", 0, 0, 7), "FMUL V0.2D,V0.2D,V7.2D")
	assert.Equal(t, "V10.S4, V0.S4, V0.S4", neonThreeSame("S4", 0, 0, 10), "FADD V0.4S,V0.4S,V10.4S")
}

func TestEmitRecordsUnsupportedVariants(t *testing.T) {
	t.Parallel()

	emitters := map[string]func(arch *VectormathsARM64Arch, emitter *asmgen.Emitter, variant simdvariant.Variant){
		"EmitDotProduct":               (*VectormathsARM64Arch).EmitDotProduct,
		"EmitEuclideanDistanceSquared": (*VectormathsARM64Arch).EmitEuclideanDistanceSquared,
		"EmitNormalise":                (*VectormathsARM64Arch).EmitNormalise,
		"EmitAdd":                      (*VectormathsARM64Arch).EmitAdd,
		"EmitDotF64":                   (*VectormathsARM64Arch).EmitDotF64,
		"EmitScaleF64":                 (*VectormathsARM64Arch).EmitScaleF64,
	}
	for name, emit := range emitters {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			emitter := asmgen.NewEmitter()
			emit(New(), emitter, simdvariant.SSE)
			require.ErrorIs(t, emitter.Err(), simdvariant.ErrUnknownVariant)
			assert.Contains(t, emitter.Err().Error(), name)
			assert.Zero(t, emitter.Len(), "an unsupported variant must not emit a body")
		})
	}
}

func TestParseVectorRegister(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name     string
		register string
		expected uint8
		valid    bool
	}{
		{name: "lowest", register: "V0", expected: 0, valid: true},
		{name: "two digits", register: "V10", expected: 10, valid: true},
		{name: "highest", register: "V31", expected: 31, valid: true},
		{name: "out of range", register: "V32", expected: 0, valid: false},
		{name: "beyond a byte", register: "V300", expected: 0, valid: false},
		{name: "wrong bank", register: "R1", expected: 0, valid: false},
		{name: "no digits", register: "V", expected: 0, valid: false},
		{name: "bad digit", register: "V1x", expected: 0, valid: false},
		{name: "signed", register: "V-1", expected: 0, valid: false},
		{name: "empty", register: "", expected: 0, valid: false},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			index, err := parseVectorRegister(testCase.register)
			if !testCase.valid {
				require.ErrorIs(t, err, ErrInvalidRegister)
				emitter := asmgen.NewEmitter()
				_, ok := vectorRegisterIndex(emitter, testCase.register)
				assert.False(t, ok)
				require.ErrorIs(t, emitter.Err(), ErrInvalidRegister)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, testCase.expected, index)
		})
	}
}

func TestInvalidRegistersStopEmission(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		emit func(emitter *asmgen.Emitter)
		name string
	}{
		{name: "f32 fold", emit: func(emitter *asmgen.Emitter) { foldF32NEON(emitter, []string{"V0", "V99"}) }},
		{name: "dot f64 fold", emit: func(emitter *asmgen.Emitter) { dotF64NEONFold(emitter, []string{"V0", "W"}) }},
		{name: "scale slot past the registers", emit: func(emitter *asmgen.Emitter) { scaleF64NEONSlotBody(emitter, 64) }},
		{name: "scale slot negative", emit: func(emitter *asmgen.Emitter) { scaleF64NEONSlotBody(emitter, -16) }},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			emitter := asmgen.NewEmitter()
			testCase.emit(emitter)
			require.ErrorIs(t, emitter.Err(), ErrInvalidRegister)
		})
	}
}

func TestEveryKernelEmitsACompleteBody(t *testing.T) {
	t.Parallel()

	emitters := map[string]func(arch *VectormathsARM64Arch, emitter *asmgen.Emitter, variant simdvariant.Variant){
		"EmitDotProduct":               (*VectormathsARM64Arch).EmitDotProduct,
		"EmitEuclideanDistanceSquared": (*VectormathsARM64Arch).EmitEuclideanDistanceSquared,
		"EmitNormalise":                (*VectormathsARM64Arch).EmitNormalise,
		"EmitAdd":                      (*VectormathsARM64Arch).EmitAdd,
		"EmitDotF64":                   (*VectormathsARM64Arch).EmitDotF64,
		"EmitScaleF64":                 (*VectormathsARM64Arch).EmitScaleF64,
	}
	for _, variant := range []simdvariant.Variant{simdvariant.NEON} {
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

func TestEmitDotPartialsF64NEON(t *testing.T) {
	output := emitToString(func(arch *VectormathsARM64Arch, emitter *asmgen.Emitter) {
		arch.EmitDotPartialsF64(emitter, simdvariant.NEON)
	})

	assert.NotContains(t, output, "VFMLA", "each product must be rounded before it is added")
	assert.Contains(t, output, "VFMUL V24.D2, V0.D2, V0.D2", "expected FMUL V0.2D, V0.2D, V24.2D")
	assert.Contains(t, output, "VFADD V0.D2, V16.D2, V16.D2", "expected FADD V16.2D, V16.2D, V0.2D")
	assert.Contains(t, output, "VST1.P [V20.D2, V21.D2, V22.D2, V23.D2], 64(R4)")
	assert.Contains(t, output, "RET")

	emitter := asmgen.NewEmitter()
	New().EmitDotPartialsF64(emitter, simdvariant.AVX2)
	require.ErrorIs(t, emitter.Err(), simdvariant.ErrUnknownVariant)
}
