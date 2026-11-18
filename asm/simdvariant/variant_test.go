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

package simdvariant

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"piko.sh/asmgen"
)

func TestVariantString(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name     string
		expected string
		variant  Variant
	}{
		{name: "sse", variant: SSE, expected: "SSE"},
		{name: "avx2", variant: AVX2, expected: "AVX2"},
		{name: "neon", variant: NEON, expected: "NEON"},
		{name: "simd128", variant: SIMD128, expected: "SIMD128"},
		{name: "out of range", variant: Variant(200), expected: "Variant(200)"},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.expected, testCase.variant.String())
		})
	}
}

func TestUnsupportedRecordsTheFailure(t *testing.T) {
	t.Parallel()

	emitter := asmgen.NewEmitter()
	Unsupported(emitter, "EmitKernel addI32", NEON)
	err := emitter.Err()
	require.ErrorIs(t, err, ErrUnknownVariant)
	require.ErrorIs(t, err, asmgen.ErrHandlerEmission)
	assert.Contains(t, err.Error(), "NEON for EmitKernel addI32")
}

func TestVectorBytes(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name    string
		variant Variant
		want    int
	}{
		{name: "AVX2 is 256 bits", variant: AVX2, want: 32},
		{name: "SSE is 128 bits", variant: SSE, want: 16},
		{name: "NEON is 128 bits", variant: NEON, want: 16},
		{name: "SIMD128 is 128 bits", variant: SIMD128, want: 16},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.want, testCase.variant.VectorBytes())
		})
	}
}
