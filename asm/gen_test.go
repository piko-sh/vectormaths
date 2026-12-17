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

package asm

import (
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"piko.sh/asmgen"

	vectormaths_amd64 "piko.sh/vectormaths/asm/asmgen_arch_amd64"
	vectormaths_arm64 "piko.sh/vectormaths/asm/asmgen_arch_arm64"
	vectormaths_wasm "piko.sh/vectormaths/asm/asmgen_arch_wasm"
)

var (
	fusedMnemonics = regexp.MustCompile(`(?m)^\s+(V?F(N?M(ADD|SUB|LA|LS))[A-Z0-9.]*|F(32x4|64x2)Relaxed[A-Za-z]*)\s`)
	textDirective  = regexp.MustCompile(`^TEXT \x{00b7}(\w+)\(SB\)`)
	fusedKernels   = map[string]struct{}{
		"asm_dot_f32_arm64.s dotF32":                   {},
		"asm_dot_f64_arm64.s dotF64Kern":               {},
		"asm_euclid_sq_f32_arm64.s euclidSqF32Kern":    {},
		"asm_normalise_f32_arm64.s normaliseF32":       {},
		"asm_dot_f64_amd64.s dotF64AVX2FMA":            {},
		"asm_euclid_sq_f32_amd64.s euclidSqF32AVX2FMA": {},
	}
)

func TestOnlyTheDefaultReductionKernelsFuseAMultiplyWithAnAdd(t *testing.T) {
	t.Parallel()

	writer := asmgen.NewMemoryFileSystem()
	architectures := []VectormathsArchitecturePort{vectormaths_amd64.New(), vectormaths_arm64.New(), vectormaths_wasm.New()}
	require.NoError(t, asmgen.GenerateFiles(t.Context(), writer, architectures, FileGroups(), nil, nil))
	paths := writer.Paths()
	require.NotEmpty(t, paths)
	fusing := map[string]bool{}
	for _, path := range paths {
		content, ok := writer.File(path)
		require.True(t, ok, path)
		for kernel, fused := range fusedInstructionsByKernel(string(content)) {
			key := filepath.Base(path) + " " + kernel
			_, allowed := fusedKernels[key]
			if !allowed {
				assert.Empty(t, fused, "%s uses fused multiply-add", key)
				continue
			}
			fusing[key] = len(fused) > 0
		}
	}
	for key := range fusedKernels {
		assert.True(t, fusing[key], "%s should accumulate with fused multiply-add", key)
	}
}

func TestTheFusedPatternRecognisesEveryFusedForm(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name  string
		line  string
		fused bool
	}{
		{name: "AVX2 packed double", line: "\tVFMADD231PD Y1, Y2, Y0 \n", fused: true},
		{name: "AVX2 scalar single", line: "\tVFMADD231SS X1, X2, X0 \n", fused: true},
		{name: "AVX2 negated", line: "\tVFNMSUB213PS Y1, Y2, Y0 \n", fused: true},
		{name: "NEON vector", line: "\tVFMLA V1.S4, V2.S4, V0.S4 \n", fused: true},
		{name: "NEON scalar", line: "\tFMADDS F1, F2, F3, F0 \n", fused: true},
		{name: "wasm relaxed", line: "\tF32x4RelaxedMadd \n", fused: true},
		{name: "separate multiply", line: "\tVMULPD Y1, Y2, Y0 \n", fused: false},
		{name: "separate add", line: "\tVFADD V1.S4, V2.S4, V0.S4 \n", fused: false},
		{name: "minimum", line: "\tVFMIN V1.S4, V2.S4, V0.S4 \n", fused: false},
		{name: "move", line: "\tFMOVD F1, F0 \n", fused: false},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.fused, fusedMnemonics.MatchString(testCase.line))
		})
	}
}

func TestFusedInstructionsAreAttributedToTheirKernel(t *testing.T) {
	t.Parallel()

	source := "TEXT \u00b7plain(SB), NOSPLIT, $0-8\n\tVMULPD Y1, Y2, Y0 \nTEXT \u00b7fused(SB), NOSPLIT, $0-8\n\tVFMADD231PD Y1, Y2, Y0 \n"
	byKernel := fusedInstructionsByKernel(source)
	assert.Empty(t, byKernel["plain"])
	assert.Len(t, byKernel["fused"], 1)
}

func fusedInstructionsByKernel(source string) map[string][]string {
	byKernel := map[string][]string{}
	kernel := ""
	for line := range strings.Lines(source) {
		if match := textDirective.FindStringSubmatch(line); match != nil {
			kernel = match[1]
			byKernel[kernel] = nil
			continue
		}
		if fusedMnemonics.MatchString(line) {
			byKernel[kernel] = append(byKernel[kernel], strings.TrimSpace(line))
		}
	}
	return byKernel
}
