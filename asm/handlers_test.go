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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"piko.sh/asmgen"

	"piko.sh/vectormaths/asm/kernel"
)

func TestVectormathsFileGroupsReturnsAllExpectedGroups(t *testing.T) {
	groups := FileGroups()

	require.Len(t, groups, 11, "expected 7 hand-written file groups and 4 parametric kernel families")

	expectedBaseNames := []string{
		"asm_dot_f32",
		"asm_euclid_sq_f32",
		"asm_normalise_f32",
		"asm_add_f64",
		"asm_dot_f64",
		"asm_scale_f64",
		"asm_dot_partials_f64",
		"asm_lanes_binary",
		"asm_lanes_unary",
		"asm_lanes_reduce",
		"asm_lanes_convert",
	}

	for index, group := range groups {
		assert.Equal(t, expectedBaseNames[index], group.BaseName, "group %d base name mismatch", index)
	}
}

func TestAllVectormathsHandlersHaveRequiredFields(t *testing.T) {
	groups := FileGroups()

	for _, group := range groups {
		for index, handler := range group.Handlers {
			t.Run(group.BaseName+"/"+handler.Name, func(t *testing.T) {
				assert.NotEmpty(t, handler.Name, "handler %d in %s has empty Name", index, group.BaseName)

				hasComment := handler.Comment != "" || handler.CommentFunction != nil
				assert.True(t, hasComment, "handler %q in %s has neither Comment nor CommentFunction", handler.Name, group.BaseName)

				assert.NotEmpty(t, handler.FrameSize, "handler %q in %s has empty FrameSize", handler.Name, group.BaseName)
				assert.NotEmpty(t, handler.Flags, "handler %q in %s has empty Flags", handler.Name, group.BaseName)
				assert.NotNil(t, handler.Emit, "handler %q in %s has nil Emit", handler.Name, group.BaseName)
			})
		}
	}
}

func TestVectormathsHandlerCounts(t *testing.T) {
	groups := FileGroups()

	expectedCounts := map[string]int{
		"asm_dot_f32":          4,
		"asm_euclid_sq_f32":    4,
		"asm_normalise_f32":    4,
		"asm_add_f64":          4,
		"asm_dot_f64":          4,
		"asm_scale_f64":        4,
		"asm_dot_partials_f64": 4,
		"asm_lanes_binary":     462 + 237 + 237,
		"asm_lanes_unary":      104 + 56 + 56,
		"asm_lanes_reduce":     98 + 52 + 52,
		"asm_lanes_convert":    65 + 46 + 46,
	}

	for _, group := range groups {
		expected, exists := expectedCounts[group.BaseName]
		require.True(t, exists, "unexpected group %s", group.BaseName)
		assert.Equal(t, expected, len(group.Handlers), "handler count mismatch for %s", group.BaseName)
	}
}

func TestVectormathsFrameSizes(t *testing.T) {
	groups := FileGroups()

	expectedFrameSize := map[string]string{
		"asm_dot_f32":          "$0-52",
		"asm_euclid_sq_f32":    "$0-52",
		"asm_normalise_f32":    "$0-28",
		"asm_add_f64":          "$0-72",
		"asm_dot_f64":          "$0-56",
		"asm_scale_f64":        "$0-32",
		"asm_dot_partials_f64": "$0-72",
	}

	for _, group := range groups {
		if _, fixed := expectedFrameSize[group.BaseName]; !fixed {
			continue
		}
		for _, handler := range group.Handlers {
			t.Run(handler.Name, func(t *testing.T) {
				want := expectedFrameSize[group.BaseName]
				assert.Equal(t, want, handler.FrameSize, "expected %s for %s", want, handler.Name)
			})
		}
	}
}

func TestParametricKernelFrameSizes(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name  string
		frame string
		spec  kernel.Spec
	}{
		{name: "binary", spec: kernel.Spec{Shape: kernel.Binary, Op: kernel.OpAdd, Lane: kernel.I32, From: kernel.I32}, frame: "$0-72"},
		{name: "integer scalar", spec: kernel.Spec{Shape: kernel.BinaryScalar, Op: kernel.OpAdd, Lane: kernel.I8, From: kernel.I8}, frame: "$0-56"},
		{name: "float32 scalar is not padded", spec: kernel.Spec{Shape: kernel.BinaryScalar, Op: kernel.OpMul, Lane: kernel.F32, From: kernel.F32}, frame: "$0-52"},
		{name: "unary", spec: kernel.Spec{Shape: kernel.Unary, Op: kernel.OpNeg, Lane: kernel.I16, From: kernel.I16}, frame: "$0-48"},
		{name: "select", spec: kernel.Spec{Shape: kernel.Select, Op: kernel.OpNone, Lane: kernel.I64, From: kernel.I64}, frame: "$0-96"},
		{name: "fill float32", spec: kernel.Spec{Shape: kernel.Fill, Op: kernel.OpNone, Lane: kernel.F32, From: kernel.F32}, frame: "$0-28"},
		{name: "count", spec: kernel.Spec{Shape: kernel.CountZero, Op: kernel.OpNone, Lane: kernel.I32, From: kernel.I32}, frame: "$0-32"},
		{name: "translate", spec: kernel.Spec{Shape: kernel.Translate, Op: kernel.OpNone, Lane: kernel.U8, From: kernel.U8}, frame: "$0-56"},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			handler := parametricHandler(testCase.spec, kernelTargets()[0])
			assert.Equal(t, testCase.frame, handler.FrameSize)
		})
	}
}

func TestKernelFrameSizeRejectsAnInvalidSignature(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		wantErr   error
		name      string
		want      string
		arguments []asmgen.Parameter
		results   []asmgen.Parameter
	}{
		{name: "valid", arguments: []asmgen.Parameter{{Name: "dst", Kind: asmgen.ParameterSlice}}, want: "$0-24"},
		{name: "empty name", arguments: []asmgen.Parameter{{Name: "", Kind: asmgen.ParameterSlice}}, wantErr: asmgen.ErrInvalidParameter},
		{name: "unknown kind", arguments: []asmgen.Parameter{{Name: "dst", Kind: asmgen.ParameterKind(255)}}, wantErr: asmgen.ErrInvalidParameter},
		{name: "duplicate slot", arguments: []asmgen.Parameter{{Name: "dst", Kind: asmgen.ParameterWord}}, results: []asmgen.Parameter{{Name: "dst", Kind: asmgen.ParameterWord}}, wantErr: asmgen.ErrInvalidParameter},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			frameSize, err := kernelFrameSize(testCase.arguments, testCase.results)
			if testCase.wantErr != nil {
				require.ErrorIs(t, err, testCase.wantErr)
				assert.Empty(t, frameSize)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, testCase.want, frameSize)
		})
	}
}

func TestKernelHandlerFailsGenerationWhenItsFrameCannotBeLaidOut(t *testing.T) {
	t.Parallel()

	_, frameErr := kernelFrameSize([]asmgen.Parameter{{Name: "", Kind: asmgen.ParameterSlice}}, nil)
	require.Error(t, frameErr)
	spec := kernel.Spec{Shape: kernel.Binary, Op: kernel.OpAdd, Lane: kernel.I32, From: kernel.I32}
	target := kernelTargets()[0]
	group := asmgen.FileGroup[VectormathsArchitecturePort]{
		BaseName:        "asm_frame_failure",
		OutputDir:       vectormathsOutputDir,
		BuildConstraint: vectormathsBuildConstraint,
		Includes:        vectormathsIncludes,
		Handlers:        []asmgen.HandlerDefinition[VectormathsArchitecturePort]{kernelHandler(spec, target, "", frameErr)},
		Architectures:   []asmgen.Architecture{target.architecture},
	}

	writer := asmgen.NewMemoryFileSystem()
	err := asmgen.GenerateFiles(t.Context(), writer, []VectormathsArchitecturePort{target.port}, []asmgen.FileGroup[VectormathsArchitecturePort]{group}, nil, nil)

	require.ErrorIs(t, err, asmgen.ErrHandlerEmission)
	require.ErrorIs(t, err, asmgen.ErrInvalidParameter)
	assert.ErrorContains(t, err, spec.Symbol(target.variant))
	assert.Empty(t, writer.Paths())
}

func TestEmittedKernelsCoverEveryArchitecture(t *testing.T) {
	t.Parallel()

	counts := map[string]int{}
	for _, emitted := range EmittedKernels() {
		counts[string(emitted.Architecture)+"/"+emitted.Variant.String()]++
		if emitted.Variant.String() == "AVX2" {
			assert.Empty(t, emitted.Guard, "AVX2 kernels need no guard beyond hasAVX2: %s", emitted.Spec.Name())
		}
	}
	for _, target := range []string{"amd64/SSE", "amd64/AVX2", "arm64/NEON", "wasm/SIMD128"} {
		assert.Positive(t, counts[target], target)
	}
}
