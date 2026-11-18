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

package gowrap

import (
	"go/parser"
	"go/token"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFilesParseAndCarryTheirConstraints(t *testing.T) {
	t.Parallel()

	files, err := Files()
	require.NoError(t, err)
	constraints := map[string]string{
		"zlanes_amd64.go":   "//go:build !safe && !(js && wasm) && amd64",
		"zlanes_arm64.go":   "//go:build !safe && !(js && wasm) && arm64",
		"zlanes_wasm.go":    "//go:build !safe && js && wasm && !nosimd",
		"zlanes_generic.go": "//go:build safe || (js && wasm && nosimd) || (!(js && wasm) && !amd64 && !arm64)",
	}
	for _, file := range files {
		t.Run(file.Path, func(t *testing.T) {
			t.Parallel()
			_, parseErr := parser.ParseFile(token.NewFileSet(), file.Path, file.Content, parser.ParseComments)
			require.NoError(t, parseErr)
			assert.True(t, strings.HasPrefix(string(file.Content), generatedMarker))
			if constraint, ok := constraints[file.Path]; ok {
				assert.Contains(t, string(file.Content), constraint+"\n")
			}
		})
	}
}

func TestEveryFunctionHasAReference(t *testing.T) {
	t.Parallel()

	known := map[string]bool{}
	for _, each := range references() {
		known[each.name] = true
	}
	for _, each := range functions() {
		assert.True(t, known[each.reference], "%s uses %s", each.name, each.reference)
		assert.False(t, existingFunctions[each.name], each.name)
	}
}

func TestRenderingHelpers(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name string
		got  string
		want string
	}{
		{name: "parameters group by type", got: parameterList([]parameter{
			{name: "dst", goType: "[]int8"}, {name: "a", goType: "[]int8"}, {name: "k", goType: "int8"},
		}), want: "dst, a []int8, k int8"},
		{name: "arguments", got: argumentList([]parameter{{name: "dst"}, {name: "a"}}), want: "dst, a"},
		{name: "short comment", got: wrapComment("AddI8 adds."), want: "// AddI8 adds.\n"},
		{name: "reinterpreted kernel argument", got: kernelSliceArgument("a", "uint32", "int32", "[:n]"), want: "reinterpret[int32](a[:n])"},
		{name: "same-type kernel argument", got: kernelSliceArgument("a", "int32", "int32", "[n:]"), want: "a[n:]"},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.want, testCase.got)
		})
	}
	for line := range strings.SplitSeq(wrapComment(strings.Repeat("word ", 60)), "\n") {
		assert.LessOrEqual(t, len(line), docWidth)
	}
}
