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

package vectormaths

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func panicValue(call func()) (recovered any) {
	defer func() { recovered = recover() }()
	call()
	return nil
}

func TestDualSliceKernelsRequireEqualLengths(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		call    func()
		name    string
		message string
	}{
		{name: "DotF64 with a shorter b", call: func() { DotF64(make([]float64, 8), make([]float64, 2)) }, message: "DotF64 got lengths 8 and 2"},
		{name: "DotF64 with a longer b", call: func() { DotF64(make([]float64, 1), make([]float64, 3)) }, message: "DotF64 got lengths 1 and 3"},
		{name: "DotF64 with an empty a", call: func() { DotF64(nil, make([]float64, 1)) }, message: "DotF64 got lengths 0 and 1"},
		{name: "AddF64 with a shorter dst", call: func() { AddF64(make([]float64, 2), make([]float64, 8), make([]float64, 8)) }, message: "AddF64 got lengths 2 and 8"},
		{name: "AddF64 with a shorter a", call: func() { AddF64(make([]float64, 8), make([]float64, 2), make([]float64, 8)) }, message: "AddF64 got lengths 8 and 2"},
		{name: "AddF64 with a shorter b", call: func() { AddF64(make([]float64, 8), make([]float64, 8), make([]float64, 5)) }, message: "AddF64 got lengths 8 and 5"},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			recovered := panicValue(testCase.call)
			err, ok := recovered.(error)
			require.True(t, ok, "expected an error panic, got %v", recovered)
			assert.True(t, errors.Is(err, ErrLengthMismatch))
			assert.ErrorContains(t, err, testCase.message)
		})
	}
}

func TestDualSliceKernelsAcceptEqualLengths(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name   string
		length int
	}{
		{name: "empty", length: 0},
		{name: "odd", length: 7},
		{name: "long", length: 67},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			a := make([]float64, testCase.length)
			b := make([]float64, testCase.length)
			destination := make([]float64, testCase.length)
			for index := range a {
				a[index] = float64(index)
				b[index] = 2
			}
			exact := float64(testCase.length * (testCase.length - 1))
			assert.Nil(t, panicValue(func() { assert.Equal(t, exact, DotF64(a, b)) }))
			assert.Nil(t, panicValue(func() { AddF64(destination, a, b) }))
			for index := range destination {
				assert.Equal(t, float64(index)+2, destination[index])
			}
		})
	}
}
