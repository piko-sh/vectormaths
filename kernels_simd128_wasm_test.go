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

//go:build !safe && js && wasm && !nosimd

package vectormaths

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/assert"
)

const (
	simdParityLengths = 67
)

func sumLanesF64(count int, term func(index int) float64) float64 {
	var lanes [2]float64
	index := 0
	for ; index+2 <= count; index += 2 {
		lanes[0] += term(index)
		lanes[1] += term(index + 1)
	}
	total := lanes[0] + lanes[1]
	for ; index < count; index++ {
		total += term(index)
	}
	return total
}

func sumLanesF32(count int, term func(index int) float32) float32 {
	var lanes [4]float32
	index := 0
	for ; index+4 <= count; index += 4 {
		for lane := range lanes {
			lanes[lane] += term(index + lane)
		}
	}
	total := ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3]
	for ; index < count; index++ {
		total += term(index)
	}
	return total
}

func sameBits(want, got float64) bool {
	if math.IsNaN(want) || math.IsNaN(got) {
		return math.IsNaN(want) && math.IsNaN(got)
	}
	return math.Float64bits(want) == math.Float64bits(got)
}

func parityInputs(random *rand.Rand) map[string]func() float64 {
	specials := []float64{
		0, math.Copysign(0, -1), 1, -1, math.MaxFloat64, -math.MaxFloat64, math.SmallestNonzeroFloat64,
		math.MaxFloat32, math.SmallestNonzeroFloat32, math.Inf(1), math.Inf(-1), math.NaN(),
	}
	return map[string]func() float64{
		"unit range":     func() float64 { return random.Float64()*2 - 1 },
		"wide exponents": func() float64 { return math.Ldexp(random.Float64()-0.5, random.IntN(120)-60) },
		"special values": func() float64 { return specials[random.IntN(len(specials))] },
	}
}

func fill(length int, generate func() float64) ([]float64, []float32) {
	doubles := make([]float64, length)
	singles := make([]float32, length)
	for index := range length {
		doubles[index] = generate()
		singles[index] = float32(doubles[index])
	}
	return doubles, singles
}

func TestSIMD128KernelsMatchTheirModelsBitForBit(t *testing.T) {
	t.Parallel()

	random := rand.New(rand.NewPCG(7, 11))
	for name, generate := range parityInputs(random) {
		for length := range simdParityLengths {
			a, a32 := fill(length, generate)
			b, b32 := fill(length, generate)
			checks := map[string][2]float64{
				"DotF64": {sumLanesF64(length, func(lane int) float64 { return float64(a[lane] * b[lane]) }), DotF64(a, b)},
				"dotF32": {float64(sumLanesF32(length, func(lane int) float32 { return float32(a32[lane] * b32[lane]) })), float64(dotF32(a32, b32))},
				"euclidSqF32": {float64(sumLanesF32(length, func(lane int) float32 {
					difference := a32[lane] - b32[lane]
					return float32(difference * difference)
				})), float64(euclidSqF32Kern(a32, b32))},
			}
			for kernel, pair := range checks {
				assert.Truef(t, sameBits(pair[0], pair[1]), "%s %s length %d: want %v, got %v",
					kernel, name, length, pair[0], pair[1])
			}
		}
	}
}

func TestSIMD128ElementwiseKernelsMatchGo(t *testing.T) {
	t.Parallel()

	random := rand.New(rand.NewPCG(13, 17))
	for name, generate := range parityInputs(random) {
		for length := range simdParityLengths {
			a, a32 := fill(length, generate)
			b, _ := fill(length, generate)
			coefficient := generate()
			sum := make([]float64, length)
			AddF64(sum, a, b)
			scaled := append([]float64(nil), a...)
			ScaleF64(scaled, coefficient)
			normalised := append([]float32(nil), a32...)
			squares := normaliseF32(normalised)
			want, wantSum := normaliseModel(a32)
			assert.Truef(t, sameBits(float64(wantSum), float64(squares)), "normaliseF32 %s length %d: sum %v, want %v", name, length, squares, wantSum)
			for index := range length {
				assert.Truef(t, sameBits(a[index]+b[index], sum[index]), "AddF64 %s length %d index %d", name, length, index)
				assert.Truef(t, sameBits(a[index]*coefficient, scaled[index]), "ScaleF64 %s length %d index %d", name, length, index)
				assert.Truef(t, sameBits(float64(want[index]), float64(normalised[index])),
					"normaliseF32 %s length %d index %d: want %v, got %v", name, length, index, want[index], normalised[index])
			}
		}
	}
}

func TestSIMD128KernelsStayWithinTheirSlices(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name   string
		length int
	}{
		{name: "empty", length: 0},
		{name: "one", length: 1},
		{name: "partial lane group", length: 6},
		{name: "whole lane groups", length: 8},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			backing := make([]float64, testCase.length+4)
			for index := range backing {
				backing[index] = math.NaN()
				if index < testCase.length {
					backing[index] = 1
				}
			}
			view := backing[:testCase.length]
			assert.Equal(t, float64(testCase.length), DotF64(view, view))
			assert.Equal(t, float64(testCase.length), SumF64(view))
			ScaleF64(view, 2)
			AddF64(view, view, view)
			for index := testCase.length; index < len(backing); index++ {
				assert.True(t, math.IsNaN(backing[index]), "a kernel wrote past the slice at %d", index)
			}
		})
	}
}

func normaliseModel(v []float32) ([]float32, float32) {
	out := append([]float32(nil), v...)
	sum := sumLanesF32(len(v), func(lane int) float32 { return float32(v[lane] * v[lane]) })
	if !inNormalRangeF32(sum) {
		return out, sum
	}
	scale := float32(1.0 / math.Sqrt(float64(sum)))
	for index := range out {
		out[index] *= scale
	}
	return out, sum
}
