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
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
)

type laneParityCase struct {
	run  func(r *rand.Rand, n int) (any, any)
	name string
}

type laneParityMode struct {
	apply func(t *testing.T)
	name  string
}

var (
	laneParityLengths = func() []int {
		lengths := make([]int, 0, 90)
		for length := range 70 {
			lengths = append(lengths, length)
		}
		return append(lengths, 127, 128, 129, 255, 256, 257, 300, 511, 512, 513, 640, 1000, 1031)
	}()
)

func TestSimdLaneParity(t *testing.T) {
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			for _, testCase := range laneParityCases {
				t.Run(testCase.name, func(t *testing.T) {
					t.Parallel()
					random := rand.New(rand.NewPCG(uint64(len(testCase.name)), 0x5EED))
					for _, length := range laneParityLengths {
						got, want := testCase.run(random, length)
						requireLanesEqual(t, want, got, fmt.Sprintf("%s length %d", testCase.name, length))
					}
				})
			}
		})
	}
}

func requireLanesEqual(t *testing.T, want any, got any, label string) {
	t.Helper()
	wantValue, gotValue := reflect.ValueOf(want), reflect.ValueOf(got)
	require.Equal(t, wantValue.Kind(), gotValue.Kind(), label)
	switch wantValue.Kind() {
	case reflect.Slice:
		require.Equal(t, wantValue.Len(), gotValue.Len(), label)
		for index := range wantValue.Len() {
			requireLanesEqual(t, wantValue.Index(index).Interface(), gotValue.Index(index).Interface(),
				fmt.Sprintf("%s [%d]", label, index))
		}
	case reflect.Float32, reflect.Float64:
		wantFloat, gotFloat := wantValue.Float(), gotValue.Float()
		if math.IsNaN(wantFloat) {
			require.Truef(t, math.IsNaN(gotFloat), "%s: want NaN, got %v", label, gotFloat)
			return
		}
		require.Equalf(t, math.Float64bits(wantFloat), math.Float64bits(gotFloat), "%s: want %v, got %v", label, wantFloat, gotFloat)
	default:
		require.Equal(t, want, got, label)
	}
}

func randomScalar[T Number](r *rand.Rand) T {
	var zero T
	if one := T(1); one/2 != 0 {
		specials := []float64{0, math.Copysign(0, -1), 1, -1, math.NaN(), math.Inf(1), math.Inf(-1), 0.5, -2.75, 1e-30}
		if r.IntN(3) == 0 {
			return T(specials[r.IntN(len(specials))])
		}
		return T((r.Float64()*2 - 1) * math.Pow(10, float64(r.IntN(8)-3)))
	}
	width := uint64(reflect.TypeFor[T]().Size() * 8)
	bitsValue := r.Uint64()
	switch r.IntN(6) {
	case 0:
		return zero
	case 1:
		return T(1)
	case 2:
		return zero - 1
	case 3:
		return T(uint64(1) << (width - 1))
	case 4:
		return T(uint64(1)<<(width-1) - 1)
	default:
		return T(bitsValue)
	}
}

func randomLanes[T Number](r *rand.Rand, n int) []T {
	values := make([]T, n)
	for index := range values {
		values[index] = randomScalar[T](r)
	}
	return values
}

func randomNonZero[T Integer](r *rand.Rand) T {
	for {
		if value := randomScalar[T](r); value != 0 {
			return value
		}
	}
}

func randomCounts[T Integer](r *rand.Rand, n int) []T {
	width := int(laneBits[T]())
	counts := make([]T, n)
	for index := range counts {
		counts[index] = T(r.IntN(width + 4))
		if isSigned[T]() && r.IntN(50) == 0 {
			counts[index] = T(-1 - r.IntN(3))
		}
	}
	return counts
}

func randomShift(r *rand.Rand, width int) uint {
	return uint(r.IntN(width + 3))
}

func refPartialsReduce[T Float](a []T, identity T, partials int, fold func(partials, a []T), combine func(acc T, a []T) T) T {
	acc := identity
	if n := len(a) &^ (partials - 1); n > partials {
		lanes := slices.Clone(a[:partials])
		fold(lanes, a[partials:n])
		acc = combine(acc, lanes)
		a = a[n:]
	}
	return combine(acc, a)
}
