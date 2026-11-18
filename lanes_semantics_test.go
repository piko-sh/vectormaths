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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func repeatTo[T any](pattern []T, n int) []T {
	out := make([]T, n)
	for index := range out {
		out[index] = pattern[index%len(pattern)]
	}
	return out
}

var (
	negativeZero = math.Copysign(0, -1)
)

func TestSimdShiftSemantics(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		run       func() (any, int)
		want      any
		name      string
		wantFault int
	}{
		{name: "left shift by the width or more gives zero", run: func() (any, int) {
			dst := make([]int8, 5)
			return dst, ShlI8(dst, []int8{1, 1, 1, 1, -1}, []int8{0, 7, 8, 100, 1})
		}, want: []int8{1, -128, 0, 0, -2}, wantFault: 5},
		{name: "negative count faults", run: func() (any, int) {
			dst := make([]int32, 4)
			return dst, ShlI32(dst, []int32{3, 3, 3, 3}, []int32{1, 2, -1, 1})
		}, want: []int32{6, 12, 0, 0}, wantFault: 2},
		{name: "arithmetic right shift fills with the sign", run: func() (any, int) {
			dst := make([]int16, 3)
			return dst, ShrI16(dst, []int16{-8, -8, 8}, []int16{2, 16, 40})
		}, want: []int16{-2, -1, 0}, wantFault: 3},
		{name: "logical right shift fills with zeros", run: func() (any, int) {
			dst := make([]uint16, 3)
			return dst, ShrU16(dst, []uint16{0x8000, 0x8000, 0xffff}, []uint16{15, 16, 4})
		}, want: []uint16{1, 0, 0x0fff}, wantFault: 3},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			got, fault := testCase.run()
			assert.Equal(t, testCase.wantFault, fault)
			assert.Equal(t, testCase.want, got)
		})
	}
}

func TestSimdScalarShiftSemantics(t *testing.T) {
	t.Parallel()

	const length = 37
	testCases := []struct {
		run  func() any
		want any
		name string
	}{
		{name: "left by the width", run: func() any {
			dst := make([]int32, length)
			ShlScalarI32(dst, repeatTo([]int32{1, -1}, length), 32)
			return dst
		}, want: make([]int32, length)},
		{name: "arithmetic right beyond the width", run: func() any {
			dst := make([]int64, length)
			ShrScalarI64(dst, repeatTo([]int64{-5, 5}, length), 70)
			return dst
		}, want: repeatTo([]int64{-1, 0}, length)},
		{name: "logical right by the width", run: func() any {
			dst := make([]uint8, length)
			ShrScalarU8(dst, repeatTo([]uint8{0xff}, length), 8)
			return dst
		}, want: make([]uint8, length)},
		{name: "unsigned left within the width", run: func() any {
			dst := make([]uint16, length)
			ShlScalarU16(dst, repeatTo([]uint16{0x8001}, length), 1)
			return dst
		}, want: repeatTo([]uint16{2}, length)},
		{name: "arithmetic right of a byte", run: func() any {
			dst := make([]int8, length)
			ShrScalarI8(dst, repeatTo([]int8{-128, 64}, length), 3)
			return dst
		}, want: repeatTo([]int8{-16, 8}, length)},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.want, testCase.run())
		})
	}
}

func TestSimdDivisionSemantics(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		run       func() (any, int)
		want      any
		name      string
		wantFault int
	}{
		{name: "minimum divided by minus one wraps", run: func() (any, int) {
			dst := make([]int32, 2)
			return dst, DivI32(dst, []int32{math.MinInt32, 7}, []int32{-1, 2})
		}, want: []int32{math.MinInt32, 3}, wantFault: 2},
		{name: "minimum modulo minus one is zero", run: func() (any, int) {
			dst := make([]int64, 2)
			return dst, RemI64(dst, []int64{math.MinInt64, -7}, []int64{-1, 2})
		}, want: []int64{0, -1}, wantFault: 2},
		{name: "zero divisor stops the loop", run: func() (any, int) {
			dst := []uint8{9, 9, 9, 9}
			return dst, DivU8(dst, []uint8{10, 20, 30, 40}, []uint8{5, 4, 0, 2})
		}, want: []uint8{2, 5, 9, 9}, wantFault: 2},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			got, fault := testCase.run()
			assert.Equal(t, testCase.wantFault, fault)
			assert.Equal(t, testCase.want, got)
		})
	}
}

func TestSimdWrappingSemantics(t *testing.T) {
	t.Parallel()

	const length = 41
	testCases := []struct {
		run  func() any
		want any
		name string
	}{
		{name: "absolute value of the minimum", run: func() any {
			dst := make([]int8, length)
			AbsI8(dst, repeatTo([]int8{-128, -3, 4}, length))
			return dst
		}, want: repeatTo([]int8{-128, 3, 4}, length)},
		{name: "negation of the minimum", run: func() any {
			dst := make([]int16, length)
			NegI16(dst, repeatTo([]int16{math.MinInt16, 5}, length))
			return dst
		}, want: repeatTo([]int16{math.MinInt16, -5}, length)},
		{name: "ramp wraps", run: func() any {
			dst := make([]int8, 4)
			RampI8(dst, 120, 5)
			return dst
		}, want: []int8{120, 125, -126, -121}},
		{name: "population count of every bit", run: func() any {
			dst := make([]int64, length)
			PopcountI64(dst, repeatTo([]int64{-1, 0, 6}, length))
			return dst
		}, want: repeatTo([]int64{64, 0, 2}, length)},
		{name: "select treats any non-zero mask as true", run: func() any {
			dst := make([]int16, length)
			SelectI16(dst, repeatTo([]int16{2, 0, -1, 256}, length), repeatTo([]int16{1}, length), repeatTo([]int16{9}, length))
			return dst
		}, want: repeatTo([]int16{1, 9, 1, 1}, length)},
		{name: "sum of bytes wraps", run: func() any {
			return SumI8(repeatTo([]int8{100}, 300))
		}, want: int8(48)},
		{name: "prefix sum continues from the carry", run: func() any {
			dst := make([]int32, 3)
			return []any{dst, PrefixSumI32(dst, []int32{1, 2, 3}, 10)}
		}, want: []any{[]int32{11, 13, 16}, int32(16)}},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.want, testCase.run())
		})
	}
}

func TestSimdFloatSemantics(t *testing.T) {
	t.Parallel()

	const length = 23
	nan := math.NaN()
	testCases := []struct {
		run   func() []float64
		check func(t *testing.T, got []float64)
		name  string
	}{
		{name: "min propagates NaN", run: func() []float64 {
			dst := make([]float64, length)
			MinF64(dst, repeatTo([]float64{nan, 1, 2}, length), repeatTo([]float64{1, nan, 3}, length))
			return dst
		}, check: func(t *testing.T, got []float64) {
			for index, value := range got {
				if index%3 == 2 {
					assert.Equal(t, 2.0, value)
					continue
				}
				assert.True(t, math.IsNaN(value), "index %d", index)
			}
		}},
		{name: "min orders negative zero first", run: func() []float64 {
			dst := make([]float64, length)
			MinF64(dst, repeatTo([]float64{0, negativeZero}, length), repeatTo([]float64{negativeZero, 0}, length))
			return dst
		}, check: func(t *testing.T, got []float64) {
			for _, value := range got {
				assert.True(t, math.Signbit(value) && value == 0)
			}
		}},
		{name: "max orders positive zero first", run: func() []float64 {
			dst := make([]float64, length)
			MaxScalarF64(dst, repeatTo([]float64{negativeZero}, length), 0)
			return dst
		}, check: func(t *testing.T, got []float64) {
			for _, value := range got {
				assert.True(t, !math.Signbit(value) && value == 0)
			}
		}},
		{name: "min reduce sees NaN anywhere", run: func() []float64 {
			values := repeatTo([]float64{3, 1, 2}, 100)
			values[77] = nan
			minimum, ok := MinReduceF64(values)
			assert.True(t, ok)
			return []float64{minimum}
		}, check: func(t *testing.T, got []float64) { assert.True(t, math.IsNaN(got[0])) }},
		{name: "max reduce of signed zeros", run: func() []float64 {
			maximum, _ := MaxReduceF64(repeatTo([]float64{negativeZero, negativeZero, 0}, 50))
			return []float64{maximum}
		}, check: func(t *testing.T, got []float64) { assert.False(t, math.Signbit(got[0])) }},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			testCase.check(t, testCase.run())
		})
	}
}

func TestSimdFloatCompareSemantics(t *testing.T) {
	t.Parallel()

	const length = 19
	nan := float32(math.NaN())
	a := repeatTo([]float32{nan, 1, 2}, length)
	b := repeatTo([]float32{nan, 1, 3}, length)
	testCases := []struct {
		compare func(dst []int32, a, b []float32)
		name    string
		want    []int32
	}{
		{name: "equal is false for NaN", compare: CmpEqF32, want: []int32{0, -1, 0}},
		{name: "not-equal is true for NaN", compare: CmpNeF32, want: []int32{-1, 0, -1}},
		{name: "less-than", compare: CmpLtF32, want: []int32{0, 0, -1}},
		{name: "greater-or-equal", compare: CmpGeF32, want: []int32{0, -1, 0}},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			dst := make([]int32, length)
			testCase.compare(dst, a, b)
			assert.Equal(t, repeatTo(testCase.want, length), dst)
		})
	}
}

func TestSimdLengthMismatchPanics(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		call func()
		name string
	}{
		{name: "binary", call: func() { AddI32(make([]int32, 2), make([]int32, 3), make([]int32, 2)) }},
		{name: "convert", call: func() { Convert(make([]int8, 2), make([]float64, 3)) }},
		{name: "translate", call: func() { TranslateBytes(make([]byte, 1), nil, &[256]byte{}) }},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			defer func() {
				err, ok := recover().(error)
				require.True(t, ok, "expected an error panic")
				require.ErrorIs(t, err, ErrLengthMismatch)
			}()
			testCase.call()
		})
	}
}

func TestSimdRoundingSemantics(t *testing.T) {
	nan := math.NaN()
	values := []float64{
		0, negativeZero, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.49999999999999994, -0.49999999999999994,
		0.3, -0.3, 0.7, -0.7, 1e-310, -1e-310, 4503599627370495.5, -4503599627370495.5, 4503599627370497,
		1 << 53, -(1 << 53), 8388607.5, -8388607.5, 8388609, 1e300, -1e300, math.Inf(1), math.Inf(-1), nan,
	}
	functions := []struct {
		f64  func(dst, a []float64)
		f32  func(dst, a []float32)
		want func(float64) float64
		name string
	}{
		{name: "Floor", f64: FloorF64, f32: FloorF32, want: math.Floor},
		{name: "Ceil", f64: CeilF64, f32: CeilF32, want: math.Ceil},
		{name: "Trunc", f64: TruncF64, f32: TruncF32, want: math.Trunc},
		{name: "Round", f64: RoundF64, f32: RoundF32, want: math.Round},
	}
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			for _, function := range functions {
				t.Run(function.name, func(t *testing.T) {
					t.Parallel()
					a64 := repeatTo(values, 97)
					a32 := make([]float32, len(a64))
					for index, value := range a64 {
						a32[index] = float32(value)
					}
					got64, got32 := make([]float64, len(a64)), make([]float32, len(a32))
					function.f64(got64, a64)
					function.f32(got32, a32)
					for index := range a64 {
						requireLanesEqual(t, function.want(a64[index]), got64[index], fmt.Sprintf("float64 %v", a64[index]))
						requireLanesEqual(t, float32(function.want(float64(a32[index]))), got32[index], fmt.Sprintf("float32 %v", a32[index]))
					}
				})
			}
		})
	}
}
