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
	"math/big"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type conversionCase struct {
	run  func(t *testing.T, r *rand.Rand, n int)
	name string
}

func convertCase[D, S Number]() conversionCase {
	return conversionCase{
		name: reflect.TypeFor[S]().Name() + "To" + reflect.TypeFor[D]().Name(),
		run: func(t *testing.T, r *rand.Rand, n int) {
			src := randomLanes[S](r, n)
			got := make([]D, n)
			Convert(got, src)
			for index, value := range src {
				requireLanesEqual(t, D(value), got[index], fmt.Sprintf("element %d of %d", index, n))
			}
		},
	}
}

func saturateCase[D Integer, S Integer]() conversionCase {
	return conversionCase{
		name: reflect.TypeFor[S]().Name() + "To" + reflect.TypeFor[D]().Name(),
		run: func(t *testing.T, r *rand.Rand, n int) {
			src := randomLanes[S](r, n)
			got := make([]D, n)
			ConvertSaturate(got, src)
			width := uint(reflect.TypeFor[D]().Size() * 8)
			low, high := new(big.Int), new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), width), big.NewInt(1))
			if isSigned[D]() {
				high.Rsh(high, 1)
				low.Neg(high).Sub(low, big.NewInt(1))
			}
			for index, value := range src {
				wide := new(big.Int)
				if isSigned[S]() {
					wide.SetInt64(int64(value))
				} else {
					wide.SetUint64(uint64(value))
				}
				if wide.Cmp(low) < 0 {
					wide.Set(low)
				}
				if wide.Cmp(high) > 0 {
					wide.Set(high)
				}
				var want D
				if isSigned[D]() {
					want = D(wide.Int64())
				} else {
					want = D(wide.Uint64())
				}
				require.Equalf(t, want, got[index], "element %d of %d: %v", index, n, value)
			}
		},
	}
}

func allConvertCases() []conversionCase {
	return []conversionCase{
		convertCase[int8, int8](), convertCase[int16, int8](), convertCase[int32, int8](), convertCase[int64, int8](),
		convertCase[uint8, int8](), convertCase[uint16, int8](), convertCase[uint32, int8](), convertCase[uint64, int8](),
		convertCase[float32, int8](), convertCase[float64, int8](),
		convertCase[int8, uint8](), convertCase[int16, uint8](), convertCase[int32, uint8](), convertCase[int64, uint8](),
		convertCase[uint8, uint8](), convertCase[uint16, uint8](), convertCase[uint32, uint8](), convertCase[uint64, uint8](),
		convertCase[float32, uint8](), convertCase[float64, uint8](),
		convertCase[int8, int16](), convertCase[int16, int16](), convertCase[int32, int16](), convertCase[int64, int16](),
		convertCase[uint8, int16](), convertCase[uint16, int16](), convertCase[uint32, int16](), convertCase[uint64, int16](),
		convertCase[float32, int16](), convertCase[float64, int16](),
		convertCase[int8, uint16](), convertCase[int16, uint16](), convertCase[int32, uint16](), convertCase[int64, uint16](),
		convertCase[uint8, uint16](), convertCase[uint16, uint16](), convertCase[uint32, uint16](), convertCase[uint64, uint16](),
		convertCase[float32, uint16](), convertCase[float64, uint16](),
		convertCase[int8, int32](), convertCase[int16, int32](), convertCase[int32, int32](), convertCase[int64, int32](),
		convertCase[uint8, int32](), convertCase[uint16, int32](), convertCase[uint32, int32](), convertCase[uint64, int32](),
		convertCase[float32, int32](), convertCase[float64, int32](),
		convertCase[int8, uint32](), convertCase[int16, uint32](), convertCase[int32, uint32](), convertCase[int64, uint32](),
		convertCase[uint8, uint32](), convertCase[uint16, uint32](), convertCase[uint32, uint32](), convertCase[uint64, uint32](),
		convertCase[float32, uint32](), convertCase[float64, uint32](),
		convertCase[int8, int64](), convertCase[int16, int64](), convertCase[int32, int64](), convertCase[int64, int64](),
		convertCase[uint8, int64](), convertCase[uint16, int64](), convertCase[uint32, int64](), convertCase[uint64, int64](),
		convertCase[float32, int64](), convertCase[float64, int64](),
		convertCase[int8, uint64](), convertCase[int16, uint64](), convertCase[int32, uint64](), convertCase[int64, uint64](),
		convertCase[uint8, uint64](), convertCase[uint16, uint64](), convertCase[uint32, uint64](), convertCase[uint64, uint64](),
		convertCase[float32, uint64](), convertCase[float64, uint64](),
		convertCase[int8, float32](), convertCase[int16, float32](), convertCase[int32, float32](), convertCase[int64, float32](),
		convertCase[uint8, float32](), convertCase[uint16, float32](), convertCase[uint32, float32](), convertCase[uint64, float32](),
		convertCase[float32, float32](), convertCase[float64, float32](),
		convertCase[int8, float64](), convertCase[int16, float64](), convertCase[int32, float64](), convertCase[int64, float64](),
		convertCase[uint8, float64](), convertCase[uint16, float64](), convertCase[uint32, float64](), convertCase[uint64, float64](),
		convertCase[float32, float64](), convertCase[float64, float64](),
	}
}

func allSaturateCases() []conversionCase {
	return []conversionCase{
		saturateCase[int8, int16](), saturateCase[uint8, int16](), saturateCase[int8, uint16](), saturateCase[uint8, uint16](),
		saturateCase[int16, int32](), saturateCase[uint16, int32](), saturateCase[int16, uint32](), saturateCase[uint16, uint32](),
		saturateCase[int8, int64](), saturateCase[uint32, int64](), saturateCase[int32, uint64](), saturateCase[uint64, int8](),
		saturateCase[int64, uint64](), saturateCase[uint64, int64](), saturateCase[int16, int8](), saturateCase[uint16, int8](),
		saturateCase[int32, uint8](), saturateCase[int8, int8](), saturateCase[uint8, uint64](), saturateCase[int8, uint64](),
	}
}

func TestSimdConvertMatchesGoConversion(t *testing.T) {
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			for _, group := range []struct {
				name  string
				cases []conversionCase
			}{{name: "Convert", cases: allConvertCases()}, {name: "ConvertSaturate", cases: allSaturateCases()}} {
				for _, testCase := range group.cases {
					t.Run(group.name+"/"+testCase.name, func(t *testing.T) {
						t.Parallel()
						random := rand.New(rand.NewPCG(7, uint64(len(testCase.name))))
						for _, length := range laneParityLengths {
							testCase.run(t, random, length)
						}
					})
				}
			}
		})
	}
}

func maskCase[T Integer](t *testing.T, r *rand.Rand, n int, density int) {
	mask := make([]T, n)
	for index := range mask {
		if r.IntN(density) == 0 {
			mask[index] = randomNonZero[T](r)
		}
	}
	count, first, all := 0, -1, true
	for index, value := range mask {
		if value != 0 {
			count++
			if first < 0 {
				first = index
			}
			continue
		}
		all = false
	}
	assert.Equal(t, count, CountTrue(mask), "CountTrue")
	assert.Equal(t, first, FirstTrue(mask), "FirstTrue")
	assert.Equal(t, first >= 0, AnyTrue(mask), "AnyTrue")
	assert.Equal(t, all, AllTrue(mask), "AllTrue")
}

func TestSimdMaskReductions(t *testing.T) {
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			checks := []struct {
				run  func(t *testing.T, r *rand.Rand, n int, density int)
				name string
			}{
				{name: "int8", run: maskCase[int8]}, {name: "int16", run: maskCase[int16]},
				{name: "int32", run: maskCase[int32]}, {name: "int64", run: maskCase[int64]},
				{name: "uint8", run: maskCase[uint8]}, {name: "uint16", run: maskCase[uint16]},
				{name: "uint32", run: maskCase[uint32]}, {name: "uint64", run: maskCase[uint64]},
			}
			for _, check := range checks {
				t.Run(check.name, func(t *testing.T) {
					t.Parallel()
					random := rand.New(rand.NewPCG(11, uint64(len(check.name))))
					for _, length := range laneParityLengths {
						for _, density := range []int{1, 2, 40, 1 << 20} {
							check.run(t, random, length, density)
						}
					}
				})
			}
		})
	}
}

func TestSimdTranslateBytes(t *testing.T) {
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			random := rand.New(rand.NewPCG(3, 5))
			var table [256]byte
			for index := range table {
				table[index] = byte(random.Uint32())
			}
			for _, length := range laneParityLengths {
				src := make([]byte, length)
				for index := range src {
					src[index] = byte(random.Uint32())
				}
				want := make([]byte, length)
				for index, value := range src {
					want[index] = table[value]
				}
				got := make([]byte, length)
				TranslateBytes(got, src, &table)
				require.Equal(t, want, got, "length %d", length)
				inPlace := slices.Clone(src)
				TranslateBytes(inPlace, inPlace, &table)
				require.Equal(t, want, inPlace, "in place, length %d", length)
			}
		})
	}
}

func TestSimdTranslateBytesShort(t *testing.T) {
	t.Parallel()

	gamma := []byte{0, 3, 9, 20, 40, 70, 110, 160}
	testCases := []struct {
		name      string
		src       []byte
		want      []byte
		wantFault int
	}{
		{name: "empty", src: nil, want: nil, wantFault: 0},
		{name: "every entry", src: []byte{0, 1, 2, 3, 4, 5, 6, 7}, want: []byte{0, 3, 9, 20, 40, 70, 110, 160}, wantFault: 8},
		{name: "fault in the middle", src: []byte{7, 0, 8, 1}, want: []byte{160, 0, 0, 0}, wantFault: 2},
		{name: "fault at the end of a long run", src: append(make([]byte, 2000), 200), want: make([]byte, 2001), wantFault: 2000},
		{name: "fault at the start", src: []byte{255, 1}, want: []byte{0, 0}, wantFault: 0},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			got := make([]byte, len(testCase.src))
			fault := TranslateBytesShort(got, testCase.src, gamma)
			assert.Equal(t, testCase.wantFault, fault)
			assert.Equal(t, len(testCase.want), len(got))
			assert.True(t, slices.Equal(testCase.want, got), "got %v", got)
		})
	}
}

func TestSimdGatherAndScatter(t *testing.T) {
	t.Parallel()

	table := []float32{10, 20, 30, 40}
	testCases := []struct {
		run       func() (any, int)
		want      any
		name      string
		wantFault int
	}{
		{
			name: "gather converts and stops at a bad index",
			run: func() (any, int) {
				dst := make([]int64, 4)
				return dst, Gather(dst, table, []int8{3, 0, -1, 1})
			},
			want: []int64{40, 10, 0, 0}, wantFault: 2,
		},
		{
			name: "gather with unsigned indices past the end",
			run: func() (any, int) {
				dst := make([]float32, 3)
				return dst, Gather(dst, table, []uint64{1, 2, 1 << 63})
			},
			want: []float32{20, 30, 0}, wantFault: 2,
		},
		{
			name: "scatter lets later lanes win",
			run: func() (any, int) {
				dst := make([]int16, 4)
				return dst, Scatter(dst, []int32{1, 3, 1}, []float64{5, 6, 7})
			},
			want: []int16{0, 7, 0, 6}, wantFault: 3,
		},
		{
			name: "scatter stops at a bad index",
			run: func() (any, int) {
				dst := make([]uint8, 2)
				return dst, Scatter(dst, []int32{0, 2, 1}, []int64{300, 4, 5})
			},
			want: []uint8{44, 0}, wantFault: 1,
		},
		{
			name: "masked scatter ignores bad indices in masked-off lanes",
			run: func() (any, int) {
				dst := make([]int32, 3)
				return dst, ScatterMasked(dst, []int64{9, 2, -4, 0}, []int32{1, 2, 3, 4}, []uint8{0, 1, 0, 1})
			},
			want: []int32{4, 0, 2}, wantFault: 4,
		},
		{
			name: "masked scatter faults on an active bad index",
			run: func() (any, int) {
				dst := make([]int32, 3)
				return dst, ScatterMasked(dst, []int64{1, 7}, []int32{1, 2}, []int64{-1, 1})
			},
			want: []int32{0, 1, 0}, wantFault: 1,
		},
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

func TestSimdStridedLoadsAndStores(t *testing.T) {
	t.Parallel()

	source := []int16{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
	testCases := []struct {
		run       func() (any, int)
		want      any
		name      string
		wantFault int
	}{
		{name: "stride two", run: func() (any, int) {
			dst := make([]int32, 4)
			return dst, LoadStrided(dst, source, 1, 2)
		}, want: []int32{1, 3, 5, 7}, wantFault: 4},
		{name: "stride three runs off the end", run: func() (any, int) {
			dst := make([]int64, 5)
			return dst, LoadStrided(dst, source, 0, 3)
		}, want: []int64{0, 3, 6, 9, 0}, wantFault: 4},
		{name: "negative stride", run: func() (any, int) {
			dst := make([]float64, 4)
			return dst, LoadStrided(dst, source, 9, -4)
		}, want: []float64{9, 5, 1, 0}, wantFault: 3},
		{name: "stride zero repeats one element", run: func() (any, int) {
			dst := make([]uint8, 3)
			return dst, LoadStrided(dst, source, 6, 0)
		}, want: []uint8{6, 6, 6}, wantFault: 3},
		{name: "stride one converts the run", run: func() (any, int) {
			dst := make([]float32, 4)
			return dst, LoadStrided(dst, source, 8, 1)
		}, want: []float32{8, 9, 0, 0}, wantFault: 2},
		{name: "base out of range", run: func() (any, int) {
			dst := make([]int16, 2)
			return dst, LoadStrided(dst, source, -1, 1)
		}, want: []int16{0, 0}, wantFault: 0},
		{name: "store narrows with wrapping", run: func() (any, int) {
			dst := make([]int8, 6)
			return dst, StoreStrided(dst, 0, 2, []int32{1, 255, 384})
		}, want: []int8{1, 0, -1, 0, -128, 0}, wantFault: 3},
		{name: "store faults past the end", run: func() (any, int) {
			dst := make([]int8, 3)
			return dst, StoreStrided(dst, 1, 1, []int8{5, 6, 7})
		}, want: []int8{0, 5, 6}, wantFault: 2},
		{name: "masked store skips masked-off positions", run: func() (any, int) {
			dst := make([]uint16, 4)
			return dst, StoreStridedMasked(dst, 3, -2, []float32{1, 2, 3, 4}, []int8{1, 0, 0, 0})
		}, want: []uint16{0, 0, 0, 1}, wantFault: 4},
		{name: "masked store faults on an active position", run: func() (any, int) {
			dst := make([]uint16, 4)
			return dst, StoreStridedMasked(dst, 3, -2, []float32{1, 2, 3}, []int8{1, 1, 1})
		}, want: []uint16{0, 2, 0, 1}, wantFault: 2},
		{name: "overflowing stride faults", run: func() (any, int) {
			dst := make([]int16, 3)
			return dst, LoadStrided(dst, source, 5, math.MaxInt)
		}, want: []int16{5, 0, 0}, wantFault: 1},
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

func TestSimdConvertFloatToIntOutsideTheRange(t *testing.T) {
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			testCases := []struct {
				specials map[int]float32
				name     string
			}{
				{name: "all in range", specials: nil},
				{name: "NaN in the middle", specials: map[int]float32{37: float32(math.NaN())}},
				{name: "too large near the end", specials: map[int]float32{93: 3e9, 94: -3e9}},
				{name: "boundary values", specials: map[int]float32{5: -2147483648, 6: 2147483520, 7: 2147483648}},
				{name: "infinities", specials: map[int]float32{0: float32(math.Inf(1)), 64: float32(math.Inf(-1))}},
			}
			for _, testCase := range testCases {
				t.Run(testCase.name, func(t *testing.T) {
					t.Parallel()
					src := make([]float32, 101)
					for index := range src {
						src[index] = float32(index*1000) - 50000.5
					}
					for index, value := range testCase.specials {
						src[index] = value
					}
					got := make([]int32, len(src))
					Convert(got, src)
					for index, value := range src {
						require.Equalf(t, int32(value), got[index], "element %d: %v", index, value)
					}
				})
			}
		})
	}
}

func gatherParity[D, E Number, I Integer](t *testing.T, r *rand.Rand, n int) {
	src := randomLanes[E](r, 50)
	idx := make([]I, n)
	for index := range idx {
		idx[index] = I(r.IntN(len(src)))
		if r.IntN(200) == 0 {
			idx[index] = I(len(src) + r.IntN(3))
		}
	}
	want, got := make([]D, n), make([]D, n)
	wantFault := n
	for index, position := range idx {
		if int(position) >= len(src) {
			wantFault = index
			break
		}
		want[index] = D(src[position])
	}
	require.Equal(t, wantFault, Gather(got, src, idx), "fault for length %d", n)
	requireLanesEqual(t, want, got, fmt.Sprintf("length %d", n))
}

func TestSimdGatherParity(t *testing.T) {
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			checks := []struct {
				run  func(t *testing.T, r *rand.Rand, n int)
				name string
			}{
				{name: "int32 by int32", run: gatherParity[int32, int32, int32]},
				{name: "uint32 by uint32 from int32", run: gatherParity[uint32, int32, uint32]},
				{name: "float32 by int64", run: gatherParity[float32, float32, int64]},
				{name: "int64 by int32", run: gatherParity[int64, int64, int32]},
				{name: "float64 by uint64", run: gatherParity[float64, float64, uint64]},
				{name: "int16 by int32 has no kernel", run: gatherParity[int16, int16, int32]},
				{name: "float64 from int32 converts", run: gatherParity[float64, int32, int32]},
			}
			for _, check := range checks {
				t.Run(check.name, func(t *testing.T) {
					t.Parallel()
					random := rand.New(rand.NewPCG(13, uint64(len(check.name))))
					for _, length := range laneParityLengths {
						check.run(t, random, length)
					}
				})
			}
		})
	}
}

func stridedParity[D, E Number](t *testing.T, r *rand.Rand, n int) {
	src := randomLanes[E](r, n*3+r.IntN(9))
	for _, stride := range []int{1, 2, 3, 4, 5} {
		for _, base := range []int{0, 1, 3, max(0, len(src)-n*stride/2)} {
			if base >= len(src) {
				continue
			}
			want, got := make([]D, n), make([]D, n)
			wantFault := n
			for index := range want {
				position := base + index*stride
				if position >= len(src) {
					wantFault = index
					break
				}
				want[index] = D(src[position])
			}
			label := fmt.Sprintf("length %d stride %d base %d", n, stride, base)
			require.Equal(t, wantFault, LoadStrided(got, src, base, stride), label)
			requireLanesEqual(t, want, got, label)
		}
	}
}

func TestSimdLoadStridedParity(t *testing.T) {
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			checks := []struct {
				run  func(t *testing.T, r *rand.Rand, n int)
				name string
			}{
				{name: "uint8", run: stridedParity[uint8, uint8]},
				{name: "int16", run: stridedParity[int16, int16]},
				{name: "uint32 from int32", run: stridedParity[uint32, int32]},
				{name: "float32", run: stridedParity[float32, float32]},
				{name: "int64", run: stridedParity[int64, int64]},
				{name: "float64", run: stridedParity[float64, float64]},
				{name: "int32 from uint8 converts", run: stridedParity[int32, uint8]},
			}
			for _, check := range checks {
				t.Run(check.name, func(t *testing.T) {
					t.Parallel()
					random := rand.New(rand.NewPCG(17, uint64(len(check.name))))
					for _, length := range laneParityLengths {
						check.run(t, random, length)
					}
				})
			}
		})
	}
}

func decodeLanes[T Integer](data []byte) []T {
	size := int(laneBits[T]() / 8)
	values := make([]T, len(data)/size)
	for index := range values {
		var bits uint64
		for offset := size - 1; offset >= 0; offset-- {
			bits = bits<<8 | uint64(data[index*size+offset])
		}
		values[index] = T(bits)
	}
	return values
}

func forEachDispatchMode(t *testing.T, check func(t *testing.T)) {
	t.Helper()
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			check(t)
		})
	}
}

func loopGather[D, E Number, I Integer](dst []D, src []E, idx []I) int {
	for index := range dst {
		if idx[index] < 0 || uint64(idx[index]) >= uint64(len(src)) {
			return index
		}
		dst[index] = D(src[idx[index]])
	}
	return len(dst)
}

func loopScatter[D, E Number, I Integer](dst []E, idx []I, src []D) int {
	for index := range src {
		if idx[index] < 0 || uint64(idx[index]) >= uint64(len(dst)) {
			return index
		}
		dst[idx[index]] = E(src[index])
	}
	return len(src)
}

func loopStrided(count int, length int, base int, stride int, visit func(index int, position int)) int {
	position := big.NewInt(int64(base))
	step := big.NewInt(int64(stride))
	limit := big.NewInt(int64(length))
	for index := range count {
		if position.Sign() < 0 || position.Cmp(limit) >= 0 {
			return index
		}
		visit(index, int(position.Int64()))
		position.Add(position, step)
	}
	return count
}

func fuzzIndices[I Integer](data []byte, length int, fold bool) []I {
	idx := decodeLanes[I](data)
	if !fold {
		return idx
	}
	for index, value := range idx {
		if value >= 0 {
			idx[index] = I(uint64(value) % uint64(length+2))
		}
	}
	return idx
}

func FuzzGather(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}, []byte{0, 0, 0, 0, 1, 0, 0, 0, 255, 255, 255, 255}, true)
	f.Add(make([]byte, 200), []byte{0x7f, 0xff, 0xff, 0xff, 0, 0, 0, 0x80}, false)
	f.Fuzz(func(t *testing.T, table []byte, indices []byte, fold bool) {
		src32 := decodeLanes[int32](table)
		src64 := decodeLanes[int64](table)
		forEachDispatchMode(t, func(t *testing.T) {
			checkGather(t, src32, fuzzIndices[int32](indices, len(src32), fold))
			checkGather(t, src32, fuzzIndices[uint32](indices, len(src32), fold))
			checkGather(t, src64, fuzzIndices[int64](indices, len(src64), fold))
			checkGather(t, src64, fuzzIndices[uint64](indices, len(src64), fold))
			checkGather(t, src64, fuzzIndices[int8](indices, len(src64), fold))
		})
	})
}

func checkGather[E Integer, I Integer](t *testing.T, src []E, idx []I) {
	t.Helper()
	want, got := make([]E, len(idx)), make([]E, len(idx))
	require.Equal(t, loopGather(want, src, idx), Gather(got, src, idx))
	require.Equal(t, want, got)
}

func FuzzScatter(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8}, []byte{0, 0, 0, 0, 7, 0, 0, 0, 250, 255, 255, 255}, 9, true)
	f.Fuzz(func(t *testing.T, values []byte, indices []byte, length int, fold bool) {
		length = int(uint(length) % 300)
		src := decodeLanes[int32](values)
		idx := fuzzIndices[int64](indices, length, fold)
		count := min(len(src), len(idx))
		src, idx = src[:count], idx[:count]
		forEachDispatchMode(t, func(t *testing.T) {
			want, got := make([]int16, length), make([]int16, length)
			require.Equal(t, loopScatter(want, idx, src), Scatter(got, idx, src))
			require.Equal(t, want, got)
		})
	})
}

func FuzzLoadStrided(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 7, 0, 2)
	f.Add(make([]byte, 64), 16, 63, -3)
	f.Add(make([]byte, 64), 4, 1, math.MaxInt)
	f.Fuzz(func(t *testing.T, table []byte, count int, base int, stride int) {
		count = int(uint(count) % 200)
		src8, src32 := decodeLanes[int8](table), decodeLanes[int32](table)
		forEachDispatchMode(t, func(t *testing.T) {
			want8, got8 := make([]int8, count), make([]int8, count)
			fault := loopStrided(count, len(src8), base, stride, func(index int, position int) { want8[index] = src8[position] })
			require.Equal(t, fault, LoadStrided(got8, src8, base, stride))
			require.Equal(t, want8, got8)
			want64, got64 := make([]int64, count), make([]int64, count)
			fault = loopStrided(count, len(src32), base, stride, func(index int, position int) { want64[index] = int64(src32[position]) })
			require.Equal(t, fault, LoadStrided(got64, src32, base, stride))
			require.Equal(t, want64, got64)
		})
	})
}

func FuzzStoreStrided(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8}, 40, 3, 5)
	f.Add([]byte{9, 8, 7}, 3, 2, -1)
	f.Add([]byte{9, 8, 7}, 30, 0, math.MinInt)
	f.Fuzz(func(t *testing.T, values []byte, length int, base int, stride int) {
		length = int(uint(length) % 300)
		src := decodeLanes[int16](values)
		forEachDispatchMode(t, func(t *testing.T) {
			want, got := make([]uint8, length), make([]uint8, length)
			fault := loopStrided(len(src), length, base, stride, func(index int, position int) { want[position] = uint8(src[index]) })
			require.Equal(t, fault, StoreStrided(got, base, stride, src))
			require.Equal(t, want, got)
		})
	})
}

func FuzzTranslateBytesShort(f *testing.F) {
	f.Add([]byte("hello, world"), []byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, false)
	f.Add(bytes255(), bytes255(), true)
	f.Fuzz(func(t *testing.T, src []byte, lut []byte, inPlace bool) {
		forEachDispatchMode(t, func(t *testing.T) {
			want := make([]byte, len(src))
			wantFault := len(src)
			for index, value := range src {
				if len(lut) < translationTableSize && int(value) >= len(lut) {
					wantFault = index
					break
				}
				want[index] = lut[value]
			}
			got := make([]byte, len(src))
			input := src
			if inPlace {
				got = slices.Clone(src)
				input = got
				for index := wantFault; index < len(src); index++ {
					want[index] = src[index]
				}
			}
			require.Equal(t, wantFault, TranslateBytesShort(got, input, lut))
			require.Equal(t, want, got)
		})
	})
}

func bytes255() []byte {
	table := make([]byte, translationTableSize-1)
	for index := range table {
		table[index] = byte(index)
	}
	return table
}
