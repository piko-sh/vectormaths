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
	"hash/fnv"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	consistentGoldenDigest uint64 = 0x32d08ee6fce85321

	orderedDotMaxLength      = 600
	orderedDotCasesPerLength = 200
)

var (
	consistentLengths = []int{1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 255, 256, 257, 300, 1000}

	orderedDotSink float64
)

func TestConsistentFunctionsMatchAnOrderedFloat64Reference(t *testing.T) {
	t.Parallel()

	for _, input := range consistentInputs() {
		t.Run(input.name, func(t *testing.T) {
			t.Parallel()
			a, b := input.a, input.b
			dot, normA, normB := referenceOrderedSum(referenceProducts(a, b)), referenceOrderedSum(referenceProducts(a, a)), referenceOrderedSum(referenceProducts(b, b))
			distance := referenceOrderedSum(referenceSquaredDifferences(a, b))

			requireSameBits(t, float32(dot), DotProductSimilarityConsistent(a, b), "dot product")
			requireSameBits(t, float32(distance), EuclidSqF32Consistent(a, b), "squared distance")
			requireSameBits(t, float32(1/(1+math.Sqrt(distance))), EuclideanSimilarityConsistent(a, b), "euclidean")
			requireSameBits(t, float32(math.Sqrt(normA)), NormF32Consistent(a), "norm")
			wantCosine := float32(0)
			if normA != 0 && normB != 0 {
				wantCosine = float32(max(-1, min(1, dot/math.Sqrt(normA*normB))))
			}
			requireSameBits(t, wantCosine, CosineSimilarityConsistent(a, b), "cosine")

			normalised := append([]float32(nil), a...)
			NormaliseF32Consistent(normalised)
			for index, value := range a {
				want := value
				if normA != 0 {
					want = float32(float64(value) / math.Sqrt(normA))
				}
				requireSameBits(t, want, normalised[index], fmt.Sprintf("normalised [%d]", index))
			}

			wide := widen(a)
			wideB := widen(b)
			assert.Equal(t, math.Float64bits(SumF64(referenceProducts(a, b))), math.Float64bits(dot), "the order is that of SumF64")
			assert.Equal(t, math.Float64bits(referenceOrderedSum(referenceProductsF64(wide, wideB))), math.Float64bits(DotF64Consistent(wide, wideB)), "DotF64Consistent")
		})
	}
}

func TestConsistentFunctionsGiveTheSameBitsEverywhere(t *testing.T) {
	t.Parallel()

	digest := fnv.New64a()
	for _, value := range consistentGoldenResults() {
		var word [8]byte
		bits := math.Float64bits(value)
		for index := range word {
			word[index] = byte(bits >> (8 * index))
		}
		_, err := digest.Write(word[:])
		require.NoError(t, err)
	}
	assert.Equal(t, consistentGoldenDigest, digest.Sum64(), "digest %#x", digest.Sum64())
}

func TestConsistentFunctionsRejectInvalidInput(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		call func(a, b []float32) float32
		name string
	}{
		{name: "cosine", call: CosineSimilarityConsistent},
		{name: "euclidean", call: EuclideanSimilarityConsistent},
		{name: "euclid squared", call: EuclidSqF32Consistent},
		{name: "dot product", call: DotProductSimilarityConsistent},
		{name: "compute", call: func(a, b []float32) float32 { return ComputeSimilarityConsistent(a, b, Cosine) }},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			assert.Zero(t, testCase.call(nil, nil))
			assert.Zero(t, testCase.call([]float32{1, 2}, []float32{1}))
		})
	}
	assert.Zero(t, CosineSimilarityConsistent([]float32{0, 0}, []float32{1, 1}))
	assert.Zero(t, NormF32Consistent(nil))
	zero := []float32{0, 0, 0}
	NormaliseF32Consistent(zero)
	assert.Equal(t, []float32{0, 0, 0}, zero)
	assert.Panics(t, func() { DotF64Consistent([]float64{1}, nil) })
}

func TestComputeSimilarityConsistentSelectsTheMetric(t *testing.T) {
	t.Parallel()

	a := []float32{1, 2, 3}
	b := []float32{3, -2, 1}
	testCases := []struct {
		metric Metric
		want   float32
	}{
		{metric: Cosine, want: CosineSimilarityConsistent(a, b)},
		{metric: Euclidean, want: EuclideanSimilarityConsistent(a, b)},
		{metric: DotProduct, want: DotProductSimilarityConsistent(a, b)},
		{metric: Metric("unknown"), want: CosineSimilarityConsistent(a, b)},
	}
	for _, testCase := range testCases {
		t.Run(string(testCase.metric), func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.want, ComputeSimilarityConsistent(a, b, testCase.metric))
		})
	}
}

func FuzzConsistentFunctionsMatchTheReference(f *testing.F) {
	f.Add([]byte{0, 0, 128, 63, 0, 0, 0, 64}, []byte{0, 0, 64, 64, 0, 0, 128, 64})
	f.Add(make([]byte, 4*40), make([]byte, 4*40))
	f.Fuzz(func(t *testing.T, first []byte, second []byte) {
		a, b := float32sFromBytes(first), float32sFromBytes(second)
		length := min(len(a), len(b))
		a, b = a[:length], b[:length]
		if length == 0 {
			return
		}
		dot := referenceOrderedSum(referenceProducts(a, b))
		requireSameBits(t, float32(dot), DotProductSimilarityConsistent(a, b), "dot product")
		requireSameBits(t, float32(referenceOrderedSum(referenceSquaredDifferences(a, b))), EuclidSqF32Consistent(a, b), "squared distance")
		requireSameBits(t, float32(math.Sqrt(referenceOrderedSum(referenceProducts(a, a)))), NormF32Consistent(a), "norm")
	})
}

type consistentInput struct {
	name string
	a    []float32
	b    []float32
}

func consistentInputs() []consistentInput {
	random := rand.New(rand.NewPCG(0xC0457, 0x15E7))
	generators := []struct {
		generate func() float32
		name     string
	}{
		{name: "unit", generate: func() float32 { return random.Float32()*2 - 1 }},
		{name: "wide", generate: func() float32 { return float32(math.Ldexp(random.Float64()-0.5, random.IntN(160)-80)) }},
		{name: "huge", generate: func() float32 { return (random.Float32()*2 - 1) * 1e30 }},
		{name: "tiny", generate: func() float32 { return (random.Float32()*2 - 1) * 1e-30 }},
	}
	var inputs []consistentInput
	for _, generator := range generators {
		for _, length := range consistentLengths {
			a, b := make([]float32, length), make([]float32, length)
			for index := range a {
				a[index], b[index] = generator.generate(), generator.generate()
			}
			inputs = append(inputs, consistentInput{name: fmt.Sprintf("%s/%d", generator.name, length), a: a, b: b})
		}
	}
	return inputs
}

func consistentGoldenResults() []float64 {
	var results []float64
	for _, input := range consistentInputs() {
		a, b := input.a, input.b
		results = append(results,
			float64(CosineSimilarityConsistent(a, b)),
			float64(EuclideanSimilarityConsistent(a, b)),
			float64(EuclidSqF32Consistent(a, b)),
			float64(DotProductSimilarityConsistent(a, b)),
			float64(NormF32Consistent(a)),
			DotF64Consistent(widen(a), widen(b)),
		)
		normalised := append([]float32(nil), a...)
		NormaliseF32Consistent(normalised)
		for _, value := range normalised {
			results = append(results, float64(value))
		}
	}
	return results
}

func referenceProducts(a, b []float32) []float64 {
	products := make([]float64, len(a))
	for index := range a {
		products[index] = float64(float64(a[index]) * float64(b[index]))
	}
	return products
}

func referenceProductsF64(a, b []float64) []float64 {
	products := make([]float64, len(a))
	for index := range a {
		products[index] = float64(a[index] * b[index])
	}
	return products
}

func referenceSquaredDifferences(a, b []float32) []float64 {
	squares := make([]float64, len(a))
	for index := range a {
		difference := float64(float64(a[index]) - float64(b[index]))
		squares[index] = float64(difference * difference)
	}
	return squares
}

func referenceOrderedSum(terms []float64) float64 {
	total := 0.0
	whole := len(terms) &^ (sumPartialsF64 - 1)
	if whole > sumPartialsF64 {
		partials := append([]float64(nil), terms[:sumPartialsF64]...)
		for start := sumPartialsF64; start < whole; start += sumPartialsF64 {
			for lane := range partials {
				partials[lane] += terms[start+lane]
			}
		}
		for _, partial := range partials {
			total += partial
		}
		terms = terms[whole:]
	}
	for _, term := range terms {
		total += term
	}
	return total
}

func widen(values []float32) []float64 {
	wide := make([]float64, len(values))
	for index, value := range values {
		wide[index] = float64(value)
	}
	return wide
}

func float32sFromBytes(data []byte) []float32 {
	values := make([]float32, len(data)/4)
	for index := range values {
		bits := uint32(data[4*index]) | uint32(data[4*index+1])<<8 | uint32(data[4*index+2])<<16 | uint32(data[4*index+3])<<24
		values[index] = math.Float32frombits(bits)
	}
	return values
}

func requireSameBits(t *testing.T, want, got float32, label string) {
	t.Helper()
	if math.IsNaN(float64(want)) {
		require.Truef(t, math.IsNaN(float64(got)), "%s: want NaN, got %v", label, got)
		return
	}
	require.Equalf(t, math.Float32bits(want), math.Float32bits(got), "%s: want %v, got %v", label, want, got)
}

func TestDotF64ConsistentMatchesTheBlockedReference(t *testing.T) {
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			random := rand.New(rand.NewPCG(0x5eed, 0xd07))
			compared, nanResults, samePayload := 0, 0, 0
			for length := 0; length <= orderedDotMaxLength; length++ {
				for trial := range orderedDotCasesPerLength {
					a, b := orderedDotOperands(random, length, trial)
					want := dotF64Blocked(a, b)
					got := DotF64Consistent(a, b)
					if math.IsNaN(want) && math.IsNaN(got) {
						if math.Float64bits(want) == math.Float64bits(got) {
							samePayload++
						}
					} else {
						require.Equalf(t, math.Float64bits(want), math.Float64bits(got),
							"length %d trial %d: want %v (%#x), got %v (%#x)", length, trial, want, math.Float64bits(want), got, math.Float64bits(got))
					}
					plain := referenceOrderedSum(referenceProductsF64(a, b))
					if math.IsNaN(plain) {
						require.Truef(t, math.IsNaN(got), "length %d trial %d: want NaN, got %v", length, trial, got)
						nanResults++
					} else {
						require.Equalf(t, math.Float64bits(plain), math.Float64bits(got), "length %d trial %d: plain reference", length, trial)
					}
					compared++
				}
			}
			t.Logf("%d operand pairs, %d with a NaN result, %d of those with the same payload", compared, nanResults, samePayload)
		})
	}
}

func TestDotF64ConsistentKeepsTheSignOfZero(t *testing.T) {
	t.Parallel()

	negativeZero := math.Copysign(0, -1)
	for _, length := range []int{0, 1, 15, 16, 17, 31, 32, 33, 48, 255, 256, 600} {
		a := make([]float64, length)
		b := make([]float64, length)
		for index := range a {
			a[index], b[index] = negativeZero, 1
		}
		want := dotF64Blocked(a, b)
		got := DotF64Consistent(a, b)
		require.Equalf(t, math.Float64bits(want), math.Float64bits(got), "length %d", length)
		require.Falsef(t, math.Signbit(got), "length %d: SumF64 starts from +0", length)
	}
}

func BenchmarkDotF64Consistent(b *testing.B) {
	for _, length := range []int{16, 64, 255, 256, 1024} {
		x, y := benchmarkOperands(length)
		b.Run(fmt.Sprintf("consistent/%d", length), func(b *testing.B) {
			for b.Loop() {
				orderedDotSink = DotF64Consistent(x, y)
			}
		})
		b.Run(fmt.Sprintf("blocked/%d", length), func(b *testing.B) {
			for b.Loop() {
				orderedDotSink = dotF64Blocked(x, y)
			}
		})
		b.Run(fmt.Sprintf("fused/%d", length), func(b *testing.B) {
			for b.Loop() {
				orderedDotSink = DotF64(x, y)
			}
		})
	}
}

func dotF64Blocked(a, b []float64) float64 {
	sum := newOrderedSumF64(len(a))
	var products [termBlock]float64
	for start := 0; start < len(a); start += termBlock {
		end := min(start+termBlock, len(a))
		block := products[:end-start]
		mulF64(block, a[start:end], b[start:end])
		sum.add(block)
	}
	return sum.total
}

func orderedDotOperands(random *rand.Rand, length int, trial int) ([]float64, []float64) {
	a := make([]float64, length)
	b := make([]float64, length)
	for index := range a {
		a[index] = orderedDotValue(random, trial%6)
		b[index] = orderedDotValue(random, trial%6)
	}
	return a, b
}

func orderedDotValue(random *rand.Rand, kind int) float64 {
	sign := 1.0
	if random.IntN(2) == 0 {
		sign = -1
	}
	switch kind {
	case 1:
		if random.IntN(64) == 0 {
			return orderedDotSpecial(random)
		}
	case 2:
		if random.IntN(2) == 0 {
			return orderedDotSpecial(random)
		}
	case 3:
		return math.Copysign(0, sign)
	case 4:
		return sign * math.Float64frombits(random.Uint64N(1<<52))
	case 5:
		return sign * math.Ldexp(1+random.Float64(), 480+random.IntN(50))
	}
	return sign * (0.5 + random.Float64()) * math.Pow(10, float64(random.IntN(41)-20))
}

func orderedDotSpecial(random *rand.Rand) float64 {
	switch random.IntN(7) {
	case 0:
		return math.Copysign(0, -1)
	case 1:
		return 0
	case 2:
		return math.Inf(1)
	case 3:
		return math.Inf(-1)
	case 4:
		return math.Float64frombits(0x7ff8000000000000 | random.Uint64N(1<<51))
	case 5:
		return math.Float64frombits(1 + random.Uint64N(1<<52-1))
	default:
		return math.MaxFloat64
	}
}

func benchmarkOperands(length int) ([]float64, []float64) {
	x := make([]float64, length)
	y := make([]float64, length)
	for index := range x {
		x[index] = float64((index*7)%31-15) * 0.01
		y[index] = float64((index*13)%17-8) * 0.1
	}
	return x, y
}
