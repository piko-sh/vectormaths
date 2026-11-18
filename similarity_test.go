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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCosineSimilarity(t *testing.T) {
	tests := []struct {
		name string
		a    []float32
		b    []float32
		want float32
		eps  float32
	}{
		{
			name: "identical vectors",
			a:    []float32{1, 0, 0},
			b:    []float32{1, 0, 0},
			want: 1.0,
			eps:  1e-6,
		},
		{
			name: "opposite vectors",
			a:    []float32{1, 0, 0},
			b:    []float32{-1, 0, 0},
			want: -1.0,
			eps:  1e-6,
		},
		{
			name: "orthogonal vectors",
			a:    []float32{1, 0, 0},
			b:    []float32{0, 1, 0},
			want: 0.0,
			eps:  1e-6,
		},
		{
			name: "normalised similar",
			a:    []float32{0.6, 0.8, 0},
			b:    []float32{0.8, 0.6, 0},
			want: 0.96,
			eps:  1e-5,
		},
		{
			name: "different lengths returns zero",
			a:    []float32{1, 0},
			b:    []float32{1, 0, 0},
			want: 0,
			eps:  0,
		},
		{
			name: "empty vectors return zero",
			a:    []float32{},
			b:    []float32{},
			want: 0,
			eps:  0,
		},
		{
			name: "zero vector returns zero",
			a:    []float32{0, 0, 0},
			b:    []float32{1, 2, 3},
			want: 0,
			eps:  0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := CosineSimilarity(tc.a, tc.b)
			assert.InDelta(t, tc.want, got, float64(tc.eps))
		})
	}
}

func TestEuclideanSimilarity(t *testing.T) {
	tests := []struct {
		name string
		a    []float32
		b    []float32
		want float32
		eps  float32
	}{
		{
			name: "identical vectors",
			a:    []float32{1, 2, 3},
			b:    []float32{1, 2, 3},
			want: 1.0,
			eps:  1e-6,
		},
		{
			name: "distant vectors",
			a:    []float32{0, 0, 0},
			b:    []float32{10, 10, 10},
			want: float32(1.0 / (1.0 + math.Sqrt(300))),
			eps:  1e-5,
		},
		{
			name: "unit distance",
			a:    []float32{0, 0},
			b:    []float32{1, 0},
			want: 0.5,
			eps:  1e-6,
		},
		{
			name: "different lengths returns zero",
			a:    []float32{1},
			b:    []float32{1, 2},
			want: 0,
			eps:  0,
		},
		{
			name: "empty vectors return zero",
			a:    []float32{},
			b:    []float32{},
			want: 0,
			eps:  0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := EuclideanSimilarity(tc.a, tc.b)
			assert.InDelta(t, tc.want, got, float64(tc.eps))
		})
	}
}

func TestDotProductSimilarity(t *testing.T) {
	tests := []struct {
		name string
		a    []float32
		b    []float32
		want float32
		eps  float32
	}{
		{
			name: "unit vectors same direction",
			a:    []float32{1, 0, 0},
			b:    []float32{1, 0, 0},
			want: 1.0,
			eps:  1e-6,
		},
		{
			name: "orthogonal vectors",
			a:    []float32{1, 0},
			b:    []float32{0, 1},
			want: 0.0,
			eps:  1e-6,
		},
		{
			name: "scaled vectors",
			a:    []float32{2, 3},
			b:    []float32{4, 5},
			want: 23.0,
			eps:  1e-5,
		},
		{
			name: "negative dot product",
			a:    []float32{1, 0},
			b:    []float32{-1, 0},
			want: -1.0,
			eps:  1e-6,
		},
		{
			name: "different lengths returns zero",
			a:    []float32{1, 2, 3},
			b:    []float32{1, 2},
			want: 0,
			eps:  0,
		},
		{
			name: "empty vectors return zero",
			a:    []float32{},
			b:    []float32{},
			want: 0,
			eps:  0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := DotProductSimilarity(tc.a, tc.b)
			assert.InDelta(t, tc.want, got, float64(tc.eps))
		})
	}
}

func TestComputeSimilarity(t *testing.T) {
	a := []float32{1, 0, 0}
	b := []float32{0, 1, 0}

	t.Run("cosine metric", func(t *testing.T) {
		got := ComputeSimilarity(a, b, Cosine)
		assert.InDelta(t, 0.0, got, 1e-6)
	})

	t.Run("euclidean metric", func(t *testing.T) {
		got := ComputeSimilarity(a, b, Euclidean)
		expected := float32(1.0 / (1.0 + math.Sqrt(2)))
		assert.InDelta(t, expected, got, 1e-5)
	})

	t.Run("dot_product metric", func(t *testing.T) {
		got := ComputeSimilarity(a, b, DotProduct)
		assert.InDelta(t, 0.0, got, 1e-6)
	})

	t.Run("unknown metric defaults to cosine", func(t *testing.T) {
		got := ComputeSimilarity(a, b, "unknown")
		cosine := CosineSimilarity(a, b)
		assert.Equal(t, cosine, got)
	})
}

func scalarDotF32(a, b []float32) float32 {
	var sum float64
	for index := range a {
		sum += float64(a[index]) * float64(b[index])
	}
	return float32(sum)
}

func scalarEuclidSqF32(a, b []float32) float32 {
	var sum float64
	for index := range a {
		diff := float64(a[index]) - float64(b[index])
		sum += diff * diff
	}
	return float32(sum)
}

func TestDotProductSimilarityKnownValues(t *testing.T) {
	tests := []struct {
		name string
		a    []float32
		b    []float32
		want float32
		eps  float64
	}{
		{
			name: "empty",
			a:    []float32{},
			b:    []float32{},
			want: 0,
			eps:  0,
		},
		{
			name: "single element",
			a:    []float32{3},
			b:    []float32{4},
			want: 12,
			eps:  1e-6,
		},
		{
			name: "three elements (tail only)",
			a:    []float32{1, 2, 3},
			b:    []float32{4, 5, 6},
			want: 32,
			eps:  1e-5,
		},
		{
			name: "four elements (exact SIMD width)",
			a:    []float32{1, 2, 3, 4},
			b:    []float32{5, 6, 7, 8},
			want: 70,
			eps:  1e-5,
		},
		{
			name: "five elements (one SIMD + one tail)",
			a:    []float32{1, 2, 3, 4, 5},
			b:    []float32{6, 7, 8, 9, 10},
			want: 130,
			eps:  1e-4,
		},
		{
			name: "eight elements (two SIMD iterations)",
			a:    []float32{1, 1, 1, 1, 1, 1, 1, 1},
			b:    []float32{2, 2, 2, 2, 2, 2, 2, 2},
			want: 16,
			eps:  1e-6,
		},
		{
			name: "negative values",
			a:    []float32{-1, 2, -3, 4},
			b:    []float32{4, -3, 2, -1},
			want: -20,
			eps:  1e-5,
		},
		{
			name: "self-dot (norm squared)",
			a:    []float32{3, 4},
			b:    []float32{3, 4},
			want: 25,
			eps:  1e-6,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := DotProductSimilarity(tc.a, tc.b)
			assert.InDelta(t, tc.want, got, tc.eps)
		})
	}
}

func TestEuclidSqF32KnownValues(t *testing.T) {
	tests := []struct {
		name string
		a    []float32
		b    []float32
		want float32
		eps  float64
	}{
		{
			name: "empty",
			a:    []float32{},
			b:    []float32{},
			want: 0,
			eps:  0,
		},
		{
			name: "identical",
			a:    []float32{1, 2, 3},
			b:    []float32{1, 2, 3},
			want: 0,
			eps:  1e-6,
		},
		{
			name: "unit distance",
			a:    []float32{0, 0},
			b:    []float32{1, 0},
			want: 1,
			eps:  1e-6,
		},
		{
			name: "four elements (exact SIMD width)",
			a:    []float32{1, 2, 3, 4},
			b:    []float32{5, 6, 7, 8},
			want: 64,
			eps:  1e-5,
		},
		{
			name: "five elements (SIMD + tail)",
			a:    []float32{0, 0, 0, 0, 0},
			b:    []float32{3, 4, 0, 0, 5},
			want: 50,
			eps:  1e-5,
		},
		{
			name: "negative differences",
			a:    []float32{10, 20, 30},
			b:    []float32{7, 16, 25},
			want: 34,
			eps:  1e-5,
		},
	}

	tests[5].want = 50

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := EuclidSqF32(tc.a, tc.b)
			assert.InDelta(t, tc.want, got, tc.eps)
		})
	}
}

func TestDotProductSimilarityMatchesAFloat64Loop(t *testing.T) {
	randomSource := rand.New(rand.NewPCG(42, 42>>1|1))
	sizes := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 128, 255, 256, 768, 1536}

	for _, dimension := range sizes {
		t.Run(fmt.Sprintf("n=%d", dimension), func(t *testing.T) {
			a := randomVector(randomSource, dimension)
			b := randomVector(randomSource, dimension)

			got := DotProductSimilarity(a, b)
			want := scalarDotF32(a, b)

			if want == 0 {
				assert.Equal(t, want, got)
				return
			}

			relErr := math.Abs(float64(got-want)) / math.Abs(float64(want))
			require.Less(t, relErr, 1e-4,
				"n=%d: got=%v want=%v relErr=%v", dimension, got, want, relErr)
		})
	}
}

func TestEuclidSqF32MatchesAFloat64Loop(t *testing.T) {
	randomSource := rand.New(rand.NewPCG(99, 99>>1|1))
	sizes := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 128, 255, 256, 768, 1536}

	for _, dimension := range sizes {
		t.Run(fmt.Sprintf("n=%d", dimension), func(t *testing.T) {
			a := randomVector(randomSource, dimension)
			b := randomVector(randomSource, dimension)

			got := EuclidSqF32(a, b)
			want := scalarEuclidSqF32(a, b)

			if want == 0 {
				assert.Equal(t, want, got)
				return
			}

			relErr := math.Abs(float64(got-want)) / math.Abs(float64(want))
			require.Less(t, relErr, 1e-4,
				"n=%d: got=%v want=%v relErr=%v", dimension, got, want, relErr)
		})
	}
}

func TestEuclidSqF32RejectsInvalidInput(t *testing.T) {
	t.Run("matching vectors", func(t *testing.T) {
		got := EuclidSqF32([]float32{1, 2, 3}, []float32{4, 5, 6})
		assert.InDelta(t, 27.0, got, 1e-5)
	})

	t.Run("different lengths returns zero", func(t *testing.T) {
		got := EuclidSqF32([]float32{1, 2}, []float32{1})
		assert.Equal(t, float32(0), got)
	})

	t.Run("empty returns zero", func(t *testing.T) {
		got := EuclidSqF32([]float32{}, []float32{})
		assert.Equal(t, float32(0), got)
	})
}

func BenchmarkDotProductSimilarity(b *testing.B) {
	dims := []int{3, 128, 768, 1536}
	for _, dim := range dims {
		b.Run(fmt.Sprintf("dim=%d", dim), func(b *testing.B) {
			randomSource := rand.New(rand.NewPCG(42, 42>>1|1))
			a := randomVector(randomSource, dim)
			v := randomVector(randomSource, dim)

			b.ReportAllocs()

			for b.Loop() {
				_ = DotProductSimilarity(a, v)
			}
		})
	}
}

func BenchmarkEuclidSqF32Similarity(b *testing.B) {
	dims := []int{3, 128, 768, 1536}
	for _, dim := range dims {
		b.Run(fmt.Sprintf("dim=%d", dim), func(b *testing.B) {
			randomSource := rand.New(rand.NewPCG(42, 42>>1|1))
			a := randomVector(randomSource, dim)
			v := randomVector(randomSource, dim)

			b.ReportAllocs()

			for b.Loop() {
				_ = EuclidSqF32(a, v)
			}
		})
	}
}

func BenchmarkCosineSimilarity(b *testing.B) {
	dims := []int{3, 128, 768, 1536}
	for _, dim := range dims {
		b.Run(fmt.Sprintf("dim=%d", dim), func(b *testing.B) {
			randomSource := rand.New(rand.NewPCG(42, 42>>1|1))
			a := randomVector(randomSource, dim)
			v := randomVector(randomSource, dim)

			b.ReportAllocs()

			for b.Loop() {
				_ = CosineSimilarity(a, v)
			}
		})
	}
}

func TestNormaliseF32(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		v := []float32{}
		NormaliseF32(v)
		assert.Empty(t, v)
	})

	t.Run("single_element", func(t *testing.T) {
		v := []float32{5.0}
		NormaliseF32(v)
		assert.InDelta(t, 1.0, v[0], 1e-6)
	})

	t.Run("zero_vector", func(t *testing.T) {
		v := []float32{0, 0, 0, 0}
		NormaliseF32(v)
		for _, x := range v {
			assert.Equal(t, float32(0), x)
		}
	})

	t.Run("unit_vector", func(t *testing.T) {
		v := []float32{1, 0, 0, 0}
		NormaliseF32(v)
		assert.InDelta(t, 1.0, v[0], 1e-6)
		assert.InDelta(t, 0.0, v[1], 1e-6)
		assert.InDelta(t, 0.0, v[2], 1e-6)
		assert.InDelta(t, 0.0, v[3], 1e-6)
	})

	t.Run("known_result_3_4", func(t *testing.T) {
		v := []float32{3, 4}
		NormaliseF32(v)
		assert.InDelta(t, 0.6, v[0], 1e-6)
		assert.InDelta(t, 0.8, v[1], 1e-6)
	})

	t.Run("negative_values", func(t *testing.T) {
		v := []float32{-3, -4}
		NormaliseF32(v)
		assert.InDelta(t, -0.6, v[0], 1e-6)
		assert.InDelta(t, -0.8, v[1], 1e-6)
	})

	sizes := []int{4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33}
	for _, dimension := range sizes {
		t.Run(fmt.Sprintf("size_%d_magnitude_is_one", dimension), func(t *testing.T) {
			randomSource := rand.New(rand.NewPCG(42, 42>>1|1))
			v := randomVector(randomSource, dimension)
			NormaliseF32(v)
			magnitude := NormF32(v)
			assert.InDelta(t, 1.0, magnitude, 1e-4,
				"n=%d: magnitude after normalisation should be ~1.0, got %v", dimension, magnitude)
		})
	}
}

func TestNormaliseF32MatchesAFloat64Loop(t *testing.T) {
	randomSource := rand.New(rand.NewPCG(99, 99>>1|1))
	sizes := []int{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 128, 255, 256, 768, 1536}

	for _, dimension := range sizes {
		t.Run(fmt.Sprintf("n=%d", dimension), func(t *testing.T) {
			simdVector := randomVector(randomSource, dimension)
			referenceVector := make([]float32, dimension)
			copy(referenceVector, simdVector)

			NormaliseF32(simdVector)
			scalarNormaliseF32(referenceVector)

			for index := range simdVector {
				if referenceVector[index] == 0 {
					assert.InDelta(t, 0.0, simdVector[index], 1e-6,
						"n=%d i=%d", dimension, index)
					continue
				}
				relErr := math.Abs(float64(simdVector[index]-referenceVector[index])) / math.Abs(float64(referenceVector[index]))
				require.Less(t, relErr, 1e-4,
					"n=%d i=%d: got=%v want=%v relErr=%v", dimension, index, simdVector[index], referenceVector[index], relErr)
			}
		})
	}
}

func TestNormF32(t *testing.T) {
	t.Run("3_4_triangle", func(t *testing.T) {
		assert.InDelta(t, 5.0, NormF32([]float32{3, 4}), 1e-6)
	})
	t.Run("zero_vector", func(t *testing.T) {
		assert.Equal(t, float32(0), NormF32([]float32{0, 0, 0}))
	})
	t.Run("empty", func(t *testing.T) {
		assert.Equal(t, float32(0), NormF32(nil))
	})
	t.Run("unit", func(t *testing.T) {
		assert.InDelta(t, 1.0, NormF32([]float32{1, 0, 0}), 1e-6)
	})
}

func BenchmarkNormaliseF32(b *testing.B) {
	dims := []int{3, 128, 768, 1536}
	for _, dim := range dims {
		b.Run(fmt.Sprintf("simd/dim=%d", dim), func(b *testing.B) {
			randomSource := rand.New(rand.NewPCG(42, 42>>1|1))
			v := randomVector(randomSource, dim)

			b.ReportAllocs()

			for b.Loop() {
				NormaliseF32(v)
			}
		})

		b.Run(fmt.Sprintf("scalar/dim=%d", dim), func(b *testing.B) {
			randomSource := rand.New(rand.NewPCG(42, 42>>1|1))
			v := randomVector(randomSource, dim)

			b.ReportAllocs()

			for b.Loop() {
				scalarNormaliseF32(v)
			}
		})
	}
}

func scalarNormaliseF32(v []float32) {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum == 0 {
		return
	}
	reciprocalSqrt := 1.0 / math.Sqrt(sum)
	for index := range v {
		v[index] = float32(float64(v[index]) * reciprocalSqrt)
	}
}

func randomVector(randomSource *rand.Rand, dimension int) []float32 {
	v := make([]float32, dimension)
	for index := range v {
		v[index] = randomSource.Float32()*2 - 1
	}
	return v
}

func TestFastFunctionsStayWithinTheirErrorBoundOfAFloat64Reference(t *testing.T) {
	t.Parallel()

	for _, input := range consistentInputs() {
		t.Run(input.name, func(t *testing.T) {
			t.Parallel()
			a, b := input.a, input.b
			length := float64(len(a))
			products, squaresA, squaresB := referenceProducts(a, b), referenceProducts(a, a), referenceProducts(b, b)
			differences := referenceSquaredDifferences(a, b)
			normA, normB := sumF64Plain(squaresA), sumF64Plain(squaresB)

			assertWithinFloat32Bound(t, sumF64Plain(products), DotProductSimilarity(a, b), sumAbsolute(products), length, "dot product")
			assertWithinFloat32Bound(t, sumF64Plain(differences), EuclidSqF32(a, b), sumAbsolute(differences), length, "squared distance")
			assertWithinFloat32Bound(t, math.Sqrt(normA), NormF32(a), math.Sqrt(normA), 2*length, "norm")
			if normA != 0 && normB != 0 {
				assertWithinFloat32Bound(t, sumF64Plain(products)/math.Sqrt(normA*normB), CosineSimilarity(a, b), 1, 3*length, "cosine")
			}

			normalised := append([]float32(nil), a...)
			NormaliseF32(normalised)
			for index, value := range a {
				want := float64(value)
				if normA != 0 {
					want /= math.Sqrt(normA)
				}
				assertWithinFloat32Bound(t, want, normalised[index], math.Abs(want), 2*length, fmt.Sprintf("normalised [%d]", index))
			}

			wideA, wideB := widen(a), widen(b)
			wideProducts := referenceProductsF64(wideA, wideB)
			bound := (length + 2) * 0x1p-53 * sumAbsolute(wideProducts)
			assert.InDeltaf(t, sumF64Plain(wideProducts), DotF64(wideA, wideB), bound+math.SmallestNonzeroFloat64, "DotF64")
		})
	}
}

func TestFastFunctionsRecomputeOutOfRangeSumsConsistently(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name string
		a    []float32
		b    []float32

		sumsOverflow bool
	}{
		{name: "overflowing squares", a: []float32{3e20, -2e20, 1e20, 5}, b: []float32{1e20, 4e20, -2e20, 1}, sumsOverflow: true},
		{name: "underflowing squares", a: []float32{3e-30, -2e-30, 1e-30, 5e-31}, b: []float32{1e-30, 4e-30, -2e-30, 1e-31}, sumsOverflow: false},
		{name: "products that cancel after overflowing", a: []float32{1e20, -1e20, 1}, b: []float32{1e20, 1e20, 1}, sumsOverflow: true},
		{name: "zero vector", a: []float32{0, 0, 0}, b: []float32{1, 2, 3}, sumsOverflow: true},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			a, b := testCase.a, testCase.b
			requireSameBits(t, CosineSimilarityConsistent(a, b), CosineSimilarity(a, b), "cosine")
			requireSameBits(t, NormF32Consistent(a), NormF32(a), "norm")
			if testCase.sumsOverflow {
				requireSameBits(t, DotProductSimilarityConsistent(a, b), DotProductSimilarity(a, b), "dot product")
				requireSameBits(t, EuclidSqF32Consistent(a, b), EuclidSqF32(a, b), "squared distance")
			}

			fast, consistent := append([]float32(nil), a...), append([]float32(nil), a...)
			NormaliseF32(fast)
			NormaliseF32Consistent(consistent)
			for index := range fast {
				requireSameBits(t, consistent[index], fast[index], fmt.Sprintf("normalised [%d]", index))
			}
		})
	}
}

func TestCosineSimilarityStaysWithinMinusOneAndOne(t *testing.T) {
	t.Parallel()

	randomSource := rand.New(rand.NewPCG(3, 5))
	for _, dimension := range []int{1, 3, 8, 17, 64, 768} {
		a := randomVector(randomSource, dimension)
		negated := make([]float32, dimension)
		for index, value := range a {
			negated[index] = -value
		}
		for _, similarity := range []float32{CosineSimilarity(a, a), CosineSimilarity(a, negated), CosineSimilarityConsistent(a, a), CosineSimilarityConsistent(a, negated)} {
			assert.LessOrEqualf(t, similarity, float32(1), "n=%d", dimension)
			assert.GreaterOrEqualf(t, similarity, float32(-1), "n=%d", dimension)
		}
	}
	assert.True(t, math.IsNaN(float64(CosineSimilarity([]float32{float32(math.NaN()), 1}, []float32{1, 1}))))
}

func FuzzFastFunctionsStayWithinTheirErrorBound(f *testing.F) {
	f.Add([]byte{0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64}, []byte{0, 0, 64, 64, 0, 0, 128, 64, 0, 0, 128, 191})
	f.Add(make([]byte, 4*67), make([]byte, 4*67))
	f.Fuzz(func(t *testing.T, first []byte, second []byte) {
		a, b := float32sFromBytes(first), float32sFromBytes(second)
		length := min(len(a), len(b))
		a, b = a[:length], b[:length]
		for index := range length {
			if !isFiniteF32(a[index]) || !isFiniteF32(b[index]) {
				return
			}
		}
		products, differences := referenceProducts(a, b), referenceSquaredDifferences(a, b)
		if length == 0 || math.IsInf(sumAbsolute(products), 0) || math.IsInf(sumAbsolute(differences), 0) {
			return
		}
		assertWithinFloat32Bound(t, sumF64Plain(products), DotProductSimilarity(a, b), sumAbsolute(products), float64(length), "dot product")
		assertWithinFloat32Bound(t, sumF64Plain(differences), EuclidSqF32(a, b), sumAbsolute(differences), float64(length), "squared distance")
		similarity := CosineSimilarity(a, b)
		assert.LessOrEqual(t, similarity, float32(1))
		assert.GreaterOrEqual(t, similarity, float32(-1))
		normalised := append([]float32(nil), a...)
		NormaliseF32(normalised)
		for _, value := range normalised {
			assert.LessOrEqual(t, math.Abs(float64(value)), 1+0x1p-20)
		}
	})
}

func assertWithinFloat32Bound(t *testing.T, want float64, got float32, scale float64, terms float64, label string) {
	t.Helper()
	if math.Abs(want) > math.MaxFloat32 {
		assert.Truef(t, math.IsInf(float64(got), int(math.Copysign(1, want))), "%s: want %v, got %v", label, want, got)
		return
	}
	bound := (terms+2)*0x1p-24*scale + (terms+1)*0x1p-149
	assert.InDeltaf(t, want, float64(got), bound, "%s: want %v, got %v, bound %v", label, want, got, bound)
}

func sumF64Plain(terms []float64) float64 {
	total := 0.0
	for _, term := range terms {
		total += term
	}
	return total
}

func sumAbsolute(terms []float64) float64 {
	total := 0.0
	for _, term := range terms {
		total += math.Abs(term)
	}
	return total
}
