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
	"math"
)

// Metric specifies how to measure similarity between vectors.
type Metric string

const (
	// Cosine selects cosine similarity.
	Cosine Metric = "cosine"

	// Euclidean uses Euclidean distance converted to a similarity score in [0, 1] where 1
	// means identical vectors.
	Euclidean Metric = "euclidean"

	// DotProduct selects the raw dot product.
	DotProduct Metric = "dot_product"

	// smallestNormalF32 is the smallest positive normal float32.
	smallestNormalF32 = 0x1p-126
)

// ComputeSimilarity calculates vector similarity using the selected metric.
//
// Results can differ between CPUs. ComputeSimilarityConsistent gives the same bits across
// CPUs.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector.
// Takes metric (Metric) which selects the similarity method.
//
// Returns float32 which is the chosen similarity score, using cosine for an unknown
// metric.
func ComputeSimilarity(a, b []float32, metric Metric) float32 {
	switch metric {
	case Euclidean:
		return EuclideanSimilarity(a, b)
	case DotProduct:
		return DotProductSimilarity(a, b)
	default:
		return CosineSimilarity(a, b)
	}
}

// CosineSimilarity calculates the cosine similarity between two vectors.
//
// Accumulation order and fused multiply-add can make results differ between CPUs. A zero,
// subnormal, infinite or NaN squared norm triggers recomputation in float64.
// CosineSimilarityConsistent gives the same bits across CPUs.
//
// Takes a ([]float32) which is the first vector to compare.
// Takes b ([]float32) which is the second vector to compare.
//
// Returns float32 which is in [-1, 1], or zero when lengths differ, vectors are empty or
// either vector has zero magnitude. A NaN element gives NaN.
func CosineSimilarity(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	similarity, _ := cosine(a, b)
	return similarity
}

// EuclideanSimilarity converts Euclidean distance to a similarity score.
//
// Results can differ between CPUs. EuclideanSimilarityConsistent gives the same bits
// across CPUs.
//
// Takes a ([]float32) which is the first vector to compare.
// Takes b ([]float32) which is the second vector to compare.
//
// Returns float32 which is in [0, 1], or zero when lengths differ or vectors are empty.
func EuclideanSimilarity(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	distance := math.Sqrt(float64(squaredDistance(a, b)))
	return float32(1.0 / (1.0 + distance))
}

// EuclidSqF32 computes the squared Euclidean distance between two float32 vectors.
//
// Results can differ between CPUs. Non-finite sums are recomputed in float64.
// EuclidSqF32Consistent gives the same bits across CPUs.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector.
//
// Returns float32 which is the sum of squared differences, or 0 if the vectors have
// different lengths or are empty.
func EuclidSqF32(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	return squaredDistance(a, b)
}

// DotProductSimilarity calculates the dot product between two vectors.
//
// Results can differ between CPUs. Non-finite sums are recomputed in float64.
// DotProductSimilarityConsistent gives the same bits across CPUs.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector.
//
// Returns float32 which is the dot product, or zero if the vectors have different lengths
// or are empty. DotProductSimilarityChecked reports those cases as errors.
func DotProductSimilarity(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	if dot := dotF32(a, b); isFiniteF32(dot) {
		return dot
	}
	return float32(dotF64Widened(a, b))
}

// NormaliseF32 scales a float32 vector in place to unit length.
//
// A zero vector is left unchanged. Results can differ between CPUs. A zero, subnormal,
// infinite or NaN sum of squares triggers recomputation in float64.
// NormaliseF32Consistent gives the same bits across CPUs.
//
// Takes v ([]float32) which is modified in place.
func NormaliseF32(v []float32) {
	if len(v) == 0 {
		return
	}
	if sum := normaliseF32(v); !inNormalRangeF32(sum) {
		NormaliseF32Consistent(v)
	}
}

// NormF32 returns the L2 magnitude of a float32 vector.
//
// Results can differ between CPUs. A zero, subnormal, infinite or NaN sum of squares
// triggers recomputation in float64. NormF32Consistent gives the same bits across CPUs.
//
// Takes v ([]float32) which is the input vector.
//
// Returns float32 which is the L2 norm, or 0 if the vector is empty.
func NormF32(v []float32) float32 {
	if len(v) == 0 {
		return 0
	}
	if sum := dotF32(v, v); inNormalRangeF32(sum) {
		return float32(math.Sqrt(float64(sum)))
	}
	return NormF32Consistent(v)
}

// DotF64 computes the dot product of two float64 slices.
//
// Results can differ between CPUs. DotF64Consistent gives the same bits across CPUs.
//
// A length mismatch causes a panic with an error wrapping ErrLengthMismatch.
//
// Takes a ([]float64) which is the first operand slice.
// Takes b ([]float64) which is the second operand slice.
//
// Returns float64 which is the dot product sum(a[i]*b[i]).
func DotF64(a, b []float64) float64 {
	requireEqualLengths("DotF64", len(a), len(b))
	return dotF64Kern(a, b)
}

// cosine computes the fast cosine similarity of two vectors of equal, non-zero length.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector, as long as a.
//
// Returns float32 which is the similarity clamped to [-1, 1], or 0 for a zero vector.
// Returns bool which is false when either vector has zero magnitude.
func cosine(a, b []float32) (float32, bool) {
	normA, normB := dotF32(a, a), dotF32(b, b)
	if !inNormalRangeF32(normA) || !inNormalRangeF32(normB) {
		return cosineConsistent(a, b)
	}
	return clampCosine(float64(dotF32(a, b)) / math.Sqrt(float64(normA)*float64(normB))), true
}

// squaredDistance computes the fast squared Euclidean distance of two vectors of equal
// length.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector, as long as a.
//
// Returns float32 which is the sum of squared differences.
func squaredDistance(a, b []float32) float32 {
	if sum := euclidSqF32Kern(a, b); isFiniteF32(sum) {
		return sum
	}
	return float32(squaredDistanceF64(a, b))
}

// clampCosine clamps a cosine to [-1, 1] against rounding and rounds it to float32.
//
// Takes value (float64) which is the unclamped cosine.
//
// Returns float32 which is in [-1, 1], or NaN when value is NaN.
func clampCosine(value float64) float32 {
	return float32(max(-1, min(1, value)))
}

// inNormalRangeF32 reports whether a non-negative sum is a normal finite float32, so that
// it neither overflowed nor lost precision to underflow.
//
// Takes sum (float32) which is the sum to check.
//
// Returns bool which is false for zero, subnormal, infinite and NaN sums.
func inNormalRangeF32(sum float32) bool {
	return sum >= smallestNormalF32 && sum <= math.MaxFloat32
}

// isFiniteF32 reports whether a float32 is neither infinite nor NaN.
//
// Takes value (float32) which is the value to check.
//
// Returns bool which is true for finite values.
func isFiniteF32(value float32) bool {
	return value-value == 0
}
