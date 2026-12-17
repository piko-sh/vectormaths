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

// ComputeSimilarityConsistent is ComputeSimilarity with the same result on every CPU,
// architecture and build.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector.
// Takes metric (Metric) which selects the similarity method.
//
// Returns float32 which is the chosen similarity score, using cosine for an unknown
// metric.
func ComputeSimilarityConsistent(a, b []float32, metric Metric) float32 {
	switch metric {
	case Euclidean:
		return EuclideanSimilarityConsistent(a, b)
	case DotProduct:
		return DotProductSimilarityConsistent(a, b)
	default:
		return CosineSimilarityConsistent(a, b)
	}
}

// CosineSimilarityConsistent calculates the cosine similarity between two vectors with
// the same result on every CPU, architecture and build.
//
// Products are rounded before addition and accumulated in float64 in the fixed order of
// SumF64.
//
// Takes a ([]float32) which is the first vector to compare.
// Takes b ([]float32) which is the second vector to compare.
//
// Returns float32 which is in [-1, 1], or zero when lengths differ, vectors are empty or
// either vector has zero magnitude. A NaN element gives NaN.
func CosineSimilarityConsistent(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	similarity, _ := cosineConsistent(a, b)
	return similarity
}

// EuclideanSimilarityConsistent converts Euclidean distance to a similarity score with
// the same result on every CPU, architecture and build.
//
// Takes a ([]float32) which is the first vector to compare.
// Takes b ([]float32) which is the second vector to compare.
//
// Returns float32 which is in [0, 1], or zero when lengths differ or vectors are empty.
func EuclideanSimilarityConsistent(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	distance := math.Sqrt(squaredDistanceF64(a, b))
	return float32(1.0 / (1.0 + distance))
}

// EuclidSqF32Consistent computes the squared Euclidean distance between two float32
// vectors with the same result on every CPU, architecture and build.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector.
//
// Returns float32 which is the sum of squared differences, or 0 if the vectors have
// different lengths or are empty.
func EuclidSqF32Consistent(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	return float32(squaredDistanceF64(a, b))
}

// DotProductSimilarityConsistent calculates the dot product between two vectors with the
// same result on every CPU, architecture and build.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector.
//
// Returns float32 which is the dot product, or zero if the vectors have different lengths
// or are empty.
func DotProductSimilarityConsistent(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	return float32(dotF64Widened(a, b))
}

// NormaliseF32Consistent scales v to unit length with the same result on every CPU,
// architecture and build.
//
// The magnitude and divisions are computed in float64. A zero vector is left unchanged.
//
// Takes v ([]float32) which is modified in place.
func NormaliseF32Consistent(v []float32) {
	norm := math.Sqrt(squaredNormF64(v))
	if norm == 0 {
		return
	}
	normaliseInPlace(v, norm)
}

// NormF32Consistent returns the L2 magnitude with the same result on every CPU,
// architecture and build.
//
// Takes v ([]float32) which is the input vector.
//
// Returns float32 which is the L2 norm, or 0 if the vector is empty.
func NormF32Consistent(v []float32) float32 {
	return float32(math.Sqrt(squaredNormF64(v)))
}

// DotF64Consistent computes the dot product of two float64 slices with the same result on
// every CPU, architecture and build.
//
// Each product is rounded before addition. The result equals SumF64 of those products,
// which are never stored: the products of each whole run of 16 go straight into the 16
// partial results, which start as the first 16 products themselves.
//
// A length mismatch causes a panic with an error wrapping ErrLengthMismatch.
//
// Takes a ([]float64) which is the first operand slice.
// Takes b ([]float64) which is the second operand slice.
//
// Returns float64 which is the dot product sum(a[i]*b[i]).
func DotF64Consistent(a, b []float64) float64 {
	requireEqualLengths("DotF64Consistent", len(a), len(b))
	var partials [sumPartialsF64]float64
	total := float64(0)
	if whole := len(a) &^ (sumPartialsF64 - 1); whole > sumPartialsF64 {
		mulF64(partials[:], a[:sumPartialsF64], b[:sumPartialsF64])
		dotPartialsF64(partials[:], a[sumPartialsF64:whole], b[sumPartialsF64:whole])
		total = refReduceAdd(total, partials[:])
		a, b = a[whole:], b[whole:]
	}
	var rest [2 * sumPartialsF64]float64
	mulF64(rest[:len(a)], a, b)
	return refReduceAdd(total, rest[:len(a)])
}

// cosineConsistent computes the consistent cosine similarity of two vectors of equal,
// non-zero length.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector, as long as a.
//
// Returns float32 which is the similarity clamped to [-1, 1], or 0 for a zero vector.
// Returns bool which is false when either vector has zero magnitude.
func cosineConsistent(a, b []float32) (float32, bool) {
	dot, normA, normB := cosineTermsF64(a, b)
	if normA == 0 || normB == 0 {
		return 0, false
	}
	return clampCosine(dot / math.Sqrt(normA*normB)), true
}
