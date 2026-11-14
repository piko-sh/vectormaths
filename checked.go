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
)

// Valid reports whether m is one of the supported metrics.
//
// Returns bool which is true for Cosine, Euclidean and DotProduct.
func (m Metric) Valid() bool {
	return m == Cosine || m == Euclidean || m == DotProduct
}

// ComputeSimilarityChecked is ComputeSimilarity that reports invalid input instead of
// returning 0 or falling back to cosine similarity.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector.
// Takes metric (Metric) which selects the similarity method.
//
// Returns float32 which is the similarity score using the chosen metric.
// Returns error which wraps ErrUnknownMetric, ErrLengthMismatch, ErrEmptyVector or
// ErrZeroMagnitude.
func ComputeSimilarityChecked(a, b []float32, metric Metric) (float32, error) {
	switch metric {
	case Cosine:
		return CosineSimilarityChecked(a, b)
	case Euclidean:
		return EuclideanSimilarityChecked(a, b)
	case DotProduct:
		return DotProductSimilarityChecked(a, b)
	default:
		return 0, fmt.Errorf("%w: %q", ErrUnknownMetric, metric)
	}
}

// CosineSimilarityChecked is CosineSimilarity that reports invalid input instead of
// returning 0.
//
// Takes a ([]float32) which is the first vector to compare.
// Takes b ([]float32) which is the second vector to compare.
//
// Returns float32 which is a value in [-1, 1].
// Returns error which wraps ErrLengthMismatch, ErrEmptyVector or ErrZeroMagnitude.
func CosineSimilarityChecked(a, b []float32) (float32, error) {
	if err := checkPair("CosineSimilarityChecked", len(a), len(b)); err != nil {
		return 0, err
	}
	normA := dotF32(a, a)
	normB := dotF32(b, b)
	if normA == 0 || normB == 0 {
		return 0, fmt.Errorf("%w: CosineSimilarityChecked", ErrZeroMagnitude)
	}
	return dotF32(a, b) / float32(math.Sqrt(float64(normA)*float64(normB))), nil
}

// EuclideanSimilarityChecked is EuclideanSimilarity that reports invalid input instead of
// returning 0.
//
// Takes a ([]float32) which is the first vector to compare.
// Takes b ([]float32) which is the second vector to compare.
//
// Returns float32 which is a value in (0, 1] where 1 indicates identical vectors.
// Returns error which wraps ErrLengthMismatch or ErrEmptyVector.
func EuclideanSimilarityChecked(a, b []float32) (float32, error) {
	if err := checkPair("EuclideanSimilarityChecked", len(a), len(b)); err != nil {
		return 0, err
	}
	return EuclideanSimilarity(a, b), nil
}

// EuclidSqF32Checked is EuclidSqF32 that reports invalid input instead of returning 0.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector.
//
// Returns float32 which is the sum of squared differences.
// Returns error which wraps ErrLengthMismatch or ErrEmptyVector.
func EuclidSqF32Checked(a, b []float32) (float32, error) {
	if err := checkPair("EuclidSqF32Checked", len(a), len(b)); err != nil {
		return 0, err
	}
	return euclidSqF32Kern(a, b), nil
}

// DotProductSimilarityChecked is DotProductSimilarity that reports invalid input instead
// of returning 0.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector.
//
// Returns float32 which is the dot product.
// Returns error which wraps ErrLengthMismatch or ErrEmptyVector.
func DotProductSimilarityChecked(a, b []float32) (float32, error) {
	if err := checkPair("DotProductSimilarityChecked", len(a), len(b)); err != nil {
		return 0, err
	}
	return dotF32(a, b), nil
}

// NormF32Checked is NormF32 that reports an empty vector instead of returning 0.
//
// Takes v ([]float32) which is the input vector.
//
// Returns float32 which is the L2 norm.
// Returns error which wraps ErrEmptyVector when v is empty.
func NormF32Checked(v []float32) (float32, error) {
	if len(v) == 0 {
		return 0, fmt.Errorf("%w: NormF32Checked", ErrEmptyVector)
	}
	return NormF32(v), nil
}

// DotF64Checked is DotF64 that returns an error instead of panicking when the slices
// have different lengths. Empty slices are valid and yield 0.
//
// Takes a ([]float64) which is the first operand slice.
// Takes b ([]float64) which is the second operand slice.
//
// Returns float64 which is the dot product.
// Returns error which wraps ErrLengthMismatch when the lengths differ.
func DotF64Checked(a, b []float64) (float64, error) {
	if err := checkLengths("DotF64Checked", len(a), len(b)); err != nil {
		return 0, err
	}
	return DotF64(a, b), nil
}

// AddF64Checked is AddF64 that returns an error instead of panicking when the slices
// have different lengths. dst is left untouched on error.
//
// Takes dst ([]float64) which is the destination slice.
// Takes a ([]float64) which is the first operand slice.
// Takes b ([]float64) which is the second operand slice.
//
// Returns error which wraps ErrLengthMismatch when the lengths differ.
func AddF64Checked(dst, a, b []float64) error {
	if err := checkLengths("AddF64Checked", len(dst), len(a), len(b)); err != nil {
		return err
	}
	AddF64(dst, a, b)
	return nil
}

// checkPair checks that two vectors have the same, non-zero length.
//
// Takes function (string) which names the caller for the error message.
// Takes first (int) which is the first vector's length.
// Takes second (int) which is the second vector's length.
//
// Returns error which wraps ErrLengthMismatch or ErrEmptyVector.
func checkPair(function string, first, second int) error {
	if err := checkLengths(function, first, second); err != nil {
		return err
	}
	if first == 0 {
		return fmt.Errorf("%w: %s", ErrEmptyVector, function)
	}
	return nil
}

// checkLengths checks that every length equals the first.
//
// Takes function (string) which names the caller for the error message.
// Takes lengths (...int) which are the slice lengths to compare.
//
// Returns error which wraps ErrLengthMismatch naming the first differing length.
func checkLengths(function string, lengths ...int) error {
	for index, length := range lengths {
		if length != lengths[0] {
			return fmt.Errorf("%w: %s argument %d has length %d, want %d", ErrLengthMismatch, function, index, length, lengths[0])
		}
	}
	return nil
}
