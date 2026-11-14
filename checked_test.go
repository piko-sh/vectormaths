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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMetricValid(t *testing.T) {
	t.Parallel()

	for _, metric := range []Metric{Cosine, Euclidean, DotProduct} {
		assert.True(t, metric.Valid(), metric)
	}
	for _, metric := range []Metric{"", "manhattan", "Cosine"} {
		assert.False(t, metric.Valid(), metric)
	}
}

func TestCheckedSimilarityMatchesTheFastFunctions(t *testing.T) {
	t.Parallel()

	a := []float32{1, 2, 3, 4, 5}
	b := []float32{5, 4, 3, 2, 1}
	testCases := []struct {
		checked func(a, b []float32) (float32, error)
		fast    func(a, b []float32) float32
		name    string
	}{
		{name: "cosine", checked: CosineSimilarityChecked, fast: CosineSimilarity},
		{name: "euclidean", checked: EuclideanSimilarityChecked, fast: EuclideanSimilarity},
		{name: "euclid squared", checked: EuclidSqF32Checked, fast: EuclidSqF32},
		{name: "dot product", checked: DotProductSimilarityChecked, fast: DotProductSimilarity},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			got, err := testCase.checked(a, b)
			require.NoError(t, err)
			assert.InDelta(t, testCase.fast(a, b), got, 1e-6)

			_, err = testCase.checked(a, b[:4])
			require.ErrorIs(t, err, ErrLengthMismatch)

			_, err = testCase.checked(nil, nil)
			require.ErrorIs(t, err, ErrEmptyVector)
		})
	}
}

func TestComputeSimilarityChecked(t *testing.T) {
	t.Parallel()

	a := []float32{1, 0, 0}
	b := []float32{0, 1, 0}
	testCases := []struct {
		wantErr  error
		name     string
		metric   Metric
		expected float32
	}{
		{name: "cosine", metric: Cosine, expected: 0, wantErr: nil},
		{name: "euclidean", metric: Euclidean, expected: float32(1 / (1 + math.Sqrt2)), wantErr: nil},
		{name: "dot product", metric: DotProduct, expected: 0, wantErr: nil},
		{name: "unknown metric", metric: "manhattan", expected: 0, wantErr: ErrUnknownMetric},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			got, err := ComputeSimilarityChecked(a, b, testCase.metric)
			if testCase.wantErr != nil {
				require.ErrorIs(t, err, testCase.wantErr)
				return
			}
			require.NoError(t, err)
			assert.InDelta(t, testCase.expected, got, 1e-6)
		})
	}
}

func TestCosineSimilarityCheckedRejectsZeroVectors(t *testing.T) {
	t.Parallel()

	_, err := CosineSimilarityChecked([]float32{0, 0}, []float32{1, 1})
	require.ErrorIs(t, err, ErrZeroMagnitude)
	_, err = CosineSimilarityChecked([]float32{1, 1}, []float32{0, 0})
	require.ErrorIs(t, err, ErrZeroMagnitude)
}

func TestNormF32Checked(t *testing.T) {
	t.Parallel()

	got, err := NormF32Checked([]float32{3, 4})
	require.NoError(t, err)
	assert.InDelta(t, 5, got, 1e-6)

	_, err = NormF32Checked(nil)
	require.ErrorIs(t, err, ErrEmptyVector)
}

func TestFloat64CheckedFunctions(t *testing.T) {
	t.Parallel()

	got, err := DotF64Checked([]float64{1, 2, 3}, []float64{4, 5, 6})
	require.NoError(t, err)
	assert.InDelta(t, 32, got, 1e-12)

	got, err = DotF64Checked(nil, nil)
	require.NoError(t, err)
	assert.Zero(t, got)

	_, err = DotF64Checked([]float64{1}, []float64{1, 2})
	require.ErrorIs(t, err, ErrLengthMismatch)

	dst := make([]float64, 3)
	require.NoError(t, AddF64Checked(dst, []float64{1, 2, 3}, []float64{10, 20, 30}))
	assert.Equal(t, []float64{11, 22, 33}, dst)

	untouched := []float64{7, 7, 7}
	require.ErrorIs(t, AddF64Checked(untouched, []float64{1, 2, 3}, []float64{1, 2}), ErrLengthMismatch)
	assert.Equal(t, []float64{7, 7, 7}, untouched, "dst must be left untouched on error")
	require.ErrorIs(t, AddF64Checked(untouched, []float64{1, 2}, []float64{1, 2, 3}), ErrLengthMismatch)
}
