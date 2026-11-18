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

//go:build !safe && !(js && wasm) && amd64

package vectormaths

// dotF64SSE computes the dot product of equal-length float64 slices using SSE2.
//
// Takes a ([]float64) which is the first input vector.
// Takes b ([]float64) which is the second vector, with the same length as a.
//
// Returns float64 which is the dot product sum(a[i]*b[i]).
//
//go:noescape
func dotF64SSE(a, b []float64) float64

// dotF64AVX2FMA computes the dot product of equal-length float64 slices using AVX2 and
// FMA.
//
// The caller must check for both AVX2 and FMA.
//
// Takes a ([]float64) which is the first input vector.
// Takes b ([]float64) which is the second input vector.
//
// Returns float64 which is the dot product sum(a[i]*b[i]).
//
//go:noescape
func dotF64AVX2FMA(a, b []float64) float64

// dotF64Kern computes the dot product of equal-length float64 slices.
//
// It uses AVX2 and FMA when both are available, or SSE2 otherwise.
//
// Takes a ([]float64) which is the first input vector.
// Takes b ([]float64) which is the second input vector, as long as a.
//
// Returns float64 which is the dot product sum(a[i]*b[i]).
func dotF64Kern(a, b []float64) float64 {
	if hasAVX2 && hasFMA {
		return dotF64AVX2FMA(a, b)
	}
	return dotF64SSE(a, b)
}
