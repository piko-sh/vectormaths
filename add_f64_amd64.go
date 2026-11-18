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

// addF64SSE writes dst[i] = a[i] + b[i] using SSE2.
//
// Takes dst ([]float64) which is the destination, mutated in place.
// Takes a ([]float64) which has the same length as dst.
// Takes b ([]float64) which has the same length as dst.
//
//go:noescape
func addF64SSE(dst, a, b []float64)

// addF64AVX2 writes dst[i] = a[i] + b[i] using AVX2.
//
// Takes dst ([]float64) which is the destination, mutated in place.
// Takes a ([]float64) which has the same length as dst.
// Takes b ([]float64) which has the same length as dst.
//
//go:noescape
func addF64AVX2(dst, a, b []float64)

// AddF64 writes dst[i] = a[i] + b[i] for every element.
//
// A length mismatch causes a panic with an error wrapping ErrLengthMismatch.
//
// Takes dst ([]float64) which receives the result. It may be a or b, but must not
// partially overlap either.
// Takes a ([]float64) which is the first operand slice.
// Takes b ([]float64) which is the second operand slice.
func AddF64(dst, a, b []float64) {
	requireEqualLengths("AddF64", len(dst), len(a))
	requireEqualLengths("AddF64", len(dst), len(b))
	if hasAVX2 {
		addF64AVX2(dst, a, b)
		return
	}
	addF64SSE(dst, a, b)
}
