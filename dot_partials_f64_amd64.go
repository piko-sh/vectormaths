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

// dotPartialsF64SSE folds the rounded product a[i]*b[i] into partials[i%16] using SSE2.
//
// len(partials) is 16, len(b) is at least len(a), and only len(a) rounded down to a
// multiple of 16 elements are read.
//
// Takes partials ([]float64) which holds the 16 partial results and is updated in place.
// Takes a ([]float64) which is the first operand slice.
// Takes b ([]float64) which is the second operand slice.
//
//go:noescape
func dotPartialsF64SSE(partials, a, b []float64)

// dotPartialsF64AVX2 is dotPartialsF64SSE using AVX2. It uses no FMA instruction.
//
// Takes partials ([]float64) which holds the 16 partial results and is updated in place.
// Takes a ([]float64) which is the first operand slice.
// Takes b ([]float64) which is the second operand slice.
//
//go:noescape
func dotPartialsF64AVX2(partials, a, b []float64)

// dotPartialsF64 folds the rounded product a[i]*b[i] into partials[i%16].
//
// len(partials) is 16, len(b) is at least len(a), and only len(a) rounded down to a
// multiple of 16 elements are read.
//
// Takes partials ([]float64) which holds the 16 partial results and is updated in place.
// Takes a ([]float64) which is the first operand slice.
// Takes b ([]float64) which is the second operand slice.
func dotPartialsF64(partials, a, b []float64) {
	if hasAVX2 {
		dotPartialsF64AVX2(partials, a, b)
		return
	}
	dotPartialsF64SSE(partials, a, b)
}
