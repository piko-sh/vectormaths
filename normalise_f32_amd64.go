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

// normaliseF32SSE scales v in place to unit length using SSE.
//
// A zero, subnormal, infinite or NaN sum of squares leaves v unchanged.
//
// Takes v ([]float32) which is the vector to normalise.
//
// Returns float32 which is the sum of squares before scaling.
//
//go:noescape
func normaliseF32SSE(v []float32) float32

// normaliseF32AVX2 scales v in place to unit length using AVX2.
//
// A zero, subnormal, infinite or NaN sum of squares leaves v unchanged.
//
// Takes v ([]float32) which is the vector to normalise.
//
// Returns float32 which is the sum of squares before scaling.
//
//go:noescape
func normaliseF32AVX2(v []float32) float32

// normaliseF32 scales v in place to unit length using SIMD selected for the current CPU.
//
// A zero, subnormal, infinite or NaN sum of squares leaves v unchanged.
//
// Takes v ([]float32) which is the vector to normalise.
//
// Returns float32 which is the sum of squares before scaling.
func normaliseF32(v []float32) float32 {
	if hasAVX2 {
		return normaliseF32AVX2(v)
	}
	return normaliseF32SSE(v)
}
