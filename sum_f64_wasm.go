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

//go:build !safe && js && wasm && !nosimd

package vectormaths

// sumF64Kern reduces a []float64 to its sum with wasm SIMD128.
//
// It adds the even and odd lane sums, then an odd final element.
//
// Takes a ([]float64) which is the input vector.
//
// Returns the sum of every element.
//
//go:noescape
func sumF64Kern(a []float64) float64

// SumF64 reduces a []float64 to its sum on js/wasm through the SIMD128 kernel.
//
// Takes a ([]float64) which is the input vector.
//
// Returns the sum of every element.
func SumF64(a []float64) float64 {
	return sumF64Kern(a)
}
