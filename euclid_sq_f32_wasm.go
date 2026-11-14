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

// euclidSqF32Kern computes the squared Euclidean distance between two equal-length
// float32 slices with wasm SIMD128, summing in the same lane order as dotF32.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector (callers guarantee equal length).
//
// Returns float32 which is the sum of squared differences.
//
//go:noescape
func euclidSqF32Kern(a, b []float32) float32
