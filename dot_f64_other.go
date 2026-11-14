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

//go:build !safe && !(js && wasm) && !amd64 && !arm64

package vectormaths

// DotF64 computes the dot product of two float64 slices.
//
// Unequal slice lengths panic with an error wrapping ErrLengthMismatch.
//
// Takes a ([]float64) which is the first operand slice.
// Takes b ([]float64) which is the second operand slice.
//
// Returns float64 which is the dot product sum(a[i]*b[i]).
func DotF64(a, b []float64) float64 {
	requireEqualLengths("DotF64", len(a), len(b))
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}
