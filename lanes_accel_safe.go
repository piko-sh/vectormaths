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

//go:build safe || (js && wasm && nosimd) || (!(js && wasm) && !amd64 && !arm64)

package vectormaths

import (
	"slices"
)

// convertAccelerated has no fast paths in the pure-Go build.
//
// Returns int which is always 0.
func convertAccelerated[D, S Number](_ []D, _ []S) int {
	return 0
}

// saturateAccelerated has no fast paths in the pure-Go build.
//
// Returns int which is always 0.
func saturateAccelerated[D Integer, S Integer](_ []D, _ []S) int {
	return 0
}

// countTrue counts the non-zero elements of a mask.
//
// Takes mask ([]T) which is the mask.
//
// Returns int which is the count.
func countTrue[T Integer](mask []T) int {
	count := 0
	for _, value := range mask {
		if value != 0 {
			count++
		}
	}
	return count
}

// allTrue reports whether no element of a mask is zero.
//
// Takes mask ([]T) which is the mask.
//
// Returns bool which is true for an empty mask.
func allTrue[T Integer](mask []T) bool {
	return !slices.Contains(mask, 0)
}

// firstTrue finds the first non-zero element of a mask.
//
// Takes mask ([]T) which is the mask.
//
// Returns int which is the element index, or -1.
func firstTrue[T Integer](mask []T) int {
	for index, value := range mask {
		if value != 0 {
			return index
		}
	}
	return -1
}

// gatherAccelerated has no fast paths in the pure-Go build.
//
// Returns int which is always 0.
func gatherAccelerated[D, E Number, I Integer](_ []D, _ []E, _ []I) int {
	return 0
}

// loadStridedAccelerated has no fast paths in the pure-Go build.
//
// Returns int which is always 0.
func loadStridedAccelerated[D, E Number](_ []D, _ []E, _, _ int) int {
	return 0
}
