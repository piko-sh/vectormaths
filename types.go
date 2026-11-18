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

const (
	// narrowestLaneBits is the width of the narrowest element type.
	narrowestLaneBits = 8

	// widestLaneBits is the width of the widest element type.
	widestLaneBits = 64
)

// Signed is the set of signed integer element types, including named types built on them.
type Signed interface {
	~int8 | ~int16 | ~int32 | ~int64
}

// Unsigned is the set of unsigned integer element types, including named types built on
// them.
type Unsigned interface {
	~uint8 | ~uint16 | ~uint32 | ~uint64
}

// Integer is the set of integer element types.
type Integer interface {
	Signed | Unsigned
}

// Float is the set of float element types.
type Float interface {
	~float32 | ~float64
}

// Number is the set of every element type the kernels accept.
type Number interface {
	Integer | Float
}

// laneBits returns the width of T in bits.
//
// Returns uint64 which is 8, 16, 32 or 64.
func laneBits[T Integer]() uint64 {
	probe := T(1)
	for width := uint64(narrowestLaneBits); width < widestLaneBits; width *= 2 {
		if probe<<width == 0 {
			return width
		}
	}
	return widestLaneBits
}

// isSigned reports whether T is a signed integer or float type.
//
// Returns bool which is true when zero minus one is negative.
func isSigned[T Number]() bool {
	var zero T
	return zero-1 < zero
}
