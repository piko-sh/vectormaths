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
)

const (
	// translationTableSize is the number of entries in a full byte translation table.
	translationTableSize = 256

	// translationChunk is how many bytes TranslateBytesShort checks per maximum before
	// translating them with the full table.
	translationChunk = 1024
)

// Convert writes dst[i] = D(src[i]) using Go conversion rules on the current platform.
//
// Out-of-range float conversions and NaNs follow Go rules for the current platform.
//
// A length mismatch causes a panic with an error wrapping ErrLengthMismatch.
//
// Takes dst ([]D) which receives the result. It may be src, but must not partially
// overlap it.
// Takes src ([]S) which is the source slice.
func Convert[D, S Number](dst []D, src []S) {
	requireEqualLengths("Convert", len(dst), len(src))
	n := convertAccelerated(dst, src)
	refConvert(dst[n:], src[n:])
}

// ConvertSaturate writes src[i] clamped to the range of D into dst[i].
//
// A length mismatch causes a panic with an error wrapping ErrLengthMismatch.
//
// Takes dst ([]D) which receives the result. It may be src, but must not partially
// overlap it.
// Takes src ([]S) which is the source slice.
func ConvertSaturate[D Integer, S Integer](dst []D, src []S) {
	requireEqualLengths("ConvertSaturate", len(dst), len(src))
	n := saturateAccelerated(dst, src)
	refConvertSaturate(dst[n:], src[n:])
}

// CountTrue returns the number of non-zero elements of mask.
//
// Takes mask ([]T) which holds one mask lane per element.
//
// Returns int which is the count.
func CountTrue[T Integer](mask []T) int {
	return countTrue(mask)
}

// AnyTrue reports whether any element of mask is non-zero.
//
// Takes mask ([]T) which holds one mask lane per element.
//
// Returns bool which is false for an empty mask.
func AnyTrue[T Integer](mask []T) bool {
	return firstTrue(mask) >= 0
}

// AllTrue reports whether every element of mask is non-zero.
//
// Takes mask ([]T) which holds one mask lane per element.
//
// Returns bool which is true for an empty mask.
func AllTrue[T Integer](mask []T) bool {
	return allTrue(mask)
}

// FirstTrue returns the index of the first non-zero element of mask.
//
// Takes mask ([]T) which holds one mask lane per element.
//
// Returns int which is the index, or -1 when every element is zero.
func FirstTrue[T Integer](mask []T) int {
	return firstTrue(mask)
}

// Gather writes dst[i] = D(src[idx[i]]) for every element.
//
// Processing stops before the first index outside [0, len(src)).
//
// A length mismatch between dst and idx causes a panic with an error wrapping
// ErrLengthMismatch.
//
// Takes dst ([]D) which receives the result and must not overlap src or idx.
// Takes src ([]E) which is the table read from.
// Takes idx ([]I) which holds one index into src per element.
//
// Returns int which is the index of the first faulting element, or len(dst) when none
// faults.
func Gather[D, E Number, I Integer](dst []D, src []E, idx []I) int {
	requireEqualLengths("Gather", len(dst), len(idx))
	idx = idx[:len(dst)]
	for i := gatherAccelerated(dst, src, idx); i < len(dst); i++ {
		position, ok := indexInRange(idx[i], len(src))
		if !ok {
			return i
		}
		dst[i] = D(src[position])
	}
	return len(dst)
}

// Scatter writes dst[idx[i]] = E(src[i]) for every element in increasing i, so a later
// element wins when two indices are equal.
//
// Processing stops before the first index outside [0, len(dst)).
//
// A length mismatch between idx and src causes a panic with an error wrapping
// ErrLengthMismatch.
//
// Takes dst ([]E) which receives the result and must not overlap idx or src.
// Takes idx ([]I) which holds one index into dst per element.
// Takes src ([]D) which holds the values to write.
//
// Returns int which is the index of the first faulting element, or len(src) when none
// faults.
func Scatter[D, E Number, I Integer](dst []E, idx []I, src []D) int {
	requireEqualLengths("Scatter", len(idx), len(src))
	idx = idx[:len(src)]
	for i := range src {
		position, ok := indexInRange(idx[i], len(dst))
		if !ok {
			return i
		}
		dst[position] = E(src[i])
	}
	return len(src)
}

// ScatterMasked writes dst[idx[i]] = E(src[i]) for every element whose mask is non-zero,
// in increasing i.
//
// Processing stops before the first selected index outside [0, len(dst)).
//
// A length mismatch between idx, src and mask causes a panic with an error wrapping
// ErrLengthMismatch.
//
// Takes dst ([]E) which receives the result and must not overlap idx, src or mask.
// Takes idx ([]I) which holds one index into dst per element.
// Takes src ([]D) which holds the values to write.
// Takes mask ([]M) which selects writes. Zero entries skip index checks.
//
// Returns int which is the index of the first faulting element, or len(src) when none
// faults.
func ScatterMasked[D, E Number, I Integer, M Integer](dst []E, idx []I, src []D, mask []M) int {
	requireEqualLengths("ScatterMasked", len(idx), len(src))
	requireEqualLengths("ScatterMasked", len(mask), len(src))
	idx, mask = idx[:len(src)], mask[:len(src)]
	for i := range src {
		if mask[i] == 0 {
			continue
		}
		position, ok := indexInRange(idx[i], len(dst))
		if !ok {
			return i
		}
		dst[position] = E(src[i])
	}
	return len(src)
}

// LoadStrided writes dst[i] = D(src[base+i*stride]) for every element.
//
// Processing stops before the first position outside [0, len(src)).
//
// Takes dst ([]D) which receives the result and must not overlap src.
// Takes src ([]E) which is the slice read from.
// Takes base (int) which is the position of the first element.
// Takes stride (int) which is the distance between neighbouring positions and may be zero
// or negative.
//
// Returns int which is the index of the first faulting element, or len(dst) when none
// faults.
func LoadStrided[D, E Number](dst []D, src []E, base, stride int) int {
	if len(dst) == 0 {
		return 0
	}
	if base < 0 || base >= len(src) {
		return 0
	}
	switch stride {
	case 0:
		refFill(dst, D(src[base]))
		return len(dst)
	case 1:
		count := min(len(dst), len(src)-base)
		Convert(dst[:count], src[base:base+count])
		return count
	}
	start := loadStridedAccelerated(dst, src, base, stride)
	position := base + start*stride
	for i := start; i < len(dst); i++ {
		if position < 0 || position >= len(src) {
			return i
		}
		dst[i] = D(src[position])
		position = advancePosition(position, stride)
	}
	return len(dst)
}

// StoreStrided writes dst[base+i*stride] = E(src[i]) for every element, narrowing with
// wrapping as Go's conversion does.
//
// Processing stops before the first position outside [0, len(dst)).
//
// Takes dst ([]E) which receives the result and must not overlap src.
// Takes base (int) which is the position of the first element.
// Takes stride (int) which is the distance between neighbouring positions and may be zero
// or negative.
// Takes src ([]D) which holds the values to write.
//
// Returns int which is the index of the first faulting element, or len(src) when none
// faults.
func StoreStrided[D, E Number](dst []E, base, stride int, src []D) int {
	if len(src) == 0 {
		return 0
	}
	if stride == 1 && base >= 0 && base < len(dst) {
		count := min(len(src), len(dst)-base)
		Convert(dst[base:base+count], src[:count])
		return count
	}
	position := base
	for i := range src {
		if position < 0 || position >= len(dst) {
			return i
		}
		dst[position] = E(src[i])
		position = advancePosition(position, stride)
	}
	return len(src)
}

// StoreStridedMasked writes dst[base+i*stride] = E(src[i]) for every element whose mask
// is non-zero.
//
// Processing stops before the first selected position outside [0, len(dst)).
//
// A length mismatch between src and mask causes a panic with an error wrapping
// ErrLengthMismatch.
//
// Takes dst ([]E) which receives the result and must not overlap src or mask.
// Takes base (int) which is the position of the first element.
// Takes stride (int) which is the distance between neighbouring positions and may be zero
// or negative.
// Takes src ([]D) which holds the values to write.
// Takes mask ([]M) which selects writes. Zero entries skip index checks.
//
// Returns int which is the index of the first faulting element, or len(src) when none
// faults.
func StoreStridedMasked[D, E Number, M Integer](dst []E, base, stride int, src []D, mask []M) int {
	requireEqualLengths("StoreStridedMasked", len(mask), len(src))
	mask = mask[:len(src)]
	position := base
	for i := range src {
		if mask[i] != 0 {
			if position < 0 || position >= len(dst) {
				return i
			}
			dst[position] = E(src[i])
		}
		position = advancePosition(position, stride)
	}
	return len(src)
}

// TranslateBytes writes dst[i] = lut[src[i]] for every element.
//
// A length mismatch causes a panic with an error wrapping ErrLengthMismatch.
//
// Takes dst ([]byte) which receives the result. It may be src, but must not partially
// overlap it.
// Takes src ([]byte) which holds the table indices.
// Takes lut (*[256]byte) which is the translation table.
func TranslateBytes(dst, src []byte, lut *[translationTableSize]byte) {
	requireEqualLengths("TranslateBytes", len(dst), len(src))
	translateBytes(dst, src, lut)
}

// TranslateBytesShort writes dst[i] = lut[src[i]] using a short table.
//
// Processing stops before the first source byte greater than or equal to len(lut).
//
// A length mismatch causes a panic with an error wrapping ErrLengthMismatch.
//
// Takes dst ([]byte) which receives the result. It may be src, but must not partially
// overlap it.
// Takes src ([]byte) which holds the table indices.
// Takes lut ([]byte) which is the translation table. Entries beyond 256 are never read.
//
// Returns int which is the index of the first faulting element, or len(dst) when none
// faults.
func TranslateBytesShort(dst, src, lut []byte) int {
	requireEqualLengths("TranslateBytesShort", len(dst), len(src))
	var table [translationTableSize]byte
	limit := copy(table[:], lut)
	if limit == len(table) {
		translateBytes(dst, src, &table)
		return len(dst)
	}
	for start := 0; start < len(src); start += translationChunk {
		end := min(start+translationChunk, len(src))
		if largest, _ := MaxReduceU8(src[start:end]); int(largest) < limit {
			translateBytes(dst[start:end], src[start:end], &table)
			continue
		}
		for i := start; i < end; i++ {
			if int(src[i]) >= limit {
				return i
			}
			dst[i] = table[src[i]]
		}
	}
	return len(dst)
}

// refConvert writes dst[i] = D(src[i]) with Go's conversion.
//
// Takes dst ([]D) which is the destination slice.
// Takes src ([]S) which is the source slice, at least as long as dst.
func refConvert[D, S Number](dst []D, src []S) {
	src = src[:len(dst)]
	for i := range dst {
		dst[i] = D(src[i])
	}
}

// refConvertSaturate writes src[i] clamped to D's range.
//
// Takes dst ([]D) which is the destination slice.
// Takes src ([]S) which is the source slice, at least as long as dst.
func refConvertSaturate[D Integer, S Integer](dst []D, src []S) {
	src = src[:len(dst)]
	shift := widestLaneBits - laneBits[D]()
	signedLow, signedHigh := int64(math.MinInt64)>>shift, int64(math.MaxInt64)>>shift
	signedHighBits, unsignedHigh := uint64(math.MaxInt64)>>shift, ^uint64(0)>>shift
	destinationSigned, sourceSigned := isSigned[D](), isSigned[S]()
	for i := range dst {
		value := src[i]
		switch {
		case sourceSigned && destinationSigned:
			dst[i] = D(max(min(int64(value), signedHigh), signedLow))
		case sourceSigned:
			wide := int64(value)
			switch {
			case wide < 0:
				dst[i] = 0
			case uint64(wide) > unsignedHigh:
				dst[i] = D(unsignedHigh)
			default:
				dst[i] = D(wide)
			}
		case destinationSigned:
			dst[i] = D(min(uint64(value), signedHighBits))
		default:
			dst[i] = D(min(uint64(value), unsignedHigh))
		}
	}
}

// refTranslateBytes writes dst[i] = lut[src[i]].
//
// Takes dst ([]byte) which is the destination slice.
// Takes src ([]byte) which is the source slice, at least as long as dst.
// Takes lut (*[256]byte) which is the table.
func refTranslateBytes(dst, src []byte, lut *[translationTableSize]byte) {
	src = src[:len(dst)]
	for i := range dst {
		dst[i] = lut[src[i]]
	}
}

// indexInRange converts an index to int when it lies in [0, length).
//
// Takes index (I) which is the index of any integer type.
// Takes length (int) which is the length of the indexed slice.
//
// Returns int which is the index as an int.
// Returns bool which is false when the index is negative or too large.
func indexInRange[I Integer](index I, length int) (int, bool) {
	if index < 0 || uint64(index) > math.MaxInt {
		return 0, false
	}
	position := int(index)
	return position, position < length
}

// advancePosition adds stride to position, giving -1 when the sum overflows so that the
// next element faults.
//
// Takes position (int) which is the current position.
// Takes stride (int) which is the distance to the next position.
//
// Returns int which is the next position, or -1 on overflow.
func advancePosition(position int, stride int) int {
	if (stride > 0 && position > math.MaxInt-stride) || (stride < 0 && position < math.MinInt-stride) {
		return -1
	}
	return position + stride
}
