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

//go:build !safe && ((!(js && wasm) && (amd64 || arm64)) || (js && wasm && !nosimd))

package vectormaths

import (
	"unsafe"
)

const (
	// halfBytes is the size of a 16-bit element.
	halfBytes = 2

	// wordBytes is the size of a 32-bit element.
	wordBytes = 4

	// doubleBytes is the size of a 64-bit element.
	doubleBytes = 8

	// minimumKernelStride is the smallest stride with a deinterleave kernel.
	minimumKernelStride = 2

	// maximumKernelStride is the largest stride with a deinterleave kernel.
	maximumKernelStride = 4
)

// laneKind identifies an element type at run time, in the same order as the generator's
// lane kinds so the generated dispatchers can switch on it.
type laneKind uint8

const (
	// laneI8 is int8.
	laneI8 laneKind = iota

	// laneI16 is int16.
	laneI16

	// laneI32 is int32.
	laneI32

	// laneI64 is int64.
	laneI64

	// laneU8 is uint8.
	laneU8

	// laneU16 is uint16.
	laneU16

	// laneU32 is uint32.
	laneU32

	// laneU64 is uint64.
	laneU64

	// laneF32 is float32.
	laneF32

	// laneF64 is float64.
	laneF64
)

// kindOf classifies an element type.
//
// Returns laneKind which identifies T.
func kindOf[T Number]() laneKind {
	var zero T
	size := unsafe.Sizeof(zero)
	if one := T(1); one/2 != 0 {
		if size == wordBytes {
			return laneF32
		}
		return laneF64
	}
	kind := laneI8
	switch size {
	case halfBytes:
		kind = laneI16
	case wordBytes:
		kind = laneI32
	case doubleBytes:
		kind = laneI64
	}
	if !isSigned[T]() {
		kind += laneU8
	}
	return kind
}

// isInteger reports whether the kind is an integer type.
//
// Returns bool which is false for float32 and float64.
func (k laneKind) isInteger() bool { return k <= laneU64 }

// bytes returns the width of the kind in bytes.
//
// Returns int which is 1, 2, 4 or 8.
func (k laneKind) bytes() int {
	if k == laneF32 {
		return wordBytes
	}
	if k == laneF64 {
		return doubleBytes
	}
	return 1 << (k % laneU8)
}

// signed returns the signed integer kind of the same width.
//
// Returns laneKind which is laneI8 to laneI64 for integers, and k itself for floats.
func (k laneKind) signed() laneKind {
	if k.isInteger() {
		return k % laneU8
	}
	return k
}

// isBitCopy reports whether two kinds match or are integer kinds of the same width.
//
// Takes to (laneKind) which is the destination kind.
// Takes from (laneKind) which is the source kind.
//
// Returns bool which is true when a conversion is a bit copy.
func isBitCopy(to laneKind, from laneKind) bool {
	return to == from || (to.isInteger() && from.isInteger() && to.bytes() == from.bytes())
}

// reinterpret views a slice as a slice of another element type of the same size.
//
// Takes s ([]S) which is the slice to view.
//
// Returns []D which shares s's memory.
func reinterpret[D, S any](s []S) []D {
	return unsafe.Slice((*D)(unsafe.Pointer(unsafe.SliceData(s))), len(s))
}

// asBytes views a slice as its bytes.
//
// Takes s ([]T) which is the slice to view.
//
// Returns []byte which shares s's memory.
func asBytes[T any](s []T) []byte {
	var zero T
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*int(unsafe.Sizeof(zero)))
}

// convertAccelerated converts the prefix of src that a bit copy or a kernel handles.
//
// Takes dst ([]D) which is the destination slice.
// Takes src ([]S) which is the source slice of the same length.
//
// Returns int which is the number of elements converted.
func convertAccelerated[D, S Number](dst []D, src []S) int {
	if len(dst) == 0 {
		return 0
	}
	to, from := kindOf[D](), kindOf[S]()
	if to == from || (to.isInteger() && from.isInteger() && to.bytes() == from.bytes()) {
		copy(asBytes(dst), asBytes(src))
		return len(dst)
	}
	if to.isInteger() {
		to = to.signed()
		if from.isInteger() && from.bytes() > to.bytes() {
			from = from.signed()
		}
	}
	return convertKernel(to, from, unsafe.Pointer(unsafe.SliceData(dst)), unsafe.Pointer(unsafe.SliceData(src)), len(dst))
}

// saturateAccelerated narrows with saturation the prefix of src that a kernel handles.
//
// Takes dst ([]D) which is the destination slice.
// Takes src ([]S) which is the source slice of the same length.
//
// Returns int which is the number of elements converted.
func saturateAccelerated[D Integer, S Integer](dst []D, src []S) int {
	if len(dst) == 0 {
		return 0
	}
	return saturateKernel(kindOf[D](), kindOf[S](), unsafe.Pointer(unsafe.SliceData(dst)), unsafe.Pointer(unsafe.SliceData(src)), len(dst))
}

// countTrue counts the non-zero elements of a mask with the zero-count kernels.
//
// Takes mask ([]T) which is the mask.
//
// Returns int which is the count.
func countTrue[T Integer](mask []T) int {
	var zero T
	switch unsafe.Sizeof(zero) {
	case 1:
		return len(mask) - countZeroI8(reinterpret[int8](mask))
	case halfBytes:
		return len(mask) - countZeroI16(reinterpret[int16](mask))
	case wordBytes:
		return len(mask) - countZeroI32(reinterpret[int32](mask))
	default:
		return len(mask) - countZeroI64(reinterpret[int64](mask))
	}
}

// allTrue reports whether no element of a mask is zero.
//
// Takes mask ([]T) which is the mask.
//
// Returns bool which is true for an empty mask.
func allTrue[T Integer](mask []T) bool {
	var zero T
	switch unsafe.Sizeof(zero) {
	case 1:
		return firstZeroI8(reinterpret[int8](mask)) < 0
	case halfBytes:
		return firstZeroI16(reinterpret[int16](mask)) < 0
	case wordBytes:
		return firstZeroI32(reinterpret[int32](mask)) < 0
	default:
		return firstZeroI64(reinterpret[int64](mask)) < 0
	}
}

// firstTrue finds the first non-zero element of a mask from its first non-zero byte.
//
// Takes mask ([]T) which is the mask.
//
// Returns int which is the element index, or -1.
func firstTrue[T Integer](mask []T) int {
	var zero T
	index := firstNonZeroBytes(asBytes(mask))
	if index < 0 {
		return -1
	}
	return index / int(unsafe.Sizeof(zero))
}

// gatherAccelerated gathers the prefix before a vector with an out-of-range index.
//
// Takes dst ([]D) which is the destination slice.
// Takes src ([]E) which is the table read from.
// Takes idx ([]I) which holds the indices, as long as dst.
//
// Returns int which is the number of elements gathered.
func gatherAccelerated[D, E Number, I Integer](dst []D, src []E, idx []I) int {
	return gatherKernel(dst, src, idx)
}

// loadStridedAccelerated copies every stride-th element with a kernel for strides 2, 3
// and 4 when D and E share a bit pattern.
//
// It stops before the first group that would reach past the end of src.
//
// Takes dst ([]D) which is the destination slice.
// Takes src ([]E) which is the slice read from.
// Takes base (int) which is the first position, already checked to be in range.
// Takes stride (int) which is the distance between positions.
//
// Returns int which is the number of elements copied.
func loadStridedAccelerated[D, E Number](dst []D, src []E, base, stride int) int {
	if stride < minimumKernelStride || stride > maximumKernelStride {
		return 0
	}
	to, from := kindOf[D](), kindOf[E]()
	if !isBitCopy(to, from) {
		return 0
	}
	count := min(len(dst), (len(src)-base)/stride)
	if count <= 0 {
		return 0
	}
	return deinterleaveKernel(to.bytes(), stride, unsafe.Pointer(unsafe.SliceData(dst)), unsafe.Pointer(&src[base]), count)
}
