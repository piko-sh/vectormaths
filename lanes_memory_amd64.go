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

import (
	"math"
	"unsafe"
)

const (
	// avx2WordLanes is the number of 32-bit elements a 32-bit-index AVX2 gather fills.
	avx2WordLanes = 8

	// avx2DoubleLanes is the number of elements the other AVX2 gathers fill.
	avx2DoubleLanes = 4
)

// gatherKernel gathers with an AVX2 kernel when the element types share a bit pattern and
// both elements and indices are 32 or 64 bits wide. 32-bit indices are used only when
// len(src) fits them, because the instruction treats them as signed.
//
// Takes dst ([]D) which is the destination slice.
// Takes src ([]E) which is the table read from.
// Takes idx ([]I) which holds the indices, as long as dst.
//
// Returns int which is the number of elements gathered.
func gatherKernel[D, E Number, I Integer](dst []D, src []E, idx []I) int {
	if !hasAVX2 || len(dst) == 0 {
		return 0
	}
	to, from, index := kindOf[D](), kindOf[E](), kindOf[I]()
	if !isBitCopy(to, from) || to.bytes() < wordBytes || index.bytes() < wordBytes || (index.bytes() == wordBytes && len(src) > math.MaxInt32) {
		return 0
	}
	destination, table := unsafe.Pointer(unsafe.SliceData(dst)), unsafe.Pointer(unsafe.SliceData(src))
	indices := unsafe.Pointer(unsafe.SliceData(idx))
	wide := len(dst) &^ (avx2WordLanes - 1)
	narrow := len(dst) &^ (avx2DoubleLanes - 1)
	switch {
	case to.bytes() == wordBytes && index.bytes() == wordBytes:
		return gatherI32ByI32AVX2(unsafe.Slice((*int32)(destination), wide), unsafe.Slice((*int32)(table), len(src)), unsafe.Slice((*int32)(indices), wide))
	case to.bytes() == wordBytes:
		return gatherI32ByI64AVX2(unsafe.Slice((*int32)(destination), narrow), unsafe.Slice((*int32)(table), len(src)), unsafe.Slice((*int64)(indices), narrow))
	case index.bytes() == wordBytes:
		return gatherI64ByI32AVX2(unsafe.Slice((*int64)(destination), narrow), unsafe.Slice((*int64)(table), len(src)), unsafe.Slice((*int32)(indices), narrow))
	default:
		return gatherI64ByI64AVX2(unsafe.Slice((*int64)(destination), narrow), unsafe.Slice((*int64)(table), len(src)), unsafe.Slice((*int64)(indices), narrow))
	}
}
