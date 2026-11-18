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
	"testing"

	"github.com/stretchr/testify/require"
)

type faultingCheck func(t *testing.T, a []byte, b []byte)

func faultingPair[T Integer](function func(dst, a, b []T) int, reference func(dst, a, b []T) int) faultingCheck {
	return func(t *testing.T, aBytes []byte, bBytes []byte) {
		t.Helper()
		a, b := decodeLanes[T](aBytes), decodeLanes[T](bBytes)
		count := min(len(a), len(b))
		a, b = a[:count], b[:count]
		want, got := make([]T, count), make([]T, count)
		require.Equal(t, reference(want, a, b), function(got, a, b))
		require.Equal(t, want, got)
	}
}

var (
	divisionChecks = map[string]faultingCheck{
		"DivI8": faultingPair(DivI8, refDiv[int8]), "RemI8": faultingPair(RemI8, refRem[int8]),
		"DivI16": faultingPair(DivI16, refDiv[int16]), "RemI16": faultingPair(RemI16, refRem[int16]),
		"DivI32": faultingPair(DivI32, refDiv[int32]), "RemI32": faultingPair(RemI32, refRem[int32]),
		"DivI64": faultingPair(DivI64, refDiv[int64]), "RemI64": faultingPair(RemI64, refRem[int64]),
		"DivU8": faultingPair(DivU8, refDiv[uint8]), "RemU8": faultingPair(RemU8, refRem[uint8]),
		"DivU16": faultingPair(DivU16, refDiv[uint16]), "RemU16": faultingPair(RemU16, refRem[uint16]),
		"DivU32": faultingPair(DivU32, refDiv[uint32]), "RemU32": faultingPair(RemU32, refRem[uint32]),
		"DivU64": faultingPair(DivU64, refDiv[uint64]), "RemU64": faultingPair(RemU64, refRem[uint64]),
	}
	shiftChecks = map[string]faultingCheck{
		"ShlI8": faultingPair(ShlI8, refShl[int8]), "ShrI8": faultingPair(ShrI8, refShr[int8]),
		"ShlI16": faultingPair(ShlI16, refShl[int16]), "ShrI16": faultingPair(ShrI16, refShr[int16]),
		"ShlI32": faultingPair(ShlI32, refShl[int32]), "ShrI32": faultingPair(ShrI32, refShr[int32]),
		"ShlI64": faultingPair(ShlI64, refShl[int64]), "ShrI64": faultingPair(ShrI64, refShr[int64]),
		"ShlU8": faultingPair(ShlU8, refShl[uint8]), "ShrU8": faultingPair(ShrU8, refShr[uint8]),
		"ShlU16": faultingPair(ShlU16, refShl[uint16]), "ShrU16": faultingPair(ShrU16, refShr[uint16]),
		"ShlU32": faultingPair(ShlU32, refShl[uint32]), "ShrU32": faultingPair(ShrU32, refShr[uint32]),
		"ShlU64": faultingPair(ShlU64, refShl[uint64]), "ShrU64": faultingPair(ShrU64, refShr[uint64]),
	}
)

func runFaultingChecks(t *testing.T, checks map[string]faultingCheck, a []byte, b []byte) {
	t.Helper()
	forEachDispatchMode(t, func(t *testing.T) {
		for name, check := range checks {
			t.Run(name, func(t *testing.T) { check(t, a, b) })
		}
	})
}

func FuzzDivisionAndRemainder(f *testing.F) {
	f.Add([]byte{0x80, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0x80, 9, 10, 11, 12}, []byte{0xff, 0xff, 0xff, 0xff, 3, 0, 7, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff})
	f.Add([]byte{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, []byte{1, 2, 3, 4, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})
	f.Fuzz(func(t *testing.T, a []byte, b []byte) {
		runFaultingChecks(t, divisionChecks, a, b)
	})
}

func FuzzShifts(f *testing.F) {
	f.Add([]byte{0x80, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, []byte{0, 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 0xff, 2, 3})
	f.Fuzz(func(t *testing.T, a []byte, b []byte) {
		runFaultingChecks(t, shiftChecks, a, b)
	})
}
