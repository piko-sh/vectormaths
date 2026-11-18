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

package kernel

// Lane is the element type of a kernel's vectors.
type Lane uint8

const (
	// I8 is a signed 8-bit lane.
	I8 Lane = iota

	// I16 is a signed 16-bit lane.
	I16

	// I32 is a signed 32-bit lane.
	I32

	// I64 is a signed 64-bit lane.
	I64

	// U8 is an unsigned 8-bit lane.
	U8

	// U16 is an unsigned 16-bit lane.
	U16

	// U32 is an unsigned 32-bit lane.
	U32

	// U64 is an unsigned 64-bit lane.
	U64

	// F32 is a float32 lane.
	F32

	// F64 is a float64 lane.
	F64

	// laneCount sizes the lane tables.
	laneCount
)

const (
	// BitsPerByte is the number of bits in a byte.
	BitsPerByte = 8

	// VectorBytes is the width of a 128-bit vector in bytes.
	VectorBytes = 16

	// NoLane is the byte shuffle index that selects zero.
	NoLane = 0x80
)

var (
	// laneSuffixes are the public name suffixes of each lane kind.
	laneSuffixes = [laneCount]string{
		I8: "I8", I16: "I16", I32: "I32", I64: "I64",
		U8: "U8", U16: "U16", U32: "U32", U64: "U64",
		F32: "F32", F64: "F64",
	}

	// laneGoTypes are the Go element types of each lane kind.
	laneGoTypes = [laneCount]string{
		I8: "int8", I16: "int16", I32: "int32", I64: "int64",
		U8: "uint8", U16: "uint16", U32: "uint32", U64: "uint64",
		F32: "float32", F64: "float64",
	}

	// signedLanes are the signed integer lanes of the same width as each lane kind.
	signedLanes = [laneCount]Lane{
		I8: I8, I16: I16, I32: I32, I64: I64,
		U8: I8, U16: I16, U32: I32, U64: I64,
		F32: I32, F64: I64,
	}

	// widerLanes maps each lane to twice its width, leaving the widest lanes unchanged.
	widerLanes = [laneCount]Lane{
		I8: I16, I16: I32, I32: I64, I64: I64,
		U8: U16, U16: U32, U32: U64, U64: U64,
		F32: F64, F64: F64,
	}

	// narrowerLanes maps each lane to half its width, leaving the narrowest lanes unchanged.
	narrowerLanes = [laneCount]Lane{
		I8: I8, I16: I8, I32: I16, I64: I32,
		U8: U8, U16: U8, U32: U16, U64: U32,
		F32: F32, F64: F32,
	}

	// laneBytes are the widths of each lane kind in bytes.
	laneBytes = [laneCount]int{
		I8: 1, I16: 2, I32: 4, I64: 8,
		U8: 1, U16: 2, U32: 4, U64: 8,
		F32: 4, F64: 8,
	}

	// SignedLanes are the signed integer lanes, narrowest first.
	SignedLanes = []Lane{I8, I16, I32, I64}

	// UnsignedLanes are the unsigned integer lanes, narrowest first.
	UnsignedLanes = []Lane{U8, U16, U32, U64}

	// IntegerLanes are every integer lane, signed first.
	IntegerLanes = []Lane{I8, I16, I32, I64, U8, U16, U32, U64}

	// FloatLanes are the float lanes.
	FloatLanes = []Lane{F32, F64}
)

// Bytes returns the width of one lane in bytes.
//
// Returns int which is 1, 2, 4 or 8.
func (l Lane) Bytes() int { return laneBytes[l] }

// Bits returns the width of one lane in bits.
//
// Returns int which is 8, 16, 32 or 64.
func (l Lane) Bits() int { return laneBytes[l] * BitsPerByte }

// IsFloat reports whether the lane holds floats.
//
// Returns bool which is true for F32 and F64.
func (l Lane) IsFloat() bool { return l == F32 || l == F64 }

// IsUnsigned reports whether the lane holds unsigned integers.
//
// Returns bool which is true for U8 to U64.
func (l Lane) IsUnsigned() bool { return l >= U8 && l <= U64 }

// Suffix returns the public name suffix of the lane, such as "I32".
//
// Returns string which is the suffix.
func (l Lane) Suffix() string { return laneSuffixes[l] }

// GoType returns the Go element type of the lane, such as "int32".
//
// Returns string which is the type name.
func (l Lane) GoType() string { return laneGoTypes[l] }

// Signed returns the signed integer lane of the same width.
//
// Returns Lane which is I8, I16, I32 or I64.
func (l Lane) Signed() Lane { return signedLanes[l] }

// Wider returns the lane twice as wide with the same signedness.
//
// Returns Lane which is the wider lane, or l itself when it is already 64 bits wide.
func (l Lane) Wider() Lane { return widerLanes[l] }

// Narrower returns the lane half as wide with the same signedness.
//
// Returns Lane which is the narrower lane, or l itself when it is already the narrowest.
func (l Lane) Narrower() Lane { return narrowerLanes[l] }

// Is64 reports whether the lane is 64 bits wide.
//
// Returns bool which is true for I64, U64 and F64.
func (l Lane) Is64() bool { return l.Signed() == I64 }

// Unsigned returns the unsigned integer lane of the same width.
//
// Returns Lane which is U8, U16, U32 or U64.
func (l Lane) Unsigned() Lane { return l.Signed() + U8 }
