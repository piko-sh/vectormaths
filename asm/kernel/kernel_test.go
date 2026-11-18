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

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"piko.sh/vectormaths/asm/simdvariant"
)

func TestSpecNamesAndShapes(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name       string
		wantName   string
		wantParams string
		spec       Spec
		wantUnit   int
		variant    simdvariant.Variant
		wantResult bool
	}{
		{name: "binary", spec: Spec{Shape: Binary, Op: OpAdd, Lane: I32, From: I32}, wantName: "addI32", wantParams: "dst, a, b []int32", wantUnit: 8, variant: simdvariant.AVX2},
		{name: "float compare writes integer masks", spec: Spec{Shape: Binary, Op: OpCmpLt, Lane: F64, From: F64}, wantName: "cmpLtF64", wantParams: "dst []int64, a, b []float64", wantUnit: 2, variant: simdvariant.SSE},
		{name: "scalar", spec: Spec{Shape: BinaryScalar, Op: OpMin, Lane: U16, From: U16}, wantName: "minScalarU16", wantParams: "dst, a []uint16, k uint64", wantUnit: 8, variant: simdvariant.NEON},
		{name: "reversed scalar", spec: Spec{Shape: ScalarBinary, Op: OpDiv, Lane: F32, From: F32}, wantName: "scalarDivF32", wantParams: "dst, a []float32, k float32", wantUnit: 4, variant: simdvariant.SIMD128},
		{name: "reduce", spec: Spec{Shape: Reduce, Op: OpMax, Lane: I8, From: I8}, wantName: "maxReduceI8", wantParams: "acc, a []int8", wantUnit: 32, variant: simdvariant.AVX2},
		{name: "count", spec: Spec{Shape: CountZero, Op: OpNone, Lane: I16, From: I16}, wantName: "countZeroI16", wantParams: "a []int16", wantUnit: 8, variant: simdvariant.SSE, wantResult: true},
		{name: "widening conversion steps by the narrower lane", spec: Spec{Shape: Convert, Op: OpNone, Lane: I64, From: U8}, wantName: "convertU8ToI64", wantParams: "dst []int64, src []uint8", wantUnit: 16, variant: simdvariant.NEON},
		{name: "saturating narrow", spec: Spec{Shape: ConvertSaturate, Op: OpNone, Lane: U8, From: I16}, wantName: "saturateI16ToU8", wantParams: "dst []uint8, src []int16", wantUnit: 16, variant: simdvariant.SSE},
		{name: "translate", spec: Spec{Shape: Translate, Op: OpNone, Lane: U8, From: U8}, wantName: "translateBytes", wantParams: "dst, src []byte, lut *[256]byte", wantUnit: 32, variant: simdvariant.AVX2},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.wantName, testCase.spec.Name())
			assert.Equal(t, testCase.wantName+testCase.variant.String(), testCase.spec.Symbol(testCase.variant))
			assert.Equal(t, testCase.wantParams, testCase.spec.GoParameters())
			assert.Equal(t, testCase.wantUnit, testCase.spec.Unit(testCase.variant))
			assert.Equal(t, testCase.wantResult, testCase.spec.HasResult())
			assert.NotEmpty(t, testCase.spec.Comment("symbol", "SSE"))
		})
	}
}

func TestCatalogueHasUniqueNames(t *testing.T) {
	t.Parallel()

	seen := map[string]bool{}
	for _, spec := range Catalogue() {
		assert.False(t, seen[spec.Name()], spec.Name())
		seen[spec.Name()] = true
	}
	assert.False(t, seen["addF64"], "the hand-written AddF64 kernel keeps its own name")
	assert.Greater(t, len(seen), 300)
}

func TestLaneProperties(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		suffix   string
		goType   string
		bits     int
		lane     Lane
		signed   Lane
		unsigned bool
		float    bool
	}{
		{lane: I8, suffix: "I8", goType: "int8", bits: 8, signed: I8},
		{lane: U16, suffix: "U16", goType: "uint16", bits: 16, signed: I16, unsigned: true},
		{lane: F32, suffix: "F32", goType: "float32", bits: 32, signed: I32, float: true},
		{lane: U64, suffix: "U64", goType: "uint64", bits: 64, signed: I64, unsigned: true},
	}
	for _, testCase := range testCases {
		t.Run(testCase.suffix, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.suffix, testCase.lane.Suffix())
			assert.Equal(t, testCase.goType, testCase.lane.GoType())
			assert.Equal(t, testCase.bits, testCase.lane.Bits())
			assert.Equal(t, testCase.signed, testCase.lane.Signed())
			assert.Equal(t, testCase.unsigned, testCase.lane.IsUnsigned())
			assert.Equal(t, testCase.float, testCase.lane.IsFloat())
		})
	}
}

func TestFloatSumsAndProductsKeepTheSamePartialsOnEveryVariant(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		accumulators map[simdvariant.Variant]int
		name         string
		spec         Spec
		wantUnit     int
		ordered      bool
	}{
		{name: "float32 sum", spec: Spec{Shape: Reduce, Op: OpAdd, Lane: F32, From: F32}, ordered: true, wantUnit: 32,
			accumulators: map[simdvariant.Variant]int{simdvariant.AVX2: 4, simdvariant.SSE: 8, simdvariant.NEON: 8, simdvariant.SIMD128: 8}},
		{name: "float64 product", spec: Spec{Shape: Reduce, Op: OpMul, Lane: F64, From: F64}, ordered: true, wantUnit: 16,
			accumulators: map[simdvariant.Variant]int{simdvariant.AVX2: 4, simdvariant.SSE: 8, simdvariant.NEON: 8, simdvariant.SIMD128: 8}},
		{name: "float minimum is order free", spec: Spec{Shape: Reduce, Op: OpMin, Lane: F32, From: F32}, ordered: false,
			accumulators: map[simdvariant.Variant]int{simdvariant.AVX2: 1, simdvariant.SSE: 1}},
		{name: "integer sum is exact", spec: Spec{Shape: Reduce, Op: OpAdd, Lane: I32, From: I32}, ordered: false,
			accumulators: map[simdvariant.Variant]int{simdvariant.AVX2: 1, simdvariant.NEON: 1}},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.ordered, testCase.spec.OrderedPartials())
			for variant, count := range testCase.accumulators {
				assert.Equal(t, count, testCase.spec.Accumulators(variant), variant.String())
				if testCase.ordered {
					assert.Equal(t, testCase.wantUnit, testCase.spec.Unit(variant), variant.String())
				}
			}
		})
	}
}

func TestEveryShapeDescribesItsFrame(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		wantFormula string
		wantParams  string
		spec        Spec
		arguments   int
		results     int
	}{
		{spec: Spec{Shape: BinaryScalar, Op: OpAdd, Lane: F32, From: F32}, wantFormula: "dst[i] = a[i] + k", wantParams: "dst, a []float32, k float32", arguments: 3},
		{spec: Spec{Shape: BinaryScalar, Op: OpCmpLt, Lane: F64, From: F64}, wantFormula: "writes all ones where a[i] < k, and zero elsewhere", wantParams: "dst []int64, a []float64, k float64", arguments: 3},
		{spec: Spec{Shape: Binary, Op: OpMin, Lane: I8, From: I8}, wantFormula: "dst[i] = min(a[i], b[i])", wantParams: "dst, a, b []int8", arguments: 3},
		{spec: Spec{Shape: Unary, Op: OpRound, Lane: F64, From: F64}, wantFormula: "dst[i] = round(a[i])", wantParams: "dst, a []float64", arguments: 2},
		{spec: Spec{Shape: ShiftScalar, Op: OpShl, Lane: I16, From: I16}, wantFormula: "dst[i] = a[i] << k", wantParams: "dst, a []int16, k uint64", arguments: 3},
		{spec: Spec{Shape: Select, Op: OpNone, Lane: I32, From: I32}, wantFormula: "writes a[i] where mask[i] is non-zero, and b[i] elsewhere", wantParams: "dst, mask, a, b []int32", arguments: 4},
		{spec: Spec{Shape: Fill, Op: OpNone, Lane: F64, From: F64}, wantFormula: "dst[i] = k", wantParams: "dst []float64, k float64", arguments: 2},
		{spec: Spec{Shape: Ramp, Op: OpAdd, Lane: I64, From: I64}, wantFormula: "dst[i] = dst[i-lanes] + k", wantParams: "dst []int64, k uint64", arguments: 2},
		{spec: Spec{Shape: Reduce, Op: OpAdd, Lane: F32, From: F32}, wantFormula: "acc = add(acc, a)", wantParams: "acc, a []float32", arguments: 2},
		{spec: Spec{Shape: FirstNonZero, Op: OpNone, Lane: U8, From: U8}, wantFormula: "finds the first vector with a non-zero byte", wantParams: "a []byte", arguments: 1, results: 1},
		{spec: Spec{Shape: FirstZero, Op: OpNone, Lane: I16, From: I16}, wantFormula: "finds the first vector with a zero lane", wantParams: "a []int16", arguments: 1, results: 1},
		{spec: Spec{Shape: CountZero, Op: OpNone, Lane: I32, From: I32}, wantFormula: "counts the zero lanes", wantParams: "a []int32", arguments: 1, results: 1},
		{spec: Spec{Shape: Convert, Op: OpNone, Lane: I32, From: F32}, wantFormula: "dst[i] = int32(src[i])", wantParams: "dst []int32, src []float32", arguments: 2, results: 1},
		{spec: Spec{Shape: ConvertSaturate, Op: OpNone, Lane: I8, From: I16}, wantFormula: "dst[i] = clamp(src[i])", wantParams: "dst []int8, src []int16", arguments: 2},
		{spec: Spec{Shape: Translate, Op: OpNone, Lane: U8, From: U8}, wantFormula: "dst[i] = lut[src[i]]", wantParams: "dst, src []byte, lut *[256]byte", arguments: 3},
		{spec: Spec{Shape: Gather, Op: OpNone, Lane: I64, From: I32}, wantFormula: "dst[i] = src[idx[i]]", wantParams: "dst, src []int64, idx []int32", arguments: 3, results: 1},
		{spec: Spec{Shape: Deinterleave, Op: OpNone, Lane: I16, From: I16, Stride: 3}, wantFormula: "dst[i] = src[i*3]", wantParams: "dst []int16, src []int16", arguments: 2},
	}
	for _, testCase := range testCases {
		t.Run(testCase.spec.Name(), func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, testCase.wantFormula, testCase.spec.Formula())
			assert.Equal(t, testCase.wantParams, testCase.spec.GoParameters())
			assert.Len(t, testCase.spec.Arguments(), testCase.arguments)
			assert.Len(t, testCase.spec.Results(), testCase.results)
			assert.Positive(t, testCase.spec.Unit(simdvariant.SSE))
		})
	}
}

func TestDeinterleaveTablesPickEveryStrideElement(t *testing.T) {
	t.Parallel()

	spec := Spec{Shape: Deinterleave, Op: OpNone, Lane: I32, From: I32, Stride: 2}
	first, second := spec.DeinterleaveTable(0), spec.DeinterleaveTable(1)
	assert.Equal(t, [VectorBytes]byte{0, 1, 2, 3, 8, 9, 10, 11, NoLane, NoLane, NoLane, NoLane, NoLane, NoLane, NoLane, NoLane}, first)
	assert.Equal(t, [VectorBytes]byte{NoLane, NoLane, NoLane, NoLane, NoLane, NoLane, NoLane, NoLane, 0, 1, 2, 3, 8, 9, 10, 11}, second)
}

func TestOpTitlesAndLaneWidths(t *testing.T) {
	t.Parallel()

	assert.Empty(t, OpNone.Title())
	assert.Equal(t, "Round", OpRound.Title())
	assert.Equal(t, "CmpGe", OpCmpGe.Title())
	assert.Empty(t, OpNeg.Operator())
	assert.Equal(t, I16, I8.Wider())
	assert.True(t, U64.Is64())
	assert.False(t, F32.Is64())
	assert.Equal(t, U32, I32.Unsigned())
	assert.Equal(t, I8, I16.Narrower())
}
