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

// dotPairF64 holds two dot product operands of one length end to end, so a relation check
// draws them together.
type dotPairF64 []float64

// dotPairOperands builds a dotPairF64 of two operands from drawn scalars.
//
// Each operand has up to 600 elements. Every element is one of the three drawn values,
// which the falsifier draws by their bits with signed zeros, NaNs, infinities and
// subnormals, or a value from a seeded sequence with 53 significant bits and a magnitude
// from about 2^-31 to 2^32.
//
// Takes length (uint16) which picks the operand length.
// Takes first (float64) which is the first drawn value.
// Takes second (float64) which is the second drawn value.
// Takes third (float64) which is the third drawn value.
// Takes seed (uint64) which seeds the sequence.
//
// Returns dotPairF64 which holds both operands.
//
//rocq:generator dotPairF64 dotPairOperands
func dotPairOperands(length uint16, first, second, third float64, seed uint64) dotPairF64 {
	const (
		longest       = 601
		multiplier    = 6364136223846793005
		increment     = 1442695040888963407
		choiceShift   = 61
		mantissaShift = 11
		mantissaSign  = int64(1) << 52
		mantissaRange = int64(1) << 53
		exponentShift = 3
		exponentMask  = 63
		exponentBias  = 84
	)
	values := make(dotPairF64, 2*(int(length)%longest))
	for index := range values {
		seed = seed*multiplier + increment
		switch seed >> choiceShift {
		case 0:
			values[index] = first
		case 1:
			values[index] = second
		case 2:
			values[index] = third
		default:
			mantissa := int64(seed >> mantissaShift)
			if mantissa >= mantissaSign {
				mantissa -= mantissaRange
			}
			values[index] = math.Ldexp(float64(mantissa), int(seed>>exponentShift&exponentMask)-exponentBias)
		}
	}
	return values
}

// dotPairConsistent is DotF64Consistent of the two halves of pair.
//
// Takes pair (dotPairF64) which holds both operands.
//
// Returns float64 which is their dot product.
//
//rocq:equiv dotPairReference compare=sameFloatOrNaN
func dotPairConsistent(pair dotPairF64) float64 {
	half := len(pair) / 2
	return DotF64Consistent(pair[:half], pair[half:2*half])
}

// dotPairReference is the documented meaning of DotF64Consistent in plain Go.
//
// It applies to the two halves of pair: every product rounded, product i added into
// partial result i mod 16 starting from the first 16 products when there is more than one
// whole run of 16, the partial results added in order to +0, then the remaining products
// one by one.
//
// Takes pair (dotPairF64) which holds both operands.
//
// Returns float64 which is their dot product.
func dotPairReference(pair dotPairF64) float64 {
	half := len(pair) / 2
	products := make([]float64, half)
	for index := range products {
		products[index] = float64(pair[index] * pair[half+index])
	}
	total := float64(0)
	if whole := half &^ (sumPartialsF64 - 1); whole > sumPartialsF64 {
		partials := append([]float64(nil), products[:sumPartialsF64]...)
		for index := sumPartialsF64; index < whole; index++ {
			partials[index%sumPartialsF64] += products[index]
		}
		for _, partial := range partials {
			total += partial
		}
		products = products[whole:]
	}
	for _, product := range products {
		total += product
	}
	return total
}

// sameFloatOrNaN reports whether two floats have the same bits, counting any two NaNs as
// the same. Go may swap the operands of a commutative float operation, so plain Go code
// does not fix which payload a NaN result carries.
//
// Takes x (float64) which is the first value.
// Takes y (float64) which is the second value.
//
// Returns bool which is true when they match.
func sameFloatOrNaN(x, y float64) bool {
	return math.Float64bits(x) == math.Float64bits(y) || (math.IsNaN(x) && math.IsNaN(y))
}
