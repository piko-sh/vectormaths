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
	// sumPartialsF64 is the number of partial results SumF64 keeps.
	sumPartialsF64 = 16

	// termBlock is the number of float64 terms computed on the stack at a time.
	//
	// It is a multiple of sumPartialsF64.
	termBlock = 256
)

// orderedSumF64 adds a stream of float64 terms in exactly the order SumF64 adds a slice,
// so the total equals SumF64 of all the terms whichever blocks they arrive in.
type orderedSumF64 struct {
	// partials holds the partial results of the whole runs.
	partials [sumPartialsF64]float64

	// total is the running total.
	total float64

	// whole is the number of leading terms that go through partials.
	whole int

	// seen is the number of terms added so far.
	seen int
}

// add folds the next block of terms into the sum.
//
// Every block before the last must hold a multiple of sumPartialsF64 terms.
//
// Takes terms ([]float64) which is the next block.
func (s *orderedSumF64) add(terms []float64) {
	if s.seen < s.whole {
		run := terms[:min(len(terms), s.whole-s.seen)]
		terms = terms[len(run):]
		if s.seen == 0 {
			copy(s.partials[:], run)
			s.seen, run = sumPartialsF64, run[sumPartialsF64:]
		}
		addPartialsF64(s.partials[:], run)
		s.seen += len(run)
		if s.seen == s.whole {
			s.total = refReduceAdd(s.total, s.partials[:])
		}
	}
	s.total = refReduceAdd(s.total, terms)
	s.seen += len(terms)
}

// newOrderedSumF64 prepares an ordered sum of count terms.
//
// Takes count (int) which is the number of terms that will be added.
//
// Returns orderedSumF64 which is empty.
func newOrderedSumF64(count int) orderedSumF64 {
	whole := count &^ (sumPartialsF64 - 1)
	if whole <= sumPartialsF64 {
		whole = 0
	}
	return orderedSumF64{partials: [sumPartialsF64]float64{}, total: 0, whole: whole, seen: 0}
}

// squaredNormF64 returns the sum of the squares of a float32 vector, computed in float64.
//
// Takes v ([]float32) which is the vector.
//
// Returns float64 which is the sum of v[i]*v[i].
func squaredNormF64(v []float32) float64 {
	sum := newOrderedSumF64(len(v))
	var widened [termBlock]float64
	for start := 0; start < len(v); start += termBlock {
		end := min(start+termBlock, len(v))
		block := widened[:end-start]
		Convert(block, v[start:end])
		mulF64(block, block, block)
		sum.add(block)
	}
	return sum.total
}

// cosineTermsF64 returns the dot product and the squared norms of two float32 vectors of
// equal length, computed in float64.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector, as long as a.
//
// Returns dot (float64) which is the sum of a[i]*b[i].
// Returns normA (float64) which is the sum of a[i]*a[i].
// Returns normB (float64) which is the sum of b[i]*b[i].
func cosineTermsF64(a, b []float32) (dot, normA, normB float64) {
	dotSum, normASum, normBSum := newOrderedSumF64(len(a)), newOrderedSumF64(len(a)), newOrderedSumF64(len(a))
	var wideA, wideB, products [termBlock]float64
	for start := 0; start < len(a); start += termBlock {
		end := min(start+termBlock, len(a))
		blockA, blockB, block := wideA[:end-start], wideB[:end-start], products[:end-start]
		Convert(blockA, a[start:end])
		Convert(blockB, b[start:end])
		mulF64(block, blockA, blockB)
		dotSum.add(block)
		mulF64(block, blockA, blockA)
		normASum.add(block)
		mulF64(block, blockB, blockB)
		normBSum.add(block)
	}
	return dotSum.total, normASum.total, normBSum.total
}

// squaredDistanceF64 returns the squared Euclidean distance between two float32 vectors
// of equal length, computed in float64.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector, as long as a.
//
// Returns float64 which is the sum of (a[i]-b[i])^2.
func squaredDistanceF64(a, b []float32) float64 {
	sum := newOrderedSumF64(len(a))
	var wideA, wideB [termBlock]float64
	for start := 0; start < len(a); start += termBlock {
		end := min(start+termBlock, len(a))
		blockA, blockB := wideA[:end-start], wideB[:end-start]
		Convert(blockA, a[start:end])
		Convert(blockB, b[start:end])
		subF64(blockA, blockA, blockB)
		mulF64(blockA, blockA, blockA)
		sum.add(blockA)
	}
	return sum.total
}

// dotF64Widened returns the dot product of two float32 vectors of equal length, computed
// in float64.
//
// Takes a ([]float32) which is the first vector.
// Takes b ([]float32) which is the second vector, as long as a.
//
// Returns float64 which is the sum of a[i]*b[i].
func dotF64Widened(a, b []float32) float64 {
	sum := newOrderedSumF64(len(a))
	var wideA, wideB [termBlock]float64
	for start := 0; start < len(a); start += termBlock {
		end := min(start+termBlock, len(a))
		blockA, blockB := wideA[:end-start], wideB[:end-start]
		Convert(blockA, a[start:end])
		Convert(blockB, b[start:end])
		mulF64(blockA, blockA, blockB)
		sum.add(blockA)
	}
	return sum.total
}

// normaliseInPlace divides every element of v by norm in float64 and rounds the quotient
// back to float32.
//
// Takes v ([]float32) which is modified in place.
// Takes norm (float64) which is the divisor.
func normaliseInPlace(v []float32, norm float64) {
	var widened [termBlock]float64
	for start := 0; start < len(v); start += termBlock {
		end := min(start+termBlock, len(v))
		block := widened[:end-start]
		Convert(block, v[start:end])
		divScalarF64(block, block, norm)
		Convert(v[start:end], block)
	}
}
