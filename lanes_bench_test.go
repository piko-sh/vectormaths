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
	"math/rand/v2"
	"testing"
)

const (
	laneBenchLength = 4096
)

var (
	laneBenchSink int64
)

func BenchmarkLanes(b *testing.B) {
	random := rand.New(rand.NewPCG(1, 2))
	bytesA, bytesB := randomLanes[uint8](random, laneBenchLength), randomLanes[uint8](random, laneBenchLength)
	wordsA, wordsB := randomLanes[int32](random, laneBenchLength), randomLanes[int32](random, laneBenchLength)
	floats := randomLanes[float32](random, laneBenchLength)
	byteOut, wordOut, floatOut := make([]uint8, laneBenchLength), make([]int32, laneBenchLength), make([]float32, laneBenchLength)
	var gamma [256]byte
	for index := range gamma {
		gamma[index] = byte(index * index >> 8)
	}
	benchmarks := []struct {
		run   func()
		name  string
		bytes int
	}{
		{name: "AddI32", bytes: 4, run: func() { AddI32(wordOut, wordsA, wordsB) }},
		{name: "AddScalarI32", bytes: 4, run: func() { AddScalarI32(wordOut, wordsA, 3) }},
		{name: "MulI32", bytes: 4, run: func() { MulI32(wordOut, wordsA, wordsB) }},
		{name: "MaxU8", bytes: 1, run: func() { MaxU8(byteOut, bytesA, bytesB) }},
		{name: "CmpLtI32", bytes: 4, run: func() { CmpLtI32(wordOut, wordsA, wordsB) }},
		{name: "ShrScalarI32", bytes: 4, run: func() { ShrScalarI32(wordOut, wordsA, 3) }},
		{name: "SelectI32", bytes: 4, run: func() { SelectI32(wordOut, wordsB, wordsA, wordsB) }},
		{name: "SumI32", bytes: 4, run: func() { laneBenchSink += int64(SumI32(wordsA)) }},
		{name: "MaxReduceU8", bytes: 1, run: func() { value, _ := MaxReduceU8(bytesA); laneBenchSink += int64(value) }},
		{name: "SumF32", bytes: 4, run: func() { laneBenchSink += int64(SumF32(floats)) }},
		{name: "ConvertU8ToI32", bytes: 1, run: func() { Convert(wordOut, bytesA) }},
		{name: "ConvertI32ToF32", bytes: 4, run: func() { Convert(floatOut, wordsA) }},
		{name: "TranslateBytes", bytes: 1, run: func() { TranslateBytes(byteOut, bytesA, &gamma) }},
		{name: "CountTrueI32", bytes: 4, run: func() { laneBenchSink += int64(CountTrue(wordsA)) }},
		{name: "FillI32", bytes: 4, run: func() { FillI32(wordOut, 7) }},
		{name: "RampI32", bytes: 4, run: func() { RampI32(wordOut, 7, 3) }},
	}
	for _, benchmark := range benchmarks {
		b.Run(benchmark.name, func(b *testing.B) {
			b.SetBytes(int64(benchmark.bytes * laneBenchLength))
			for b.Loop() {
				benchmark.run()
			}
		})
	}
}
