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
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestDotPartialsF64MatchesAGoFold(t *testing.T) {
	for _, mode := range laneParityModes() {
		t.Run(mode.name, func(t *testing.T) {
			mode.apply(t)
			requireDotPartialsF64MatchesAGoFold(t)
		})
	}
}

func requireDotPartialsF64MatchesAGoFold(t *testing.T) {
	t.Helper()
	random := rand.New(rand.NewPCG(0xfeed, 0xbeef))
	for runs := range 40 {
		for trial := range 50 {
			length := runs * sumPartialsF64
			a, b := orderedDotOperands(random, length, trial)
			seed, _ := orderedDotOperands(random, sumPartialsF64, trial)
			got := append([]float64(nil), seed...)
			want := append([]float64(nil), seed...)
			dotPartialsF64(got, a, b)
			for index := range a {
				want[index%sumPartialsF64] += float64(a[index] * b[index])
			}
			for lane := range want {
				if math.IsNaN(want[lane]) {
					require.Truef(t, math.IsNaN(got[lane]), "runs %d trial %d lane %d", runs, trial, lane)
					continue
				}
				require.Equalf(t, math.Float64bits(want[lane]), math.Float64bits(got[lane]), "runs %d trial %d lane %d", runs, trial, lane)
			}
		}
	}
}

func TestDotPartialsF64ReadsOnlyWholeRuns(t *testing.T) {
	t.Parallel()

	partials := make([]float64, sumPartialsF64)
	a := make([]float64, 3*sumPartialsF64)
	b := make([]float64, 3*sumPartialsF64)
	for index := range a {
		a[index], b[index] = 1, float64(index)
	}
	dotPartialsF64(partials, a[:2*sumPartialsF64], b[:2*sumPartialsF64])
	for lane, partial := range partials {
		require.Equalf(t, float64(lane)+float64(lane+sumPartialsF64), partial, "lane %d", lane)
	}
}
