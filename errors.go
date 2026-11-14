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
	"errors"
)

var (
	// ErrLengthMismatch is returned by the checked functions, and is the error DotF64 and
	// AddF64 panic with, when slices have different lengths.
	ErrLengthMismatch = errors.New("vectormaths: slices have different lengths")

	// ErrEmptyVector is returned by the checked functions when a vector has no elements,
	// where the fast functions would return 0.
	ErrEmptyVector = errors.New("vectormaths: vector is empty")

	// ErrZeroMagnitude is returned by CosineSimilarityChecked when a vector has zero
	// magnitude, so the angle between the vectors is undefined.
	ErrZeroMagnitude = errors.New("vectormaths: vector has zero magnitude")

	// ErrUnknownMetric is returned by ComputeSimilarityChecked for a metric that is not
	// Cosine, Euclidean or DotProduct.
	ErrUnknownMetric = errors.New("vectormaths: unknown similarity metric")
)
