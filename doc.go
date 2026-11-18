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

// Package vectormaths provides vector similarity, normalisation and slice operations with
// SIMD acceleration.
//
// Integer arithmetic wraps as in Go. Shifts follow Go rules, and element-wise float
// operations match Go without fused multiply-add.
//
// Float sums and products use the same accumulation order on every architecture and
// build. Results can differ from a sequential loop.
//
// Similarity, norm, normalisation and DotF64 results can differ between CPUs because of
// accumulation order and fused multiply-add. Their Consistent forms use a fixed order and
// give the same bits across CPUs.
//
// Operations that can fault return the first faulting index and leave that element and
// later elements unwritten. Length mismatches panic with ErrLengthMismatch. Similarity
// functions return zero for mismatched lengths, and Checked forms return errors.
package vectormaths
