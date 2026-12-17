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

package asm

import (
	"piko.sh/asmgen"
)

const (
	// vectormathsBuildConstraint is the build constraint applied to generated vectormaths
	// assembly files.
	vectormathsBuildConstraint = "!safe && !(js && wasm)"

	// vectormathsOutputDir is the output directory for generated vectormaths assembly files.
	vectormathsOutputDir = "."

	// wasmBuildConstraint selects the wasm kernels for the default js/wasm build. The safe
	// build and the nosimd tag use the Go fallbacks instead.
	wasmBuildConstraint = "!safe && js && !nosimd"
)

var (
	// wasmConstraints supplies build constraints for the wasm kernels.
	wasmConstraints = map[asmgen.Architecture]string{
		asmgen.ArchitectureAMD64:   vectormathsBuildConstraint,
		asmgen.ArchitectureARM64:   vectormathsBuildConstraint,
		asmgen.ArchitecturePPC64:   vectormathsBuildConstraint,
		asmgen.ArchitecturePPC64LE: vectormathsBuildConstraint,
		asmgen.ArchitecturePPC64X:  vectormathsBuildConstraint,
		asmgen.ArchitectureS390X:   vectormathsBuildConstraint,
		asmgen.ArchitectureWASM:    wasmBuildConstraint,
	}

	// vectormathsIncludes lists the assembly include files required by generated SIMD
	// functions.
	vectormathsIncludes = []string{"textflag.h"}
)

// FileGroups returns all FileGroup definitions for the vectormaths SIMD functions.
//
// Returns []asmgen.FileGroup[VectormathsArchitecturePort] containing the hand-written
// float kernels followed by one group per parametric kernel family.
func FileGroups() []asmgen.FileGroup[VectormathsArchitecturePort] {
	return append(fixedGroups(), parametricGroups()...)
}

// fixedGroups returns the hand-written float kernel file groups.
//
// Returns []asmgen.FileGroup[VectormathsArchitecturePort] containing the dot product,
// squared Euclidean distance, normalise, float64 dot product, add, scale and float64
// ordered dot product file groups.
func fixedGroups() []asmgen.FileGroup[VectormathsArchitecturePort] {
	return []asmgen.FileGroup[VectormathsArchitecturePort]{
		{
			BaseName:            "asm_dot_f32",
			OutputDir:           vectormathsOutputDir,
			BuildConstraint:     vectormathsBuildConstraint,
			ArchBuildConstraint: wasmConstraints,
			Includes:            vectormathsIncludes,
			Handlers:            dotProductHandlers(),
		},
		{
			BaseName:            "asm_euclid_sq_f32",
			OutputDir:           vectormathsOutputDir,
			BuildConstraint:     vectormathsBuildConstraint,
			ArchBuildConstraint: wasmConstraints,
			Includes:            vectormathsIncludes,
			Handlers:            euclideanDistanceHandlers(),
		},
		{
			BaseName:            "asm_normalise_f32",
			OutputDir:           vectormathsOutputDir,
			BuildConstraint:     vectormathsBuildConstraint,
			ArchBuildConstraint: wasmConstraints,
			Includes:            vectormathsIncludes,
			Handlers:            normaliseHandlers(),
		},
		{
			BaseName:            "asm_add_f64",
			OutputDir:           vectormathsOutputDir,
			BuildConstraint:     vectormathsBuildConstraint,
			ArchBuildConstraint: wasmConstraints,
			Includes:            vectormathsIncludes,
			Handlers:            addF64Handlers(),
		},
		{
			BaseName:            "asm_dot_f64",
			OutputDir:           vectormathsOutputDir,
			BuildConstraint:     vectormathsBuildConstraint,
			ArchBuildConstraint: wasmConstraints,
			Includes:            vectormathsIncludes,
			Handlers:            dotF64Handlers(),
		},
		{
			BaseName:            "asm_scale_f64",
			OutputDir:           vectormathsOutputDir,
			BuildConstraint:     vectormathsBuildConstraint,
			ArchBuildConstraint: wasmConstraints,
			Includes:            vectormathsIncludes,
			Handlers:            scaleF64Handlers(),
		},
		{
			BaseName:            "asm_dot_partials_f64",
			OutputDir:           vectormathsOutputDir,
			BuildConstraint:     vectormathsBuildConstraint,
			ArchBuildConstraint: wasmConstraints,
			Includes:            vectormathsIncludes,
			Handlers:            dotPartialsF64Handlers(),
		},
	}
}
