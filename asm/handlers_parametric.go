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
	"fmt"
	"slices"

	"piko.sh/asmgen"

	vectormaths_amd64 "piko.sh/vectormaths/asm/asmgen_arch_amd64"
	vectormaths_arm64 "piko.sh/vectormaths/asm/asmgen_arch_arm64"
	vectormaths_wasm "piko.sh/vectormaths/asm/asmgen_arch_wasm"
	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

// kernelTarget is one architecture adapter and a variant it emits.
type kernelTarget struct {
	// port is the adapter that answers support queries and emits bodies.
	port VectormathsArchitecturePort

	// architecture is the adapter's architecture.
	architecture asmgen.Architecture

	// instructionSet names the variant in comments.
	instructionSet string

	// variant is the instruction set.
	variant simdvariant.Variant
}

// KernelFamily is one generated assembly file of parametric kernels.
type KernelFamily struct {
	// BaseName is the file name stem, such as "asm_lanes_binary".
	BaseName string

	// Shapes are the kernel shapes the file holds.
	Shapes []kernel.Shape
}

var (
	// kernelFamilies split the parametric kernels into files by shape.
	kernelFamilies = []KernelFamily{
		{BaseName: "asm_lanes_binary", Shapes: []kernel.Shape{kernel.Binary, kernel.BinaryScalar, kernel.ScalarBinary}},
		{BaseName: "asm_lanes_unary", Shapes: []kernel.Shape{kernel.Unary, kernel.ShiftScalar, kernel.Select, kernel.Fill, kernel.Ramp}},
		{BaseName: "asm_lanes_reduce", Shapes: []kernel.Shape{kernel.Reduce, kernel.FirstNonZero, kernel.FirstZero, kernel.CountZero}},
		{BaseName: "asm_lanes_convert", Shapes: []kernel.Shape{kernel.Convert, kernel.ConvertSaturate, kernel.Translate, kernel.Deinterleave, kernel.Gather}},
	}
)

// KernelFamilies returns the generated files of parametric kernels.
//
// Returns []KernelFamily in output order.
func KernelFamilies() []KernelFamily {
	return kernelFamilies
}

// kernelTargets returns every adapter and variant pair that emits parametric kernels.
//
// Returns []kernelTarget in a stable order.
func kernelTargets() []kernelTarget {
	amd64 := vectormaths_amd64.New()
	arm64 := vectormaths_arm64.New()
	wasm := vectormaths_wasm.New()
	return []kernelTarget{
		{port: amd64, architecture: asmgen.ArchitectureAMD64, variant: simdvariant.SSE, instructionSet: "SSE"},
		{port: amd64, architecture: asmgen.ArchitectureAMD64, variant: simdvariant.AVX2, instructionSet: "AVX2"},
		{port: arm64, architecture: asmgen.ArchitectureARM64, variant: simdvariant.NEON, instructionSet: "NEON"},
		{port: wasm, architecture: asmgen.ArchitectureWASM, variant: simdvariant.SIMD128, instructionSet: "wasm SIMD128"},
	}
}

// KernelVariant describes an emitted kernel and the CPU guard its caller checks.
type KernelVariant struct {
	// Guard is the Go condition that must hold before the kernel runs, or "".
	Guard string

	// Architecture is the target architecture.
	Architecture asmgen.Architecture

	// Spec identifies the kernel.
	Spec kernel.Spec

	// Variant is the instruction set.
	Variant simdvariant.Variant
}

// EmittedKernels returns every kernel variant that some adapter emits, in catalogue
// order.
//
// Returns []KernelVariant which the Go wrapper generator dispatches to.
func EmittedKernels() []KernelVariant {
	var emitted []KernelVariant
	targets := kernelTargets()
	for _, spec := range kernel.Catalogue() {
		for _, target := range targets {
			if !target.port.SupportsKernel(spec, target.variant) {
				continue
			}
			emitted = append(emitted, KernelVariant{
				Guard:        target.port.KernelGuard(spec, target.variant),
				Spec:         spec,
				Architecture: target.architecture,
				Variant:      target.variant,
			})
		}
	}
	return emitted
}

// parametricGroups returns one file group per kernel family.
//
// Returns []asmgen.FileGroup[VectormathsArchitecturePort] holding every supported kernel.
func parametricGroups() []asmgen.FileGroup[VectormathsArchitecturePort] {
	targets := kernelTargets()
	groups := make([]asmgen.FileGroup[VectormathsArchitecturePort], 0, len(kernelFamilies))
	for _, family := range kernelFamilies {
		var handlers []asmgen.HandlerDefinition[VectormathsArchitecturePort]
		for _, spec := range kernel.Catalogue() {
			if !familyHolds(family, spec.Shape) {
				continue
			}
			for _, target := range targets {
				if target.port.SupportsKernel(spec, target.variant) {
					handlers = append(handlers, parametricHandler(spec, target))
				}
			}
		}
		groups = append(groups, asmgen.FileGroup[VectormathsArchitecturePort]{
			BaseName:              family.BaseName,
			OutputDir:             vectormathsOutputDir,
			BuildConstraint:       vectormathsBuildConstraint,
			HeaderComment:         "",
			HeaderCommentFunction: nil,
			Includes:              vectormathsIncludes,
			ArchBuildConstraint:   wasmConstraints,
			Handlers:              handlers,
			Architectures:         nil,
		})
	}
	return groups
}

// familyHolds reports whether a family's file holds kernels of a shape.
//
// Takes family (KernelFamily) which is the file.
// Takes shape (kernel.Shape) which is the kernel shape.
//
// Returns bool which is true when the shape belongs in the file.
func familyHolds(family KernelFamily, shape kernel.Shape) bool {
	return slices.Contains(family.Shapes, shape)
}

// parametricHandler builds the handler of one kernel for one target.
//
// An invalid frame makes its Emit report asmgen.ErrHandlerEmission.
//
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes target (kernelTarget) which is the adapter and variant.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] which targets the chosen
// architecture.
func parametricHandler(spec kernel.Spec, target kernelTarget) asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	frameSize, frameErr := kernelFrameSize(spec.Arguments(), spec.Results())
	return kernelHandler(spec, target, frameSize, frameErr)
}

// kernelHandler builds the handler of one kernel for one target from its laid-out frame.
//
// Takes spec (kernel.Spec) which identifies the kernel.
// Takes target (kernelTarget) which is the adapter and variant.
// Takes frameSize (string) which is the TEXT frame size argument.
// Takes frameErr (error) which is the failure to lay out the frame, or nil.
//
// Returns asmgen.HandlerDefinition[VectormathsArchitecturePort] whose Emit reports
// frameErr through the emitter instead of emitting a body.
func kernelHandler(spec kernel.Spec, target kernelTarget, frameSize string, frameErr error) asmgen.HandlerDefinition[VectormathsArchitecturePort] {
	symbol := spec.Symbol(target.variant)
	variant := target.variant
	return asmgen.HandlerDefinition[VectormathsArchitecturePort]{
		CommentFunction: nil,
		Emit: func(emitter *asmgen.Emitter, architecture VectormathsArchitecturePort) {
			if frameErr != nil {
				emitter.Fail("laying out the frame of %s: %w", symbol, frameErr)
				return
			}
			architecture.EmitKernel(emitter, spec, variant)
		},
		Name:          symbol,
		Comment:       spec.Comment(symbol, target.instructionSet),
		FrameSize:     frameSize,
		Flags:         flagNoSplit,
		ArchFlags:     nil,
		ArchFrameSize: nil,
		Architectures: []asmgen.Architecture{target.architecture},
	}
}

// kernelFrameSize lays out a kernel's Go signature and returns its TEXT frame size.
//
// Takes arguments ([]asmgen.Parameter) which are the kernel's Go arguments.
// Takes results ([]asmgen.Parameter) which are the kernel's Go results.
//
// Returns string which is the frame size, such as "$0-72".
// Returns error which wraps the asmgen layout error when the signature is invalid.
func kernelFrameSize(arguments []asmgen.Parameter, results []asmgen.Parameter) (string, error) {
	signature, err := asmgen.NewSignature(arguments, results)
	if err != nil {
		return "", fmt.Errorf("laying out kernel signature: %w", err)
	}
	frameSize, err := signature.FrameSize(0)
	if err != nil {
		return "", fmt.Errorf("sizing kernel frame: %w", err)
	}
	return frameSize, nil
}
