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

package gowrap

import (
	"slices"
	"strconv"
	"strings"

	"piko.sh/asmgen"

	vmasm "piko.sh/vectormaths/asm"
	"piko.sh/vectormaths/asm/kernel"
	"piko.sh/vectormaths/asm/simdvariant"
)

// archFile describes one generated per-architecture dispatcher file.
type archFile struct {
	// architecture is the target, or "" for the pure-Go file.
	architecture asmgen.Architecture

	// suffix is the file name suffix, such as "amd64".
	suffix string

	// constraint is the //go:build expression.
	constraint string
}

var (
	// archFiles are the dispatcher files in output order.
	archFiles = []archFile{
		{architecture: asmgen.ArchitectureAMD64, suffix: "amd64", constraint: "!safe && !(js && wasm) && amd64"},
		{architecture: asmgen.ArchitectureARM64, suffix: "arm64", constraint: "!safe && !(js && wasm) && arm64"},
		{architecture: asmgen.ArchitectureWASM, suffix: "wasm", constraint: "!safe && js && wasm && !nosimd"},
		{architecture: "", suffix: "generic", constraint: "safe || (js && wasm && nosimd) || (!(js && wasm) && !amd64 && !arm64)"},
	}
)

// kernelIndex maps a kernel name stem to its variants on one architecture, best first.
type kernelIndex map[string][]archKernel

// indexKernels groups the emitted kernels of one architecture by spec name.
//
// Takes emitted ([]vmasm.KernelVariant) which are every emitted kernel.
// Takes architecture (asmgen.Architecture) which selects the target.
//
// Returns kernelIndex which lists AVX2 before the other variants.
// Returns []vmasm.KernelVariant which are the kernels of the architecture in order.
func indexKernels(emitted []vmasm.KernelVariant, architecture asmgen.Architecture) (kernelIndex, []vmasm.KernelVariant) {
	index := kernelIndex{}
	var own []vmasm.KernelVariant
	for _, each := range emitted {
		if each.Architecture != architecture {
			continue
		}
		own = append(own, each)
		index[each.Spec.Name()] = append(index[each.Spec.Name()], archKernel{
			symbol: each.Spec.Symbol(each.Variant),
			guard:  each.Guard,
			unit:   each.Spec.Unit(each.Variant),
			avx2:   each.Variant == simdvariant.AVX2,
		})
	}
	for name, variants := range index {
		slices.SortStableFunc(variants, func(left, right archKernel) int {
			switch {
			case left.avx2 == right.avx2:
				return 0
			case left.avx2:
				return -1
			default:
				return 1
			}
		})
		index[name] = variants
	}
	return index, own
}

// renderKernelDeclarations renders the Go declarations of the kernels of one
// architecture.
//
// Takes own ([]vmasm.KernelVariant) which are the architecture's kernels.
//
// Returns string which holds the declarations.
func renderKernelDeclarations(own []vmasm.KernelVariant) string {
	var builder strings.Builder
	for _, each := range own {
		symbol := each.Spec.Symbol(each.Variant)
		setName := each.Variant.String()
		if each.Variant == simdvariant.SIMD128 {
			setName = "wasm SIMD128"
		}
		builder.WriteString("\n" + wrapComment(each.Spec.Comment(symbol, setName)))
		builder.WriteString("//\n//go:noescape\nfunc " + symbol + "(" + each.Spec.GoParameters() + ")")
		if each.Spec.HasResult() {
			builder.WriteString(" int")
		}
		builder.WriteString("\n")
	}
	return builder.String()
}

// renderMaskImplementations renders the zero-search and zero-count helpers the generic
// mask functions call.
//
// Takes index (kernelIndex) which holds the architecture's kernels.
//
// Returns string which holds the helpers.
func renderMaskImplementations(index kernelIndex) string {
	var builder strings.Builder
	for _, lane := range kernel.SignedLanes {
		goType := lane.GoType()
		countName := "countZero" + lane.Suffix()
		builder.WriteString("\n// " + countName + " returns the number of zero elements of a.\n")
		builder.WriteString("func " + countName + "(a []" + goType + ") int {\n\tcount, n := 0, 0\n")
		if variants := index[countName]; len(variants) > 0 {
			builder.WriteString(dispatch(variants, func(variant archKernel) string {
				return "\t\tn = len(a) &^ " + strconv.Itoa(variant.unit-1) + "\n\t\tif n > 0 {\n\t\t\tcount = " + variant.symbol + "(a[:n])\n\t\t}\n"
			}))
		}
		builder.WriteString("\tfor _, value := range a[n:] {\n\t\tif value == 0 {\n\t\t\tcount++\n\t\t}\n\t}\n\treturn count\n}\n")
		firstName := "firstZero" + lane.Suffix()
		builder.WriteString("\n// " + firstName + " returns the index of the first zero element of a, or -1.\n")
		builder.WriteString(renderSearch(firstName, "[]"+goType, "value == 0", index[firstName]))
	}
	builder.WriteString("\n// firstNonZeroBytes returns the index of the first non-zero byte of a, or -1.\n")
	builder.WriteString(renderSearch("firstNonZeroBytes", "[]byte", "value != 0", index["firstNonZeroBytes"]))
	return builder.String()
}

// renderSearch renders a search helper that lets a kernel skip whole vectors and scans
// the rest in Go.
//
// Takes name (string) which is the helper name.
// Takes sliceType (string) which is the parameter type.
// Takes condition (string) which is true for the wanted element value.
// Takes variants ([]archKernel) which are best first, or empty.
//
// Returns string which is the helper.
func renderSearch(name string, sliceType string, condition string, variants []archKernel) string {
	var builder strings.Builder
	builder.WriteString("func " + name + "(a " + sliceType + ") int {\n\tstart := 0\n")
	if len(variants) > 0 {
		builder.WriteString(dispatch(variants, func(variant archKernel) string {
			return "\t\tif n := len(a) &^ " + strconv.Itoa(variant.unit-1) + "; n > 0 {\n\t\t\tstart = " + variant.symbol + "(a[:n])\n\t\t}\n"
		}))
	}
	builder.WriteString("\tfor index, value := range a[start:] {\n\t\tif " + condition + " {\n\t\t\treturn start + index\n\t\t}\n\t}\n\treturn -1\n}\n")
	return builder.String()
}

// renderTranslate renders the byte translation helper.
//
// Takes index (kernelIndex) which holds the architecture's kernels.
//
// Returns string which is the helper.
func renderTranslate(index kernelIndex) string {
	var builder strings.Builder
	builder.WriteString("\n// translateBytes writes dst[i] = lut[src[i]] for every element.\n")
	builder.WriteString("func translateBytes(dst, src []byte, lut *[256]byte) {\n")
	variants := index["translateBytes"]
	if len(variants) == 0 {
		builder.WriteString("\trefTranslateBytes(dst, src, lut)\n}\n")
		return builder.String()
	}
	builder.WriteString(declareCount(variants))
	builder.WriteString(dispatch(variants, func(variant archKernel) string {
		return "\t\tn " + assignCount(variants) + " len(dst) &^ " + strconv.Itoa(variant.unit-1) + "\n\t\tif n > 0 {\n\t\t\t" + variant.symbol + "(dst[:n], src[:n], lut)\n\t\t}\n"
	}))
	builder.WriteString("\trefTranslateBytes(dst[n:], src[n:], lut)\n}\n")
	return builder.String()
}

// renderConversions renders the conversion dispatchers the generic Convert and
// ConvertSaturate call.
//
// Takes index (kernelIndex) which holds the architecture's kernels.
//
// Returns string which holds both dispatchers.
func renderConversions(index kernelIndex) string {
	var builder strings.Builder
	sections := []struct {
		name  string
		doc   string
		pairs []kernel.ConvertPair
		shape kernel.Shape
	}{
		{name: "convertKernel", doc: "converts the longest whole-vector prefix a kernel handles and returns its length.", shape: kernel.Convert, pairs: kernel.ConvertPairs()},
		{name: "saturateKernel", doc: "narrows with saturation the longest whole-vector prefix a kernel handles and returns its length.", shape: kernel.ConvertSaturate, pairs: kernel.SaturatePairs()},
	}
	for _, section := range sections {
		builder.WriteString("\n" + wrapComment(section.name+" "+section.doc))
		builder.WriteString("func " + section.name + "(to laneKind, from laneKind, dst unsafe.Pointer, src unsafe.Pointer, n int) int {\n\tswitch {\n")
		for _, pair := range section.pairs {
			spec := kernel.Spec{Shape: section.shape, Op: kernel.OpNone, Lane: pair.To, From: pair.From, Stride: 0}
			variants := index[spec.Name()]
			if len(variants) == 0 {
				continue
			}
			builder.WriteString("\tcase to == lane" + pair.To.Suffix() + " && from == lane" + pair.From.Suffix() + ":\n")
			builder.WriteString(dispatch(variants, func(variant archKernel) string {
				call := variant.symbol + "(unsafe.Slice((*" + pair.To.GoType() + ")(dst), m), unsafe.Slice((*" + pair.From.GoType() + ")(src), m))"
				if spec.Checked() {
					return "\t\tm := n &^ " + strconv.Itoa(variant.unit-1) + "\n\t\tif m == 0 {\n\t\t\treturn 0\n\t\t}\n\t\treturn " + call + "\n"
				}
				return "\t\tm := n &^ " + strconv.Itoa(variant.unit-1) + "\n\t\tif m > 0 {\n\t\t\t" + call + "\n\t\t}\n\t\treturn m\n"
			}))
		}
		builder.WriteString("\t}\n\treturn 0\n}\n")
	}
	return builder.String()
}

// renderArchFile renders the body of one dispatcher file after the package clause.
//
// Takes file (archFile) which is the target.
// Takes list ([]function) which are the public functions.
// Takes emitted ([]vmasm.KernelVariant) which are every emitted kernel.
//
// Returns string which is the file body.
func renderArchFile(file archFile, list []function, emitted []vmasm.KernelVariant) string {
	var builder strings.Builder
	index, own := kernelIndex{}, []vmasm.KernelVariant(nil)
	if file.architecture != "" {
		index, own = indexKernels(emitted, file.architecture)
		builder.WriteString("import (\n\t\"unsafe\"\n)\n")
		builder.WriteString(renderKernelDeclarations(own))
	}
	for position := range list {
		each := list[position]
		if each.family == familyGoOnly {
			continue
		}
		builder.WriteString("\n" + renderImplementation(each, index[each.spec.Name()]))
	}
	builder.WriteString(renderPartialsHelpers(index))
	builder.WriteString(renderTranslate(index))
	if file.architecture != "" {
		builder.WriteString(renderMaskImplementations(index))
		builder.WriteString(renderConversions(index))
		builder.WriteString(renderDeinterleave(index))
	}
	return builder.String()
}

// renderDeinterleave renders the strided-load dispatcher LoadStrided calls.
//
// Takes index (kernelIndex) which holds the architecture's kernels.
//
// Returns string which is the dispatcher.
func renderDeinterleave(index kernelIndex) string {
	var builder strings.Builder
	builder.WriteString("\n// deinterleaveKernel copies the strided prefix a kernel handles and returns its length.\n" +
		"//\n// src must hold stride elements per element of dst.\n")
	builder.WriteString("func deinterleaveKernel(elementBytes int, stride int, dst unsafe.Pointer, src unsafe.Pointer, n int) int {\n\tswitch {\n")
	for _, lane := range kernel.SignedLanes {
		for stride := kernel.MinimumStride; stride <= kernel.MaximumStride; stride++ {
			spec := kernel.Spec{Shape: kernel.Deinterleave, Op: kernel.OpNone, Lane: lane, From: lane, Stride: stride}
			variants := index[spec.Name()]
			if len(variants) == 0 {
				continue
			}
			builder.WriteString("\tcase elementBytes == " + strconv.Itoa(lane.Bytes()) + " && stride == " + strconv.Itoa(stride) + ":\n")
			builder.WriteString(dispatch(variants, func(variant archKernel) string {
				return "\t\tm := n &^ " + strconv.Itoa(variant.unit-1) + "\n\t\tif m > 0 {\n\t\t\t" + variant.symbol +
					"(unsafe.Slice((*" + lane.GoType() + ")(dst), m), unsafe.Slice((*" + lane.GoType() + ")(src), m*" + strconv.Itoa(stride) + "))\n\t\t}\n\t\treturn m\n"
			}))
		}
	}
	builder.WriteString("\t}\n\treturn 0\n}\n")
	return builder.String()
}
