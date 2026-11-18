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

	"piko.sh/vectormaths/asm/kernel"
)

const (
	// docWidth is the column at which doc comments wrap.
	docWidth = 90
)

// wrapComment wraps text into "// " comment lines of at most docWidth columns.
//
// Takes text (string) which is one paragraph.
//
// Returns string which holds the comment lines, each ending in a newline.
func wrapComment(text string) string {
	var builder strings.Builder
	line := "//"
	for word := range strings.FieldsSeq(text) {
		if len(line)+1+len(word) > docWidth && line != "//" {
			builder.WriteString(line + "\n")
			line = "//"
		}
		line += " " + word
	}
	builder.WriteString(line + "\n")
	return builder.String()
}

// parameterList renders Go parameters, grouping neighbours of the same type.
//
// Takes parameters ([]parameter) which are the parameters in order.
//
// Returns string such as "dst, a, b []int32, k int32".
func parameterList(parameters []parameter) string {
	var parts []string
	for index, each := range parameters {
		if index+1 < len(parameters) && parameters[index+1].goType == each.goType {
			parts = append(parts, each.name+",")
			continue
		}
		parts = append(parts, each.name+" "+each.goType+",")
	}
	text := strings.Join(parts, " ")
	return strings.TrimSuffix(text, ",")
}

// argumentList renders the parameter names as call arguments.
//
// Takes parameters ([]parameter) which are the parameters in order.
//
// Returns string such as "dst, a, b".
func argumentList(parameters []parameter) string {
	names := make([]string, len(parameters))
	for index, each := range parameters {
		names[index] = each.name
	}
	return strings.Join(names, ", ")
}

// renderAPI renders the public functions after the package clause.
//
// Takes list ([]function) which are the functions in output order.
//
// Returns string which holds every function.
func renderAPI(list []function) string {
	var builder strings.Builder
	for index := range list {
		if index > 0 {
			builder.WriteString("\n")
		}
		renderPublicFunction(&builder, &list[index])
	}
	return builder.String()
}

// renderPublicFunction renders one public function with its doc comment.
//
// Takes builder (*strings.Builder) which receives the source.
// Takes each (*function) which is the function.
func renderPublicFunction(builder *strings.Builder, each *function) {
	builder.WriteString(wrapComment(each.summary))
	for _, note := range each.notes {
		if note == aliasNote {
			continue
		}
		builder.WriteString("//\n" + wrapComment(note))
	}
	builder.WriteString("//\n")
	for _, parameterDoc := range each.parameters {
		description := parameterDoc.doc + "."
		if parameterDoc.name == destinationName && slices.Contains(each.notes, aliasNote) {
			description += " " + aliasNote
		}
		builder.WriteString(wrapComment("Takes " + parameterDoc.name + " (" + parameterDoc.goType + ") which " + description))
	}
	if len(each.resultDocs) > 0 {
		builder.WriteString("//\n")
		for _, resultDoc := range each.resultDocs {
			builder.WriteString(wrapComment(resultDoc))
		}
	}
	builder.WriteString("func " + each.name + "(" + parameterList(each.parameters) + ")")
	if each.result != "" {
		builder.WriteString(" " + each.result)
	}
	builder.WriteString(" {\n")
	for _, pair := range each.lengths {
		builder.WriteString("\trequireEqualLengths(\"" + each.name + "\", len(" + pair[0] + "), len(" + pair[1] + "))\n")
	}
	call := each.reference
	if each.family != familyGoOnly {
		call = each.implementation()
	}
	builder.WriteString("\t")
	if each.result != "" {
		builder.WriteString("return ")
	}
	builder.WriteString(call + "(" + argumentList(each.parameters) + ")\n}\n")
}

// variantGuard returns the switch condition that selects a kernel variant, or "" when the
// variant always runs.
//
// Takes variant (archKernel) which is the emitted kernel.
//
// Returns string which is a Go boolean expression or "".
func variantGuard(variant archKernel) string {
	guard := variant.guard
	if variant.avx2 {
		if guard == "" {
			return "hasAVX2"
		}
		return "hasAVX2 && " + guard
	}
	return guard
}

// archKernel is one kernel variant emitted for the architecture being rendered.
type archKernel struct {
	// symbol is the assembly symbol.
	symbol string

	// guard is the adapter's extra CPU condition, or "".
	guard string

	// unit is the element count of one kernel step.
	unit int

	// avx2 marks the AVX2 variant, which also needs hasAVX2.
	avx2 bool
}

// dispatch renders a switch that picks the first runnable variant and runs body for it.
//
// When the last variant needs no guard it becomes the default case.
//
// Takes variants ([]archKernel) which are best first.
// Takes body (func(variant archKernel) string) which renders one case's statements,
// indented by two tabs.
//
// Returns string which is the switch, or the single unguarded body.
func dispatch(variants []archKernel, body func(variant archKernel) string) string {
	if len(variants) == 1 && variantGuard(variants[0]) == "" {
		return strings.ReplaceAll("\n"+body(variants[0]), "\n\t\t", "\n\t")[1:]
	}
	var builder strings.Builder
	builder.WriteString("\tswitch {\n")
	for _, variant := range variants {
		guard := variantGuard(variant)
		if guard == "" {
			builder.WriteString("\tdefault:\n")
		} else {
			builder.WriteString("\tcase " + guard + ":\n")
		}
		builder.WriteString(body(variant))
	}
	builder.WriteString("\t}\n")
	return builder.String()
}

// kernelSliceArgument renders a slice argument cut to n for a kernel, reinterpreting it
// when the kernel's lane type differs from the function's.
//
// Takes name (string) which is the slice expression.
// Takes from (string) which is the function's element type.
// Takes to (string) which is the kernel's element type.
// Takes cut (string) which is the slice expression suffix, such as "[:n]".
//
// Returns string which is the argument.
func kernelSliceArgument(name string, from string, to string, cut string) string {
	if from == to {
		return name + cut
	}
	return "reinterpret[" + to + "](" + name + cut + ")"
}

// kernelScalarArgument renders the scalar argument of a kernel.
//
// Takes spec (kernel.Spec) which is the kernel.
// Takes expression (string) which is the scalar expression.
//
// Returns string which converts integers to uint64 and passes floats unchanged.
func kernelScalarArgument(spec kernel.Spec, expression string) string {
	if spec.ScalarGoType() == "uint64" {
		return "uint64(" + expression + ")"
	}
	return expression
}

// elementTypeOf returns the element type of a slice parameter.
//
// Takes each (function) which owns the parameter.
// Takes name (string) which is the parameter name.
//
// Returns string such as "int32".
func elementTypeOf(each function, name string) string {
	for _, parameterDoc := range each.parameters {
		if parameterDoc.name == name {
			return strings.TrimPrefix(parameterDoc.goType, "[]")
		}
	}
	return ""
}

// kernelElementType returns the element type the kernel declares for a slice parameter.
//
// Takes each (function) which owns the parameter.
// Takes name (string) which is the parameter name.
//
// Returns string such as "int32".
func kernelElementType(each function, name string) string {
	if name == "dst" {
		return each.spec.DestinationLane().GoType()
	}
	return each.spec.Lane.GoType()
}

// renderImplementation renders the implementation of a function for one architecture.
//
// Takes each (function) which is the function.
// Takes variants ([]archKernel) which are the available variants, best first. An empty
// slice selects the pure-Go body.
//
// Returns string which is the implementation function.
func renderImplementation(each function, variants []archKernel) string {
	var builder strings.Builder
	name := each.implementation()
	builder.WriteString("func " + name + "(" + parameterList(each.parameters) + ")")
	if each.result != "" {
		builder.WriteString(" " + each.result)
	}
	builder.WriteString(" {\n")
	switch each.family {
	case familyReduce:
		builder.WriteString(renderReduceBody(each, variants))
	case familyRamp:
		builder.WriteString(renderRampBody(each, variants))
	default:
		builder.WriteString(renderElementwiseBody(each, variants))
	}
	builder.WriteString("}\n")
	return builder.String()
}

// renderElementwiseBody renders the body of an element-wise or scalar-shift function.
//
// Takes each (function) which is the function.
// Takes variants ([]archKernel) which are best first, or empty.
//
// Returns string which is the body.
func renderElementwiseBody(each function, variants []archKernel) string {
	var builder strings.Builder
	referenceCall := func(cut string) string {
		arguments := make([]string, 0, len(each.parameters))
		for _, parameterDoc := range each.parameters {
			if parameterDoc.goType[0] == '[' {
				arguments = append(arguments, parameterDoc.name+cut)
				continue
			}
			arguments = append(arguments, parameterDoc.name)
		}
		return "\t" + each.reference + "(" + strings.Join(arguments, ", ") + ")\n"
	}
	if len(variants) == 0 {
		return referenceCall("")
	}
	if each.family == familyShiftScalar {
		width := strconv.Itoa(each.lane.Bits())
		if each.op == kernel.OpShr && !each.lane.IsUnsigned() {
			builder.WriteString("\tk = min(k, " + width + "-1)\n")
		} else {
			builder.WriteString("\tif k >= " + width + " {\n\t\trefFill(dst, 0)\n\t\treturn\n\t}\n")
		}
	}
	builder.WriteString(declareCount(variants))
	builder.WriteString(dispatch(variants, func(variant archKernel) string {
		arguments := make([]string, 0, len(each.parameters))
		for _, parameterDoc := range each.parameters {
			if parameterDoc.goType[0] == '[' {
				arguments = append(arguments, kernelSliceArgument(parameterDoc.name, elementTypeOf(each, parameterDoc.name),
					kernelElementType(each, parameterDoc.name), "[:n]"))
				continue
			}
			arguments = append(arguments, kernelScalarArgument(each.spec, parameterDoc.name))
		}
		return "\t\tn " + assignCount(variants) + " len(" + each.slices[0] + ") &^ " + strconv.Itoa(variant.unit-1) + "\n" +
			"\t\tif n > 0 {\n\t\t\t" + variant.symbol + "(" + strings.Join(arguments, ", ") + ")\n\t\t}\n"
	}))
	builder.WriteString(referenceCall("[n:]"))
	return builder.String()
}

// declareCount declares the processed count n before a dispatch, unless the single
// unguarded variant declares it itself.
//
// Takes variants ([]archKernel) which are best first.
//
// Returns string which is the declaration or "".
func declareCount(variants []archKernel) string {
	if len(variants) == 1 && variantGuard(variants[0]) == "" {
		return ""
	}
	return "\tn := 0\n"
}

// assignCount returns the operator that sets n inside a dispatch case.
//
// Takes variants ([]archKernel) which are best first.
//
// Returns string which is ":=" when declareCount declared nothing and "=" otherwise.
func assignCount(variants []archKernel) string {
	if declareCount(variants) == "" {
		return ":="
	}
	return "="
}

// identity returns the starting accumulator of an order-free reduction.
//
// Takes op (kernel.Op) which is the reduction.
// Takes goType (string) which is the element type.
//
// Returns string which is the Go expression.
func identity(op kernel.Op, goType string) string {
	switch op {
	case kernel.OpMul:
		return goType + "(1)"
	case kernel.OpAnd:
		return "^" + goType + "(0)"
	default:
		return goType + "(0)"
	}
}

// renderReduceBody renders the body of a reduction.
//
// Takes each (function) which is the function.
// Takes variants ([]archKernel) which are best first, or empty.
//
// Returns string which is the body.
func renderReduceBody(each function, variants []archKernel) string {
	if each.spec.OrderedPartials() {
		return renderPartialsReduceBody(each)
	}
	var builder strings.Builder
	goType := each.lane.GoType()
	ordered := each.op == kernel.OpMin || each.op == kernel.OpMax
	if ordered {
		builder.WriteString("\tif len(a) == 0 {\n\t\treturn 0, false\n\t}\n\tacc := a[0]\n")
	} else {
		builder.WriteString("\tacc := " + identity(each.op, goType) + "\n")
	}
	if len(variants) > 0 {
		builder.WriteString(dispatch(variants, func(variant archKernel) string {
			unit := strconv.Itoa(variant.unit)
			kernelType := each.spec.Lane.GoType()
			return "\t\tif n := len(a) &^ " + strconv.Itoa(variant.unit-1) + "; n > " + unit + " {\n" +
				"\t\t\tvar lanes [" + unit + "]" + goType + "\n" +
				"\t\t\tcopy(lanes[:], a[:" + unit + "])\n" +
				"\t\t\t" + variant.symbol + "(" + kernelSliceArgument("lanes", goType, kernelType, "[:]") + ", " +
				kernelSliceArgument("a", goType, kernelType, "["+unit+":n]") + ")\n" +
				"\t\t\tacc = " + each.reference + "(acc, lanes[:])\n" +
				"\t\t\ta = a[n:]\n\t\t}\n"
		}))
	}
	if ordered {
		builder.WriteString("\treturn " + each.reference + "(acc, a), true\n")
	} else {
		builder.WriteString("\treturn " + each.reference + "(acc, a)\n")
	}
	return builder.String()
}

// renderPartialsReduceBody renders a float sum or product with a fixed accumulation
// order.
//
// Takes each (function) which is a float Sum or Product.
//
// Returns string which is the body.
func renderPartialsReduceBody(each function) string {
	goType := each.lane.GoType()
	partials := kernel.ReductionBytes / each.lane.Bytes()
	unit := strconv.Itoa(partials)
	return "\tacc := " + identity(each.op, goType) + "\n" +
		"\tif n := len(a) &^ " + strconv.Itoa(partials-1) + "; n > " + unit + " {\n" +
		"\t\tvar partials [" + unit + "]" + goType + "\n" +
		"\t\tcopy(partials[:], a[:" + unit + "])\n" +
		"\t\t" + partialsHelper(each.spec) + "(partials[:], a[" + unit + ":n])\n" +
		"\t\tacc = " + each.reference + "(acc, partials[:])\n" +
		"\t\ta = a[n:]\n\t}\n" +
		"\treturn " + each.reference + "(acc, a)\n"
}

// partialsHelper returns the name of the helper that folds whole runs into partial
// results for a float sum or product kernel.
//
// Takes spec (kernel.Spec) which is a float Reduce kernel of OpAdd or OpMul.
//
// Returns string such as "addPartialsF32".
func partialsHelper(spec kernel.Spec) string {
	return spec.Op.Name() + "Partials" + spec.Lane.Suffix()
}

// renderPartialsHelpers renders the helpers that fold whole runs of a float slice into
// partial results, using a kernel where one exists and the reference loop otherwise.
//
// Takes index (kernelIndex) which holds the architecture's kernels, or is empty for the
// pure-Go file.
//
// Returns string which holds every helper.
func renderPartialsHelpers(index kernelIndex) string {
	var builder strings.Builder
	for _, lane := range kernel.FloatLanes {
		for _, op := range []kernel.Op{kernel.OpAdd, kernel.OpMul} {
			spec := kernel.Spec{Shape: kernel.Reduce, Op: op, Lane: lane, From: lane, Stride: 0}
			name := partialsHelper(spec)
			partials := strconv.Itoa(kernel.ReductionBytes / lane.Bytes())
			builder.WriteString("\n" + wrapComment(name+" folds element i of a into partials[i%"+partials+"]."))
			builder.WriteString("//\n" + wrapComment("len(partials) is "+partials+" and len(a) is a multiple of it."))
			builder.WriteString("func " + name + "(partials, a []" + lane.GoType() + ") {\n")
			variants := index[spec.Name()]
			if len(variants) == 0 {
				builder.WriteString("\trefPartial" + op.Title() + "(partials, a)\n}\n")
				continue
			}
			builder.WriteString(dispatch(variants, func(variant archKernel) string {
				return "\t\t" + variant.symbol + "(partials, a)\n"
			}))
			builder.WriteString("}\n")
		}
	}
	return builder.String()
}

// renderRampBody renders the body of a ramp.
//
// Takes each (function) which is the function.
// Takes variants ([]archKernel) which are best first, or empty.
//
// Returns string which is the body.
func renderRampBody(each function, variants []archKernel) string {
	if len(variants) == 0 {
		return "\trefRamp(dst, start, step)\n"
	}
	goType := each.lane.GoType()
	var builder strings.Builder
	builder.WriteString("\tn := 0\n")
	builder.WriteString(dispatch(variants, func(variant archKernel) string {
		unit := strconv.Itoa(variant.unit)
		return "\t\tif m := len(dst) &^ " + strconv.Itoa(variant.unit-1) + "; m > " + unit + " {\n" +
			"\t\t\tn = m\n" +
			"\t\t\trefRamp(dst[:" + unit + "], start, step)\n" +
			"\t\t\t" + variant.symbol + "(dst[:n], uint64(" + goType + "(" + unit + ")*step))\n\t\t}\n"
	}))
	builder.WriteString("\trefRamp(dst[n:], start+" + goType + "(n)*step, step)\n")
	return builder.String()
}
