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
	"strconv"
	"strings"

	"piko.sh/vectormaths/asm/kernel"
)

const (
	// randomArguments closes a call to a random slice generator.
	randomArguments = "](r, n)"
)

// testInput returns the expression that creates a random value for a parameter.
//
// Takes each (function) which owns the parameter.
// Takes parameterDoc (parameter) which is the parameter.
//
// Returns string which is a Go expression using r and n.
func testInput(each function, parameterDoc parameter) string {
	goType := strings.TrimPrefix(parameterDoc.goType, "[]")
	switch {
	case parameterDoc.name == "counts":
		return "randomCounts[" + goType + randomArguments
	case parameterDoc.goType[0] == '[':
		return "randomLanes[" + goType + randomArguments
	case parameterDoc.goType == "uint":
		return "randomShift(r, " + strconv.Itoa(each.lane.Bits()) + ")"
	case each.family == familyGoOnly && parameterDoc.name == "k":
		return "randomNonZero[" + goType + "](r)"
	default:
		return "randomScalar[" + goType + "](r)"
	}
}

// renderTestCase renders one parity case.
//
// Takes each (function) which is the function under test.
//
// Returns string which is the case literal.
func renderTestCase(each function) string {
	var builder strings.Builder
	builder.WriteString("\t{name: \"" + each.name + "\", run: func(r *rand.Rand, n int) (any, any) {\n")
	var arguments []string
	for _, parameterDoc := range each.parameters {
		if parameterDoc.name == "dst" {
			arguments = append(arguments, "dst")
			continue
		}
		builder.WriteString("\t\t" + parameterDoc.name + " := " + testInput(each, parameterDoc) + "\n")
		arguments = append(arguments, parameterDoc.name)
	}
	if each.family == familyReduce {
		builder.WriteString(renderReduceCase(each))
		return builder.String()
	}
	destinationType := each.parameters[0].goType
	builder.WriteString("\t\tgot, want := make(" + destinationType + ", n), make(" + destinationType + ", n)\n")
	call := func(name string, destination string) string {
		return name + "(" + destination + strings.TrimPrefix(strings.Join(arguments, ", "), "dst") + ")"
	}
	if each.result != "" {
		builder.WriteString("\t\tgotResult := " + call(each.name, "got") + "\n")
		builder.WriteString("\t\twantResult := " + call(each.reference, "want") + "\n")
		builder.WriteString("\t\treturn []any{got, gotResult}, []any{want, wantResult}\n\t}},\n")
		return builder.String()
	}
	builder.WriteString("\t\t" + call(each.name, "got") + "\n")
	builder.WriteString("\t\t" + call(each.reference, "want") + "\n")
	if len(each.parameters) > 1 && each.parameters[1].goType == destinationType && each.parameters[1].goType[0] == '[' {
		first := each.parameters[1].name
		builder.WriteString("\t\tinPlace := slices.Clone(" + first + ")\n")
		inPlaceArguments := strings.Replace(strings.Join(arguments, ", "), "dst, "+first, "inPlace, inPlace", 1)
		builder.WriteString("\t\t" + each.name + "(" + inPlaceArguments + ")\n")
		builder.WriteString("\t\treturn []any{got, inPlace}, []any{want, want}\n\t}},\n")
		return builder.String()
	}
	builder.WriteString("\t\treturn got, want\n\t}},\n")
	return builder.String()
}

// renderReduceCase renders the tail of a reduction parity case.
//
// Takes each (function) which is the reduction.
//
// Returns string which compares the function with the reference fold.
func renderReduceCase(each function) string {
	goType := each.lane.GoType()
	if each.op == kernel.OpMin || each.op == kernel.OpMax {
		return "\t\tgotValue, gotOK := " + each.name + "(a)\n" +
			"\t\tif n == 0 {\n\t\t\treturn []any{gotValue, gotOK}, []any{" + goType + "(0), false}\n\t\t}\n" +
			"\t\treturn []any{gotValue, gotOK}, []any{" + each.reference + "(a[0], a), true}\n\t}},\n"
	}
	if each.spec.OrderedPartials() {
		return "\t\treturn " + each.name + "(a), refPartialsReduce(a, " + identity(each.op, goType) + ", " +
			strconv.Itoa(kernel.ReductionBytes/each.lane.Bytes()) + ", refPartial" + each.op.Title() + "[" + goType + "], " +
			each.reference + "[" + goType + "])\n\t}},\n"
	}
	return "\t\treturn " + each.name + "(a), " + each.reference + "(" + identity(each.op, goType) + ", a)\n\t}},\n"
}

// renderTests renders the parity test file body after the package clause.
//
// Takes list ([]function) which are the public functions.
//
// Returns string which is the test file body.
func renderTests(list []function) string {
	var builder strings.Builder
	builder.WriteString("import (\n\t\"math/rand/v2\"\n\t\"slices\"\n)\n\n")
	builder.WriteString("var laneParityCases = []laneParityCase{\n")
	for index := range list {
		builder.WriteString(renderTestCase(list[index]))
	}
	builder.WriteString("}\n")
	return builder.String()
}
