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

// Command asmgen generates the Plan 9 assembly (.s) files for the vectormaths SIMD
// kernels. It drives the piko.sh/asmgen framework with the vectormaths architecture
// adapters and file groups.
//
// Usage:
//
//	go run ./cmd/asmgen            # write the .s files to the repository root
//	go run ./cmd/asmgen -validate  # verify the committed .s files are up to date
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"piko.sh/asmgen"

	vmasm "piko.sh/vectormaths/asm"
	vmamd64 "piko.sh/vectormaths/asm/asmgen_arch_amd64"
	vmarm64 "piko.sh/vectormaths/asm/asmgen_arch_arm64"
)

const (
	// moduleMarker is the go.mod module line identifying this repository's root.
	moduleMarker = "module piko.sh/vectormaths"

	// generatedFileHeader is the copyright, licence, and banner block appended below the
	// generated-code marker at the top of every generated .s file.
	generatedFileHeader = `// Copyright 2026 PolitePixels Limited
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
// strip others of their rights and dignity.`
)

// main parses flags and runs either assembly generation or validation.
func main() {
	validate := flag.Bool("validate", false, "compare generated output against existing files instead of writing")
	flag.Parse()

	if err := chdirToRepoRoot(); err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(1)
	}

	run := runGeneration
	if *validate {
		run = runValidation
	}
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(1)
	}
}

// headerOptions returns the asmgen options that reproduce this project's generated-file
// header. Generation and validation must use the same options so validation compares
// against byte-identical output.
//
// Returns []asmgen.Option carrying the tool name and file header.
func headerOptions() []asmgen.Option {
	return []asmgen.Option{
		asmgen.WithGeneratedByTool("cmd/asmgen"),
		asmgen.WithFileHeader(generatedFileHeader),
	}
}

// architectures returns the vectormaths architecture adapters that emit the SIMD kernels.
//
// Returns []vmasm.VectormathsArchitecturePort for amd64 and arm64.
func architectures() []vmasm.VectormathsArchitecturePort {
	return []vmasm.VectormathsArchitecturePort{
		vmamd64.New(),
		vmarm64.New(),
	}
}

// runGeneration writes the vectormaths Plan 9 assembly files to disk.
//
// Returns error when file generation or writing fails.
func runGeneration() error {
	writer := asmgen.NewDiskWriter()
	if err := asmgen.GenerateFiles(writer, architectures(), vmasm.FileGroups(), nil, nil, headerOptions()...); err != nil {
		return fmt.Errorf("generating vectormaths files: %w", err)
	}
	fmt.Println("generated all vectormaths assembly files")
	return nil
}

// runValidation regenerates the assembly files in memory and compares them against the
// committed files on disk, reporting any mismatches.
//
// Returns error when validation fails or mismatches are found.
func runValidation() error {
	mismatches, err := asmgen.GenerateAndValidate(architectures(), vmasm.FileGroups(), nil, nil, headerOptions()...)
	if err != nil {
		return fmt.Errorf("validating vectormaths files: %w", err)
	}
	if len(mismatches) == 0 {
		fmt.Println("all generated files match existing files")
		return nil
	}
	for _, m := range mismatches {
		fmt.Fprintf(os.Stderr, "mismatch in %s at line %d:\n  expected: %q\n  actual:   %q\n",
			m.File, m.Line, m.Expected, m.Actual)
	}
	return fmt.Errorf("%d file(s) have mismatches", len(mismatches))
}

// chdirToRepoRoot walks up from the current directory to the repository root (the
// directory whose go.mod declares this module) and chdirs there, so the generators'
// repo-root-relative output paths resolve correctly regardless of the invocation cwd.
//
// Returns error when no module go.mod is found before the filesystem root.
func chdirToRepoRoot() error {
	cwd, err := os.Getwd()
	if err != nil {
		return fmt.Errorf("getwd: %w", err)
	}
	dir := cwd
	for {
		if isModuleRoot(dir) {
			if dir == cwd {
				return nil
			}
			return os.Chdir(dir)
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return fmt.Errorf("cmd/asmgen: %s go.mod not found above %q", moduleMarker, cwd)
		}
		dir = parent
	}
}

// isModuleRoot reports whether dir contains this module's go.mod.
//
// Takes dir (string) which is the candidate directory.
//
// Returns bool which is true when dir/go.mod declares this module.
func isModuleRoot(dir string) bool {
	data, err := os.ReadFile(filepath.Join(dir, "go.mod")) //nolint:gosec // G304: trusted repo-root walk, not user input
	if err != nil {
		return false
	}
	firstLine, _, _ := strings.Cut(string(data), "\n")
	return strings.TrimSpace(firstLine) == moduleMarker
}
