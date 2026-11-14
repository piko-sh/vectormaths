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
// kernels.
//
// It writes the .s files to the repository root, found by walking up from the working
// directory to the go.mod that declares piko.sh/vectormaths. The -validate flag compares
// the generated output with the committed files instead of writing.
package main

import (
	"bufio"
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"piko.sh/asmgen"

	vmasm "piko.sh/vectormaths/asm"
	vmamd64 "piko.sh/vectormaths/asm/asmgen_arch_amd64"
	vmarm64 "piko.sh/vectormaths/asm/asmgen_arch_arm64"
	vmwasm "piko.sh/vectormaths/asm/asmgen_arch_wasm"
)

const (
	// modulePathName is the module path whose go.mod marks this repository's root.
	modulePathName = "piko.sh/vectormaths"

	// goModFile is the name of the module definition file.
	goModFile = "go.mod"

	// exitSuccess is the process exit code when generation or validation succeeds.
	exitSuccess = 0

	// exitFailure is the process exit code when generation or validation fails.
	exitFailure = 1

	// exitUsage is the process exit code for invalid command-line arguments.
	exitUsage = 2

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

var (
	// errModuleRootNotFound is returned when no ancestor directory holds this module's
	// go.mod.
	errModuleRootNotFound = errors.New("cmd/asmgen: module root not found")

	// errMismatches is returned when validation finds generated files that differ from the
	// committed ones.
	errMismatches = errors.New("cmd/asmgen: generated files differ from committed files")
)

// main runs the generator with the process arguments and exits with its status.
func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

// run parses arguments, locates the repository root and generates or validates the
// assembly files.
//
// Takes arguments ([]string) which are the command-line arguments after the program name.
// Takes stdout (io.Writer) which receives progress messages.
// Takes stderr (io.Writer) which receives errors and mismatch reports.
//
// Returns int which is the process exit code.
func run(arguments []string, stdout io.Writer, stderr io.Writer) int {
	flags := flag.NewFlagSet("asmgen", flag.ContinueOnError)
	flags.SetOutput(stderr)
	validate := flags.Bool("validate", false, "compare generated output against existing files instead of writing")
	if err := flags.Parse(arguments); err != nil {
		return exitUsage
	}

	workingDirectory, err := os.Getwd()
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "cmd/asmgen: reading working directory: %v\n", err)
		return exitFailure
	}
	root, err := findModuleRoot(workingDirectory)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "%v\n", err)
		return exitFailure
	}
	if err := runInRoot(root, *validate, stdout, stderr); err != nil {
		_, _ = fmt.Fprintf(stderr, "%v\n", err)
		return exitFailure
	}
	return exitSuccess
}

// runInRoot opens the repository root and generates or validates the assembly files in
// it, closing the root afterwards.
//
// Takes root (string) which is the repository root directory.
// Takes validate (bool) which selects validation instead of generation.
// Takes stdout (io.Writer) which receives progress messages.
// Takes stderr (io.Writer) which receives mismatch reports.
//
// Returns error when the root cannot be opened or closed, or the operation fails.
func runInRoot(root string, validate bool, stdout io.Writer, stderr io.Writer) (err error) {
	fileSystem, err := asmgen.NewDiskFileSystem(root)
	if err != nil {
		return fmt.Errorf("cmd/asmgen: %w", err)
	}
	defer func() {
		if closeErr := fileSystem.Close(); closeErr != nil {
			err = errors.Join(err, fmt.Errorf("cmd/asmgen: %w", closeErr))
		}
	}()
	if validate {
		return runValidation(fileSystem, stdout, stderr)
	}
	return runGeneration(fileSystem, stdout)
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
// Returns []vmasm.VectormathsArchitecturePort for amd64, arm64 and wasm.
func architectures() []vmasm.VectormathsArchitecturePort {
	return []vmasm.VectormathsArchitecturePort{
		vmamd64.New(),
		vmarm64.New(),
		vmwasm.New(),
	}
}

// runGeneration writes the vectormaths Plan 9 assembly files.
//
// Takes writer (asmgen.FileSystemWriterPort) which writes the generated files.
// Takes stdout (io.Writer) which receives the completion message.
//
// Returns error when file generation or writing fails.
func runGeneration(writer asmgen.FileSystemWriterPort, stdout io.Writer) error {
	if err := asmgen.GenerateFiles(writer, architectures(), vmasm.FileGroups(), nil, nil, headerOptions()...); err != nil {
		return fmt.Errorf("generating vectormaths files: %w", err)
	}
	_, _ = fmt.Fprintln(stdout, "generated all vectormaths assembly files")
	return nil
}

// runValidation regenerates the assembly files in memory and compares them against the
// committed files, reporting any mismatches.
//
// Takes reader (asmgen.FileSystemReaderPort) which reads the committed files.
// Takes stdout (io.Writer) which receives the success message.
// Takes stderr (io.Writer) which receives each mismatch.
//
// Returns error when validation fails or mismatches are found.
func runValidation(reader asmgen.FileSystemReaderPort, stdout io.Writer, stderr io.Writer) error {
	mismatches, err := asmgen.GenerateAndValidate(reader, architectures(), vmasm.FileGroups(), nil, nil, headerOptions()...)
	if err != nil {
		return fmt.Errorf("validating vectormaths files: %w", err)
	}
	if len(mismatches) == 0 {
		_, _ = fmt.Fprintln(stdout, "all generated files match existing files")
		return nil
	}
	for _, mismatch := range mismatches {
		_, _ = fmt.Fprintf(stderr, "mismatch in %s at line %d:\n  on disk:   %q\n  generated: %q\n",
			mismatch.File, mismatch.Line, mismatch.OnDisk, mismatch.Generated)
	}
	return fmt.Errorf("%w: %d file(s)", errMismatches, len(mismatches))
}

// findModuleRoot walks up from start to the directory whose go.mod declares this module.
//
// Takes start (string) which is the directory to begin from.
//
// Returns string which is the repository root.
// Returns error which wraps errModuleRootNotFound when no ancestor holds the module's
// go.mod, or the error from a go.mod that exists but cannot be read.
func findModuleRoot(start string) (string, error) {
	directory, err := filepath.Abs(start)
	if err != nil {
		return "", fmt.Errorf("cmd/asmgen: resolving %q: %w", start, err)
	}
	for {
		found, err := declaresModule(directory)
		if err != nil {
			return "", err
		}
		if found {
			return directory, nil
		}
		parent := filepath.Dir(directory)
		if parent == directory {
			return "", fmt.Errorf("%w: no %s declaring %s above %q", errModuleRootNotFound, goModFile, modulePathName, start)
		}
		directory = parent
	}
}

// declaresModule reports whether directory holds a go.mod declaring this module.
//
// Takes directory (string) which is the candidate directory.
//
// Returns bool which is true when the directory's go.mod declares this module.
// Returns error when the directory or its go.mod exists but cannot be read.
func declaresModule(directory string) (found bool, err error) {
	root, err := os.OpenRoot(directory)
	if err != nil {
		return false, fmt.Errorf("cmd/asmgen: opening %q: %w", directory, err)
	}
	defer func() {
		if closeErr := root.Close(); closeErr != nil {
			err = errors.Join(err, fmt.Errorf("cmd/asmgen: closing %q: %w", directory, closeErr))
		}
	}()
	data, err := root.ReadFile(goModFile)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("cmd/asmgen: reading %s in %q: %w", goModFile, directory, err)
	}
	declared, ok := modulePath(data)
	return ok && declared == modulePathName, nil
}

// modulePath returns the module path declared by go.mod content, skipping blank lines and
// comments before the module directive.
//
// Takes data ([]byte) which is the go.mod content.
//
// Returns string which is the declared module path.
// Returns bool which is false when no module directive is found.
func modulePath(data []byte) (string, bool) {
	scanner := bufio.NewScanner(bytes.NewReader(data))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "//") {
			continue
		}
		rest, ok := strings.CutPrefix(line, "module")
		if !ok || rest == "" || (rest[0] != ' ' && rest[0] != '\t') {
			return "", false
		}
		path, _, _ := strings.Cut(strings.TrimSpace(rest), "//")
		path = strings.TrimSpace(path)
		if unquoted, err := strconv.Unquote(path); err == nil {
			path = unquoted
		}
		return path, path != ""
	}
	if err := scanner.Err(); err != nil {
		return "", false
	}
	return "", false
}
