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

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	testGoMod = "module piko.sh/vectormaths\n\ngo 1.27.0\n"
)

func repositoryRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", ".."))
	require.NoError(t, err)
	return root
}

func writeModule(t *testing.T, directory string, content string) {
	t.Helper()
	require.NoError(t, os.WriteFile(filepath.Join(directory, goModFile), []byte(content), 0o600))
}

func TestModulePath(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name     string
		content  string
		expected string
		found    bool
	}{
		{name: "plain directive", content: "module piko.sh/vectormaths\n", expected: "piko.sh/vectormaths", found: true},
		{name: "comments and blanks first", content: "// header\n\n  module piko.sh/vectormaths // trailing\n", expected: "piko.sh/vectormaths", found: true},
		{name: "quoted path", content: "module \"piko.sh/vectormaths\"\n", expected: "piko.sh/vectormaths", found: true},
		{name: "tab separator", content: "module\tpiko.sh/other\n", expected: "piko.sh/other", found: true},
		{name: "other directive first", content: "go 1.27.0\nmodule piko.sh/vectormaths\n", expected: "", found: false},
		{name: "module prefix of a longer word", content: "modules piko.sh/vectormaths\n", expected: "", found: false},
		{name: "directive without path", content: "module\n", expected: "", found: false},
		{name: "empty file", content: "", expected: "", found: false},
	}
	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			t.Parallel()
			path, found := modulePath([]byte(testCase.content))
			assert.Equal(t, testCase.found, found)
			assert.Equal(t, testCase.expected, path)
		})
	}
}

func TestFindModuleRoot(t *testing.T) {
	t.Parallel()

	t.Run("walks up to the module root", func(t *testing.T) {
		t.Parallel()
		root := t.TempDir()
		writeModule(t, root, testGoMod)
		nested := filepath.Join(root, "a", "b")
		require.NoError(t, os.MkdirAll(nested, 0o750))
		found, err := findModuleRoot(nested)
		require.NoError(t, err)
		assert.Equal(t, root, found)
	})

	t.Run("skips a go.mod for another module", func(t *testing.T) {
		t.Parallel()
		root := t.TempDir()
		writeModule(t, root, testGoMod)
		inner := filepath.Join(root, "inner")
		require.NoError(t, os.MkdirAll(inner, 0o750))
		writeModule(t, inner, "module example.com/other\n")
		found, err := findModuleRoot(inner)
		require.NoError(t, err)
		assert.Equal(t, root, found)
	})

	t.Run("reports a missing root", func(t *testing.T) {
		t.Parallel()
		_, err := findModuleRoot(t.TempDir())
		require.ErrorIs(t, err, errModuleRootNotFound)
	})

	t.Run("reports an unreadable go.mod", func(t *testing.T) {
		t.Parallel()
		root := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(root, goModFile), 0o750))
		_, err := findModuleRoot(root)
		require.Error(t, err)
		assert.NotErrorIs(t, err, errModuleRootNotFound)
	})
}

func TestRunValidatesTheCommittedFiles(t *testing.T) {
	t.Chdir(repositoryRoot(t))

	var stdout, stderr bytes.Buffer
	assert.Equal(t, exitSuccess, run(t.Context(), []string{"-validate"}, &stdout, &stderr), stderr.String())
	assert.Contains(t, stdout.String(), "all generated files match existing files")
}

func TestRunGeneratesTheCommittedFiles(t *testing.T) {
	committedRoot := repositoryRoot(t)
	root := t.TempDir()
	writeModule(t, root, testGoMod)
	t.Chdir(root)

	var stdout, stderr bytes.Buffer
	require.Equal(t, exitSuccess, run(t.Context(), nil, &stdout, &stderr), stderr.String())

	generated, err := filepath.Glob(filepath.Join(root, "*.s"))
	require.NoError(t, err)
	require.NotEmpty(t, generated)
	for _, path := range generated {
		name := filepath.Base(path)
		want, err := os.ReadFile(filepath.Join(committedRoot, name))
		require.NoError(t, err, name)
		got, err := os.ReadFile(path)
		require.NoError(t, err, name)
		assert.Equal(t, string(want), string(got), name)
		info, err := os.Stat(path)
		require.NoError(t, err)
		assert.Equal(t, os.FileMode(0o644), info.Mode().Perm(), name)
	}
}

func TestRunReportsFailures(t *testing.T) {
	t.Run("missing files fail validation", func(t *testing.T) {
		root := t.TempDir()
		writeModule(t, root, testGoMod)
		t.Chdir(root)
		var stdout, stderr bytes.Buffer
		assert.Equal(t, exitFailure, run(t.Context(), []string{"-validate"}, &stdout, &stderr))
		assert.Contains(t, stderr.String(), "mismatch in")
		assert.Contains(t, stderr.String(), errMismatches.Error())
	})

	t.Run("no module root", func(t *testing.T) {
		t.Chdir(t.TempDir())
		var stdout, stderr bytes.Buffer
		assert.Equal(t, exitFailure, run(t.Context(), nil, &stdout, &stderr))
		assert.Contains(t, stderr.String(), errModuleRootNotFound.Error())
	})

	t.Run("unknown flag", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		assert.Equal(t, exitUsage, run(t.Context(), []string{"-unknown"}, &stdout, &stderr))
	})
}

func TestOrphanedGeneratedFiles(t *testing.T) {
	writeFiles := func(t *testing.T) string {
		t.Helper()
		root := t.TempDir()
		writeModule(t, root, testGoMod)
		require.NoError(t, os.WriteFile(filepath.Join(root, "asm_stale_amd64.s"), append(slices.Clone(generatedMarker), "\n\nTEXT x\n"...), 0o600))
		require.NoError(t, os.WriteFile(filepath.Join(root, "notes.go"), []byte("package notes\n"), 0o600))
		require.NoError(t, os.WriteFile(filepath.Join(root, "empty.txt"), nil, 0o600))
		return root
	}

	t.Run("validation reports them", func(t *testing.T) {
		root := writeFiles(t)
		t.Chdir(root)
		var stdout, stderr bytes.Buffer
		assert.Equal(t, exitFailure, run(t.Context(), []string{"-validate"}, &stdout, &stderr))
		assert.Contains(t, stderr.String(), "orphaned generated file asm_stale_amd64.s")
		assert.Contains(t, stderr.String(), errOrphans.Error())
		assert.NotContains(t, stderr.String(), "orphaned generated file notes.go")
	})

	t.Run("generation removes them and keeps other files", func(t *testing.T) {
		root := writeFiles(t)
		t.Chdir(root)
		var stdout, stderr bytes.Buffer
		require.Equal(t, exitSuccess, run(t.Context(), nil, &stdout, &stderr), stderr.String())
		assert.Contains(t, stdout.String(), "removed orphaned generated file asm_stale_amd64.s")
		assert.NoFileExists(t, filepath.Join(root, "asm_stale_amd64.s"))
		assert.FileExists(t, filepath.Join(root, "notes.go"))
		assert.FileExists(t, filepath.Join(root, "empty.txt"))

		stdout.Reset()
		stderr.Reset()
		assert.Equal(t, exitSuccess, run(t.Context(), []string{"-validate"}, &stdout, &stderr), stderr.String())
	})

	t.Run("an unreadable entry is reported", func(t *testing.T) {
		root := t.TempDir()
		writeModule(t, root, testGoMod)
		require.NoError(t, os.WriteFile(filepath.Join(root, "locked.s"), []byte("x"), 0o000))
		directory, err := os.OpenRoot(root)
		require.NoError(t, err)
		t.Cleanup(func() { require.NoError(t, directory.Close()) })
		if os.Geteuid() == 0 {
			t.Skip("root can read any file")
		}
		_, err = findOrphans(t.Context(), directory)
		require.Error(t, err)
	})
}
