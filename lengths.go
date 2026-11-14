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
	"fmt"
)

// requireEqualLengths panics with ErrLengthMismatch when two slice lengths differ.
//
// Takes function (string) which names the caller for the panic message.
// Takes first (int) which is the first slice length.
// Takes second (int) which is the second slice length.
func requireEqualLengths(function string, first, second int) {
	if first != second {
		panicLengthMismatch(function, first, second)
	}
}

// panicLengthMismatch raises the length-mismatch panic.
//
// Takes function (string) which names the caller for the panic message.
// Takes first (int) which is the first slice length.
// Takes second (int) which is the second slice length.
func panicLengthMismatch(function string, first, second int) {
	panic(fmt.Errorf("%w: %s got lengths %d and %d", ErrLengthMismatch, function, first, second))
}
