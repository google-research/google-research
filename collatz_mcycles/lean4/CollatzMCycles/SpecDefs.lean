/-
Copyright 2026 The Google Research Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-/

import Mathlib

/-!
# Sorry-free definitions from Moritz Firsching's `formal-conjectures` specification

`collatzStep`, `collatzShortcut` and `IsMCycle`, verbatim from `CollatzMCycles/Spec.lean`.
The unproved statements (the Collatz conjecture, Bařina's `2^71` check, the period bound and the
`m`-cycle targets) stay in `Spec.lean`, which the Palomar proof chain does not import.
-/

def collatzStep (n : ℕ) : ℕ :=
  if Even n then n / 2 else 3 * n + 1

def collatzShortcut (n : ℕ) : ℕ :=
  if Even n then n / 2 else (3 * n + 1) / 2

def IsMCycle (m n : ℕ) : Prop :=
  0 < n ∧ ∃ p > 0, collatzShortcut^[p] n = n ∧
    ((List.range p).map (collatzShortcut^[·] n)).Nodup ∧
    ((Finset.range p).filter fun i =>
      collatzShortcut^[i + 1] n < collatzShortcut^[i] n ∧
      collatzShortcut^[i + 1] n < collatzShortcut^[i + 2] n).card = m
