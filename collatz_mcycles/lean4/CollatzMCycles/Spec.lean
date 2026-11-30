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

import CollatzMCycles.SpecDefs

theorem collatz_conjecture (n : ℕ) (hn : n > 0) : ∃ m, collatzStep^[m] n = 1 := by
  sorry

/-- Every positive integer n ≤ 2^71 eventually reaches 1 under iteration of `collatzStep` [Ba25]. -/
theorem collatz_conjecture_of_le_two_pow_71 (n : ℕ) (hn₀ : 0 < n) (hn : n ≤ 2 ^ 71) :
    ∃ m, collatzStep^[m] n = 1 := by
  sorry

theorem le_period_collatzShortcut (n p : ℕ) (hn : 2 < n) (hp : 0 < p)
    (h : collatzShortcut^[p] n = n) : 217976794617 ≤ p := by
  sorry

theorem isMCycle_one_one : IsMCycle 1 1 := ⟨by decide, 2, by decide⟩
theorem isMCycle_one_two : IsMCycle 1 2 := ⟨by decide, 2, by decide⟩

theorem not_isMCycle_of_le_91 (m n : ℕ) (hm : m ≤ 91) (hn : 2 < n) : ¬ IsMCycle m n := by sorry
theorem not_isMCycle_92 (n : ℕ) : ¬ IsMCycle 92 n := by sorry
theorem not_isMCycle_of_le_95 (m n : ℕ) (hm : m ≤ 95) (hn : 2 < n) : ¬ IsMCycle m n := by sorry
theorem not_isMCycle_of_le_98 (m n : ℕ) (hm : m ≤ 98) (hn : 2 < n) : ¬ IsMCycle m n := by sorry
