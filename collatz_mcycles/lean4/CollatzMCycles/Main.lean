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

import CollatzMCycles.Spec
import CollatzMCycles.Orbit
import CollatzMCycles.Blocks
import CollatzMCycles.Raney
import CollatzMCycles.CycleProduct
import CollatzMCycles.Telescopic
import CollatzMCycles.Witnesses
import CollatzMCycles.WitnessData
import CollatzMCycles.Cascade.Run92
import CollatzMCycles.Cascade.Run93_94
import CollatzMCycles.Cascade.Run95
import CollatzMCycles.Cascade.Run96
import CollatzMCycles.Cascade.Run97
import CollatzMCycles.Cascade.Run98
import CollatzMCycles.Cascade.Run99_100
import CollatzMCycles.Diophantine.Terminal
import CollatzMCycles.Le91

/-!
# Main theorems (owned by `bootstrap`)

`CollatzMCycles.not_isMCycle_of_le_91`: no non-trivial `m`-cycle for `m ≤ 91`, from Moritz's
`IsMCycle`, using only `Spec.collatz_conjecture_of_le_two_pow_71` (Bařina) as external input and
the Diophantine terminal lemma `Diophantine.terminal` (owned by `dioph`).

Proof chain: Orbit (`2^71 < nmin`) → Blocks (`MCycleData`) → Raney rotation (Lemma 3.2) →
CycleProduct (Lemma 3.1) + Telescopic (Lemma 3.4) → Witnesses/WitnessData (Lemmas 3.5–3.7:
kernel-checked bootstrap `K ≥ 1 → … → K ≥ Ktop`) → Lemma 3.7 Part 1 input (`∑ 1/nmin_j ≤
100·2^(1−K/2^68)`) → `Diophantine.terminal` → `False`.

Until `Diophantine.terminal` lands, the core theorem `not_isMCycle_of_le_91_of_terminal` takes the
terminal statement as an explicit hypothesis `Terminal`; `not_isMCycle_of_le_91` is its one-line
instantiation.
-/

namespace CollatzMCycles

open Finset
open LogBounds (δ)

/--
**Main theorem (Moritz's `not_isMCycle_of_le_91`).** There is no non-trivial Collatz `m`-cycle
with `m ≤ 91` (through any `n > 2`). External inputs: `Spec.collatz_conjecture_of_le_two_pow_71`
(Bařina) and `Diophantine.terminal`.
-/
theorem not_isMCycle_of_le_91 (m n : ℕ) (hm : m ≤ 91) (hn : 2 < n) : ¬ IsMCycle m n :=
  not_isMCycle_of_le_91_of_barina collatz_conjecture_of_le_two_pow_71 m n hm hn

/-! ### Milestone 3: `not_isMCycle_92` (`m = 92`) -/

/-- Any `m`-cycle with `2 < m` has `2 < n` (since `n = 1, 2` lie on the 2-element cycle `{1, 2}`). -/
theorem two_lt_of_two_lt_m {m n : ℕ} (h : IsMCycle m n) (hm : 2 < m) : 2 < n := by
  by_contra hle
  obtain ⟨hn0, p, hp, hper, hnodup, hcard⟩ := h
  have hmp : m ≤ p := by
    rw [← hcard]
    exact (Finset.card_filter_le _ _).trans (by simp)
  have hp2 : 2 < p := lt_of_lt_of_le hm hmp
  rcases (by omega : n = 1 ∨ n = 2) with rfl | rfl
  · have := iterate_injOn_of_nodup hnodup (by omega : 0 < p) hp2
      (by decide : collatzShortcut^[0] 1 = collatzShortcut^[2] 1)
    omega
  · have := iterate_injOn_of_nodup hnodup (by omega : 0 < p) hp2
      (by decide : collatzShortcut^[0] 2 = collatzShortcut^[2] 2)
    omega

/--
**Generic cascade-boosted core contradiction (`m ≥ 92`).** Given a Raney-rotated `MCycleData m`,
pre-cascade chain `1 → K0`, cascade lemma certifying `extB j ≤ D.nmin j + 1` for `j < r` from the
12 suffix targets `j = r, …, r + 11` at `K ≥ K0`, cascade-boosted step `K0 → Q1`, post-cascade
chain `Q1 → Ktop`, and `Terminal`, derives `False`.
-/
theorem mcycle_cascade_false_of_terminal (hT : Terminal) {m : ℕ} [NeZero m]
    (hm : 1 ≤ m) (hm100 : m ≤ 100) (r : ℕ) (hr : r + 12 ≤ m)
    (certs_pre : List StepCert) (hpre : chainToOK m WitnessData.K0 1 certs_pre = true)
    (cert_k0 : StepCert) (hk0 : cert_k0.checkPrefix m WitnessData.K0 r = true)
    (hkNext : WitnessData.Q1 ≤ cert_k0.record.kNext)
    (certs_post : List StepCert) (hpost : chainToOK m Ktop WitnessData.Q1 certs_post = true)
    (extB : ℕ → ℕ)
    (hext_ge : ∀ j < r, witM (cert_k0.wits.getD j (0, 0)).1 (cert_k0.wits.getD j (0, 0)).2 ≤ extB j)
    (targets : Array ℕ)
    (htargets_eq : ∀ d < 12, targets.getD d 0 =
      witM (cert_k0.wits.getD (d + r) (0, 0)).1 (cert_k0.wits.getD (d + r) (0, 0)).2)
    (htargets_ok : ∀ d < 12,
      witOK (m - (d + r)) WitnessData.K0 m (cert_k0.wits.getD (d + r) (0, 0)) = true)
    (D : MCycleData m)
    (hraney : ∀ t : ℕ, 1 ≤ t → t ≤ m →
      t * D.K ≤ m * ∑ u ∈ range t, D.k (Fin.ofNat m (m - t + u)))
    (hcascade : (∀ d (hd : d < 12), targets.getD d 0 ≤ D.nmin ⟨d + r, by omega⟩ + 1) →
      ∀ j (hj : j < m), j < r → extB j ≤ D.nmin ⟨j, hj⟩ + 1) : False := by
  obtain ⟨g0, g1⟩ := D.cycle_product
  obtain ⟨h0, h1⟩ := D.cycle_product_delta
  have h0' : 0 < ((D.K + D.L : ℕ) : ℝ) - D.K * δ := by push_cast; exact h0
  have h1' : ((D.K + D.L : ℕ) : ℝ) - D.K * δ < (∑ j, 1 / (D.nmin j : ℝ)) / Real.log 2 := by
    push_cast; exact h1
  have hK1 : 1 ≤ D.K := by
    have : D.k ⟨0, hm⟩ ≤ D.K :=
      single_le_sum (f := D.k) (fun _ _ => Nat.zero_le _) (mem_univ _)
    have := D.k_pos ⟨0, hm⟩
    omega
  let S : Fin m → ℕ := fun j => ∑ u ∈ range (m - j), D.k (j + Fin.ofNat m u)
  have hS : ∀ j : Fin m, (m - j) * D.K ≤ m * S j := by
    intro j
    have h := hraney (m - j) (by omega) (by omega)
    have hj : m - (m - j) = j := by omega
    simp only [hj, ← Telescopic.ofNat_add_ofNat, ofNat_val] at h
    exact h
  have htel : ∀ j : Fin m,
      (δ - 1) * S j / (δ ^ (m - j) - 1) ≤ Real.logb 2 ((D.nmin j : ℝ) + 1) := by
    intro j
    have h := D.closed_form (t := m - j) (by omega) j
    simp only [S]
    push_cast
    exact h
  have hK0 : WitnessData.K0 ≤ D.K :=
    chainTo_bound hm 1 WitnessData.K0 certs_pre hpre
      D.K D.L hK1 hK1 D.nmin S D.nmin_gt hS htel h0' h1'
  have hcert : ∀ d (hd : d < 12), targets.getD d 0 ≤ D.nmin ⟨d + r, by omega⟩ + 1 := by
    intro d hd
    rw [htargets_eq d hd]
    let j : Fin m := ⟨d + r, by omega⟩
    exact witness_lower_bound m (m - (d + r)) WitnessData.K0 D.K (S j) (D.nmin j)
      hm (by omega) (D.nmin_gt j) hK0 (hS j) (htel j) _ (htargets_ok d hd)
  have hext_nmin : ∀ j (hj : j < m), j < r → extB j ≤ D.nmin ⟨j, hj⟩ + 1 := hcascade hcert
  have hQ1 : WitnessData.Q1 ≤ D.K :=
    le_trans hkNext (step_with_prefix_bound hm WitnessData.K0 r cert_k0 hk0
      extB hext_ge D.K D.L hK0 hK1 D.nmin S hext_nmin D.nmin_gt hS htel h0' h1')
  have hKtop : Ktop ≤ D.K :=
    chainTo_bound hm WitnessData.Q1 Ktop certs_post hpost
      D.K D.L hQ1 hK1 D.nmin S D.nmin_gt hS htel h0' h1'
  have hfull : ∀ j, (δ - 1) * D.K / (δ ^ m - 1) ≤ Real.logb 2 ((D.nmin j : ℝ) + 1) := by
    intro j
    have h := D.closed_form (t := m) hm j
    have hrot : (∑ u ∈ range m, (D.k (j + Fin.ofNat m u) : ℝ)) = D.K := by
      exact_mod_cast sum_range_rotate D.k j
    rwa [hrot] at h
  have hsum := terminal_sum_bound hm hm100 D.K hKtop D.nmin D.nmin_pos hfull
  exact hT D.K D.L hKtop g0 (lt_of_lt_of_le g1 hsum)

/-! #### `m = 92` (`not_isMCycle_92`) -/

set_option maxRecDepth 100000 in
theorem targets92_sf_2_eq : ∀ d < 12,
    Cascade.targets92_sf_2.getD d 0 =
      witM (WitnessData.cert_92_k0.wits.getD (d + 2) (0, 0)).1
           (WitnessData.cert_92_k0.wits.getD (d + 2) (0, 0)).2 := by decide +kernel

/-- Cascade-certified prefix targets `extB92 j` for `j = 0, 1` (`m = 92`). -/
def extB92 (j : ℕ) : ℕ := if j = 0 then 5030 * 2 ^ 61 + 1 else 2 ^ 117 + 1

set_option maxRecDepth 100000 in
theorem extB92_ge : ∀ j < 2,
    witM (WitnessData.cert_92_k0.wits.getD j (0, 0)).1
         (WitnessData.cert_92_k0.wits.getD j (0, 0)).2 ≤ extB92 j := by decide +kernel

/-- `not_isMCycle_92`, conditional on the terminal Diophantine statement. -/
theorem not_isMCycle_92_of_terminal (hT : Terminal) (n : ℕ) : ¬ IsMCycle 92 n := by
  intro h
  have hn : 2 < n := two_lt_of_two_lt_m h (by decide)
  obtain ⟨D⟩ := IsMCycle.nonempty_mCycleData collatz_conjecture_of_le_two_pow_71 h hn
  obtain ⟨D', -, -, -, hraney⟩ := D.exists_raney
  refine mcycle_cascade_false_of_terminal hT (by decide) (by decide) 2 (by decide)
    WitnessData.certs_92_pre WitnessData.certs_92_pre_ok
    WitnessData.cert_92_k0 WitnessData.cert_92_k0_ok (by decide)
    WitnessData.certs_92_post WitnessData.certs_92_post_ok
    extB92 extB92_ge Cascade.targets92_sf_2 targets92_sf_2_eq WitnessData.cert_92_k0_target_ok
    D' hraney (fun hcert j hj hj2 => ?_)
  obtain ⟨h0, h1⟩ := Cascade.m92_sf_cascade D' hcert
  rcases (by omega : j = 0 ∨ j = 1) with rfl | rfl
  · change 5030 * 2 ^ 61 + 1 ≤ D'.nmin 0 + 1; omega
  · change 2 ^ 117 + 1 ≤ D'.nmin 1 + 1; omega

/--
**Main theorem (Moritz's `not_isMCycle_92`).** There is no Collatz `92`-cycle.
External inputs: `Spec.collatz_conjecture_of_le_two_pow_71` (Bařina, via `Orbit`),
`Diophantine.terminal`, and the two certified `m = 92` windows (`Cascade.Run92`).
-/
theorem not_isMCycle_92 (n : ℕ) : ¬ IsMCycle 92 n :=
  not_isMCycle_92_of_terminal terminal_holds n

/-! #### `m = 93` and `m = 94` (`not_isMCycle_93`, `not_isMCycle_94`, `not_isMCycle_of_le_94`) -/

set_option maxRecDepth 100000 in
theorem targets93_sf_3_eq : ∀ d < 12,
    Cascade.targets93_sf_3.getD d 0 =
      witM (WitnessData.cert_93_k0.wits.getD (d + 3) (0, 0)).1
           (WitnessData.cert_93_k0.wits.getD (d + 3) (0, 0)).2 := by decide +kernel

/-- Cascade-certified prefix targets `extB93 j` for `j = 0, 1, 2` (`m = 93`). -/
def extB93 (j : ℕ) : ℕ :=
  if j = 0 then 5030 * 2 ^ 61 + 1 else if j = 1 then 2 ^ 79 + 1 else 2 ^ 117 + 1

set_option maxRecDepth 100000 in
theorem extB93_ge : ∀ j < 3,
    witM (WitnessData.cert_93_k0.wits.getD j (0, 0)).1
         (WitnessData.cert_93_k0.wits.getD j (0, 0)).2 ≤ extB93 j := by decide +kernel

theorem not_isMCycle_93_of_terminal (hT : Terminal) (n : ℕ) : ¬ IsMCycle 93 n := by
  intro h
  have hn : 2 < n := two_lt_of_two_lt_m h (by decide)
  obtain ⟨D⟩ := IsMCycle.nonempty_mCycleData collatz_conjecture_of_le_two_pow_71 h hn
  obtain ⟨D', -, -, -, hraney⟩ := D.exists_raney
  refine mcycle_cascade_false_of_terminal hT (by decide) (by decide) 3 (by decide)
    WitnessData.certs_93_pre WitnessData.certs_93_pre_ok
    WitnessData.cert_93_k0 WitnessData.cert_93_k0_ok (by decide)
    WitnessData.certs_93_post WitnessData.certs_93_post_ok
    extB93 extB93_ge Cascade.targets93_sf_3 targets93_sf_3_eq WitnessData.cert_93_k0_target_ok
    D' hraney (fun hcert j hj hj3 => ?_)
  obtain ⟨h0, h1, h2⟩ := Cascade.m93_sf_cascade D' hcert
  rcases (by omega : j = 0 ∨ j = 1 ∨ j = 2) with rfl | rfl | rfl
  · change 5030 * 2 ^ 61 + 1 ≤ D'.nmin 0 + 1; omega
  · change 2 ^ 79 + 1 ≤ D'.nmin 1 + 1; omega
  · change 2 ^ 117 + 1 ≤ D'.nmin 2 + 1; omega

theorem not_isMCycle_93 (n : ℕ) : ¬ IsMCycle 93 n :=
  not_isMCycle_93_of_terminal terminal_holds n

set_option maxRecDepth 100000 in
theorem targets94_sf_4_eq : ∀ d < 12,
    Cascade.targets94_sf_4.getD d 0 =
      witM (WitnessData.cert_94_k0.wits.getD (d + 4) (0, 0)).1
           (WitnessData.cert_94_k0.wits.getD (d + 4) (0, 0)).2 := by decide +kernel

/-- Cascade-certified prefix targets `extB94 j` for `j = 0, 1, 2, 3` (`m = 94`). -/
def extB94 (j : ℕ) : ℕ :=
  if j = 0 then 5030 * 2 ^ 61 + 1
  else if j = 1 then 2 ^ 79 + 1
  else if j = 2 then 2 ^ 87 + 1
  else 2 ^ 117 + 1

set_option maxRecDepth 100000 in
theorem extB94_ge : ∀ j < 4,
    witM (WitnessData.cert_94_k0.wits.getD j (0, 0)).1
         (WitnessData.cert_94_k0.wits.getD j (0, 0)).2 ≤ extB94 j := by decide +kernel

theorem not_isMCycle_94_of_terminal (hT : Terminal) (n : ℕ) : ¬ IsMCycle 94 n := by
  intro h
  have hn : 2 < n := two_lt_of_two_lt_m h (by decide)
  obtain ⟨D⟩ := IsMCycle.nonempty_mCycleData collatz_conjecture_of_le_two_pow_71 h hn
  obtain ⟨D', -, -, -, hraney⟩ := D.exists_raney
  refine mcycle_cascade_false_of_terminal hT (by decide) (by decide) 4 (by decide)
    WitnessData.certs_94_pre WitnessData.certs_94_pre_ok
    WitnessData.cert_94_k0 WitnessData.cert_94_k0_ok (by decide)
    WitnessData.certs_94_post WitnessData.certs_94_post_ok
    extB94 extB94_ge Cascade.targets94_sf_4 targets94_sf_4_eq WitnessData.cert_94_k0_target_ok
    D' hraney (fun hcert j hj hj4 => ?_)
  obtain ⟨h0, h1, h2, h3⟩ := Cascade.m94_sf_cascade D' hcert
  rcases (by omega : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3) with rfl | rfl | rfl | rfl
  · change 5030 * 2 ^ 61 + 1 ≤ D'.nmin 0 + 1; omega
  · change 2 ^ 79 + 1 ≤ D'.nmin 1 + 1; omega
  · change 2 ^ 87 + 1 ≤ D'.nmin 2 + 1; omega
  · change 2 ^ 117 + 1 ≤ D'.nmin 3 + 1; omega

theorem not_isMCycle_94 (n : ℕ) : ¬ IsMCycle 94 n :=
  not_isMCycle_94_of_terminal terminal_holds n

/-- No non-trivial Collatz `m`-cycle for `m ≤ 94`. -/
theorem not_isMCycle_of_le_94 (m n : ℕ) (hm : m ≤ 94) (hn : 2 < n) : ¬ IsMCycle m n := by
  rcases (by omega : m ≤ 91 ∨ m = 92 ∨ m = 93 ∨ m = 94) with h91 | rfl | rfl | rfl
  · exact not_isMCycle_of_le_91 m n h91 hn
  · exact not_isMCycle_92 n
  · exact not_isMCycle_93 n
  · exact not_isMCycle_94 n

/-! #### `m = 95` (`not_isMCycle_95`, `not_isMCycle_of_le_95`) -/

set_option maxRecDepth 100000 in
theorem targets95_sf_5_eq : ∀ d < 12,
    Cascade.targets95_sf_5.getD d 0 =
      witM (WitnessData.cert_95_k0.wits.getD (d + 5) (0, 0)).1
           (WitnessData.cert_95_k0.wits.getD (d + 5) (0, 0)).2 := by decide +kernel

/-- Cascade-certified prefix targets `extB95 j` for `j = 0, 1, 2, 3, 4` (`m = 95`). -/
def extB95 (j : ℕ) : ℕ :=
  if j = 0 then 5040 * 2 ^ 61 + 1
  else if j = 1 then 204800 * 2 ^ 61 + 1
  else if j = 2 then 2 ^ 85 + 1
  else if j = 3 then 2 ^ 93 + 1
  else 2 ^ 117 + 1

set_option maxRecDepth 100000 in
theorem extB95_ge : ∀ j < 5,
    witM (WitnessData.cert_95_k0.wits.getD j (0, 0)).1
         (WitnessData.cert_95_k0.wits.getD j (0, 0)).2 ≤ extB95 j := by decide +kernel

theorem not_isMCycle_95_of_terminal (hT : Terminal) (n : ℕ) : ¬ IsMCycle 95 n := by
  intro h
  have hn : 2 < n := two_lt_of_two_lt_m h (by decide)
  obtain ⟨D⟩ := IsMCycle.nonempty_mCycleData collatz_conjecture_of_le_two_pow_71 h hn
  obtain ⟨D', -, -, -, hraney⟩ := D.exists_raney
  refine mcycle_cascade_false_of_terminal hT (by decide) (by decide) 5 (by decide)
    WitnessData.certs_95_pre WitnessData.certs_95_pre_ok
    WitnessData.cert_95_k0 WitnessData.cert_95_k0_ok (by decide)
    WitnessData.certs_95_post WitnessData.certs_95_post_ok
    extB95 extB95_ge Cascade.targets95_sf_5 targets95_sf_5_eq WitnessData.cert_95_k0_target_ok
    D' hraney (fun hcert j hj hj5 => ?_)
  obtain ⟨h0, h1, h2, h3, h4⟩ := Cascade.m95_sf_cascade D' hcert
  rcases (by omega : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4) with rfl | rfl | rfl | rfl | rfl
  · change 5040 * 2 ^ 61 + 1 ≤ D'.nmin 0 + 1; omega
  · change 204800 * 2 ^ 61 + 1 ≤ D'.nmin 1 + 1; omega
  · change 2 ^ 85 + 1 ≤ D'.nmin 2 + 1; omega
  · change 2 ^ 93 + 1 ≤ D'.nmin 3 + 1; omega
  · change 2 ^ 117 + 1 ≤ D'.nmin 4 + 1; omega

theorem not_isMCycle_95 (n : ℕ) : ¬ IsMCycle 95 n :=
  not_isMCycle_95_of_terminal terminal_holds n

/--
**Milestone 5 (`CollatzMCycles.not_isMCycle_of_le_95`).** There is no non-trivial Collatz `m`-cycle
with `m ≤ 95` (through any `n > 2`).
-/
theorem not_isMCycle_of_le_95 (m n : ℕ) (hm : m ≤ 95) (hn : 2 < n) : ¬ IsMCycle m n := by
  rcases (by omega : m ≤ 94 ∨ m = 95) with h94 | rfl
  · exact not_isMCycle_of_le_94 m n h94 hn
  · exact not_isMCycle_95 n

/-! ### Milestone 5 Phase 2 (`m = 96, 97, 98`): 2-stage cascade helper and prefix bounds -/

/--
**Generic two-stage cascade-boosted core contradiction (`m = 97, 98`).** Given a Raney-rotated
`MCycleData m`, pre-cascade chain `1 → Kprev`, first cascade lemma certifying
`extB_kp j ≤ D.nmin j + 1` for `j < r_kp` from the 12 suffix targets `j = r_kp, …, r_kp + 11` at
`K ≥ Kprev`, cascade-boosted step `Kprev → K0`, second cascade lemma certifying
`extB_k0 j ≤ D.nmin j + 1` for `j < r_k0` from the 12 suffix targets `j = r_k0, …, r_k0 + 11` at
`K ≥ K0`, cascade-boosted step `K0 → Q1`, post-cascade chain `Q1 → Ktop`, and `Terminal`, derives
`False`.
-/
theorem mcycle_two_cascade_false_of_terminal (hT : Terminal) {m : ℕ} [NeZero m]
    (hm : 1 ≤ m) (hm100 : m ≤ 100)
    (r_kp : ℕ) (hr_kp : r_kp + 12 ≤ m)
    (r_k0 : ℕ) (hr_k0 : r_k0 + 12 ≤ m)
    (certs_pre : List StepCert) (hpre : chainToOK m WitnessData.Kprev 1 certs_pre = true)
    (cert_kp : StepCert) (hkp : cert_kp.checkPrefix m WitnessData.Kprev r_kp = true)
    (hkNext_kp : WitnessData.K0 ≤ cert_kp.record.kNext)
    (extB_kp : ℕ → ℕ)
    (hext_kp_ge : ∀ j < r_kp,
      witM (cert_kp.wits.getD j (0, 0)).1 (cert_kp.wits.getD j (0, 0)).2 ≤ extB_kp j)
    (targets_kp : Array ℕ)
    (htargets_kp_eq : ∀ d < 12, targets_kp.getD d 0 =
      witM (cert_kp.wits.getD (d + r_kp) (0, 0)).1 (cert_kp.wits.getD (d + r_kp) (0, 0)).2)
    (htargets_kp_ok : ∀ d < 12,
      witOK (m - (d + r_kp)) WitnessData.Kprev m (cert_kp.wits.getD (d + r_kp) (0, 0)) = true)
    (cert_k0 : StepCert) (hk0 : cert_k0.checkPrefix m WitnessData.K0 r_k0 = true)
    (hkNext_k0 : WitnessData.Q1 ≤ cert_k0.record.kNext)
    (extB_k0 : ℕ → ℕ)
    (hext_k0_ge : ∀ j < r_k0,
      witM (cert_k0.wits.getD j (0, 0)).1 (cert_k0.wits.getD j (0, 0)).2 ≤ extB_k0 j)
    (targets_k0 : Array ℕ)
    (htargets_k0_eq : ∀ d < 12, targets_k0.getD d 0 =
      witM (cert_k0.wits.getD (d + r_k0) (0, 0)).1 (cert_k0.wits.getD (d + r_k0) (0, 0)).2)
    (htargets_k0_ok : ∀ d < 12,
      witOK (m - (d + r_k0)) WitnessData.K0 m (cert_k0.wits.getD (d + r_k0) (0, 0)) = true)
    (certs_post : List StepCert) (hpost : chainToOK m Ktop WitnessData.Q1 certs_post = true)
    (D : MCycleData m)
    (hraney : ∀ t : ℕ, 1 ≤ t → t ≤ m →
      t * D.K ≤ m * ∑ u ∈ range t, D.k (Fin.ofNat m (m - t + u)))
    (hcascade_kp : (∀ d (hd : d < 12), targets_kp.getD d 0 ≤ D.nmin ⟨d + r_kp, by omega⟩ + 1) →
      ∀ j (hj : j < m), j < r_kp → extB_kp j ≤ D.nmin ⟨j, hj⟩ + 1)
    (hcascade_k0 : (∀ d (hd : d < 12), targets_k0.getD d 0 ≤ D.nmin ⟨d + r_k0, by omega⟩ + 1) →
      ∀ j (hj : j < m), j < r_k0 → extB_k0 j ≤ D.nmin ⟨j, hj⟩ + 1) : False := by
  obtain ⟨g0, g1⟩ := D.cycle_product
  obtain ⟨h0, h1⟩ := D.cycle_product_delta
  have h0' : 0 < ((D.K + D.L : ℕ) : ℝ) - D.K * δ := by push_cast; exact h0
  have h1' : ((D.K + D.L : ℕ) : ℝ) - D.K * δ < (∑ j, 1 / (D.nmin j : ℝ)) / Real.log 2 := by
    push_cast; exact h1
  have hK1 : 1 ≤ D.K := by
    have : D.k ⟨0, hm⟩ ≤ D.K :=
      single_le_sum (f := D.k) (fun _ _ => Nat.zero_le _) (mem_univ _)
    have := D.k_pos ⟨0, hm⟩
    omega
  let S : Fin m → ℕ := fun j => ∑ u ∈ range (m - j), D.k (j + Fin.ofNat m u)
  have hS : ∀ j : Fin m, (m - j) * D.K ≤ m * S j := by
    intro j
    have h := hraney (m - j) (by omega) (by omega)
    have hj : m - (m - j) = j := by omega
    simp only [hj, ← Telescopic.ofNat_add_ofNat, ofNat_val] at h
    exact h
  have htel : ∀ j : Fin m,
      (δ - 1) * S j / (δ ^ (m - j) - 1) ≤ Real.logb 2 ((D.nmin j : ℝ) + 1) := by
    intro j
    have h := D.closed_form (t := m - j) (by omega) j
    simp only [S]
    push_cast
    exact h
  have hKprev : WitnessData.Kprev ≤ D.K :=
    chainTo_bound hm 1 WitnessData.Kprev certs_pre hpre
      D.K D.L hK1 hK1 D.nmin S D.nmin_gt hS htel h0' h1'
  have hcert_kp : ∀ d (hd : d < 12), targets_kp.getD d 0 ≤ D.nmin ⟨d + r_kp, by omega⟩ + 1 := by
    intro d hd
    rw [htargets_kp_eq d hd]
    let j : Fin m := ⟨d + r_kp, by omega⟩
    exact witness_lower_bound m (m - (d + r_kp)) WitnessData.Kprev D.K (S j) (D.nmin j)
      hm (by omega) (D.nmin_gt j) hKprev (hS j) (htel j) _ (htargets_kp_ok d hd)
  have hext_kp_nmin : ∀ j (hj : j < m), j < r_kp → extB_kp j ≤ D.nmin ⟨j, hj⟩ + 1 :=
    hcascade_kp hcert_kp
  have hK0 : WitnessData.K0 ≤ D.K :=
    le_trans hkNext_kp (step_with_prefix_bound hm WitnessData.Kprev r_kp cert_kp hkp
      extB_kp hext_kp_ge D.K D.L hKprev hK1 D.nmin S hext_kp_nmin D.nmin_gt hS htel h0' h1')
  have hcert_k0 : ∀ d (hd : d < 12), targets_k0.getD d 0 ≤ D.nmin ⟨d + r_k0, by omega⟩ + 1 := by
    intro d hd
    rw [htargets_k0_eq d hd]
    let j : Fin m := ⟨d + r_k0, by omega⟩
    exact witness_lower_bound m (m - (d + r_k0)) WitnessData.K0 D.K (S j) (D.nmin j)
      hm (by omega) (D.nmin_gt j) hK0 (hS j) (htel j) _ (htargets_k0_ok d hd)
  have hext_k0_nmin : ∀ j (hj : j < m), j < r_k0 → extB_k0 j ≤ D.nmin ⟨j, hj⟩ + 1 :=
    hcascade_k0 hcert_k0
  have hQ1 : WitnessData.Q1 ≤ D.K :=
    le_trans hkNext_k0 (step_with_prefix_bound hm WitnessData.K0 r_k0 cert_k0 hk0
      extB_k0 hext_k0_ge D.K D.L hK0 hK1 D.nmin S hext_k0_nmin D.nmin_gt hS htel h0' h1')
  have hKtop : Ktop ≤ D.K :=
    chainTo_bound hm WitnessData.Q1 Ktop certs_post hpost
      D.K D.L hQ1 hK1 D.nmin S D.nmin_gt hS htel h0' h1'
  have hfull : ∀ j, (δ - 1) * D.K / (δ ^ m - 1) ≤ Real.logb 2 ((D.nmin j : ℝ) + 1) := by
    intro j
    have h := D.closed_form (t := m) hm j
    have hrot : (∑ u ∈ range m, (D.k (j + Fin.ofNat m u) : ℝ)) = D.K := by
      exact_mod_cast sum_range_rotate D.k j
    rwa [hrot] at h
  have hsum := terminal_sum_bound hm hm100 D.K hKtop D.nmin D.nmin_pos hfull
  exact hT D.K D.L hKtop g0 (lt_of_lt_of_le g1 hsum)

/-- Cascade-certified prefix targets `extB96 j` for `j = 0..5` (`m = 96`). -/
def extB96 (j : ℕ) : ℕ :=
  if j = 0 then 5040 * 2 ^ 61 + 1
  else if j = 1 then 204800 * 2 ^ 61 + 1
  else if j = 2 then 2 ^ 84 + 1
  else if j = 3 then 2 ^ 90 + 1
  else if j = 4 then 2 ^ 97 + 1
  else 2 ^ 117 + 1

set_option maxRecDepth 100000 in
theorem extB96_ge : ∀ j < 6,
    witM (WitnessData.cert_96_k0.wits.getD j (0, 0)).1
         (WitnessData.cert_96_k0.wits.getD j (0, 0)).2 ≤ extB96 j := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets96_sf_6_eq : ∀ d < 12,
    Cascade.targets96_sf_6.getD d 0 =
      witM (WitnessData.cert_96_k0.wits.getD (d + 6) (0, 0)).1
           (WitnessData.cert_96_k0.wits.getD (d + 6) (0, 0)).2 := by decide +kernel

theorem not_isMCycle_96_of_terminal (hT : Terminal) (n : ℕ) : ¬ IsMCycle 96 n := by
  intro h
  have hn : 2 < n := two_lt_of_two_lt_m h (by decide)
  obtain ⟨D⟩ := IsMCycle.nonempty_mCycleData collatz_conjecture_of_le_two_pow_71 h hn
  obtain ⟨D', -, -, -, hraney⟩ := D.exists_raney
  refine mcycle_cascade_false_of_terminal hT (by decide) (by decide) 6 (by decide)
    WitnessData.certs_96_pre WitnessData.certs_96_pre_ok
    WitnessData.cert_96_k0 WitnessData.cert_96_k0_ok (by decide)
    WitnessData.certs_96_post WitnessData.certs_96_post_ok
    extB96 extB96_ge Cascade.targets96_sf_6 targets96_sf_6_eq WitnessData.cert_96_k0_target_ok
    D' hraney (fun hcert j hj hj6 => ?_)
  obtain ⟨h0, h1, h2, h3, h4, h5⟩ := Cascade.m96_sf_cascade D' hcert
  rcases (by omega : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5) with
    rfl | rfl | rfl | rfl | rfl | rfl
  · change 5040 * 2 ^ 61 + 1 ≤ D'.nmin 0 + 1; omega
  · change 204800 * 2 ^ 61 + 1 ≤ D'.nmin 1 + 1; omega
  · change 2 ^ 84 + 1 ≤ D'.nmin 2 + 1; omega
  · change 2 ^ 90 + 1 ≤ D'.nmin 3 + 1; omega
  · change 2 ^ 97 + 1 ≤ D'.nmin 4 + 1; omega
  · change 2 ^ 117 + 1 ≤ D'.nmin 5 + 1; omega

theorem not_isMCycle_96 (n : ℕ) : ¬ IsMCycle 96 n :=
  not_isMCycle_96_of_terminal terminal_holds n

/-- Cascade-certified prefix targets `extB97_kprev j` for `j = 0..8` (`m = 97` at `Kprev`). -/
def extB97_kprev (j : ℕ) : ℕ :=
  if j < 8 then 2 ^ 71 + 2 else 2 ^ 86 + 1

set_option maxRecDepth 100000 in
theorem extB97_kprev_ge : ∀ j < 9,
    witM (WitnessData.cert_97_kprev.wits.getD j (0, 0)).1
         (WitnessData.cert_97_kprev.wits.getD j (0, 0)).2 ≤ extB97_kprev j := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets97_kp_9_eq : ∀ d < 12,
    Cascade.targets97_kp_9.getD d 0 =
      witM (WitnessData.cert_97_kprev.wits.getD (d + 9) (0, 0)).1
           (WitnessData.cert_97_kprev.wits.getD (d + 9) (0, 0)).2 := by decide +kernel

/-- Cascade-certified prefix targets `extB97 j` for `j = 0..6` (`m = 97` at `K0`). -/
def extB97 (j : ℕ) : ℕ :=
  if j = 0 then 5040 * 2 ^ 61 + 1
  else if j = 1 then 204800 * 2 ^ 61 + 1
  else if j = 2 then 2 ^ 83 + 1
  else if j = 3 then 2 ^ 88 + 1
  else if j = 4 then 2 ^ 94 + 1
  else if j = 5 then 2 ^ 101 + 1
  else 2 ^ 117 + 1

set_option maxRecDepth 100000 in
theorem extB97_ge : ∀ j < 7,
    witM (WitnessData.cert_97_k0.wits.getD j (0, 0)).1
         (WitnessData.cert_97_k0.wits.getD j (0, 0)).2 ≤ extB97 j := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets97_sf_7_eq : ∀ d < 12,
    Cascade.targets97_sf_7.getD d 0 =
      witM (WitnessData.cert_97_k0.wits.getD (d + 7) (0, 0)).1
           (WitnessData.cert_97_k0.wits.getD (d + 7) (0, 0)).2 := by decide +kernel

theorem not_isMCycle_97_of_terminal (hT : Terminal) (n : ℕ) : ¬ IsMCycle 97 n := by
  intro h
  have hn : 2 < n := two_lt_of_two_lt_m h (by decide)
  obtain ⟨D⟩ := IsMCycle.nonempty_mCycleData collatz_conjecture_of_le_two_pow_71 h hn
  obtain ⟨D', -, -, -, hraney⟩ := D.exists_raney
  refine mcycle_two_cascade_false_of_terminal hT (by decide) (by decide)
    9 (by decide) 7 (by decide)
    WitnessData.certs_97_pre WitnessData.certs_97_pre_ok
    WitnessData.cert_97_kprev WitnessData.cert_97_kprev_ok (by decide)
    extB97_kprev extB97_kprev_ge
    Cascade.targets97_kp_9 targets97_kp_9_eq WitnessData.cert_97_kprev_target_ok
    WitnessData.cert_97_k0 WitnessData.cert_97_k0_ok (by decide)
    extB97 extB97_ge
    Cascade.targets97_sf_7 targets97_sf_7_eq WitnessData.cert_97_k0_target_ok
    WitnessData.certs_97_post WitnessData.certs_97_post_ok
    D' hraney
    (fun hcert_kp j hj hj9 => by
      by_cases hlt : j < 8
      · simp only [extB97_kprev, hlt, ↓reduceIte]
        have := D'.nmin_gt ⟨j, hj⟩
        omega
      · have hj8 : j = 8 := by omega
        subst hj8
        have h8 := Cascade.m97_kp_cascade D' hcert_kp
        change 2 ^ 86 + 1 ≤ D'.nmin 8 + 1
        omega)
    (fun hcert_k0 j hj hj7 => by
      obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := Cascade.m97_sf_cascade D' hcert_k0
      rcases (by omega : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6) with
        rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · change 5040 * 2 ^ 61 + 1 ≤ D'.nmin 0 + 1; omega
      · change 204800 * 2 ^ 61 + 1 ≤ D'.nmin 1 + 1; omega
      · change 2 ^ 83 + 1 ≤ D'.nmin 2 + 1; omega
      · change 2 ^ 88 + 1 ≤ D'.nmin 3 + 1; omega
      · change 2 ^ 94 + 1 ≤ D'.nmin 4 + 1; omega
      · change 2 ^ 101 + 1 ≤ D'.nmin 5 + 1; omega
      · change 2 ^ 117 + 1 ≤ D'.nmin 6 + 1; omega)

theorem not_isMCycle_97 (n : ℕ) : ¬ IsMCycle 97 n :=
  not_isMCycle_97_of_terminal terminal_holds n

/-- Cascade-certified prefix targets `extB98_kprev j` for `j = 0..9` (`m = 98` at `Kprev`). -/
def extB98_kprev (j : ℕ) : ℕ :=
  if j < 8 then 2 ^ 71 + 2
  else if j = 8 then 2 ^ 80 + 1
  else 2 ^ 87 + 1

set_option maxRecDepth 100000 in
theorem extB98_kprev_ge : ∀ j < 10,
    witM (WitnessData.cert_98_kprev.wits.getD j (0, 0)).1
         (WitnessData.cert_98_kprev.wits.getD j (0, 0)).2 ≤ extB98_kprev j := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets98_kp_10_eq : ∀ d < 12,
    Cascade.targets98_kp_10.getD d 0 =
      witM (WitnessData.cert_98_kprev.wits.getD (d + 10) (0, 0)).1
           (WitnessData.cert_98_kprev.wits.getD (d + 10) (0, 0)).2 := by decide +kernel

/-- Cascade-certified prefix targets `extB98 j` for `j = 0..7` (`m = 98` at `K0`). -/
def extB98 (j : ℕ) : ℕ :=
  if j = 0 then 5040 * 2 ^ 61 + 1
  else if j = 1 then 184320 * 2 ^ 61 + 1
  else if j = 2 then 2621440 * 2 ^ 61 + 1
  else if j = 3 then 2 ^ 87 + 1
  else if j = 4 then 2 ^ 92 + 1
  else if j = 5 then 2 ^ 98 + 1
  else if j = 6 then 2 ^ 104 + 1
  else 2 ^ 117 + 1

set_option maxRecDepth 100000 in
theorem extB98_ge : ∀ j < 8,
    witM (WitnessData.cert_98_k0.wits.getD j (0, 0)).1
         (WitnessData.cert_98_k0.wits.getD j (0, 0)).2 ≤ extB98 j := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets98_sf_8_eq : ∀ d < 12,
    Cascade.targets98_sf_8.getD d 0 =
      witM (WitnessData.cert_98_k0.wits.getD (d + 8) (0, 0)).1
           (WitnessData.cert_98_k0.wits.getD (d + 8) (0, 0)).2 := by decide +kernel

theorem not_isMCycle_98_of_terminal (hT : Terminal) (n : ℕ) : ¬ IsMCycle 98 n := by
  intro h
  have hn : 2 < n := two_lt_of_two_lt_m h (by decide)
  obtain ⟨D⟩ := IsMCycle.nonempty_mCycleData collatz_conjecture_of_le_two_pow_71 h hn
  obtain ⟨D', -, -, -, hraney⟩ := D.exists_raney
  refine mcycle_two_cascade_false_of_terminal hT (by decide) (by decide)
    10 (by decide) 8 (by decide)
    WitnessData.certs_98_pre WitnessData.certs_98_pre_ok
    WitnessData.cert_98_kprev WitnessData.cert_98_kprev_ok (by decide)
    extB98_kprev extB98_kprev_ge
    Cascade.targets98_kp_10 targets98_kp_10_eq WitnessData.cert_98_kprev_target_ok
    WitnessData.cert_98_k0 WitnessData.cert_98_k0_ok (by decide)
    extB98 extB98_ge
    Cascade.targets98_sf_8 targets98_sf_8_eq WitnessData.cert_98_k0_target_ok
    WitnessData.certs_98_post WitnessData.certs_98_post_ok
    D' hraney
    (fun hcert_kp j hj hj10 => by
      by_cases hlt : j < 8
      · simp only [extB98_kprev, hlt, ↓reduceIte]
        have := D'.nmin_gt ⟨j, hj⟩
        omega
      · obtain ⟨h8, h9⟩ := Cascade.m98_kp_cascade D' hcert_kp
        rcases (by omega : j = 8 ∨ j = 9) with rfl | rfl
        · change 2 ^ 80 + 1 ≤ D'.nmin 8 + 1; omega
        · change 2 ^ 87 + 1 ≤ D'.nmin 9 + 1; omega)
    (fun hcert_k0 j hj hj8 => by
      obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩ := Cascade.m98_sf_cascade D' hcert_k0
      rcases (by omega : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7) with
        rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · change 5040 * 2 ^ 61 + 1 ≤ D'.nmin 0 + 1; omega
      · change 184320 * 2 ^ 61 + 1 ≤ D'.nmin 1 + 1; omega
      · change 2621440 * 2 ^ 61 + 1 ≤ D'.nmin 2 + 1; omega
      · change 2 ^ 87 + 1 ≤ D'.nmin 3 + 1; omega
      · change 2 ^ 92 + 1 ≤ D'.nmin 4 + 1; omega
      · change 2 ^ 98 + 1 ≤ D'.nmin 5 + 1; omega
      · change 2 ^ 104 + 1 ≤ D'.nmin 6 + 1; omega
      · change 2 ^ 117 + 1 ≤ D'.nmin 7 + 1; omega)

theorem not_isMCycle_98 (n : ℕ) : ¬ IsMCycle 98 n :=
  not_isMCycle_98_of_terminal terminal_holds n

/--
**Milestone 5 Phase 2 (`CollatzMCycles.not_isMCycle_of_le_98`).** There is no non-trivial Collatz
`m`-cycle with `m ≤ 98` (through any `n > 2`).
-/
theorem not_isMCycle_of_le_98 (m n : ℕ) (hm : m ≤ 98) (hn : 2 < n) : ¬ IsMCycle m n := by
  rcases (by omega : m ≤ 95 ∨ m = 96 ∨ m = 97 ∨ m = 98) with h95 | rfl | rfl | rfl
  · exact not_isMCycle_of_le_95 m n h95 hn
  · exact not_isMCycle_96 n
  · exact not_isMCycle_97 n
  · exact not_isMCycle_98 n

/-! ### Milestone 5 Phase 3 (`m = 99, 100`): 3-stage cascade helper and prefix bounds -/

/--
**Generic three-stage cascade-boosted core contradiction (`m = 99, 100`).** Given a Raney-rotated
`MCycleData m`, pre-cascade chain `1 → Kprev`, Stage 1 cascade-boosted step `Kprev → K0` (prefix
`r_kp`), Stage 2 cascade-boosted step `K0 → Q1` (prefix `r_k0`), Stage 3 cascade-boosted step
`Q1 → Q2` (prefix `r_q1`), post-cascade chain `Q2 → Ktop`, and `Terminal`, derives `False`.
-/
theorem mcycle_three_cascade_false_of_terminal (hT : Terminal) {m : ℕ} [NeZero m]
    (hm : 1 ≤ m) (hm100 : m ≤ 100)
    (r_kp : ℕ) (hr_kp : r_kp + 12 ≤ m)
    (r_k0 : ℕ) (hr_k0 : r_k0 + 12 ≤ m)
    (r_q1 : ℕ) (hr_q1 : r_q1 + 12 ≤ m)
    (certs_pre : List StepCert) (hpre : chainToOK m WitnessData.Kprev 1 certs_pre = true)
    (cert_kp : StepCert) (hkp : cert_kp.checkPrefix m WitnessData.Kprev r_kp = true)
    (hkNext_kp : WitnessData.K0 ≤ cert_kp.record.kNext)
    (extB_kp : ℕ → ℕ)
    (hext_kp_ge : ∀ j < r_kp,
      witM (cert_kp.wits.getD j (0, 0)).1 (cert_kp.wits.getD j (0, 0)).2 ≤ extB_kp j)
    (targets_kp : Array ℕ)
    (htargets_kp_eq : ∀ d < 12, targets_kp.getD d 0 =
      witM (cert_kp.wits.getD (d + r_kp) (0, 0)).1 (cert_kp.wits.getD (d + r_kp) (0, 0)).2)
    (htargets_kp_ok : ∀ d < 12,
      witOK (m - (d + r_kp)) WitnessData.Kprev m (cert_kp.wits.getD (d + r_kp) (0, 0)) = true)
    (cert_k0 : StepCert) (hk0 : cert_k0.checkPrefix m WitnessData.K0 r_k0 = true)
    (hkNext_k0 : WitnessData.Q1 ≤ cert_k0.record.kNext)
    (extB_k0 : ℕ → ℕ)
    (hext_k0_ge : ∀ j < r_k0,
      witM (cert_k0.wits.getD j (0, 0)).1 (cert_k0.wits.getD j (0, 0)).2 ≤ extB_k0 j)
    (targets_k0 : Array ℕ)
    (htargets_k0_eq : ∀ d < 12, targets_k0.getD d 0 =
      witM (cert_k0.wits.getD (d + r_k0) (0, 0)).1 (cert_k0.wits.getD (d + r_k0) (0, 0)).2)
    (htargets_k0_ok : ∀ d < 12,
      witOK (m - (d + r_k0)) WitnessData.K0 m (cert_k0.wits.getD (d + r_k0) (0, 0)) = true)
    (cert_q1 : StepCert) (hq1 : cert_q1.checkPrefix m WitnessData.Q1 r_q1 = true)
    (hkNext_q1 : WitnessData.Q2 ≤ cert_q1.record.kNext)
    (extB_q1 : ℕ → ℕ)
    (hext_q1_ge : ∀ j < r_q1,
      witM (cert_q1.wits.getD j (0, 0)).1 (cert_q1.wits.getD j (0, 0)).2 ≤ extB_q1 j)
    (targets_q1 : Array ℕ)
    (htargets_q1_eq : ∀ d < 12, targets_q1.getD d 0 =
      witM (cert_q1.wits.getD (d + r_q1) (0, 0)).1 (cert_q1.wits.getD (d + r_q1) (0, 0)).2)
    (htargets_q1_ok : ∀ d < 12,
      witOK (m - (d + r_q1)) WitnessData.Q1 m (cert_q1.wits.getD (d + r_q1) (0, 0)) = true)
    (certs_post : List StepCert) (hpost : chainToOK m Ktop WitnessData.Q2 certs_post = true)
    (D : MCycleData m)
    (hraney : ∀ t : ℕ, 1 ≤ t → t ≤ m →
      t * D.K ≤ m * ∑ u ∈ range t, D.k (Fin.ofNat m (m - t + u)))
    (hcascade_kp : (∀ d (hd : d < 12), targets_kp.getD d 0 ≤ D.nmin ⟨d + r_kp, by omega⟩ + 1) →
      ∀ j (hj : j < m), j < r_kp → extB_kp j ≤ D.nmin ⟨j, hj⟩ + 1)
    (hcascade_k0 : (∀ d (hd : d < 12), targets_k0.getD d 0 ≤ D.nmin ⟨d + r_k0, by omega⟩ + 1) →
      ∀ j (hj : j < m), j < r_k0 → extB_k0 j ≤ D.nmin ⟨j, hj⟩ + 1)
    (hcascade_q1 : (∀ d (hd : d < 12), targets_q1.getD d 0 ≤ D.nmin ⟨d + r_q1, by omega⟩ + 1) →
      ∀ j (hj : j < m), j < r_q1 → extB_q1 j ≤ D.nmin ⟨j, hj⟩ + 1) : False := by
  obtain ⟨g0, g1⟩ := D.cycle_product
  obtain ⟨h0, h1⟩ := D.cycle_product_delta
  have h0' : 0 < ((D.K + D.L : ℕ) : ℝ) - D.K * δ := by push_cast; exact h0
  have h1' : ((D.K + D.L : ℕ) : ℝ) - D.K * δ < (∑ j, 1 / (D.nmin j : ℝ)) / Real.log 2 := by
    push_cast; exact h1
  have hK1 : 1 ≤ D.K := by
    have : D.k ⟨0, hm⟩ ≤ D.K :=
      single_le_sum (f := D.k) (fun _ _ => Nat.zero_le _) (mem_univ _)
    have := D.k_pos ⟨0, hm⟩
    omega
  let S : Fin m → ℕ := fun j => ∑ u ∈ range (m - j), D.k (j + Fin.ofNat m u)
  have hS : ∀ j : Fin m, (m - j) * D.K ≤ m * S j := by
    intro j
    have h := hraney (m - j) (by omega) (by omega)
    have hj : m - (m - j) = j := by omega
    simp only [hj, ← Telescopic.ofNat_add_ofNat, ofNat_val] at h
    exact h
  have htel : ∀ j : Fin m,
      (δ - 1) * S j / (δ ^ (m - j) - 1) ≤ Real.logb 2 ((D.nmin j : ℝ) + 1) := by
    intro j
    have h := D.closed_form (t := m - j) (by omega) j
    simp only [S]
    push_cast
    exact h
  have hKprev : WitnessData.Kprev ≤ D.K :=
    chainTo_bound hm 1 WitnessData.Kprev certs_pre hpre
      D.K D.L hK1 hK1 D.nmin S D.nmin_gt hS htel h0' h1'
  have hcert_kp : ∀ d (hd : d < 12), targets_kp.getD d 0 ≤ D.nmin ⟨d + r_kp, by omega⟩ + 1 := by
    intro d hd
    rw [htargets_kp_eq d hd]
    let j : Fin m := ⟨d + r_kp, by omega⟩
    exact witness_lower_bound m (m - (d + r_kp)) WitnessData.Kprev D.K (S j) (D.nmin j)
      hm (by omega) (D.nmin_gt j) hKprev (hS j) (htel j) _ (htargets_kp_ok d hd)
  have hext_kp_nmin : ∀ j (hj : j < m), j < r_kp → extB_kp j ≤ D.nmin ⟨j, hj⟩ + 1 :=
    hcascade_kp hcert_kp
  have hK0 : WitnessData.K0 ≤ D.K :=
    le_trans hkNext_kp (step_with_prefix_bound hm WitnessData.Kprev r_kp cert_kp hkp
      extB_kp hext_kp_ge D.K D.L hKprev hK1 D.nmin S hext_kp_nmin D.nmin_gt hS htel h0' h1')
  have hcert_k0 : ∀ d (hd : d < 12), targets_k0.getD d 0 ≤ D.nmin ⟨d + r_k0, by omega⟩ + 1 := by
    intro d hd
    rw [htargets_k0_eq d hd]
    let j : Fin m := ⟨d + r_k0, by omega⟩
    exact witness_lower_bound m (m - (d + r_k0)) WitnessData.K0 D.K (S j) (D.nmin j)
      hm (by omega) (D.nmin_gt j) hK0 (hS j) (htel j) _ (htargets_k0_ok d hd)
  have hext_k0_nmin : ∀ j (hj : j < m), j < r_k0 → extB_k0 j ≤ D.nmin ⟨j, hj⟩ + 1 :=
    hcascade_k0 hcert_k0
  have hQ1 : WitnessData.Q1 ≤ D.K :=
    le_trans hkNext_k0 (step_with_prefix_bound hm WitnessData.K0 r_k0 cert_k0 hk0
      extB_k0 hext_k0_ge D.K D.L hK0 hK1 D.nmin S hext_k0_nmin D.nmin_gt hS htel h0' h1')
  have hcert_q1 : ∀ d (hd : d < 12), targets_q1.getD d 0 ≤ D.nmin ⟨d + r_q1, by omega⟩ + 1 := by
    intro d hd
    rw [htargets_q1_eq d hd]
    let j : Fin m := ⟨d + r_q1, by omega⟩
    exact witness_lower_bound m (m - (d + r_q1)) WitnessData.Q1 D.K (S j) (D.nmin j)
      hm (by omega) (D.nmin_gt j) hQ1 (hS j) (htel j) _ (htargets_q1_ok d hd)
  have hext_q1_nmin : ∀ j (hj : j < m), j < r_q1 → extB_q1 j ≤ D.nmin ⟨j, hj⟩ + 1 :=
    hcascade_q1 hcert_q1
  have hQ2 : WitnessData.Q2 ≤ D.K :=
    le_trans hkNext_q1 (step_with_prefix_bound hm WitnessData.Q1 r_q1 cert_q1 hq1
      extB_q1 hext_q1_ge D.K D.L hQ1 hK1 D.nmin S hext_q1_nmin D.nmin_gt hS htel h0' h1')
  have hKtop : Ktop ≤ D.K :=
    chainTo_bound hm WitnessData.Q2 Ktop certs_post hpost
      D.K D.L hQ2 hK1 D.nmin S D.nmin_gt hS htel h0' h1'
  have hfull : ∀ j, (δ - 1) * D.K / (δ ^ m - 1) ≤ Real.logb 2 ((D.nmin j : ℝ) + 1) := by
    intro j
    have h := D.closed_form (t := m) hm j
    have hrot : (∑ u ∈ range m, (D.k (j + Fin.ofNat m u) : ℝ)) = D.K := by
      exact_mod_cast sum_range_rotate D.k j
    rwa [hrot] at h
  have hsum := terminal_sum_bound hm hm100 D.K hKtop D.nmin D.nmin_pos hfull
  exact hT D.K D.L hKtop g0 (lt_of_lt_of_le g1 hsum)

/-- Cascade-certified prefix targets `extB99 j` for `j = 0..12` (`m = 99` at `K0`). -/
def extB99 (j : ℕ) : ℕ :=
  if j = 0 then 5040 * 2 ^ 61 + 1
  else if j = 1 then 2 ^ 80 + 1
  else if j = 2 then 2 ^ 89 + 1
  else if j = 3 then 2 ^ 100 + 1
  else if j = 4 then 2 ^ 115 + 1
  else if j = 5 then 2 ^ 134 + 1
  else if j = 6 then 2 ^ 158 + 1
  else if j = 7 then 2 ^ 188 + 1
  else if j = 8 then 2 ^ 228 + 1
  else if j = 9 then 2 ^ 273 + 1
  else if j = 10 then 2 ^ 345 + 1
  else if j = 11 then 2 ^ 423 + 1
  else 2 ^ 550 + 1

/-- Cascade-certified prefix targets `extB99_kprev j` for `j = 0..14` (`m = 99` at `Kprev`). -/
def extB99_kprev (j : ℕ) : ℕ :=
  if j < 4 then 2 ^ 71 + 2 else extB99 (j - 4)

/-- Cascade-certified prefix targets `extB99_q1 j` for `j = 0` (`m = 99` at `Q1`). -/
def extB99_q1 (_j : ℕ) : ℕ := 2 ^ 75 + 1

set_option maxRecDepth 100000 in
theorem extB99_kprev_ge : ∀ j < 15,
    witM (WitnessData.cert_99_kprev.wits.getD j (0, 0)).1
         (WitnessData.cert_99_kprev.wits.getD j (0, 0)).2 ≤ extB99_kprev j := by decide +kernel

set_option maxRecDepth 100000 in
theorem extB99_ge : ∀ j < 13,
    witM (WitnessData.cert_99_k0.wits.getD j (0, 0)).1
         (WitnessData.cert_99_k0.wits.getD j (0, 0)).2 ≤ extB99 j := by decide +kernel

set_option maxRecDepth 100000 in
theorem extB99_q1_ge : ∀ j < 1,
    witM (WitnessData.cert_99_q1.wits.getD j (0, 0)).1
         (WitnessData.cert_99_q1.wits.getD j (0, 0)).2 ≤ extB99_q1 j := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets99_kp_15_eq : ∀ d < 12,
    Cascade.targets99_kp_15.getD d 0 =
      witM (WitnessData.cert_99_kprev.wits.getD (d + 15) (0, 0)).1
           (WitnessData.cert_99_kprev.wits.getD (d + 15) (0, 0)).2 := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets99_sf_13_eq : ∀ d < 12,
    Cascade.sf_12.getD d 0 =
      witM (WitnessData.cert_99_k0.wits.getD (d + 13) (0, 0)).1
           (WitnessData.cert_99_k0.wits.getD (d + 13) (0, 0)).2 := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets99_q1_1_eq : ∀ d < 12,
    Cascade.targets99_q1_1.getD d 0 =
      witM (WitnessData.cert_99_q1.wits.getD (d + 1) (0, 0)).1
           (WitnessData.cert_99_q1.wits.getD (d + 1) (0, 0)).2 := by decide +kernel

theorem not_isMCycle_99_of_terminal (hT : Terminal) (n : ℕ) : ¬ IsMCycle 99 n := by
  intro h
  have hn : 2 < n := two_lt_of_two_lt_m h (by decide)
  obtain ⟨D⟩ := IsMCycle.nonempty_mCycleData collatz_conjecture_of_le_two_pow_71 h hn
  obtain ⟨D', -, -, -, hraney⟩ := D.exists_raney
  refine mcycle_three_cascade_false_of_terminal hT (by decide) (by decide)
    15 (by decide) 13 (by decide) 1 (by decide)
    WitnessData.certs_99_pre WitnessData.certs_99_pre_ok
    WitnessData.cert_99_kprev WitnessData.cert_99_kprev_ok (by decide)
    extB99_kprev extB99_kprev_ge
    Cascade.targets99_kp_15 targets99_kp_15_eq WitnessData.cert_99_kprev_target_ok
    WitnessData.cert_99_k0 WitnessData.cert_99_k0_ok (by decide)
    extB99 extB99_ge
    Cascade.sf_12 targets99_sf_13_eq WitnessData.cert_99_k0_target_ok
    WitnessData.cert_99_q1 WitnessData.cert_99_q1_ok (by decide)
    extB99_q1 extB99_q1_ge
    Cascade.targets99_q1_1 targets99_q1_1_eq WitnessData.cert_99_q1_target_ok
    WitnessData.certs_99_post WitnessData.certs_99_post_ok
    D' hraney
    (fun hcert_kp j hj hj15 => by
      by_cases hlt : j < 4
      · simp only [extB99_kprev, hlt, ↓reduceIte]
        have := D'.nmin_gt ⟨j, hj⟩
        omega
      · obtain ⟨h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩ :=
          Cascade.m99_kp_cascade D' hcert_kp
        rcases (by omega : j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 ∨ j = 8 ∨ j = 9 ∨
            j = 10 ∨ j = 11 ∨ j = 12 ∨ j = 13 ∨ j = 14) with
          rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · change 5040 * 2 ^ 61 + 1 ≤ D'.nmin 4 + 1; omega
        · change 2 ^ 80 + 1 ≤ D'.nmin 5 + 1; omega
        · change 2 ^ 89 + 1 ≤ D'.nmin 6 + 1; omega
        · change 2 ^ 100 + 1 ≤ D'.nmin 7 + 1; omega
        · change 2 ^ 115 + 1 ≤ D'.nmin 8 + 1; omega
        · change 2 ^ 134 + 1 ≤ D'.nmin 9 + 1; omega
        · change 2 ^ 158 + 1 ≤ D'.nmin 10 + 1; omega
        · change 2 ^ 188 + 1 ≤ D'.nmin 11 + 1; omega
        · change 2 ^ 228 + 1 ≤ D'.nmin 12 + 1; omega
        · change 2 ^ 273 + 1 ≤ D'.nmin 13 + 1; omega
        · change 2 ^ 345 + 1 ≤ D'.nmin 14 + 1; omega)
    (fun hcert_k0 j hj hj13 => by
      obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩ :=
        Cascade.m99_sf_cascade D' hcert_k0
      rcases (by omega : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨
          j = 6 ∨ j = 7 ∨ j = 8 ∨ j = 9 ∨ j = 10 ∨ j = 11 ∨ j = 12) with
        rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · change 5040 * 2 ^ 61 + 1 ≤ D'.nmin 0 + 1; omega
      · change 2 ^ 80 + 1 ≤ D'.nmin 1 + 1; omega
      · change 2 ^ 89 + 1 ≤ D'.nmin 2 + 1; omega
      · change 2 ^ 100 + 1 ≤ D'.nmin 3 + 1; omega
      · change 2 ^ 115 + 1 ≤ D'.nmin 4 + 1; omega
      · change 2 ^ 134 + 1 ≤ D'.nmin 5 + 1; omega
      · change 2 ^ 158 + 1 ≤ D'.nmin 6 + 1; omega
      · change 2 ^ 188 + 1 ≤ D'.nmin 7 + 1; omega
      · change 2 ^ 228 + 1 ≤ D'.nmin 8 + 1; omega
      · change 2 ^ 273 + 1 ≤ D'.nmin 9 + 1; omega
      · change 2 ^ 345 + 1 ≤ D'.nmin 10 + 1; omega
      · change 2 ^ 423 + 1 ≤ D'.nmin 11 + 1; omega
      · change 2 ^ 550 + 1 ≤ D'.nmin 12 + 1; omega)
    (fun hcert_q1 j hj hj1 => by
      have hj0 : j = 0 := by omega
      subst hj0
      have h0 := Cascade.m99_q1_cascade D' hcert_q1
      change 2 ^ 75 + 1 ≤ D'.nmin 0 + 1; omega)

theorem not_isMCycle_99 (n : ℕ) : ¬ IsMCycle 99 n :=
  not_isMCycle_99_of_terminal terminal_holds n

/-- Cascade-certified prefix targets `extB100 j` for `j = 0..14` (`m = 100` at `K0`). -/
def extB100 (j : ℕ) : ℕ :=
  if j < 13 then extB99 j
  else if j = 13 then 2 ^ 654 + 1
  else 2 ^ 850 + 1

/-- Cascade-certified prefix targets `extB100_kprev j` for `j = 0..15` (`m = 100` at `Kprev`). -/
def extB100_kprev (j : ℕ) : ℕ :=
  if j < 5 then 2 ^ 71 + 2 else extB99 (j - 5)

/-- Cascade-certified prefix targets `extB100_q1 j` for `j = 0, 1` (`m = 100` at `Q1`). -/
def extB100_q1 (j : ℕ) : ℕ :=
  if j = 0 then 2 ^ 75 + 1 else 2 ^ 80 + 1

set_option maxRecDepth 100000 in
theorem extB100_kprev_ge : ∀ j < 16,
    witM (WitnessData.cert_100_kprev.wits.getD j (0, 0)).1
         (WitnessData.cert_100_kprev.wits.getD j (0, 0)).2 ≤ extB100_kprev j := by decide +kernel

set_option maxRecDepth 100000 in
theorem extB100_ge : ∀ j < 15,
    witM (WitnessData.cert_100_k0.wits.getD j (0, 0)).1
         (WitnessData.cert_100_k0.wits.getD j (0, 0)).2 ≤ extB100 j := by decide +kernel

set_option maxRecDepth 100000 in
theorem extB100_q1_ge : ∀ j < 2,
    witM (WitnessData.cert_100_q1.wits.getD j (0, 0)).1
         (WitnessData.cert_100_q1.wits.getD j (0, 0)).2 ≤ extB100_q1 j := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets100_kp_16_eq : ∀ d < 12,
    Cascade.targets100_kp_16.getD d 0 =
      witM (WitnessData.cert_100_kprev.wits.getD (d + 16) (0, 0)).1
           (WitnessData.cert_100_kprev.wits.getD (d + 16) (0, 0)).2 := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets100_sf_15_eq : ∀ d < 12,
    Cascade.sf_14.getD d 0 =
      witM (WitnessData.cert_100_k0.wits.getD (d + 15) (0, 0)).1
           (WitnessData.cert_100_k0.wits.getD (d + 15) (0, 0)).2 := by decide +kernel

set_option maxRecDepth 100000 in
theorem targets100_q1_2_eq : ∀ d < 12,
    Cascade.targets100_q1_2.getD d 0 =
      witM (WitnessData.cert_100_q1.wits.getD (d + 2) (0, 0)).1
           (WitnessData.cert_100_q1.wits.getD (d + 2) (0, 0)).2 := by decide +kernel

theorem not_isMCycle_100_of_terminal (hT : Terminal) (n : ℕ) : ¬ IsMCycle 100 n := by
  intro h
  have hn : 2 < n := two_lt_of_two_lt_m h (by decide)
  obtain ⟨D⟩ := IsMCycle.nonempty_mCycleData collatz_conjecture_of_le_two_pow_71 h hn
  obtain ⟨D', -, -, -, hraney⟩ := D.exists_raney
  refine mcycle_three_cascade_false_of_terminal hT (by decide) (by decide)
    16 (by decide) 15 (by decide) 2 (by decide)
    WitnessData.certs_100_pre WitnessData.certs_100_pre_ok
    WitnessData.cert_100_kprev WitnessData.cert_100_kprev_ok (by decide)
    extB100_kprev extB100_kprev_ge
    Cascade.targets100_kp_16 targets100_kp_16_eq WitnessData.cert_100_kprev_target_ok
    WitnessData.cert_100_k0 WitnessData.cert_100_k0_ok (by decide)
    extB100 extB100_ge
    Cascade.sf_14 targets100_sf_15_eq WitnessData.cert_100_k0_target_ok
    WitnessData.cert_100_q1 WitnessData.cert_100_q1_ok (by decide)
    extB100_q1 extB100_q1_ge
    Cascade.targets100_q1_2 targets100_q1_2_eq WitnessData.cert_100_q1_target_ok
    WitnessData.certs_100_post WitnessData.certs_100_post_ok
    D' hraney
    (fun hcert_kp j hj hj16 => by
      by_cases hlt : j < 5
      · simp only [extB100_kprev, hlt, ↓reduceIte]
        have := D'.nmin_gt ⟨j, hj⟩
        omega
      · obtain ⟨h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩ :=
          Cascade.m100_kp_cascade D' hcert_kp
        rcases (by omega : j = 5 ∨ j = 6 ∨ j = 7 ∨ j = 8 ∨ j = 9 ∨ j = 10 ∨
            j = 11 ∨ j = 12 ∨ j = 13 ∨ j = 14 ∨ j = 15) with
          rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · change 5040 * 2 ^ 61 + 1 ≤ D'.nmin 5 + 1; omega
        · change 2 ^ 80 + 1 ≤ D'.nmin 6 + 1; omega
        · change 2 ^ 89 + 1 ≤ D'.nmin 7 + 1; omega
        · change 2 ^ 100 + 1 ≤ D'.nmin 8 + 1; omega
        · change 2 ^ 115 + 1 ≤ D'.nmin 9 + 1; omega
        · change 2 ^ 134 + 1 ≤ D'.nmin 10 + 1; omega
        · change 2 ^ 158 + 1 ≤ D'.nmin 11 + 1; omega
        · change 2 ^ 188 + 1 ≤ D'.nmin 12 + 1; omega
        · change 2 ^ 228 + 1 ≤ D'.nmin 13 + 1; omega
        · change 2 ^ 273 + 1 ≤ D'.nmin 14 + 1; omega
        · change 2 ^ 345 + 1 ≤ D'.nmin 15 + 1; omega)
    (fun hcert_k0 j hj hj15 => by
      obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩ :=
        Cascade.m100_sf_cascade D' hcert_k0
      rcases (by omega : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨
          j = 7 ∨ j = 8 ∨ j = 9 ∨ j = 10 ∨ j = 11 ∨ j = 12 ∨ j = 13 ∨ j = 14) with
        rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · change 5040 * 2 ^ 61 + 1 ≤ D'.nmin 0 + 1; omega
      · change 2 ^ 80 + 1 ≤ D'.nmin 1 + 1; omega
      · change 2 ^ 89 + 1 ≤ D'.nmin 2 + 1; omega
      · change 2 ^ 100 + 1 ≤ D'.nmin 3 + 1; omega
      · change 2 ^ 115 + 1 ≤ D'.nmin 4 + 1; omega
      · change 2 ^ 134 + 1 ≤ D'.nmin 5 + 1; omega
      · change 2 ^ 158 + 1 ≤ D'.nmin 6 + 1; omega
      · change 2 ^ 188 + 1 ≤ D'.nmin 7 + 1; omega
      · change 2 ^ 228 + 1 ≤ D'.nmin 8 + 1; omega
      · change 2 ^ 273 + 1 ≤ D'.nmin 9 + 1; omega
      · change 2 ^ 345 + 1 ≤ D'.nmin 10 + 1; omega
      · change 2 ^ 423 + 1 ≤ D'.nmin 11 + 1; omega
      · change 2 ^ 550 + 1 ≤ D'.nmin 12 + 1; omega
      · change 2 ^ 654 + 1 ≤ D'.nmin 13 + 1; omega
      · change 2 ^ 850 + 1 ≤ D'.nmin 14 + 1; omega)
    (fun hcert_q1 j hj hj2 => by
      obtain ⟨h0, h1⟩ := Cascade.m100_q1_cascade D' hcert_q1
      rcases (by omega : j = 0 ∨ j = 1) with rfl | rfl
      · change 2 ^ 75 + 1 ≤ D'.nmin 0 + 1; omega
      · change 2 ^ 80 + 1 ≤ D'.nmin 1 + 1; omega)

theorem not_isMCycle_100 (n : ℕ) : ¬ IsMCycle 100 n :=
  not_isMCycle_100_of_terminal terminal_holds n

/--
**Milestone 5 Phase 3 (`CollatzMCycles.not_isMCycle_of_le_100`).** There is no non-trivial Collatz
`m`-cycle with `m ≤ 100` (through any `n > 2`).
-/
theorem not_isMCycle_of_le_100 (m n : ℕ) (hm : m ≤ 100) (hn : 2 < n) : ¬ IsMCycle m n := by
  rcases (by omega : m ≤ 98 ∨ m = 99 ∨ m = 100) with h98 | rfl | rfl
  · exact not_isMCycle_of_le_98 m n h98 hn
  · exact not_isMCycle_99 n
  · exact not_isMCycle_100 n

end CollatzMCycles
