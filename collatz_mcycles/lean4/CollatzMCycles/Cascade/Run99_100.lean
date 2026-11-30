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

import CollatzMCycles.Cascade.Run99_100W14a
import CollatzMCycles.Cascade.Run99_100W14b
import CollatzMCycles.Cascade.Run99_100W14c
import CollatzMCycles.Cascade.Run99_100W14d
import CollatzMCycles.Cascade.Run99_100W13a
import CollatzMCycles.Cascade.Run99_100W13b
import CollatzMCycles.Cascade.Run99_100W12a
import CollatzMCycles.Cascade.Run99_100W12b
import CollatzMCycles.Cascade.Run99_100Sa
import CollatzMCycles.Cascade.Run99_100Sb

/-!
# `m = 99, 100` 2-adic affine-ladder cascade certificates (Lemma 4.1)

100% shift-free (Lemma 3.4 only) cascades for `m = 99` and `m = 100`:
* **Stage 1** (`Kprev → K₀`): reuses `cert_univ_10 … cert_univ_0` (`Run96`–`Run98`) shifted by `+4`
  (`m = 99`) / `+5` (`m = 100`); no new windows.
* **Stage 2** (`K₀ → Q₁`): uncapped Lemma 3.4 witnesses `(e, 0)` at suffix lengths `t ≤ 86` (instead
  of the generator cap `(219, 253)`).  The 13-window ladder `j = 12..0`
  (`2^550 → 2^423 → 2^345 → … → 5040·2^61`) is shared by `m = 99` and `m = 100`; `m = 100` adds the
  windows `j = 14` (`2^850`) and `j = 13` (`2^654`).  Windows with bound `≥ 2^423` use the
  `BM = 1024` checker `CascadeBig.checkWindow`; the `j = 14, 13, 12` windows are split into `k₀`-shards
  (`CascadeBig.loopK0_split`) certified in separate modules.
* **Stage 3** (`Q₁ → …`): one window (`m = 99`) / two windows (`m = 100`).
-/

namespace CollatzMCycles.Cascade

/-! ## Stage 1 (`Kprev → K₀`) -/

set_option maxRecDepth 100000 in
/-- **Lemma 4.1 for `m = 99` Stage 1 (`Kprev → K₀`).** Given the witness bounds at
`j = 15, …, 26`, the ladder `cert_univ_10 … cert_univ_0` (shifted to `j = 14..4`) yields
the bounds at `j = 4..14`. -/
theorem m99_kp_cascade (D : MCycleData 99)
    (hcert : ∀ d (hd : d < 12), targets99_kp_15.getD d 0 ≤ D.nmin ⟨d + 15, by omega⟩ + 1) :
    5040 * 2 ^ 61 ≤ D.nmin 4 ∧
      2 ^ 80 ≤ D.nmin 5 ∧
      2 ^ 89 ≤ D.nmin 6 ∧
      2 ^ 100 ≤ D.nmin 7 ∧
      2 ^ 115 ≤ D.nmin 8 ∧
      2 ^ 134 ≤ D.nmin 9 ∧
      2 ^ 158 ≤ D.nmin 10 ∧
      2 ^ 188 ≤ D.nmin 11 ∧
      2 ^ 228 ≤ D.nmin 12 ∧
      2 ^ 273 ≤ D.nmin 13 ∧
      2 ^ 345 ≤ D.nmin 14 := by
  have h10 := weaken_cert_n D targets99_kp_15 univ_10 15 14 9 (by omega) (by omega) (by omega)
    (by decide +kernel) hcert
  obtain ⟨b14, h9⟩ := step_layer_n D univ_10 univ_9 14 (2 ^ 345) 9 10 (by omega) (by omega)
    cert_univ_10 rfl (by decide +kernel) (by decide +kernel) h10
  obtain ⟨b13, h8⟩ := step_layer_n D univ_9 univ_8 13 (2 ^ 273) 10 10 (by omega) (by omega)
    cert_univ_9 rfl (by decide +kernel) (by decide +kernel) h9
  obtain ⟨b12, h7⟩ := step_layer_n D univ_8 univ_7 12 (2 ^ 228) 10 10 (by omega) (by omega)
    cert_univ_8 rfl (by decide +kernel) (by decide +kernel) h8
  obtain ⟨b11, h6⟩ := step_layer_n D univ_7 univ_6 11 (2 ^ 188) 10 11 (by omega) (by omega)
    cert_univ_7 rfl (by decide +kernel) (by decide +kernel) h7
  obtain ⟨b10, h5⟩ := step_layer_n D univ_6 univ_5 10 (2 ^ 158) 11 12 (by omega) (by omega)
    cert_univ_6 rfl (by decide +kernel) (by decide +kernel) h6
  obtain ⟨b9, h4⟩ := step_layer_n D univ_5 univ_4 9 (2 ^ 134) 12 12 (by omega) (by omega)
    cert_univ_5 rfl (by decide +kernel) (by decide +kernel) h5
  obtain ⟨b8, h3⟩ := step_layer_n D univ_4 univ_3 8 (2 ^ 115) 12 12 (by omega) (by omega)
    cert_univ_4 rfl (by decide +kernel) (by decide +kernel) h4
  obtain ⟨b7, h2⟩ := step_layer_n D univ_3 univ_2 7 (2 ^ 100) 12 12 (by omega) (by omega)
    cert_univ_3 rfl (by decide +kernel) (by decide +kernel) h3
  obtain ⟨b6, h1⟩ := step_layer_n D univ_2 univ_1 6 (2 ^ 89) 12 12 (by omega) (by omega)
    cert_univ_2 rfl (by decide +kernel) (by decide +kernel) h2
  obtain ⟨b5, h0⟩ := step_layer_n D univ_1 univ_0 5 (2 ^ 80) 12 12 (by omega) (by omega)
    cert_univ_1 rfl (by decide +kernel) (by decide +kernel) h1
  have b4 := top_layer_n D univ_0 4 (5040 * 2 ^ 61) 12 (by omega) cert_univ_0 rfl h0
  exact ⟨b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14⟩

set_option maxRecDepth 100000 in
/-- **Lemma 4.1 for `m = 100` Stage 1 (`Kprev → K₀`).** Given the witness bounds at
`j = 16, …, 27`, the ladder `cert_univ_10 … cert_univ_0` (shifted to `j = 15..5`) yields
the bounds at `j = 5..15`. -/
theorem m100_kp_cascade (D : MCycleData 100)
    (hcert : ∀ d (hd : d < 12), targets100_kp_16.getD d 0 ≤ D.nmin ⟨d + 16, by omega⟩ + 1) :
    5040 * 2 ^ 61 ≤ D.nmin 5 ∧
      2 ^ 80 ≤ D.nmin 6 ∧
      2 ^ 89 ≤ D.nmin 7 ∧
      2 ^ 100 ≤ D.nmin 8 ∧
      2 ^ 115 ≤ D.nmin 9 ∧
      2 ^ 134 ≤ D.nmin 10 ∧
      2 ^ 158 ≤ D.nmin 11 ∧
      2 ^ 188 ≤ D.nmin 12 ∧
      2 ^ 228 ≤ D.nmin 13 ∧
      2 ^ 273 ≤ D.nmin 14 ∧
      2 ^ 345 ≤ D.nmin 15 := by
  have h10 := weaken_cert_n D targets100_kp_16 univ_10 16 15 9 (by omega) (by omega) (by omega)
    (by decide +kernel) hcert
  obtain ⟨b15, h9⟩ := step_layer_n D univ_10 univ_9 15 (2 ^ 345) 9 10 (by omega) (by omega)
    cert_univ_10 rfl (by decide +kernel) (by decide +kernel) h10
  obtain ⟨b14, h8⟩ := step_layer_n D univ_9 univ_8 14 (2 ^ 273) 10 10 (by omega) (by omega)
    cert_univ_9 rfl (by decide +kernel) (by decide +kernel) h9
  obtain ⟨b13, h7⟩ := step_layer_n D univ_8 univ_7 13 (2 ^ 228) 10 10 (by omega) (by omega)
    cert_univ_8 rfl (by decide +kernel) (by decide +kernel) h8
  obtain ⟨b12, h6⟩ := step_layer_n D univ_7 univ_6 12 (2 ^ 188) 10 11 (by omega) (by omega)
    cert_univ_7 rfl (by decide +kernel) (by decide +kernel) h7
  obtain ⟨b11, h5⟩ := step_layer_n D univ_6 univ_5 11 (2 ^ 158) 11 12 (by omega) (by omega)
    cert_univ_6 rfl (by decide +kernel) (by decide +kernel) h6
  obtain ⟨b10, h4⟩ := step_layer_n D univ_5 univ_4 10 (2 ^ 134) 12 12 (by omega) (by omega)
    cert_univ_5 rfl (by decide +kernel) (by decide +kernel) h5
  obtain ⟨b9, h3⟩ := step_layer_n D univ_4 univ_3 9 (2 ^ 115) 12 12 (by omega) (by omega)
    cert_univ_4 rfl (by decide +kernel) (by decide +kernel) h4
  obtain ⟨b8, h2⟩ := step_layer_n D univ_3 univ_2 8 (2 ^ 100) 12 12 (by omega) (by omega)
    cert_univ_3 rfl (by decide +kernel) (by decide +kernel) h3
  obtain ⟨b7, h1⟩ := step_layer_n D univ_2 univ_1 7 (2 ^ 89) 12 12 (by omega) (by omega)
    cert_univ_2 rfl (by decide +kernel) (by decide +kernel) h2
  obtain ⟨b6, h0⟩ := step_layer_n D univ_1 univ_0 6 (2 ^ 80) 12 12 (by omega) (by omega)
    cert_univ_1 rfl (by decide +kernel) (by decide +kernel) h1
  have b5 := top_layer_n D univ_0 5 (5040 * 2 ^ 61) 12 (by omega) cert_univ_0 rfl h0
  exact ⟨b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩

/-! ## Stage 2 (`K₀ → Q₁`) -/

theorem cert_sf_14 : CascadeBig.checkWindow sf_14 (2 ^ 71) (2 ^ 850) = true :=
  CascadeBig.checkWindow_of_loopK0 _ _ _ 851 (by decide) (by rw [Nat.log2_two_pow])
    (CascadeBig.loopK0_split _ _ _ 431 420 (1) cert_sf_14_s0
      (CascadeBig.loopK0_split _ _ _ 78 342 (1 + 431) cert_sf_14_s1
      (CascadeBig.loopK0_split _ _ _ 82 260 (1 + 431 + 78) cert_sf_14_s2
      cert_sf_14_s3)))

theorem cert_sf_13 : CascadeBig.checkWindow sf_13 (2 ^ 71) (2 ^ 654) = true :=
  CascadeBig.checkWindow_of_loopK0 _ _ _ 655 (by decide) (by rw [Nat.log2_two_pow])
    (CascadeBig.loopK0_split _ _ _ 467 188 (1) cert_sf_13_s0
      cert_sf_13_s1)

theorem cert_sf_12 : CascadeBig.checkWindow sf_12 (2 ^ 71) (2 ^ 550) = true :=
  CascadeBig.checkWindow_of_loopK0 _ _ _ 551 (by decide) (by rw [Nat.log2_two_pow])
    (CascadeBig.loopK0_split _ _ _ 333 218 (1) cert_sf_12_s0
      cert_sf_12_s1)

set_option maxRecDepth 100000 in
/-- Shared Stage 2 ladder (`j = 12..0`, `m = 99, 100`), from the bounds at `j = 13..24` (`sf_12`). -/
theorem sf_12_to_0 {m : ℕ} [NeZero m] (D : MCycleData m) (hm : 25 ≤ m)
    (hcert : ∀ d (hd : d < 12), sf_12.getD d 0 ≤ D.nmin ⟨d + 12 + 1, by omega⟩ + 1) :
    5040 * 2 ^ 61 ≤ D.nmin ⟨0, by omega⟩ ∧
      2 ^ 80 ≤ D.nmin ⟨1, by omega⟩ ∧
      2 ^ 89 ≤ D.nmin ⟨2, by omega⟩ ∧
      2 ^ 100 ≤ D.nmin ⟨3, by omega⟩ ∧
      2 ^ 115 ≤ D.nmin ⟨4, by omega⟩ ∧
      2 ^ 134 ≤ D.nmin ⟨5, by omega⟩ ∧
      2 ^ 158 ≤ D.nmin ⟨6, by omega⟩ ∧
      2 ^ 188 ≤ D.nmin ⟨7, by omega⟩ ∧
      2 ^ 228 ≤ D.nmin ⟨8, by omega⟩ ∧
      2 ^ 273 ≤ D.nmin ⟨9, by omega⟩ ∧
      2 ^ 345 ≤ D.nmin ⟨10, by omega⟩ ∧
      2 ^ 423 ≤ D.nmin ⟨11, by omega⟩ ∧
      2 ^ 550 ≤ D.nmin ⟨12, by omega⟩ := by
  obtain ⟨b12, h11⟩ := step_layer_big D sf_12 sf_11 12 (2 ^ 550) 12 12 (by omega) (by omega)
    cert_sf_12 rfl (by decide +kernel) (by decide +kernel) hcert
  obtain ⟨b11, h10⟩ := step_layer_big D sf_11 sf_10 11 (2 ^ 423) 12 12 (by omega) (by omega)
    cert_sf_11 rfl (by decide +kernel) (by decide +kernel) h11
  obtain ⟨b10, h9⟩ := step_layer_n D sf_10 sf_9 10 (2 ^ 345) 12 12 (by omega) (by omega)
    cert_sf_10 rfl (by decide +kernel) (by decide +kernel) h10
  obtain ⟨b9, h8⟩ := step_layer_n D sf_9 sf_8 9 (2 ^ 273) 12 12 (by omega) (by omega)
    cert_sf_9 rfl (by decide +kernel) (by decide +kernel) h9
  obtain ⟨b8, h7⟩ := step_layer_n D sf_8 sf_7 8 (2 ^ 228) 12 12 (by omega) (by omega)
    cert_sf_8 rfl (by decide +kernel) (by decide +kernel) h8
  obtain ⟨b7, h6⟩ := step_layer_n D sf_7 sf_6 7 (2 ^ 188) 12 12 (by omega) (by omega)
    cert_sf_7 rfl (by decide +kernel) (by decide +kernel) h7
  obtain ⟨b6, h5⟩ := step_layer_n D sf_6 sf_5 6 (2 ^ 158) 12 12 (by omega) (by omega)
    cert_sf_6 rfl (by decide +kernel) (by decide +kernel) h6
  obtain ⟨b5, h4⟩ := step_layer_n D sf_5 sf_4 5 (2 ^ 134) 12 12 (by omega) (by omega)
    cert_sf_5 rfl (by decide +kernel) (by decide +kernel) h5
  obtain ⟨b4, h3⟩ := step_layer_n D sf_4 sf_3 4 (2 ^ 115) 12 12 (by omega) (by omega)
    cert_sf_4 rfl (by decide +kernel) (by decide +kernel) h4
  obtain ⟨b3, h2⟩ := step_layer_n D sf_3 sf_2 3 (2 ^ 100) 12 12 (by omega) (by omega)
    cert_sf_3 rfl (by decide +kernel) (by decide +kernel) h3
  obtain ⟨b2, h1⟩ := step_layer_n D sf_2 sf_1 2 (2 ^ 89) 12 12 (by omega) (by omega)
    cert_sf_2 rfl (by decide +kernel) (by decide +kernel) h2
  obtain ⟨b1, h0⟩ := step_layer_n D sf_1 sf_0 1 (2 ^ 80) 12 12 (by omega) (by omega)
    cert_sf_1 rfl (by decide +kernel) (by decide +kernel) h1
  have b0 := top_layer_n D sf_0 0 (5040 * 2 ^ 61) 12 (by omega) cert_sf_0 rfl h0
  exact ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12⟩

set_option maxRecDepth 100000 in
/-- **Lemma 4.1 for `m = 99` Stage 2 (`K₀ → Q₁`, uncapped shift-free targets).** Given the witness
bounds at `j = 13, …, 24` (`sf_12`), the shared ladder yields the bounds at `j = 0..12`. -/
theorem m99_sf_cascade (D : MCycleData 99)
    (hcert : ∀ d (hd : d < 12), sf_12.getD d 0 ≤ D.nmin ⟨d + 13, by omega⟩ + 1) :
    5040 * 2 ^ 61 ≤ D.nmin 0 ∧
      2 ^ 80 ≤ D.nmin 1 ∧
      2 ^ 89 ≤ D.nmin 2 ∧
      2 ^ 100 ≤ D.nmin 3 ∧
      2 ^ 115 ≤ D.nmin 4 ∧
      2 ^ 134 ≤ D.nmin 5 ∧
      2 ^ 158 ≤ D.nmin 6 ∧
      2 ^ 188 ≤ D.nmin 7 ∧
      2 ^ 228 ≤ D.nmin 8 ∧
      2 ^ 273 ≤ D.nmin 9 ∧
      2 ^ 345 ≤ D.nmin 10 ∧
      2 ^ 423 ≤ D.nmin 11 ∧
      2 ^ 550 ≤ D.nmin 12 :=
  sf_12_to_0 D (by omega) hcert

set_option maxRecDepth 100000 in
/-- **Lemma 4.1 for `m = 100` Stage 2 (`K₀ → Q₁`, uncapped shift-free targets).** Given the witness
bounds at `j = 15, …, 26` (`sf_14`), the windows `j = 14, 13` and the shared ladder yield the bounds
at `j = 0..14`. -/
theorem m100_sf_cascade (D : MCycleData 100)
    (hcert : ∀ d (hd : d < 12), sf_14.getD d 0 ≤ D.nmin ⟨d + 15, by omega⟩ + 1) :
    5040 * 2 ^ 61 ≤ D.nmin 0 ∧
      2 ^ 80 ≤ D.nmin 1 ∧
      2 ^ 89 ≤ D.nmin 2 ∧
      2 ^ 100 ≤ D.nmin 3 ∧
      2 ^ 115 ≤ D.nmin 4 ∧
      2 ^ 134 ≤ D.nmin 5 ∧
      2 ^ 158 ≤ D.nmin 6 ∧
      2 ^ 188 ≤ D.nmin 7 ∧
      2 ^ 228 ≤ D.nmin 8 ∧
      2 ^ 273 ≤ D.nmin 9 ∧
      2 ^ 345 ≤ D.nmin 10 ∧
      2 ^ 423 ≤ D.nmin 11 ∧
      2 ^ 550 ≤ D.nmin 12 ∧
      2 ^ 654 ≤ D.nmin 13 ∧
      2 ^ 850 ≤ D.nmin 14 := by
  obtain ⟨b14, h13⟩ := step_layer_big D sf_14 sf_13 14 (2 ^ 850) 12 12 (by omega) (by omega)
    cert_sf_14 rfl (by decide +kernel) (by decide +kernel) hcert
  obtain ⟨b13, h12⟩ := step_layer_big D sf_13 sf_12 13 (2 ^ 654) 12 12 (by omega) (by omega)
    cert_sf_13 rfl (by decide +kernel) (by decide +kernel) h13
  obtain ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12⟩ := sf_12_to_0 D (by omega) h12
  exact ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14⟩

/-! ## Stage 3 (`Q₁ → …`) -/

/-- **Lemma 4.1 for `m = 99` Stage 3 (`Q₁ → …`).** Given the witness bounds at `j = 1, …, 12`, the
certified window yields `2^75 ≤ D.nmin 0`. -/
theorem m99_q1_cascade (D : MCycleData 99)
    (hcert : ∀ d (hd : d < 12), targets99_q1_1.getD d 0 ≤ D.nmin ⟨d + 1, by omega⟩ + 1) :
    2 ^ 75 ≤ D.nmin 0 :=
  top_layer_n D targets99_q1_1 0 (2 ^ 75) 12 (by omega) cert99_q1_0 rfl hcert

set_option maxRecDepth 100000 in
/-- **Lemma 4.1 for `m = 100` Stage 3 (`Q₁ → …`).** Given the witness bounds at `j = 2, …, 13`, the
two certified windows yield `2^75 ≤ D.nmin 0` and `2^80 ≤ D.nmin 1`. -/
theorem m100_q1_cascade (D : MCycleData 100)
    (hcert : ∀ d (hd : d < 12), targets100_q1_2.getD d 0 ≤ D.nmin ⟨d + 2, by omega⟩ + 1) :
    2 ^ 75 ≤ D.nmin 0 ∧ 2 ^ 80 ≤ D.nmin 1 := by
  obtain ⟨b1, h0⟩ := step_layer_n D targets100_q1_2 targets100_q1_1 1 (2 ^ 80) 12 12 (by omega)
    (by omega) cert100_q1_1 rfl (by decide +kernel) (by decide +kernel) hcert
  have b0 := top_layer_n D targets100_q1_1 0 (2 ^ 75) 12 (by omega) cert100_q1_0 rfl h0
  exact ⟨b0, b1⟩

end CollatzMCycles.Cascade
