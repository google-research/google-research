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

import CoreBig
import Mathlib

/-!
# Verified 2-adic affine-ladder window checker, `BM = 1024` (Lemma 4.1)

`checkWindow targets lo hi = true` certifies that no odd `n₀` with `lo ≤ n₀ < hi` has a
shortcut-orbit whose first `H = targets.size` local minima `n₁, …, n_H` all satisfy
`targets[d] ≤ n_{d+1} + 1`.  The algorithm enumerates residue classes of
`a₀ := (n₀+1) / 2^{ν₂(n₀+1)}` and uses the exact affine recurrence
`2^{E_d} (n_d + 1) = 3^{K_d} a₀ + R_d` (paper, Lemma 4.1).  The soundness theorem
`checkWindow_sound` is proved without `native_decide`; the C++ prover is not trusted.

The proof is a *per-element* argument: for every admissible `n₀` we follow the unique
branch of the search tree determined by `n₀`'s own valuations `k_d = ν₂(n_d+1)`,
`l_d = ν₂(y_d)` and show that `n₀` is either pruned by a target, rolled out explicitly,
or passed to a child node (induction).  No invariant about the search state is needed
other than the trivial `P = 3^K`, `invP·P ≡ 1 [MOD 2^BM]`.
-/

namespace CollatzMCycles.CascadeBig

/-! ## Soundness -/

/-! ### `ctz` -/

theorem ctz_spec (c : ℕ) (hc : c ≠ 0) :
    c = 2 ^ ctz c * (c / 2 ^ ctz c) ∧ Odd (c / 2 ^ ctz c) := by
  induction c using Nat.strong_induction_on with
  | _ c ih =>
    rw [ctz]
    split_ifs with h
    · rcases h with h | h
      · exact absurd h hc
      · simp [Nat.odd_iff, h]
    · have h2 : c % 2 = 0 := by omega
      have hpos : 0 < c := Nat.pos_of_ne_zero hc
      have hlt : c / 2 < c := Nat.div_lt_self hpos (by norm_num)
      have hne : c / 2 ≠ 0 := by omega
      obtain ⟨h1, h3⟩ := ih (c / 2) hlt hne
      have hdiv : c / 2 ^ (1 + ctz (c / 2)) = c / 2 / 2 ^ ctz (c / 2) := by
        rw [Nat.div_div_eq_div_mul, pow_add, pow_one, mul_comm]
      refine ⟨?_, by rw [hdiv]; exact h3⟩
      rw [hdiv, pow_add, pow_one, mul_assoc, ← h1]; omega

theorem ctz_eq_of_eq {c k a : ℕ} (hc : c = 2 ^ k * a) (ha : Odd a) : ctz c = k := by
  induction k generalizing c with
  | zero =>
    subst hc; rw [ctz]; simp [Nat.odd_iff.mp ha]
  | succ k ih =>
    have ha0 : a ≠ 0 := by rintro rfl; exact absurd ha (by decide)
    have hne : c ≠ 0 := by rw [hc]; positivity
    have hc2 : c = (2 ^ k * a) * 2 := by rw [hc]; ring
    have hev : c % 2 = 0 := by rw [hc2]; simp
    have hdiv : c / 2 = 2 ^ k * a := by rw [hc2]; exact Nat.mul_div_cancel _ two_pos
    rw [ctz, dite_eq_right (by omega), hdiv, ih rfl]; omega

theorem two_pow_ctz_le (c : ℕ) (hc : c ≠ 0) : 2 ^ ctz c ≤ c := by
  obtain ⟨h1, h2⟩ := ctz_spec c hc
  have : 1 ≤ c / 2 ^ ctz c := h2.pos
  calc 2 ^ ctz c = 2 ^ ctz c * 1 := (mul_one _).symm
    _ ≤ 2 ^ ctz c * (c / 2 ^ ctz c) := Nat.mul_le_mul_left _ this
    _ = c := h1.symm

theorem ctz_le_log2 (c : ℕ) (hc : c ≠ 0) : ctz c ≤ Nat.log2 c :=
  (Nat.le_log2 hc).mpr (two_pow_ctz_le c hc)

theorem ctz_pos_of_even (c : ℕ) (hc : c ≠ 0) (he : Even c) : 1 ≤ ctz c := by
  rw [ctz]; split_ifs with h
  · rcases h with h | h
    · exact absurd h hc
    · exact absurd (Nat.even_iff.mp he) (by omega)
  · omega

/-! ### `stepC` -/

theorem ypk_add_one (c : ℕ) (hc : c ≠ 0) : ypk c + 1 = 3 ^ ctz c * (c / 2 ^ ctz c) := by
  unfold ypk
  have : 1 ≤ 3 ^ ctz c * (c / 2 ^ ctz c) :=
    Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero (by positivity) (ctz_spec c hc).2.pos.ne')
  omega

theorem ypk_ne_zero (c : ℕ) (hc : 2 ≤ c) : ypk c ≠ 0 := by
  have hc0 : c ≠ 0 := by omega
  have h := ypk_add_one c hc0
  obtain ⟨h1, h2⟩ := ctz_spec c hc0
  intro h0
  rw [h0] at h
  -- 3^k * a = 1 ⇒ k = 0 ∧ a = 1 ⇒ c = 1
  have ha : c / 2 ^ ctz c = 1 := by
    have := Nat.eq_one_of_mul_eq_one_left h.symm
    exact this
  have hk : 3 ^ ctz c = 1 := Nat.eq_one_of_mul_eq_one_right h.symm
  have hk0 : ctz c = 0 := by
    rcases Nat.eq_zero_or_pos (ctz c) with h' | h'
    · exact h'
    · exact absurd hk (by have := Nat.one_lt_pow h'.ne' (by norm_num : 1 < 3); omega)
  rw [hk0, pow_zero, Nat.div_one] at ha
  omega

theorem stepC_spec (c : ℕ) (hc : 2 ≤ c) : 2 ≤ stepC c ∧ Even (stepC c) := by
  unfold stepC
  have hy := ypk_ne_zero c hc
  obtain ⟨-, hodd⟩ := ctz_spec (ypk c) hy
  refine ⟨by have := hodd.pos; omega, ?_⟩
  exact hodd.add_one

/-! ### Trajectory of a fixed start `c₀ = n₀ + 1` -/

/-- `cseq c₀ d = n_d + 1`: the `d`-th local minimum plus one. -/
def cseq (c₀ : ℕ) (d : ℕ) : ℕ := stepC^[d] c₀

theorem cseq_zero (c₀ : ℕ) : cseq c₀ 0 = c₀ := rfl
theorem cseq_succ (c₀ d : ℕ) : cseq c₀ (d + 1) = stepC (cseq c₀ d) :=
  Function.iterate_succ_apply' _ _ _

theorem cseq_spec {c₀ : ℕ} (h2 : 2 ≤ c₀) (he : Even c₀) (d : ℕ) :
    2 ≤ cseq c₀ d ∧ Even (cseq c₀ d) := by
  induction d with
  | zero => exact ⟨h2, he⟩
  | succ d ih => rw [cseq_succ]; exact stepC_spec _ ih.1

/-- Node state along the trajectory of `c₀`. -/
structure St where
  K : ℕ
  s : ℕ
  qm : ℕ

/-- The node state determined by `c₀`'s own valuations at level `d`. -/
def st (c₀ : ℕ) : ℕ → St
  | 0 => ⟨ctz c₀, 0, 0⟩
  | d + 1 =>
    let p := st c₀ d
    let l := ctz (ypk (cseq c₀ d))
    let k := ctz (cseq c₀ (d + 1))
    ⟨p.K + k, p.s + l + k, 3 ^ k * (p.qm + 2 ^ (p.s + l) - 2 ^ p.s)⟩

/-- `a₀ = (n₀ + 1) / 2^{ν₂(n₀+1)}`. -/
def a0 (c₀ : ℕ) : ℕ := c₀ / 2 ^ ctz c₀

/-- The exact affine identity `2^s (y_d + 1) = 3^K a₀ + qm` (paper, Lemma 4.1 proof). -/
theorem st_identity {c₀ : ℕ} (h2 : 2 ≤ c₀) (he : Even c₀) (d : ℕ) :
    2 ^ (st c₀ d).s * (ypk (cseq c₀ d) + 1) = 3 ^ (st c₀ d).K * a0 c₀ + (st c₀ d).qm := by
  induction d with
  | zero =>
    simp only [st, cseq_zero, a0, pow_zero, one_mul, add_zero]
    exact ypk_add_one c₀ (by omega)
  | succ d ih =>
    obtain ⟨hc2, _⟩ := cseq_spec h2 he d
    obtain ⟨hc2', _⟩ := cseq_spec h2 he (d + 1)
    simp only [st]
    set p := st c₀ d with hp
    set c := cseq c₀ d with hc
    set c' := cseq c₀ (d + 1) with hc'
    set y := ypk c with hy
    set l := ctz y with hl
    set k' := ctz c' with hk'
    have hyne : y ≠ 0 := ypk_ne_zero c hc2
    obtain ⟨hy1, -⟩ := ctz_spec y hyne
    obtain ⟨hc'1, -⟩ := ctz_spec c' (by omega)
    have hstep : c' = y / 2 ^ l + 1 := by rw [hc', cseq_succ]; rfl
    have hy'' := ypk_add_one c' (by omega)
    rw [hy'']
    have hle : 2 ^ p.s ≤ 2 ^ (p.s + l) := Nat.pow_le_pow_right (by norm_num) (by omega)
    have hle' : 2 ^ p.s ≤ p.qm + 2 ^ (p.s + l) := by omega
    have hih : 2 ^ p.s * y + 2 ^ p.s = 3 ^ p.K * a0 c₀ + p.qm := by
      rw [← ih]; ring
    set y' := y / 2 ^ l
    set a' := c' / 2 ^ k'
    zify [hle'] at hih hy1 hc'1 hstep ⊢
    rw [pow_add, pow_add, pow_add]
    linear_combination (-((2:ℤ) ^ p.s * 2 ^ l * 3 ^ k')) * hc'1 + ((2:ℤ) ^ p.s * 2 ^ l * 3 ^ k') * hstep
      + (-((3:ℤ) ^ k' * 2 ^ p.s)) * hy1 + (3:ℤ) ^ k' * hih

/-! ### Residue-class helpers -/

theorem mod_sub_eq_of_le {N lo r a : ℕ} (hN : 0 < N) (hlo : lo ≤ a) (ha : a % N = r % N) :
    (a - lo) % N = (r % N + N - lo % N) % N := by
  have hle : lo % N ≤ r % N + N := by have := Nat.mod_lt lo hN; omega
  rw [← ZMod.natCast_eq_natCast_iff', Nat.cast_sub hlo, Nat.cast_sub hle]
  push_cast
  rw [ZMod.natCast_mod, ZMod.natCast_mod, ZMod.natCast_self,
    (ZMod.natCast_eq_natCast_iff' a r N).mpr ha]
  ring

theorem mod_sub_eq_of_le' {N hi r a : ℕ} (hN : 0 < N) (hhi : a ≤ hi) (ha : a % N = r % N) :
    (hi - a) % N = (hi % N + N - r % N) % N := by
  have hle : r % N ≤ hi % N + N := by have := Nat.mod_lt r hN; omega
  rw [← ZMod.natCast_eq_natCast_iff', Nat.cast_sub hhi, Nat.cast_sub hle]
  push_cast
  rw [ZMod.natCast_mod, ZMod.natCast_mod, ZMod.natCast_self,
    (ZMod.natCast_eq_natCast_iff' a r N).mpr ha]
  ring

theorem nextInClass_le {lo r e a : ℕ} (hlo : lo ≤ a) (ha : a % 2 ^ e = r % 2 ^ e) :
    nextInClass lo r e ≤ a := by
  unfold nextInClass
  have h := mod_sub_eq_of_le (Nat.two_pow_pos e) hlo ha
  have := Nat.mod_le (a - lo) (2 ^ e)
  omega

theorem le_lastInClass {hi r e a : ℕ} (hhi : a ≤ hi) (ha : a % 2 ^ e = r % 2 ^ e) :
    a ≤ lastInClass hi r e := by
  unfold lastInClass
  have h := mod_sub_eq_of_le' (Nat.two_pow_pos e) hhi ha
  have := Nat.mod_le (hi - a) (2 ^ e)
  omega

theorem nextInClass_mod (lo r e : ℕ) : nextInClass lo r e % 2 ^ e = r % 2 ^ e := by
  unfold nextInClass
  have hN := Nat.two_pow_pos e
  have hle : lo % 2 ^ e ≤ r % 2 ^ e + 2 ^ e := by have := Nat.mod_lt lo hN; omega
  have hz : ((2 ^ e : ℕ) : ZMod (2 ^ e)) = 0 := ZMod.natCast_self _
  rw [← ZMod.natCast_eq_natCast_iff', Nat.cast_add, ZMod.natCast_mod, Nat.cast_sub hle]
  push_cast at hz ⊢
  rw [ZMod.natCast_mod r (2 ^ e), ZMod.natCast_mod lo (2 ^ e)]
  linear_combination hz

theorem eq_nextInClass_of_lt {lo hi r e a : ℕ} (hlo : lo ≤ a) (hhi : a ≤ hi)
    (hsmall : hi - lo < 2 ^ e) (ha : a % 2 ^ e = r % 2 ^ e) : a = nextInClass lo r e := by
  unfold nextInClass
  have h := mod_sub_eq_of_le (Nat.two_pow_pos e) hlo ha
  have := Nat.mod_eq_of_lt (show a - lo < 2 ^ e by omega)
  omega

/-- Elements of the class `{a ∈ [lo', hi'] : a ≡ lo' [MOD 2^e]}` are `lo' + i·2^e`, `i ≤ (hi'-lo')/2^e`. -/
theorem exists_index {lo' hi' e a : ℕ} (hlo : lo' ≤ a) (hhi : a ≤ hi')
    (ha : a % 2 ^ e = lo' % 2 ^ e) :
    ∃ i, i < (hi' - lo') / 2 ^ e + 1 ∧ a = lo' + i * 2 ^ e := by
  have hN := Nat.two_pow_pos e
  have h := mod_sub_eq_of_le hN hlo ha
  have h0 : (a - lo') % 2 ^ e = 0 := by
    rw [h]; have := Nat.mod_lt lo' hN
    rw [show lo' % 2 ^ e + 2 ^ e - lo' % 2 ^ e = 2 ^ e by omega]; exact Nat.mod_self _
  refine ⟨(a - lo') / 2 ^ e, ?_, ?_⟩
  · have := Nat.div_le_div_right (c := 2 ^ e) (show a - lo' ≤ hi' - lo' by omega); omega
  · have := Nat.div_add_mod (a - lo') (2 ^ e)
    rw [h0, add_zero] at this
    rw [mul_comm]; omega

/-! ### Solving the Hensel congruences -/

theorem solve0 {e P invP a R : ℕ} (he : e ≤ BM) (hinv : invP * P ≡ 1 [MOD 2 ^ BM])
    (h : 2 ^ e ∣ P * a + R) :
    a % 2 ^ e = ((2 ^ BM - R % 2 ^ BM) * invP % 2 ^ BM) % 2 ^ e := by
  have hdvd : 2 ^ e ∣ 2 ^ BM := Nat.pow_dvd_pow 2 he
  rw [← ZMod.natCast_eq_natCast_iff']
  have h1 : ((P * a + R : ℕ) : ZMod (2 ^ e)) = 0 := (ZMod.natCast_eq_zero_iff _ _).mpr h
  have h2 : ((invP * P : ℕ) : ZMod (2 ^ e)) = ((1 : ℕ) : ZMod (2 ^ e)) :=
    (ZMod.natCast_eq_natCast_iff _ _ _).mpr (hinv.of_dvd hdvd)
  have h3 : ((2 ^ BM : ℕ) : ZMod (2 ^ e)) = 0 := (ZMod.natCast_eq_zero_iff _ _).mpr hdvd
  have h4 : (((2 ^ BM - R % 2 ^ BM) * invP % 2 ^ BM : ℕ) : ZMod (2 ^ e)) =
      (((2 ^ BM - R % 2 ^ BM) * invP : ℕ) : ZMod (2 ^ e)) :=
    (ZMod.natCast_eq_natCast_iff _ _ _).mpr ((Nat.mod_modEq _ _).of_dvd hdvd)
  have h5 : ((R % 2 ^ BM : ℕ) : ZMod (2 ^ e)) = (R : ZMod (2 ^ e)) :=
    (ZMod.natCast_eq_natCast_iff _ _ _).mpr ((Nat.mod_modEq _ _).of_dvd hdvd)
  rw [h4, Nat.cast_mul, Nat.cast_sub (Nat.mod_lt _ (by positivity)).le, h3, h5]
  push_cast at h1 h2 ⊢
  linear_combination (invP : ZMod (2 ^ e)) * h1 - (a : ZMod (2 ^ e)) * h2

theorem odd_of_modEq_one {invP P : ℕ} (hBM : 1 ≤ BM) (hinv : invP * P ≡ 1 [MOD 2 ^ BM]) :
    Odd invP := by
  have h2 : invP * P ≡ 1 [MOD 2] := hinv.of_dvd (by
    calc 2 = 2 ^ 1 := (pow_one 2).symm
      _ ∣ 2 ^ BM := Nat.pow_dvd_pow 2 hBM)
  have : Odd (invP * P) := by rw [Nat.odd_iff]; exact h2
  exact (Nat.odd_mul.mp this).1

theorem solve1 {sn P invP a R : ℕ} (he : sn + 1 ≤ BM) (hinv : invP * P ≡ 1 [MOD 2 ^ BM])
    (h : (P * a + R) % 2 ^ (sn + 1) = 2 ^ sn % 2 ^ (sn + 1)) :
    a % 2 ^ (sn + 1) = ((2 ^ BM - R % 2 ^ BM) * invP % 2 ^ BM + 2 ^ sn) % 2 ^ (sn + 1) := by
  have hdvd : 2 ^ (sn + 1) ∣ 2 ^ BM := Nat.pow_dvd_pow 2 he
  obtain ⟨w, hw⟩ := odd_of_modEq_one (by omega) hinv
  rw [← ZMod.natCast_eq_natCast_iff']
  have h1 : ((P * a + R : ℕ) : ZMod (2 ^ (sn + 1))) = ((2 ^ sn : ℕ) : ZMod (2 ^ (sn + 1))) :=
    (ZMod.natCast_eq_natCast_iff' _ _ _).mpr h
  have h2 : ((invP * P : ℕ) : ZMod (2 ^ (sn + 1))) = ((1 : ℕ) : ZMod (2 ^ (sn + 1))) :=
    (ZMod.natCast_eq_natCast_iff _ _ _).mpr (hinv.of_dvd hdvd)
  have h3 : ((2 ^ BM : ℕ) : ZMod (2 ^ (sn + 1))) = 0 := (ZMod.natCast_eq_zero_iff _ _).mpr hdvd
  have h4 : (((2 ^ BM - R % 2 ^ BM) * invP % 2 ^ BM : ℕ) : ZMod (2 ^ (sn + 1))) =
      (((2 ^ BM - R % 2 ^ BM) * invP : ℕ) : ZMod (2 ^ (sn + 1))) :=
    (ZMod.natCast_eq_natCast_iff _ _ _).mpr ((Nat.mod_modEq _ _).of_dvd hdvd)
  have h5 : ((R % 2 ^ BM : ℕ) : ZMod (2 ^ (sn + 1))) = (R : ZMod (2 ^ (sn + 1))) :=
    (ZMod.natCast_eq_natCast_iff _ _ _).mpr ((Nat.mod_modEq _ _).of_dvd hdvd)
  have hz : ((2 ^ (sn + 1) : ℕ) : ZMod (2 ^ (sn + 1))) = 0 := ZMod.natCast_self _
  have hw' : ((invP : ℕ) : ZMod (2 ^ (sn + 1))) = ((2 * w + 1 : ℕ) : ZMod (2 ^ (sn + 1))) := by
    rw [hw]
  rw [Nat.cast_add, h4, Nat.cast_mul, Nat.cast_sub (Nat.mod_lt _ (by positivity)).le, h3, h5]
  push_cast at h1 h2 hz hw' ⊢
  linear_combination (invP : ZMod (2 ^ (sn + 1))) * h1 - (a : ZMod (2 ^ (sn + 1))) * h2
    + (2 : ZMod (2 ^ (sn + 1))) ^ sn * hw' + (w : ZMod (2 ^ (sn + 1))) * hz

/-! ### Soundness of the search -/

theorem ypk_even (c : ℕ) (hc : c ≠ 0) : Even (ypk c) := by
  have h := ypk_add_one c hc
  have hodd : Odd (3 ^ ctz c * (c / 2 ^ ctz c)) :=
    (Odd.pow (by decide)).mul (ctz_spec c hc).2
  rw [← h] at hodd
  exact Nat.not_odd_iff_even.mp (Nat.odd_add_one.mp hodd)

theorem inv3_spec : inv3 * 3 ≡ 1 [MOD 2 ^ BM] := by
  unfold Nat.ModEq inv3 BM; decide +kernel

/-- `n₀ = c₀ − 1` is eliminated: some target fails. -/
def Elim (targets : Array ℕ) (c₀ : ℕ) : Prop :=
  ∃ d, ∃ hd : d < targets.size, stepC^[d + 1] c₀ < targets[d]

/-- Checker-state invariant. -/
def Wf (nd : Node) : Prop := nd.P = 3 ^ nd.K ∧ nd.invP * nd.P ≡ 1 [MOD 2 ^ BM]

/-- `c₀` belongs to node `nd`: `a₀` in the range and the node state is `c₀`'s own state. -/
def Good (nd : Node) (c₀ : ℕ) : Prop :=
  2 ≤ c₀ ∧ Even c₀ ∧ nd.lo ≤ a0 c₀ ∧ a0 c₀ ≤ nd.hi ∧ st c₀ nd.j = ⟨nd.K, nd.s, nd.qm⟩

/-- A node procedure is sound: `true` eliminates every member of the node. -/
def Sound (targets : Array ℕ) (f : Node → Bool) : Prop :=
  ∀ nd, Wf nd → nd.j < targets.size → f nd = true → ∀ c₀, Good nd c₀ → Elim targets c₀

theorem getD_eq {targets : Array ℕ} {d : ℕ} (hd : d < targets.size) :
    targets.getD d 0 = targets[d] := by
  simp [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem hd]

theorem elim_of_lt {targets : Array ℕ} {c₀ j : ℕ} (hj : j < targets.size)
    (h : cseq c₀ (j + 1) < targets.getD j 0) : Elim targets c₀ :=
  ⟨j, hj, by rw [getD_eq hj] at h; exact h⟩

theorem rolloutC_sound (targets : Array ℕ) (c₀ : ℕ) :
    ∀ fuel j c, rolloutC targets fuel j c = true → j < targets.size →
      c = cseq c₀ (j + 1) → Elim targets c₀ := by
  intro fuel
  induction fuel with
  | zero => intro j c h; simp [rolloutC] at h
  | succ fuel ih =>
    intro j c h hj hc
    by_cases h1 : c < targets.getD j 0
    · exact elim_of_lt hj (hc ▸ h1)
    · by_cases h2 : targets.size ≤ j + 1
      · rw [rolloutC, ite_eq_right h1, ite_eq_left h2] at h; exact absurd h (by simp)
      · rw [rolloutC, ite_eq_right h1, ite_eq_right h2] at h
        exact ih (j + 1) (stepC c) h (by omega) (by rw [hc]; exact (cseq_succ c₀ (j + 1)).symm)

theorem rolloutAll_sound (targets : Array ℕ) (j P R E lo' b1 : ℕ) :
    ∀ cnt, rolloutAll targets j P R E lo' b1 cnt = true → ∀ i, i < cnt →
      rolloutC targets (targets.size - j) j ((P * (lo' + i * 2 ^ b1) + R) / 2 ^ E) = true := by
  intro cnt
  induction cnt with
  | zero => intro _ i hi; omega
  | succ cnt ih =>
    intro h i hi
    unfold rolloutAll at h
    rw [Bool.and_eq_true] at h
    rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hi | rfl
    · exact ih h.2 i hi
    · exact h.1

/-- With `l = ν₂(y_j)`, `E = s + l`: `2^E · c_{j+1} = P a₀ + (qm + 2^E − 2^s)`. -/
theorem level_identity {c₀ : ℕ} (h2 : 2 ≤ c₀) (he : Even c₀) (j : ℕ) :
    2 ^ ((st c₀ j).s + ctz (ypk (cseq c₀ j))) * cseq c₀ (j + 1) =
      3 ^ (st c₀ j).K * a0 c₀ +
        ((st c₀ j).qm + 2 ^ ((st c₀ j).s + ctz (ypk (cseq c₀ j))) - 2 ^ (st c₀ j).s) := by
  have hid := st_identity h2 he j
  obtain ⟨hc2, -⟩ := cseq_spec h2 he j
  have hstep : cseq c₀ (j + 1) = ypk (cseq c₀ j) / 2 ^ ctz (ypk (cseq c₀ j)) + 1 := by
    rw [cseq_succ]; rfl
  rw [hstep]
  set y := ypk (cseq c₀ j) with hy
  set l := ctz y with hl
  set s := (st c₀ j).s with hs
  have hyne : y ≠ 0 := ypk_ne_zero _ hc2
  obtain ⟨hy1, -⟩ := ctz_spec y hyne
  have hle : 2 ^ s ≤ 2 ^ (s + l) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hle' : 2 ^ s ≤ (st c₀ j).qm + 2 ^ (s + l) := by omega
  set y' := y / 2 ^ l
  zify [hle'] at hid hy1 ⊢
  rw [pow_add]
  linear_combination hid - (2 : ℤ) ^ s * hy1

theorem lt_Ln_elim {P R t E a c' : ℕ} (hP : 0 < P) (hc : 2 ^ E * c' = P * a + R)
    (hlt : a < lnBound P R t E) : c' < t := by
  unfold lnBound at hlt
  split_ifs at hlt with hR
  · have h1 : (a + 1) * P ≤ t * 2 ^ E - R + P - 1 := (Nat.le_div_iff_mul_le hP).mp hlt
    have h3 : (a + 1) * P = P * a + P := by ring
    have h2 : P * a + R < t * 2 ^ E := by omega
    have h4 : 2 ^ E * c' < 2 ^ E * t := by rw [hc, mul_comm (2 ^ E) t]; exact h2
    exact Nat.lt_of_mul_lt_mul_left h4
  · omega

theorem wf_child {nd : Node} (hwf : Wf nd) (kn sn qm lo hi : ℕ) :
    Wf { j := nd.j + 1, K := nd.K + kn, P := nd.P * 3 ^ kn, s := sn, qm := qm,
         invP := nd.invP * inv3 ^ kn % M, lo := lo, hi := hi } := by
  refine ⟨by simp only; rw [hwf.1, pow_add], ?_⟩
  simp only
  unfold M
  calc nd.invP * inv3 ^ kn % 2 ^ BM * (nd.P * 3 ^ kn)
      ≡ nd.invP * inv3 ^ kn * (nd.P * 3 ^ kn) [MOD 2 ^ BM] := (Nat.mod_modEq _ _).mul_right _
    _ = (nd.invP * nd.P) * (inv3 * 3) ^ kn := by ring
    _ ≡ 1 * 1 ^ kn [MOD 2 ^ BM] := hwf.2.mul (inv3_spec.pow kn)
    _ = 1 := by simp

theorem bodyK_sound {targets : Array ℕ} {recur : Node → Bool} (hS : Sound targets recur)
    {nd : Node} (hwf : Wf nd) (hj : nd.j + 1 < targets.size)
    {c₀ : ℕ} (h2 : 2 ≤ c₀) (he : Even c₀) (hst : st c₀ nd.j = ⟨nd.K, nd.s, nd.qm⟩)
    {E R ba lo' hi' kn : ℕ}
    (hE : E = nd.s + ctz (ypk (cseq c₀ nd.j))) (hR : R = nd.qm + 2 ^ E - 2 ^ nd.s)
    (hba : ba = (2 ^ BM - R % 2 ^ BM) * nd.invP % 2 ^ BM)
    (hlo : lo' ≤ a0 c₀) (hhi : a0 c₀ ≤ hi')
    (hc : 2 ^ E * cseq c₀ (nd.j + 1) = nd.P * a0 c₀ + R)
    (hkn : ctz (cseq c₀ (nd.j + 1)) = kn) (hBM : E + kn + 1 ≤ BM)
    (h : bodyK recur targets nd E R ba lo' hi' kn = true) : Elim targets c₀ := by
  obtain ⟨hc'2, hc'even⟩ := cseq_spec h2 he (nd.j + 1)
  obtain ⟨hc'1, hodd⟩ := ctz_spec (cseq c₀ (nd.j + 1)) (by omega)
  have hcdiv : (nd.P * a0 c₀ + R) / 2 ^ E = cseq c₀ (nd.j + 1) := by
    rw [← hc]; exact Nat.mul_div_cancel_left _ (by positivity)
  -- the congruence `P a₀ + R ≡ 2^sn [MOD 2^(sn+1)]`
  obtain ⟨w, hw⟩ := hodd
  rw [hw, hkn] at hc'1
  have hmod0 : (nd.P * a0 c₀ + R) % 2 ^ (E + kn + 1) = 2 ^ (E + kn) % 2 ^ (E + kn + 1) := by
    have : nd.P * a0 c₀ + R = 2 ^ (E + kn) + 2 ^ (E + kn + 1) * w := by
      rw [← hc, hc'1]; ring
    rw [this, Nat.add_mul_mod_self_left]
  have hmod := solve1 hBM hwf.2 hmod0
  rw [← hba] at hmod
  have hlo2 : nextInClass lo' (ba + 2 ^ (E + kn)) (E + kn + 1) ≤ a0 c₀ := nextInClass_le hlo hmod
  have hhi2 : a0 c₀ ≤ lastInClass hi' (ba + 2 ^ (E + kn)) (E + kn + 1) := le_lastInClass hhi hmod
  have hmod' : a0 c₀ % 2 ^ (E + kn + 1) =
      nextInClass lo' (ba + 2 ^ (E + kn)) (E + kn + 1) % 2 ^ (E + kn + 1) := by
    rw [hmod, nextInClass_mod]
  simp only [bodyK] at h
  split_ifs at h with hC hD
  · exfalso; omega
  · obtain ⟨i, hi, hai⟩ := exists_index hlo2 hhi2 hmod'
    have h' := rolloutAll_sound targets _ _ _ _ _ _ _ h i hi
    rw [← hai, hcdiv] at h'
    exact rolloutC_sound targets c₀ _ _ _ h' (by omega) rfl
  · refine hS _ (wf_child hwf _ _ _ _ _) (by simpa using hj) h c₀ ⟨h2, he, hlo2, hhi2, ?_⟩
    simp only [st]
    rw [hst]
    subst hE hR hkn
    rfl

theorem loopK_sound {targets : Array ℕ} {recur : Node → Bool} (hS : Sound targets recur)
    {nd : Node} (hwf : Wf nd) (hj : nd.j + 1 < targets.size)
    {c₀ : ℕ} (h2 : 2 ≤ c₀) (he : Even c₀) (hst : st c₀ nd.j = ⟨nd.K, nd.s, nd.qm⟩)
    {E R ba lo' hi' : ℕ}
    (hE : E = nd.s + ctz (ypk (cseq c₀ nd.j))) (hR : R = nd.qm + 2 ^ E - 2 ^ nd.s)
    (hba : ba = (2 ^ BM - R % 2 ^ BM) * nd.invP % 2 ^ BM)
    (hlo : lo' ≤ a0 c₀) (hhi : a0 c₀ ≤ hi')
    (hc : 2 ^ E * cseq c₀ (nd.j + 1) = nd.P * a0 c₀ + R) :
    ∀ fuel kn, loopK recur targets nd E R ba lo' hi' fuel kn = true →
      kn ≤ ctz (cseq c₀ (nd.j + 1)) → ctz (cseq c₀ (nd.j + 1)) < kn + fuel →
      Elim targets c₀ := by
  obtain ⟨hc'2, hc'even⟩ := cseq_spec h2 he (nd.j + 1)
  obtain ⟨hc'1, -⟩ := ctz_spec (cseq c₀ (nd.j + 1)) (by omega)
  have hcdiv : (nd.P * a0 c₀ + R) / 2 ^ E = cseq c₀ (nd.j + 1) := by
    rw [← hc]; exact Nat.mul_div_cancel_left _ (by positivity)
  -- for `kn ≤ ν₂(c_{j+1})`: `a₀ ≡ ba [MOD 2^min(E+kn, BM)]`
  have key : ∀ kn, kn ≤ ctz (cseq c₀ (nd.j + 1)) →
      a0 c₀ % 2 ^ min (E + kn) BM = ba % 2 ^ min (E + kn) BM := by
    intro kn hkn
    have hdvd : 2 ^ min (E + kn) BM ∣ nd.P * a0 c₀ + R := by
      rw [← hc]
      refine (Nat.pow_dvd_pow 2 (min_le_left _ _)).trans ?_
      rw [pow_add]
      exact Nat.mul_dvd_mul (dvd_refl _)
        ((Nat.pow_dvd_pow 2 hkn).trans (Dvd.intro _ hc'1.symm))
    have := solve0 (min_le_right _ _) hwf.2 hdvd
    rw [← hba] at this; exact this
  intro fuel
  induction fuel with
  | zero => intro kn h hkn hlt; omega
  | succ fuel ih =>
    intro kn h hkn hlt
    simp only [loopK] at h
    split_ifs at h with hA hA2 hB
    · have hao := eq_nextInClass_of_lt hlo hhi hA (key kn hkn)
      rw [← hao, hcdiv] at h
      exact rolloutC_sound targets c₀ _ _ _ h (by omega) rfl
    · exfalso
      have hao := eq_nextInClass_of_lt hlo hhi hA (key kn hkn)
      exact hA2 (hao ▸ hhi)
    · rw [Bool.and_eq_true] at h
      rcases Nat.lt_or_eq_of_le hkn with hlt' | heq
      · exact ih (kn + 1) h.2 hlt' (by omega)
      · exact bodyK_sound hS hwf hj h2 he hst hE hR hba hlo hhi hc heq.symm (by omega) h.1

theorem bodyL_sound {targets : Array ℕ} {recur : Node → Bool} (hS : Sound targets recur)
    {nd : Node} (hwf : Wf nd) (hj : nd.j < targets.size)
    {c₀ : ℕ} (h2 : 2 ≤ c₀) (he : Even c₀) (hst : st c₀ nd.j = ⟨nd.K, nd.s, nd.qm⟩)
    (hlo : nd.lo ≤ a0 c₀) (hhi : a0 c₀ ≤ nd.hi) {l : ℕ} (hl : l = ctz (ypk (cseq c₀ nd.j)))
    (h : bodyL recur targets nd (targets.getD nd.j 0) l = true) : Elim targets c₀ := by
  have hP : 0 < nd.P := by rw [hwf.1]; positivity
  have hc : 2 ^ (nd.s + l) * cseq c₀ (nd.j + 1) =
      nd.P * a0 c₀ + (nd.qm + 2 ^ (nd.s + l) - 2 ^ nd.s) := by
    have := level_identity h2 he nd.j
    rw [hst] at this
    rw [hl, hwf.1]; exact this
  obtain ⟨hc'2, hc'even⟩ := cseq_spec h2 he (nd.j + 1)
  have hcdiv : (nd.P * a0 c₀ + (nd.qm + 2 ^ (nd.s + l) - 2 ^ nd.s)) / 2 ^ (nd.s + l) =
      cseq c₀ (nd.j + 1) := by
    rw [← hc]; exact Nat.mul_div_cancel_left _ (by positivity)
  simp only [bodyL] at h
  set E := nd.s + l with hE
  set R := nd.qm + 2 ^ E - 2 ^ nd.s with hR
  set ba := (2 ^ BM - R % 2 ^ BM) * nd.invP % 2 ^ BM with hba
  set t := targets.getD nd.j 0 with ht
  -- pruned by the target?
  by_cases hLn : a0 c₀ < lnBound nd.P R t E
  · exact elim_of_lt hj (lt_Ln_elim hP hc hLn)
  have hlo1 : max nd.lo (lnBound nd.P R t E) ≤ a0 c₀ := max_le hlo (not_lt.mp hLn)
  -- `a₀ ≡ ba [MOD 2^min(E+1, BM)]` since `c_{j+1}` is even
  have hmod : a0 c₀ % 2 ^ min (E + 1) BM = ba % 2 ^ min (E + 1) BM := by
    have hdvd : 2 ^ min (E + 1) BM ∣ nd.P * a0 c₀ + R := by
      rw [← hc]
      refine (Nat.pow_dvd_pow 2 (min_le_left _ _)).trans ?_
      rw [pow_add, pow_one]
      exact Nat.mul_dvd_mul (dvd_refl _) (even_iff_two_dvd.mp hc'even)
    exact solve0 (min_le_right _ _) hwf.2 hdvd
  have hlo' : nextInClass (max nd.lo (lnBound nd.P R t E)) ba (min (E + 1) BM) ≤ a0 c₀ :=
    nextInClass_le hlo1 hmod
  have hhi' : a0 c₀ ≤ lastInClass nd.hi ba (min (E + 1) BM) := le_lastInClass hhi hmod
  have hmod' : a0 c₀ % 2 ^ min (E + 1) BM =
      nextInClass (max nd.lo (lnBound nd.P R t E)) ba (min (E + 1) BM) % 2 ^ min (E + 1) BM := by
    rw [hmod, nextInClass_mod]
  split_ifs at h with hC hJ hD
  · exfalso; omega
  · obtain ⟨i, hi, hai⟩ := exists_index hlo' hhi' hmod'
    have h' := rolloutAll_sound targets _ _ _ _ _ _ _ h i hi
    rw [← hai, hcdiv] at h'
    exact rolloutC_sound targets c₀ _ _ _ h' hj rfl
  · have hJ := not_le.mp hJ
    have hk1 : 1 ≤ ctz (cseq c₀ (nd.j + 1)) := ctz_pos_of_even _ (by omega) hc'even
    have hX : cseq c₀ (nd.j + 1) ≤ (nd.P * lastInClass nd.hi ba (min (E + 1) BM) + R) / 2 ^ E := by
      rw [← hcdiv]
      exact Nat.div_le_div_right (Nat.add_le_add_right (Nat.mul_le_mul_left _ hhi') _)
    have hk2 : ctz (cseq c₀ (nd.j + 1)) <
        1 + (Nat.log2 ((nd.P * lastInClass nd.hi ba (min (E + 1) BM) + R) / 2 ^ E) + 1) := by
      have : ctz (cseq c₀ (nd.j + 1)) ≤
          Nat.log2 ((nd.P * lastInClass nd.hi ba (min (E + 1) BM) + R) / 2 ^ E) :=
        (Nat.le_log2 (by omega)).mpr (le_trans (two_pow_ctz_le _ (by omega)) hX)
      omega
    exact loopK_sound hS hwf hJ h2 he hst (by rw [hE, hl]) hR hba hlo' hhi' hc _ _ h hk1 hk2

theorem loopL_sound {targets : Array ℕ} {recur : Node → Bool} (hS : Sound targets recur)
    {nd : Node} (hwf : Wf nd) (hj : nd.j < targets.size)
    {c₀ : ℕ} (h2 : 2 ≤ c₀) (he : Even c₀) (hst : st c₀ nd.j = ⟨nd.K, nd.s, nd.qm⟩)
    {bmax : ℕ} (hbmax : 2 ^ nd.s * ypk (cseq c₀ nd.j) ≤ bmax)
    (hlo : nd.lo ≤ a0 c₀) (hhi : a0 c₀ ≤ nd.hi) :
    ∀ fuel l, loopL recur targets nd bmax (targets.getD nd.j 0) fuel l = true →
      l ≤ ctz (ypk (cseq c₀ nd.j)) → ctz (ypk (cseq c₀ nd.j)) < l + fuel → Elim targets c₀ := by
  have hP : 0 < nd.P := by rw [hwf.1]; positivity
  have hid : 2 ^ nd.s * (ypk (cseq c₀ nd.j) + 1) = nd.P * a0 c₀ + nd.qm := by
    have := st_identity h2 he nd.j
    rw [hst] at this; rw [hwf.1]; exact this
  obtain ⟨hc2, -⟩ := cseq_spec h2 he nd.j
  set y := ypk (cseq c₀ nd.j) with hy
  set lj := ctz y with hlj
  have hyne : y ≠ 0 := ypk_ne_zero _ hc2
  obtain ⟨hy1, -⟩ := ctz_spec y hyne
  have hstep : cseq c₀ (nd.j + 1) = y / 2 ^ lj + 1 := by rw [cseq_succ]; rfl
  have hid' : 2 ^ nd.s * y + 2 ^ nd.s = nd.P * a0 c₀ + nd.qm := by rw [← hid]; ring
  set t := targets.getD nd.j 0 with ht
  intro fuel
  induction fuel with
  | zero => intro l h hl hlt; omega
  | succ fuel ih =>
    intro l h hl hlt
    simp only [loopL] at h
    split_ifs at h with hBr hA hA2
    · -- pruned by the target for all `l' ≥ l`
      refine elim_of_lt hj ?_
      rw [hstep]
      have hle : 2 ^ (nd.s + l) ≤ 2 ^ (nd.s + lj) := Nat.pow_le_pow_right (by norm_num) (by omega)
      have h1 : 2 ^ nd.s * y < (t - 1) * 2 ^ (nd.s + lj) :=
        lt_of_le_of_lt hbmax (lt_of_lt_of_le hBr (Nat.mul_le_mul_left _ hle))
      have h2' : y < (t - 1) * 2 ^ lj := by
        rw [pow_add, show (t - 1) * (2 ^ nd.s * 2 ^ lj) = 2 ^ nd.s * ((t - 1) * 2 ^ lj) by ring] at h1
        exact Nat.lt_of_mul_lt_mul_left h1
      have h3 : y / 2 ^ lj < t - 1 := by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)]; exact h2'
      exact Nat.add_lt_of_lt_sub h3
    · -- unique candidate with `ν₂(y) ≥ l`
      have hdvd : 2 ^ min (nd.s + l) BM ∣ nd.P * a0 c₀ + (nd.qm + 2 ^ (nd.s + l) - 2 ^ nd.s) := by
        have hle : 2 ^ nd.s ≤ 2 ^ (nd.s + l) := Nat.pow_le_pow_right (by norm_num) (by omega)
        have heq : nd.P * a0 c₀ + (nd.qm + 2 ^ (nd.s + l) - 2 ^ nd.s) =
            2 ^ nd.s * y + 2 ^ (nd.s + l) := by omega
        rw [heq]
        refine (Nat.pow_dvd_pow 2 (min_le_left _ _)).trans (Nat.dvd_add ?_ (dvd_refl _))
        rw [pow_add]
        exact Nat.mul_dvd_mul (dvd_refl _) ((Nat.pow_dvd_pow 2 hl).trans (Dvd.intro _ hy1.symm))
      have hmod := solve0 (min_le_right _ _) hwf.2 hdvd
      have hao := eq_nextInClass_of_lt hlo hhi hA hmod
      rw [← hao] at h
      have hyeq : (nd.P * a0 c₀ + nd.qm - 2 ^ nd.s) / 2 ^ nd.s = y := by
        rw [show nd.P * a0 c₀ + nd.qm - 2 ^ nd.s = 2 ^ nd.s * y by omega]
        exact Nat.mul_div_cancel_left _ (by positivity)
      rw [hyeq] at h
      exact rolloutC_sound targets c₀ _ _ _ h hj hstep.symm
    · exfalso
      have hdvd : 2 ^ min (nd.s + l) BM ∣ nd.P * a0 c₀ + (nd.qm + 2 ^ (nd.s + l) - 2 ^ nd.s) := by
        have hle : 2 ^ nd.s ≤ 2 ^ (nd.s + l) := Nat.pow_le_pow_right (by norm_num) (by omega)
        have heq : nd.P * a0 c₀ + (nd.qm + 2 ^ (nd.s + l) - 2 ^ nd.s) =
            2 ^ nd.s * y + 2 ^ (nd.s + l) := by omega
        rw [heq]
        refine (Nat.pow_dvd_pow 2 (min_le_left _ _)).trans (Nat.dvd_add ?_ (dvd_refl _))
        rw [pow_add]
        exact Nat.mul_dvd_mul (dvd_refl _) ((Nat.pow_dvd_pow 2 hl).trans (Dvd.intro _ hy1.symm))
      have hmod := solve0 (min_le_right _ _) hwf.2 hdvd
      have hao := eq_nextInClass_of_lt hlo hhi hA hmod
      exact hA2 (hao ▸ hhi)
    · rw [Bool.and_eq_true] at h
      rcases Nat.lt_or_eq_of_le hl with hlt' | heq
      · exact ih (l + 1) h.2 hlt' (by omega)
      · exact bodyL_sound hS hwf hj h2 he hst hlo hhi heq h.1

theorem node_sound {targets : Array ℕ} {recur : Node → Bool} (hS : Sound targets recur) :
    Sound targets (node recur targets) := by
  intro nd hwf hj h c₀ hg
  obtain ⟨h2, he, hlo, hhi, hst⟩ := hg
  have hnot : ¬ nd.hi < nd.lo := by omega
  rw [node, ite_eq_right hnot] at h
  · have hid : 2 ^ nd.s * (ypk (cseq c₀ nd.j) + 1) = nd.P * a0 c₀ + nd.qm := by
      have := st_identity h2 he nd.j
      rw [hst] at this; rw [hwf.1]; exact this
    set y := ypk (cseq c₀ nd.j) with hy
    have hid' : 2 ^ nd.s * y + 2 ^ nd.s = nd.P * a0 c₀ + nd.qm := by rw [← hid]; ring
    have hbmax : 2 ^ nd.s * y ≤ nd.P * nd.hi + nd.qm - 2 ^ nd.s := by
      have : nd.P * a0 c₀ ≤ nd.P * nd.hi := Nat.mul_le_mul_left _ hhi
      omega
    obtain ⟨hc2, -⟩ := cseq_spec h2 he nd.j
    have hyne : y ≠ 0 := ypk_ne_zero _ hc2
    have hyeven : Even y := ypk_even _ (by omega)
    have hl1 : 1 ≤ ctz y := ctz_pos_of_even y hyne hyeven
    have hy1 : 1 ≤ 2 ^ nd.s * y :=
      Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero (by positivity) hyne)
    have hl2 : ctz y < 1 + (Nat.log2 (nd.P * nd.hi + nd.qm - 2 ^ nd.s) + 1) := by
      have : ctz y ≤ Nat.log2 (nd.P * nd.hi + nd.qm - 2 ^ nd.s) :=
        (Nat.le_log2 (by omega)).mpr (le_trans (two_pow_ctz_le y hyne)
          (le_trans (Nat.le_mul_of_pos_left y (Nat.two_pow_pos _)) hbmax))
      omega
    exact loopL_sound hS hwf hj h2 he hst hbmax hlo hhi _ _ h hl1 hl2

theorem dfs_sound (targets : Array ℕ) : ∀ fuel, Sound targets (dfs targets fuel) := by
  intro fuel
  induction fuel with
  | zero => intro nd _ _ h; simp [dfs] at h
  | succ fuel ih => intro nd hwf hj h; exact node_sound ih nd hwf hj h

theorem loopK0_sound (targets : Array ℕ) (hsize : 0 < targets.size) (lo hi : ℕ) :
    ∀ fuel k₀, loopK0 targets lo hi fuel k₀ = true → ∀ n₀, Odd n₀ → lo ≤ n₀ → n₀ < hi →
      k₀ ≤ ctz (n₀ + 1) → ctz (n₀ + 1) < k₀ + fuel → Elim targets (n₀ + 1) := by
  intro fuel
  induction fuel with
  | zero => intro k₀ h n₀ _ _ _ hk hlt; omega
  | succ fuel ih =>
    intro k₀ h n₀ hodd hlo hhi hk hlt
    simp only [loopK0, Bool.and_eq_true] at h
    rcases Nat.lt_or_eq_of_le hk with hlt' | heq
    · exact ih (k₀ + 1) h.2 n₀ hodd hlo hhi hlt' (by omega)
    · subst heq
      have hc2 : 2 ≤ n₀ + 1 := by have := hodd.pos; omega
      have he : Even (n₀ + 1) := hodd.add_one
      obtain ⟨hc1, hodd'⟩ := ctz_spec (n₀ + 1) (by omega)
      have hc1' : n₀ + 1 = 2 ^ ctz (n₀ + 1) * a0 (n₀ + 1) := hc1
      have hodd'' : Odd (a0 (n₀ + 1)) := hodd'
      have hpow := Nat.two_pow_pos (ctz (n₀ + 1))
      set A := (lo + 2 ^ ctz (n₀ + 1)) / 2 ^ ctz (n₀ + 1) with hA_def
      have hA : A ≤ a0 (n₀ + 1) := by
        have h1 : (a0 (n₀ + 1) + 1) * 2 ^ ctz (n₀ + 1) =
            2 ^ ctz (n₀ + 1) * a0 (n₀ + 1) + 2 ^ ctz (n₀ + 1) := by ring
        have h2 : lo + 2 ^ ctz (n₀ + 1) < (a0 (n₀ + 1) + 1) * 2 ^ ctz (n₀ + 1) := by omega
        have := (Nat.div_lt_iff_lt_mul hpow).mpr h2
        omega
      set loA := (if A % 2 = 1 then A else A + 1) with hloA_def
      have hloA : loA ≤ a0 (n₀ + 1) := by
        have ha := Nat.odd_iff.mp hodd''
        rw [hloA_def]
        split_ifs with hpar
        · exact hA
        · omega
      have hAhi : a0 (n₀ + 1) ≤ hi / 2 ^ ctz (n₀ + 1) := by
        rw [Nat.le_div_iff_mul_le hpow, mul_comm]; omega
      have hwf : Wf (Node.mk 0 (ctz (n₀ + 1)) (3 ^ ctz (n₀ + 1)) 0 0 (inv3 ^ ctz (n₀ + 1) % M)
          loA (hi / 2 ^ ctz (n₀ + 1))) := by
        refine ⟨rfl, ?_⟩
        show inv3 ^ ctz (n₀ + 1) % M * 3 ^ ctz (n₀ + 1) ≡ 1 [MOD 2 ^ BM]
        unfold M
        calc inv3 ^ ctz (n₀ + 1) % 2 ^ BM * 3 ^ ctz (n₀ + 1)
            ≡ inv3 ^ ctz (n₀ + 1) * 3 ^ ctz (n₀ + 1) [MOD 2 ^ BM] :=
              (Nat.mod_modEq _ _).mul_right _
          _ = (inv3 * 3) ^ ctz (n₀ + 1) := by ring
          _ ≡ 1 ^ ctz (n₀ + 1) [MOD 2 ^ BM] := inv3_spec.pow _
          _ = 1 := by simp
      exact dfs_sound targets targets.size _ hwf hsize h.1 (n₀ + 1) ⟨hc2, he, hloA, hAhi, rfl⟩

/-- **Soundness of the window checker** (Lemma 4.1, verified part).
If `checkWindow targets lo hi = true` then every odd `n₀ ∈ [lo, hi)` has some local minimum
`n_{d+1}` (`d < targets.size`) with `n_{d+1} + 1 < targets[d]`. -/
theorem checkWindow_sound (targets : Array ℕ) (lo hi : ℕ) (h : checkWindow targets lo hi = true)
    (n₀ : ℕ) (hodd : Odd n₀) (hlo : lo ≤ n₀) (hhi : n₀ < hi) :
    ∃ d, ∃ hd : d < targets.size, stepC^[d + 1] (n₀ + 1) < targets[d] := by
  have hs : targets.size ≠ 0 := by
    intro hs; rw [checkWindow, ite_eq_left hs] at h; exact absurd h (by simp)
  rw [checkWindow, ite_eq_right hs] at h
  have hsize : 0 < targets.size := Nat.pos_of_ne_zero hs
  have hc2 : 2 ≤ n₀ + 1 := by have := hodd.pos; omega
  have h1 : 1 ≤ ctz (n₀ + 1) := ctz_pos_of_even _ (by omega) hodd.add_one
  have h2 : ctz (n₀ + 1) < 1 + (Nat.log2 hi + 1) := by
    have : ctz (n₀ + 1) ≤ Nat.log2 hi :=
      (Nat.le_log2 (by omega)).mpr (le_trans (two_pow_ctz_le _ (by omega)) (by omega))
    omega
  exact loopK0_sound targets hsize lo hi _ _ h n₀ hodd hlo hhi h1 h2

/-- **Lemma 4.1 (consumer form).**  Given consecutive local minima `n 0, n 1, …`
(`n (d+1) + 1 = stepC (n d + 1)`), `n 0` odd with `lo ≤ n 0`, and certified bounds
`targets[d] ≤ n (d+1) + 1`, a successful window check forces `hi ≤ n 0`. -/
theorem window_lower_bound (targets : Array ℕ) (lo hi : ℕ) (h : checkWindow targets lo hi = true)
    (n : ℕ → ℕ) (hstep : ∀ d, n (d + 1) + 1 = stepC (n d + 1)) (hodd : Odd (n 0)) (hlo : lo ≤ n 0)
    (hcert : ∀ d (hd : d < targets.size), targets[d] ≤ n (d + 1) + 1) : hi ≤ n 0 := by
  by_contra hlt
  obtain ⟨d, hd, hfail⟩ := checkWindow_sound targets lo hi h (n 0) hodd hlo (not_le.mp hlt)
  have hiter : ∀ d, stepC^[d] (n 0 + 1) = n d + 1 := by
    intro d
    induction d with
    | zero => rfl
    | succ d ih => rw [Function.iterate_succ_apply', ih, hstep]
  rw [hiter] at hfail
  exact absurd (hcert d hd) (not_le.mpr hfail)

/-- Bridge to the block data of Lemma 2.1 (`Blocks.lean`): from `n + 1 = 2^k a` (`a` odd) and
`2^l n' = 3^k a − 1` (`n'` odd) we get `stepC (n + 1) = n' + 1`. -/
theorem stepC_eq_of_blocks {c k a l n' : ℕ} (hc : c = 2 ^ k * a) (ha : Odd a)
    (hy : 2 ^ l * n' = 3 ^ k * a - 1) (hn' : Odd n') : stepC c = n' + 1 := by
  have hk : ctz c = k := ctz_eq_of_eq hc ha
  have hca : c / 2 ^ k = a := by rw [hc]; exact Nat.mul_div_cancel_left _ (by positivity)
  have hyeq : ypk c = 2 ^ l * n' := by unfold ypk; rw [hk, hca, hy]
  unfold stepC
  rw [hyeq, ctz_eq_of_eq rfl hn', Nat.mul_div_cancel_left _ (by positivity)]

/-- Splitting `loopK0` across fuel `f1 + f2` for parallel shard evaluation. -/
theorem loopK0_append (targets : Array ℕ) (lo hi f1 f2 k₀ : ℕ) :
    loopK0 targets lo hi (f1 + f2) k₀ =
      (loopK0 targets lo hi f1 k₀ && loopK0 targets lo hi f2 (k₀ + f1)) := by
  induction f1 generalizing k₀ with
  | zero => simp [loopK0]
  | succ f1 ih =>
    rw [Nat.succ_add, loopK0, loopK0, ih (k₀ + 1), Bool.and_assoc,
      show k₀ + 1 + f1 = k₀ + (f1 + 1) by omega]

/-- Combining two certified `loopK0` shards. -/
theorem loopK0_split (targets : Array ℕ) (lo hi f1 f2 k₀ : ℕ)
    (h1 : loopK0 targets lo hi f1 k₀ = true)
    (h2 : loopK0 targets lo hi f2 (k₀ + f1) = true) :
    loopK0 targets lo hi (f1 + f2) k₀ = true := by
  rw [loopK0_append, h1, h2]; rfl

/-- Unfolding `checkWindow` when `0 < targets.size` and `Nat.log2 hi + 1 = f`. -/
theorem checkWindow_of_loopK0 (targets : Array ℕ) (lo hi f : ℕ)
    (hs : targets.size ≠ 0) (hf : Nat.log2 hi + 1 = f)
    (h : loopK0 targets lo hi f 1 = true) :
    checkWindow targets lo hi = true := by
  unfold checkWindow
  simp [hs, hf, h]

end CollatzMCycles.CascadeBig
