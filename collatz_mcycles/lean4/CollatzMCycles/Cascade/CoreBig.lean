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

/-!
# Verified 2-adic affine-ladder window checker — executable core, `BM = 1024` (Lemma 4.1)

Pure `Init` executable definitions for `CollatzMCycles.Cascade.Checker`, separated into a
standalone root module so Lake can precompile them to native `-O3` C code (`precompileModules`)
for `by native_decide` without precompiling Mathlib.
-/

namespace CollatzMCycles.CascadeBig

/-- Trailing zero bits (= `padicValNat 2 c` for `c ≠ 0`; `ctz 0 = 0`). -/
def ctz (c : Nat) : Nat :=
  if h : c = 0 ∨ c % 2 = 1 then 0 else 1 + ctz (c / 2)
decreasing_by
  have : c ≠ 0 := fun h0 => h (Or.inl h0)
  exact Nat.div_lt_self (Nat.pos_of_ne_zero this) (by decide)

/-- The peak `y = 3^k a − 1` reached from `c = n + 1 = 2^k a`. -/
def ypk (c : Nat) : Nat := 3 ^ ctz c * (c / 2 ^ ctz c) - 1

/-- One local-minimum step on `c = n + 1` (`n` odd):
`c = 2^k a` (`a` odd), peak `y = 3^k a − 1`, next `c' = y / 2^{ν₂ y} + 1`. -/
def stepC (c : Nat) : Nat := ypk c / 2 ^ ctz (ypk c) + 1

/-- Modulus bits for the maintained inverse of `3^K`. -/
def BM : Nat := 1024
/-- `2^BM`. -/
def M : Nat := 2 ^ BM
/-- Inverse of 3 modulo `2^BM`. -/
def inv3 : Nat := (2 ^ (BM + 1) + 1) / 3

/-- First `a ≥ lo` with `a ≡ r [MOD 2^e]`. -/
def nextInClass (lo r e : Nat) : Nat := lo + (r % 2 ^ e + 2 ^ e - lo % 2 ^ e) % 2 ^ e
/-- Last `a ≤ hi` with `a ≡ r [MOD 2^e]` (garbage if none exists). -/
def lastInClass (hi r e : Nat) : Nat := hi - (hi % 2 ^ e + 2 ^ e - r % 2 ^ e) % 2 ^ e

/-- Search node.  Class of `a₀`: `lo ≤ a₀ ≤ hi` (the congruence is implied by the next level's).
Level `j`: `2^s · (y_j + 1) = P · a₀ + qm` with `P = 3^K`, where `y_j` is the peak after the
`j`-th local minimum (`j = 0`: after `n₀`). -/
structure Node where
  j : Nat
  K : Nat
  P : Nat
  s : Nat
  qm : Nat
  invP : Nat
  lo : Nat
  hi : Nat

/-- Explicit rollout: `c` is the `(j+1)`-th minimum + 1; check targets `j, j+1, …`.
Returns `true` iff some target fails (the start is eliminated). -/
def rolloutC (targets : Array Nat) : Nat → Nat → Nat → Bool
  | 0, _, _ => false
  | fuel + 1, j, c =>
    if c < targets.getD j 0 then true
    else if targets.size ≤ j + 1 then false
    else rolloutC targets fuel (j + 1) (stepC c)

/-- Roll out the `cnt` elements `lo' + i·2^b1` of a class, `c_{j+1} = (P a + R) / 2^E`. -/
def rolloutAll (targets : Array Nat) (j P R E lo' b1 : Nat) : Nat → Bool
  | 0 => true
  | i + 1 =>
    rolloutC targets (targets.size - j) j ((P * (lo' + i * 2 ^ b1) + R) / 2 ^ E) &&
      rolloutAll targets j P R E lo' b1 i

/-- Body of the `kn` loop: the sub-class with `ν₂(c_{j+1}) = kn` inside the class `[lo', hi']`
of a fixed `l` (`E = s + l`, `2^E c_{j+1} = P a₀ + R`, `ba ≡ −R·P⁻¹ [MOD 2^BM]`). -/
def bodyK (recur : Node → Bool) (targets : Array Nat) (nd : Node) (E R ba lo' hi' kn : Nat) :
    Bool :=
  let sn := E + kn
  let b2 := sn + 1
  let r2 := ba + 2 ^ sn
  let lo2 := nextInClass lo' r2 b2
  let hi2 := lastInClass hi' r2 b2
  if hi2 < lo2 then true
  else
    let cnt2 := (hi2 - lo2) / 2 ^ b2 + 1
    if cnt2 ≤ 5 then rolloutAll targets nd.j nd.P R E lo2 b2 cnt2
    else
      recur { j := nd.j + 1, K := nd.K + kn, P := nd.P * 3 ^ kn, s := sn, qm := 3 ^ kn * R,
              invP := nd.invP * inv3 ^ kn % M, lo := lo2, hi := hi2 }

/-- Loop over `kn = ν₂(c_{j+1}) ≥ 1`. -/
def loopK (recur : Node → Bool) (targets : Array Nat) (nd : Node) (E R ba lo' hi' : Nat) :
    Nat → Nat → Bool
  | 0, _ => true
  | fuel + 1, kn =>
    let sn := E + kn
    let bs := min sn BM
    if hi' - lo' < 2 ^ bs then
      -- at most one `a₀` with `ν₂(c_{j+1}) ≥ kn`: roll it out, done with all `kn' ≥ kn`
      let ao := nextInClass lo' ba bs
      if ao ≤ hi' then rolloutC targets (targets.size - nd.j) nd.j ((nd.P * ao + R) / 2 ^ E)
      else true
    else if BM < sn + 1 then false
    else
      bodyK recur targets nd E R ba lo' hi' kn &&
        loopK recur targets nd E R ba lo' hi' fuel (kn + 1)

/-- Smallest `a₀` whose `c_{j+1} = (P a₀ + R) / 2^E` can reach the target `t`. -/
def lnBound (P R t E : Nat) : Nat := if R < t * 2 ^ E then (t * 2 ^ E - R + P - 1) / P else 0

/-- Body of the `l` loop: the sub-class with `ν₂(y_j) = l`; `t = targets[j]`. -/
def bodyL (recur : Node → Bool) (targets : Array Nat) (nd : Node) (t l : Nat) : Bool :=
  let E := nd.s + l
  let R := nd.qm + 2 ^ E - 2 ^ nd.s
  let ba := (2 ^ BM - R % 2 ^ BM) * nd.invP % 2 ^ BM
  let lo1 := max nd.lo (lnBound nd.P R t E)
  let b1 := min (E + 1) BM
  let lo' := nextInClass lo1 ba b1
  let hi' := lastInClass nd.hi ba b1
  if hi' < lo' then true
  else if targets.size ≤ nd.j + 1 then false
  else
    let cnt := (hi' - lo') / 2 ^ b1 + 1
    if cnt ≤ 5 then rolloutAll targets nd.j nd.P R E lo' b1 cnt
    else loopK recur targets nd E R ba lo' hi' (Nat.log2 ((nd.P * hi' + R) / 2 ^ E) + 1) 1

/-- Loop over `l = ν₂(y_j) ≥ 1`.  `bmax ≥ 2^s y_j` for all `a₀` in the class, `t = targets[j]`. -/
def loopL (recur : Node → Bool) (targets : Array Nat) (nd : Node) (bmax t : Nat) :
    Nat → Nat → Bool
  | 0, _ => true
  | fuel + 1, l =>
    let E := nd.s + l
    if bmax < (t - 1) * 2 ^ E then true   -- every `a₀` with `ν₂(y_j) ≥ l` has `c_{j+1} < t`
    else
      let be := min E BM
      if nd.hi - nd.lo < 2 ^ be then
        -- at most one `a₀` with `ν₂(y_j) ≥ l`: roll it out exactly, done with all `l' ≥ l`
        let R := nd.qm + 2 ^ E - 2 ^ nd.s
        let ba := (2 ^ BM - R % 2 ^ BM) * nd.invP % 2 ^ BM
        let ao := nextInClass nd.lo ba be
        if ao ≤ nd.hi then
          let y := (nd.P * ao + nd.qm - 2 ^ nd.s) / 2 ^ nd.s
          rolloutC targets (targets.size - nd.j) nd.j (y / 2 ^ ctz y + 1)
        else true
      else bodyL recur targets nd t l && loopL recur targets nd bmax t fuel (l + 1)

/-- One search node. -/
def node (recur : Node → Bool) (targets : Array Nat) (nd : Node) : Bool :=
  if nd.hi < nd.lo then true
  else
    let bmax := nd.P * nd.hi + nd.qm - 2 ^ nd.s
    loopL recur targets nd bmax (targets.getD nd.j 0) (Nat.log2 bmax + 1) 1

/-- Depth-first search with fuel (`fuel = targets.size` suffices). -/
def dfs (targets : Array Nat) : Nat → Node → Bool
  | 0, _ => false
  | fuel + 1, nd => node (dfs targets fuel) targets nd

/-- Root loop over `k₀ = ν₂(n₀ + 1) ≥ 1`. -/
def loopK0 (targets : Array Nat) (lo hi : Nat) : Nat → Nat → Bool
  | 0, _ => true
  | fuel + 1, k₀ =>
    let A := (lo + 2 ^ k₀) / 2 ^ k₀
    let loA := if A % 2 = 1 then A else A + 1
    dfs targets targets.size
        { j := 0, K := k₀, P := 3 ^ k₀, s := 0, qm := 0, invP := inv3 ^ k₀ % M,
          lo := loA, hi := hi / 2 ^ k₀ } &&
      loopK0 targets lo hi fuel (k₀ + 1)

/-- The window checker (Lemma 4.1).  `targets[d]` is the certified lower bound on the
`(d+1)`-th local minimum `+ 1`; the window is `lo ≤ n₀ < hi`, `n₀` odd. -/
def checkWindow (targets : Array Nat) (lo hi : Nat) : Bool :=
  if targets.size = 0 then false else loopK0 targets lo hi (Nat.log2 hi + 1) 1

end CollatzMCycles.CascadeBig
