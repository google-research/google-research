
# `CollatzMCycles` — End-to-End Lean 4 Formalization of Collatz $m$-Cycle Exclusion ($m \le 100$)

## 1. Overview & Trust Boundary

This Lake package (`leanprover/lean4:v4.35.0`, Mathlib `v4.35.0` rev
`56a005855ea17e0b0958f73ec801ae140b0a1679`) formalizes the non-existence of
non-trivial Collatz $m$-cycles for $1 \le m \le 100$ starting verbatim from the
`google-deepmind/formal-conjectures` specification (`CollatzMCycles/SpecDefs.lean`
and `CollatzMCycles/Spec.lean`).

### Main Exported Theorems (`CollatzMCycles/Le91.lean` & `CollatzMCycles/Main.lean`)

| Theorem | Signature | `sorry` Dependencies | `native_decide` Dependencies |
| :--- | :--- | :--- | :--- |
| `CollatzMCycles.Diophantine.terminal` | `(K L : ℕ) (hK : 2438425051595107335801557824 ≤ K) ... : False` | **None (`[]`)** — proved from scratch without Rhin (1987) | **None (`0`)** |
| `CollatzMCycles.not_isMCycle_of_le_91_of_barina` | `(hB : ∀ k : ℕ, 0 < k → k ≤ 2 ^ 71 → ∃ s, collatzStep^[s] k = 1) (m n : ℕ) (hm : m ≤ 91) (hn : 2 < n) : ¬ IsMCycle m n` | **None (`[]`)** — Bařina's $2^{71}$ check as explicit hypothesis `hB` | **None (`0`)** — checked 100% in the Lean kernel (`decide +kernel`) |
| `CollatzMCycles.not_isMCycle_of_le_91` | `(m n : ℕ) (hm : m ≤ 91) (hn : 2 < n) : ¬ IsMCycle m n` | Only `collatz_conjecture_of_le_two_pow_71` (`Spec.lean`) | **None (`0`)** — `decide +kernel` |
| `CollatzMCycles.not_isMCycle_92` .. `not_isMCycle_100` | `(n : ℕ) : ¬ IsMCycle m n` ($m \in \{92,\dots,100\}$) | Only `collatz_conjecture_of_le_two_pow_71` (`Spec.lean`) | Only `checkWindow` / `loopK0 ... = true` in `Cascade/Run*.lean` |
| `CollatzMCycles.not_isMCycle_of_le_100` | `(m n : ℕ) (hm : m ≤ 100) (hn : 2 < n) : ¬ IsMCycle m n` | Only `collatz_conjecture_of_le_two_pow_71` (`Spec.lean`) | 51 window/shard checks (`Run92..Run98.lean`, `Run99_100*.lean`) |

## 2. Build & Trust-Boundary Verification

With [`elan`](https://github.com/leanprover/elan) installed:

```bash
lake exe cache get
lake build
NATIVE_OK=1 bash scripts/check_axioms.sh
```

`scripts/check_axioms.sh` runs the transitive AST walker
`CollatzMCycles/Axioms.lean` across all exported theorems in
`CollatzMCycles.Main`, verifying that `Diophantine.terminal` uses only
`[propext, Classical.choice, Quot.sound]` (`SORRIED []`) and that
`collatz_conjecture_of_le_two_pow_71` is the sole `sorryAx` dependency of the
cycle theorems.

## 3. License

Licensed under the Apache License, Version 2.0.
