# Mechanized Padé Linear-Form Bounds & Collatz $m$-Cycle Exclusion ($m \le 100$)

**Authors:** Hamed Sadeghi, Evelyn Walker, and Rama Kumar Pasumarthi (Google
Research)

This directory contains an AI-assisted Lean 4.35.0 / Mathlib formalization and
exact rational and interval verification script for effective simultaneous Padé
measures on $1, \ln 2, \ln 3$ and machine-checked exclusion of non-trivial
Collatz $m$-cycles for $1 \le m \le 100$.

## Benchmarks & Public Formalization Registry

- Specification target: [`google-deepmind/formal-conjectures`][fc] AI
  autoformalization and theorem-proving benchmark (`IsMCycle`).
- Public multi-kernel formalization archive ($1 \le m \le 91$ pure-kernel
  subset): Palomar Registry [`PALOMAR-2026-11-15-000008`][palomar].

[fc]: https://github.com/google-deepmind/formal-conjectures
[palomar]: https://palomar-registry.org/entry.html?id=PALOMAR-2026-11-15-000008

## Directory Contents

- `lean4/`: Complete 41-file, 10,042-line Lean `v4.35.0` / Mathlib `v4.35.0`
  Lake package (`CollatzMCycles`):
  - `CollatzMCycles.Diophantine.terminal`: Pure-kernel Mathlib proof (`0 sorry`,
    `0 native_decide`) of an explicit multipoint Padé lower bound for
    $\Lambda = (K+L)\ln 2 - K\ln 3$, replacing Rhin (1987).
  - `CollatzMCycles.not_isMCycle_of_le_91_of_barina`: Pure-kernel
    (`decide +kernel`, `0 sorry`, `0 native_decide`) exclusion of non-trivial
    Collatz $m$-cycles for $1 \le m \le 91$ conditional on Bařina's $2^{71}$
    convergence hypothesis (Palomar entry `PALOMAR-2026-11-15-000008`).
  - `CollatzMCycles.not_isMCycle_of_le_100`: End-to-end exclusion for
    $1 \le m \le 100$ combining kernel-proved 256-bit and 1024-bit Hensel
    depth-first window checkers (`Checker.lean`, `CheckerBig.lean`) with shared
    Golden-Law universal window ladders.
- `verifiers/verify_pade.py`: Exact `fractions.Fraction` and `mpmath.iv`
  directed-rounding interval verifier ($120$–$520$ decimal digits, $\approx
  1.4\text{ s}$ runtime) certifying all finite checkpoints for the unconditional
  effective bounds $|u_0 + u_1 \ln 2 + u_2 \ln 3| > \exp(-4.27(9.70 + \ln H))$
  ($H \ge 2$) and $|(K+L)\ln 2 - K\ln 3| > \exp(-4.235(0.46057 + \ln K))$
  ($K \ge 2, L \ge 1$).

## How to Run

### 1. Run Interval & Rational Padé Verification (`~1.5 s`)

```bash
pip install -r requirements.txt
./run.sh
```

### 2. Build & Audit the Lean 4 Formalization

With [`elan`](https://github.com/leanprover/elan) installed:

```bash
cd lean4
lake exe cache get
lake build
NATIVE_OK=1 bash scripts/check_axioms.sh
```


## Acknowledgments

We thank Moritz Firsching for the `formal-conjectures` `IsMCycle`
specification, his audit of the Lean build and trust boundary, and his
guidance on Formal Conjectures and Palomar. We thank Goran Žužić for his
detailed review of the Padé reduction and citations. We thank Lenny Taelman for
his review of the Padé bound. We also thank Bo Cowgill, Eric Wieser, Thomas
Hubert, and the Mathlib community.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE) for
details.

## Disclaimer

This is not an officially supported Google product.
