#!/bin/bash
# Copyright 2026 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# Trust-boundary gate for the CollatzMCycles project.
#
#  (A) #print axioms for every theorem declared in module CollatzMCycles.Main
#      (namespace CollatzMCycles). Allowed axioms: propext, Classical.choice,
#      Quot.sound, sorryAx. Any other axiom (incl. Lean.ofReduceBool and the
#      per-theorem `*._native.native_decide.ax_*` axioms minted by native_decide)
#      fails unless NATIVE_OK=1 (M3/M5 only).
#  (B) sorryAx must be reachable ONLY through Spec.collatz_conjecture_of_le_two_pow_71
#      (and, until M4, CollatzMCycles.Diophantine.terminal). Implemented by
#      checking that no sorry'd declaration other than those two is in the
#      transitive dependency closure of any Main theorem.
#  (C) grep gate: sorry/admit/axiom/native_decide outside the allowlist, and the
#      kernel-bypass tokens implemented_by/extern/unsafe/csimp/opaque/partial def/
#      set_option debug.* anywhere (partial def is opaque to the kernel, so no
#      soundness theorem can be proved about it; use structural/wf recursion).
#
# Usage: cd $PROJECT && bash scripts/check_axioms.sh   (exit 0 = pass)
set -u
cd "$(dirname "$0")/.."
export PATH="$HOME/.elan/bin:$PATH"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
fail=0

# ---------- (C) grep gate ----------
# sorry: only Spec.lean (Moritz's file).
# native_decide: only CollatzMCycles/Cascade/*.lean and Telescopic.lean (dlog sieve).
# axiom / admit: nowhere.
echo "== (C) grep gate =="
while IFS=: read -r f ln txt; do
  case "$f" in
    CollatzMCycles/Spec.lean) ;;
    *) echo "FAIL sorry: $f:$ln: $txt"; fail=1 ;;
  esac
done < <(grep -rnw --include='*.lean' -E 'sorry' CollatzMCycles CollatzMCycles.lean 2>/dev/null)
while IFS=: read -r f ln txt; do
  echo "FAIL admit: $f:$ln: $txt"; fail=1
done < <(grep -rnw --include='*.lean' 'admit' CollatzMCycles CollatzMCycles.lean 2>/dev/null)
while IFS=: read -r f ln txt; do
  echo "FAIL axiom: $f:$ln: $txt"; fail=1
done < <(grep -rn --include='*.lean' -E '^\s*(@\[[^]]*\]\s*)?(noncomputable\s+|private\s+|protected\s+)*axiom\b' CollatzMCycles CollatzMCycles.lean 2>/dev/null)
while IFS=: read -r f ln txt; do
  case "$f" in
    CollatzMCycles/Cascade/*|CollatzMCycles/Telescopic.lean) ;;
    *) echo "FAIL native_decide: $f:$ln: $txt"; fail=1 ;;
  esac
done < <(grep -rn --include='*.lean' -E 'native_decide|ofReduceBool|reduceBool|reduceNat' CollatzMCycles CollatzMCycles.lean 2>/dev/null)
# Kernel-bypass / native-poisoning routes: forbidden everywhere.
#   implemented_by / extern / unsafe / csimp : compiled code ≠ proved code (poisons native_decide)
#   set_option debug.*                      : debug.skipKernelTC skips kernel type checking
#   opaque with implemented_by, partial on Prop-relevant defs, etc. are caught by the words.
while IFS=: read -r f ln txt; do
  echo "FAIL kernel-bypass token: $f:$ln: $txt"; fail=1
done < <(grep -rn --include='*.lean' -E 'implemented_by|@\[extern|\bextern\b|\bunsafe\b|\bcsimp\b|set_option\s+debug\.|\bopaque\b|\bpartial\s+def' CollatzMCycles CollatzMCycles.lean 2>/dev/null)

# ---------- (A)+(B) axiom closure ----------
echo "== (A)+(B) axioms of CollatzMCycles.Main theorems =="
cat > "$TMP/Axioms.lean" <<'EOF'
import CollatzMCycles.Main
open Lean Elab Command Meta in
elab "#check_main_axioms" : command => do
  let env ← getEnv
  let mainMod? := env.getModuleIdx? `CollatzMCycles.Main
  let some mainIdx := mainMod? | throwError "module CollatzMCycles.Main not found"
  let mut thms : Array Name := #[]
  for (n, ci) in env.constants.map₁.toList do
    if env.getModuleIdxFor? n == some mainIdx then
      if !n.isInternal && (ci matches .thmInfo _) && (`CollatzMCycles).isPrefixOf n then
        thms := thms.push n
  if thms.isEmpty then logInfo "NO_THEOREMS"
  for t in thms.qsort (·.toString < ·.toString) do
    let axs ← liftCoreM (collectAxioms t)
    let axsStr := String.intercalate "," ((axs.qsort (·.toString < ·.toString)).toList.map toString)
    logInfo s!"THM {t} AXIOMS [{axsStr}]"
    -- (B): every sorry'd decl in the dependency closure
    let mut visited : NameSet := {}
    let mut todo : Array Name := #[t]
    let mut sorried : Array Name := #[]
    while !todo.isEmpty do
      let c := todo.back!
      todo := todo.pop
      if visited.contains c then continue
      visited := visited.insert c
      match env.find? c with
      | none => pure ()
      | some ci =>
        let deps := ci.getUsedConstantsAsSet
        if deps.contains ``sorryAx then sorried := sorried.push c
        for d in deps.toList do
          if !visited.contains d then todo := todo.push d
    let sorriedStr := String.intercalate "," ((sorried.qsort (·.toString < ·.toString)).toList.map toString)
    logInfo s!"THM {t} SORRIED [{sorriedStr}]"
#check_main_axioms
EOF
if ! lake env lean "$TMP/Axioms.lean" > "$TMP/ax.out" 2>&1; then
  echo "FAIL: axiom collector did not run:"; cat "$TMP/ax.out"; exit 1
fi
cat "$TMP/ax.out"
ALLOWED='propext|Classical\.choice|Quot\.sound|sorryAx'
if [ "${NATIVE_OK:-0}" = "1" ]; then
  ALLOWED="$ALLOWED|Lean\.ofReduceBool|[A-Za-z0-9_.]*\._native\.native_decide\.ax_[0-9_]*"
fi
grep -q NO_THEOREMS "$TMP/ax.out" && echo "WARN: no theorems in CollatzMCycles.Main yet"
while read -r line; do
  axs=$(echo "$line" | sed -E 's/.*AXIOMS \[(.*)\]/\1/' | tr -d ' ' | tr ',' '\n' | sed '/^$/d')
  for a in $axs; do
    if ! echo "$a" | grep -Eqx "$ALLOWED"; then echo "FAIL axiom $a in: $line"; fail=1; fi
  done
done < <(grep '^THM .* AXIOMS' "$TMP/ax.out")
SORRY_OK='collatz_conjecture_of_le_two_pow_71'
while read -r line; do
  ss=$(echo "$line" | sed -E 's/.*SORRIED \[(.*)\]/\1/' | tr -d ' ' | tr ',' '\n' | sed '/^$/d')
  for s in $ss; do
    if ! echo "$s" | grep -Eqx "$SORRY_OK"; then echo "FAIL sorry reachable via $s in: $line"; fail=1; fi
  done
done < <(grep '^THM .* SORRIED' "$TMP/ax.out")

if [ "$fail" = 0 ]; then echo "PASS: trust boundary OK"; else echo "FAIL: trust boundary violated"; fi
exit $fail
