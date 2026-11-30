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

import CollatzMCycles.Cascade.Run99_100Defs

/-!
# `m = 99, 100` cascade certificates: windows `j = 5, 4, 3, 2, 1, 0`
-/

namespace CollatzMCycles.Cascade

theorem cert_sf_5 : checkWindow sf_5 (2 ^ 71) (2 ^ 134) = true := by native_decide
theorem cert_sf_4 : checkWindow sf_4 (2 ^ 71) (2 ^ 115) = true := by native_decide
theorem cert_sf_3 : checkWindow sf_3 (2 ^ 71) (2 ^ 100) = true := by native_decide
theorem cert_sf_2 : checkWindow sf_2 (2 ^ 71) (2 ^ 89) = true := by native_decide
theorem cert_sf_1 : checkWindow sf_1 (2 ^ 71) (2 ^ 80) = true := by native_decide
theorem cert_sf_0 : checkWindow sf_0 (2 ^ 71) (5040 * 2 ^ 61) = true := by native_decide

theorem cert99_q1_0 : checkWindow targets99_q1_1 (2 ^ 71) (2 ^ 75) = true := by native_decide
theorem cert100_q1_1 : checkWindow targets100_q1_2 (2 ^ 71) (2 ^ 80) = true := by native_decide
theorem cert100_q1_0 : checkWindow targets100_q1_1 (2 ^ 71) (2 ^ 75) = true := by native_decide

end CollatzMCycles.Cascade
