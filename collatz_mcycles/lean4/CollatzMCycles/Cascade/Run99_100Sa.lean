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
# `m = 99, 100` cascade certificates: windows `j = 11, 10, 9, 8, 7, 6`
-/

namespace CollatzMCycles.Cascade

theorem cert_sf_11 : CascadeBig.checkWindow sf_11 (2 ^ 71) (2 ^ 423) = true := by native_decide
theorem cert_sf_10 : checkWindow sf_10 (2 ^ 71) (2 ^ 345) = true := by native_decide
theorem cert_sf_9 : checkWindow sf_9 (2 ^ 71) (2 ^ 273) = true := by native_decide
theorem cert_sf_8 : checkWindow sf_8 (2 ^ 71) (2 ^ 228) = true := by native_decide
theorem cert_sf_7 : checkWindow sf_7 (2 ^ 71) (2 ^ 188) = true := by native_decide
theorem cert_sf_6 : checkWindow sf_6 (2 ^ 71) (2 ^ 158) = true := by native_decide

end CollatzMCycles.Cascade
