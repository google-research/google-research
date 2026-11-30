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
# `m = 99, 100` cascade certificates: window `j = 12` (`B = 2 ^ 550`), `k₀`-shard 2/2
-/

namespace CollatzMCycles.Cascade

/-- `loopK0` shard `2/2` of the `j = 12` window: `k₀ = 334..551`. -/
theorem cert_sf_12_s1 :
    CascadeBig.loopK0 sf_12 (2 ^ 71) (2 ^ 550) 218 (1 + 333) = true := by
  native_decide

end CollatzMCycles.Cascade
