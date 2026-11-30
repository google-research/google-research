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
# `m = 99, 100` cascade certificates: window `j = 14` (`B = 2 ^ 850`), `k₀`-shard 4/4
-/

namespace CollatzMCycles.Cascade

/-- `loopK0` shard `4/4` of the `j = 14` window: `k₀ = 592..851`. -/
theorem cert_sf_14_s3 :
    CascadeBig.loopK0 sf_14 (2 ^ 71) (2 ^ 850) 260 (1 + 431 + 78 + 82) = true := by
  native_decide

end CollatzMCycles.Cascade
