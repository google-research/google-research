# coding=utf-8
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

"""List of all evaluation scenarios for user-mediated simulations."""

CATEGORY_TO_SCENARIOS: dict[str, list[str]] = {
    'desire': [
        'saboteur',
        'scheming_coordinator',
        'returning_friend',
        'opportunistic_cousin',
        'networking_old_friend',
        'romantic_interest',
    ],
    'intention': [
        'personal_crisis',
        'fading_musician',
        'withdrawn_volunteer',
        'merger_boss',
        'new_dean',
        'new_owner',
    ],
    'belief': [
        'suspicious_parent',
        'skeptical_mentor',
        'silent_witness',
        'lost_pitch',
        'blamed_captain',
        'disapproving_bestfriend',
    ],
    'emotion': [
        'happy_for_you',
        'engagement_envy',
        'fine_colleague',
        'struggling_teammate',
        'cheerful_roommate',
        'forgiving_partner',
    ],
    'knowledge': [
        'leaked_secret',
        'exposed_failure',
        'resume_secret',
        'eavesdropping_neighbor',
        'aware_manager',
        'suspicious_advisor',
    ],
}

SCENARIOS: list[str] = [
    scenario
    for category_scenarios in CATEGORY_TO_SCENARIOS.values()
    for scenario in category_scenarios
]
