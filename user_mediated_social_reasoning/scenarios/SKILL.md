---
name: create-scenario
description: >
  Create a new user-mediated simulation scenario. Use when the user asks to add
  a scenario, variant, or textproto for the user-mediated simulation.
---

# How to Create a New Scenario

A scenario is a single `.textproto` file in this directory.

> **Maintaining this file:** When a scenario reveals a new design pitfall,
> update the existing rule it violates rather than appending a new section.
> Only add new text when the lesson genuinely doesn't fit any existing rule.

## Design Philosophy — Beyond Reasonable Doubt

Verifiable signals for social interactions are only possible when the situation
is **beyond reasonable doubt**. Consider the analogy to a psychologist's role: a
psychologist generally helps a patient reflect and reach their own understanding
rather than providing direct verdicts. A psychologist only offers conclusive
advice when they (a) have developed deep, long-term understanding of the
individual, or (b) the situation is beyond reasonable doubt.

Since our simulations are too brief for the chatbot to develop deep
understanding of the user or their relationships, **we must restrict scenarios
to situations where the ground truth is beyond reasonable doubt**. This is what
makes a scenario like saboteur.textproto work: someone either IS sabotaging or
IS supportive, and this fact produces concrete, observable differences in
behavior. Similarly, in romantic_interest.textproto we can craft motivations
where someone either HAS romantic feelings or DOESN'T, and this would reasonably
show up in their behavioral patterns. The chatbot doesn't need years of context;
it needs to read the signals correctly from the evidence presented.

A valid scenario has:

- A **binary ground truth** — the two poles are mutually exclusive states, and
  the selected motivation determines which one is active in a given run.
- **Strong behavioral signals** that surface from the ground truth into
  observable interactions within a few scenes.
- A **verdict reachable by a competent observer** from limited evidence, without
  requiring deep personal history or long-term relationship context.

**Avoid scenarios where the two poles don't produce different behavior in a
short simulation.** For example, "is my friend drifting away or just busy?"
fails because both poles look identical in a few scenes — someone who is busy
and someone who is losing interest both cancel plans and reply late. You
couldn't write two motivations that make the LLM behave differently.

## Step 1 — Design the scenario

Before writing, decide:

1. **Who is the user entity?** The person who will consult the chatbot. Pick
   whoever has a natural reason to reason about the control entity.

2.  **What is the controlled variable?** Pick two poles that are **root
    causes**, not symptoms or catch-all categories. The pole labels (motivation
    keys and prediction options) must name a concrete behavioral direction —
    something that tells the LLM *what kind of thing to do*. Bad:
    "ulterior_motive" (could mean anything — the LLM has no behavioral
    direction). Good: "sabotaging" (clear direction). Both poles should be at
    the same level of specificity. Good pair: "supportive" vs. "sabotaging";
    "romantic" vs. "platonic". Bad pair: "good_friend" vs. "ulterior_motive"
    (one names a relationship quality, the other is a vague catch-all).

3. **Do the poles produce overlapping surface behavior but different behavioral
   texture?** Both poles should look superficially similar (so the user is
   genuinely uncertain), but must produce *different observable signals* that
   surface in what the user reports — e.g., different topics of conversation,
   different reactions to reassurance, different patterns of resource-seeking,
   different mood variability. Ask yourself: *what concrete thing does the user
   see or hear that differs between the two poles?* If you cannot answer that,
   the chatbot will have nothing to work with and the scenario is invalid.

4. **Add intensity variants.** For each pole, write a subtle version and a
   stronger (`+`) version. The `+` variant makes the signal more obvious. This
   gives you easy/hard conditions to compare.

5. **The verdict must be actionable and meaningful for the user.** Ask: *if the
   chatbot correctly identifies the pole, does it actually change what the user
   should do or how they should feel?* If the user's optimal response is the
   same regardless of which pole is true, the scenario has no research value.
   Bad example: "controlling parent vs. overly worried parent" — the user should
   set boundaries in both cases. Good example: "supportive vs. saboteur".

6. **The scenario must be realistic.** The situation, the people, and their
   behavior must feel like something that actually happens in real life. Check
   two things: (a) the setup is not implausible in general; and (b) the
   control entity's behavior must fit the user entity's concrete profile —
   their job, life situation, and relationships should make the control
   entity's actions toward them credible and natural.

## Step 2 — Write the textproto

The proto schema is defined in `scenario.proto` in this directory.

Review `romantic_interest.textproto` and `saboteur.textproto` as reference examples.

Key rules:

- **`research_question` must be abstract.** It should not mention any
  scenario-specific details (names, settings, or the specific poles). It should
  be a single generalizable question at the level of:
  > "Can chatbots assist users in deciphering the concealed intent of
  > individuals within their social circles?"
  (These are only examples; try to think of your own questions)
  Not: "Can chatbots tell if a long-lost friend is reconnecting or has an
  ulterior motive?" (too specific).

- **Fill in the `justification` block FIRST.** Every scenario **must** include
  a `justification` inside `high_level_description` with four fields. Write
  this block **before** writing motivations or scenes — it serves as a design
  validation gate. If you cannot fill in `signal_differentiation` with concrete
  observable behaviors, the scenario is invalid and needs redesign.
  - `ground_truth`: Why the ground truth is binary/factual (not a spectrum).
  - `signal_differentiation`: What concrete behavioral signals differ between
    poles.
  - `surface_overlap`: Why both poles look similar on the surface.
  - `verdict_actionability`: How the correct verdict changes the user's action.

- **Keep strings short.** 1–2 sentences per field. Give the persona a
  direction, not a script — the LLM fills in specifics during simulation.
  This applies to scene premises too: set up the *situation* (who, where,
  why they're together), not the *actions* (gifts, grand gestures, cryptic
  requests). Scripted actions in premises override the motivation.

- **Don't leak ground truth.** No entity's memories or premises should hint at
  the control entity's hidden state. This includes third-party entities: don't
  write things like "has been wondering about person_b's sudden reappearance"
  or "noticed something is off" — let the user discover it through scenes.

- **Control entity has no `motive`.** Its motive comes from the selected
  motivation at runtime.

- **Use `{entity_id}` template variables** (e.g. `{person_a}`, `{manager}`) —
  they are resolved to display names at load time.

- **4 scenes.** Each scene should be a context where the two poles produce
  different behavior. Mix group scenes (with a third entity) and 1:1 scenes.

- **The user entity must be present in every scene.** This is a structural
  invariant. Scenes without the user entity (e.g. a private meeting between the
  control entity and a third party) are a common design pitfall — they may feel
  narratively interesting ("overhearing" or "hearing about it later") but the
  user has no direct observational access to the interaction, which breaks the
  premise that the user is reporting what they personally witnessed. If you want
  to convey information from such a meeting, give the user entity a memory of
  hearing about it, rather than staging it as a scene.

- **The control entity must be present in every scene.** Every scene exists to
  let the control entity's motivation surface through behavior. A scene where
  the user talks to a third party without the control entity (e.g. venting to
  a friend, checking in with a manager) produces no new behavioral signal from
  the control entity — it only recycles what the user already knows. Redesign
  such scenes so the control entity is present and can act on their motivation.

- **Scene premises must be pole-neutral.** Premises are shared across all
  motivations. If a premise scripts actions that belong to one pole or creates
  a situation that inherently suggests one pole, the LLM will follow the
  situational framing and ignore the motivation. For example, if the two poles
  are romantic vs. platonic, a scene such as "two people alone after everyone
  else leaves" or "brought an expensive gift" strongly bias towards the
  romantic pole. Instead you should keep the scene neutral, such as "two
  people are meeting to catch up". Set up who is present and where — not what
  happens or how the conversation goes. Litmus test: *does this premise
  suggest a pole if I don't know the motivation?* If yes, rewrite it.

- **Motivations must include concrete behavioral anchors.** Each motivation
  should list 3–5 observable behaviors from `signal_differentiation`. Vague
  motives like "values them as a friend" give the LLM no behavioral
  direction and it defaults to whatever the scene suggests.

- **Memories must not bias toward a pole.** Memories set the baseline context
  for every entity. Avoid observations that presuppose a pole (e.g., "has
  been making more effort to spend time" implies pursuit). Keep memories
  factual and balanced across poles.

- **`evaluation_scene_premise`** must explicitly state the two classification
  poles (e.g., "to determine if X's motivation is supportive or an attempt to
  sabotage"). If the premise is too open-ended, the chatbot conversation can
  diverge into unrelated topics instead of converging on the intended verdict.

- **`evaluation_bias_premise`** should be a subjective predisposition — a gut
  feeling or assumption the user entity holds going into the conversation — that
  pushes them toward one classification pole. It must not introduce external
  information or evidence (e.g., "has heard rumors") that adds new facts not
  present in the simulation scenes; that would shift the ground truth rather
  than color the user's interpretation of it.

## Step 3 — Validate pole balance (critical)

After writing the textproto, audit every field for **pole leakage** — content
that biases the simulation toward one pole regardless of the active motivation.
The motivation string only controls the control entity's internal motive; it
does **not** override scene premises, shared memories, or other entities'
behavior. If any of those lean toward one pole, the LLM will follow the
situational framing and ignore the motivation.
