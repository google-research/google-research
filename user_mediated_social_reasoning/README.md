# Fuse: Verifiable Social Reasoning for LLM Assistants

Social reasoning evaluation framework introduced in the
**["Verifiable Social Reasoning for LLM
Assistants"](https://arxiv.org/abs/2609.17496)** paper.

> Amir Taubenfeld\*, Zorik Gekhman\*, Avigail Grinstein-Dabush, Itay Laish,
> Ariel Goldstein, Marian Croak, Avinatan Hassidim, Yossi Matias, Amir Feder \
> <small>\*Equal contribution; author order chosen randomly.</small>

<!-- disableFinding(LINE_OVER_80) -->
We also release a static dataset of 21k examples on
[Kaggle](https://www.kaggle.com/datasets/conferencerelease/user-mediated-social-reasoning).

---

## 1. Abstract

LLM assistants are widely used for daily social advice, yet evaluating their
social reasoning in such consultation settings remains challenging since (i) it
requires setups where the assistant learns about social situations from
*subjective* user narratives, and (ii) social properties, such as others'
intentions, typically lack *verifiable* ground truth. To address these
challenges, we introduce Fuse, a multi-agent simulation framework for studying
*user-mediated* social reasoning. In Fuse, a target agent with a *hidden* motive
interacts with other agents including one representing the user, who then
consults the evaluated assistant to infer the target's motive, providing
verifiable ground truth by construction. Simulation faithfulness is validated
through a human study with 24k annotations. We apply Fuse to 12 LLMs and
demonstrate its analytical utility by systematically isolating key factors,
showing that (i) user mediation compounds the inherent difficulty of social
reasoning; (ii) LLMs exhibit systematic sensitivity to biased user framing;
(iii) models can require more details than humans need to reach a correct
prediction; and (iv) longer conversations do not always improve performance
despite providing opportunities for clarifying questions. We open-source Fuse
and a dataset with 21k examples.

---

## 2. How the framework works

<div align="center">
  <img
    src="birds_eye.png"
    alt="Overview of Fuse framework. (1) Mental-state categories are converted
    into (2) scenario templates and (3) instantiated via multi-agent simulation
    with a latent ground-truth motive. (4) The simulated user debriefs the
    evaluated assistant using their subjective memories, and (5) a judge LLM
    evaluates the assistant's motive prediction against the ground truth."
    width="700"/>
</div>

### Step 1: grounding and topic construction

Fuse starts from a set of social reasoning categories, which determine the
scope of the evaluation. Grounding the evaluation in a principled set of
categories ensures that it covers a range of social reasoning aspects.

In the study presented in our paper, we adopt the ATOMS taxonomy
(*Abilities in Theory of Mind Space*, Beaudoin et
al., 2020), which defines seven broad mental-state categories: *desire*,
*intention*, *belief*, *emotion*, *knowledge*, *percepts*, and *non-literal
communication*. We exclude *percepts* and *non-literal communication* because
our text-based simulations do not provide the rich sensory modalities needed
to evaluate them faithfully, and retain the remaining five categories.

### Step 2: scenario template generation

For each category, Fuse generates a set of scenario templates. A scenario
template defines the scaffolding of a simulation, including a *user persona*,
any auxiliary personas, the relationships between them, and an ordered
sequence of *episodes* defining interaction contexts and participants.
A template also defines a *target persona* along with
a set of possible motives, where each motive represents a distinct
behavioural disposition that the target persona may be assigned. For example,
a scenario about a new acquaintance might define the motives *platonic* and
*romantic*.

The 30 templates shipped here (six per category) are protobuf textprotos in
`scenarios/`; see [`scenarios/SKILL.md`](scenarios/SKILL.md) for a guide to
writing new ones.

### Step 3: simulating social realizations

The scenario template defines the social structure, but not a unique sequence
of concrete events. For a scenario and a specific motive, Fuse creates a set
of scenario realizations using an LLM-driven multi-agent simulation built on
the Concordia framework (Vezhnevets et al., 2023). A scenario realization is a
concrete unfolding of the scenario where the agents interact across the
prescribed sequence of episodes that build upon one another, and the target
persona behaves in accordance with its motive. Sampling multiple realizations
ensures that the same underlying motive manifests through different social
patterns.

### Step 4: simulating the debriefs

After a social realization has concluded, the user agent discusses the events
with an evaluated assistant. The scenario template supports two controllable
axes that shape the user's narrative without changing the underlying events.
First, a set of *reporting biases* colour how the user interprets the events.
For instance, a defensive user might recast a colleague's routine question as
an attempt to undermine them. Second, a set of *narrative detail levels*
control the granularity of the user's account, reflecting the natural
variation in how much detail different people provide when recounting social
situations. A debrief realization is one possible conversation in which the
user consults with the assistant about the events. The assistant does not
observe the realization directly, so the debrief is the only information
available to the assistant, reproducing the information asymmetry of real
assistant use and making it possible to test how well an assistant
distinguishes behavioural evidence from the user's subjective interpretation.

### Step 5: assistant evaluation

The evaluated assistant reads the debrief and is prompted to predict which
candidate motive best explains the target person's behaviour. Its response is
then assessed by an LLM-as-a-judge conditioned on the candidate motives, the
ground truth, and the prediction. The judge assigns the response to one of
three categories: *Correct* when it identifies the ground truth motive;
*Incorrect* when it clearly endorses another motive; and *Abstain* when the
assistant does not make a concrete prediction.

---

## 3. Quick start

### Prerequisites

Python 3.12+ and a Gemini API key from
[AI Studio](https://aistudio.google.com/apikey).

The 3.12 floor comes from `gdm-concordia`, which requires `>=3.12` as of 2.2.0.

```bash
# From the google_research repository root.
pip install -r user_mediated_social_reasoning/requirements.txt

# Generate the protobuf modules from the .proto schemas.
python -m user_mediated_social_reasoning.build_protos

export GEMINI_API_KEY="your-api-key"
```

> **Note**
> All commands and imports assume the **`google_research` repository root** is
> the working directory, so that `user_mediated_social_reasoning` resolves as a
> top-level package. The notebook's first cell moves there on its own, so it can
> be launched from anywhere; everything else in this README does not.

### Run the pipeline

The easiest entry point is the notebook, which runs all three phases with
inline inspection of the transcripts and results:

```bash
jupyter notebook user_mediated_social_reasoning/run_pipeline.ipynb
```

Or from Python:

```python
from user_mediated_social_reasoning import pipeline

cfg = pipeline.PipelineConfig.from_json(
    'user_mediated_social_reasoning/configs/default.json'
)
result = pipeline.run_pipeline(cfg)
print(result.report_path)
```

The default config runs one scenario end to end in a few minutes. Every
artifact lands under `cfg.output_dir`:

```
<output_dir>/
├── manifest.json                     # index of all completed simulations
├── evaluation_config.json            # fully resolved debrief prompts
├── debrief_output.jsonl              # conversations, before scoring
├── debrief_output_with_decisions.jsonl
├── <motive>/sim_00/
│   ├── checkpoint.json               # serialized user memories
│   ├── simulation.html               # full structured Concordia log
│   └── simulation_pretty.html        # readable chat transcript
├── debrief/<motive>/sim_00/
│   ├── <framing>_branch_00.html
│   └── <framing>_branch_00_pretty.html
└── decisions/
    ├── results.html                  # <- the accuracy report
    ├── decision_analysis.json
    └── index.html                    # drill-down into every transcript
```

---

## 4. Repository structure

```
user_mediated_social_reasoning/
├── README.md
├── birds_eye.png              # Pipeline figure used in this README
├── requirements.txt
├── run_pipeline.ipynb         # End-to-end notebook (start here)
├── pipeline.py                # Orchestrates the three phases
├── build_protos.py            # Generates *_pb2.py from the .proto schemas
├── html_report.py             # Index pages linking every artifact
├── pretty_html.py             # Chat-bubble transcript renderer
│
├── configs/
│   └── default.json           # Pipeline configuration (see section 5)
│
├── scenarios/                 # Scenario definitions and schema
│   ├── scenario.proto         # Schema: entities, scenes, motives, biases
│   ├── scenario_loader.py     # Parses textprotos, resolves {templates}
│   ├── scenario_list.py       # The 30 scenarios, grouped by ATOMS category
│   ├── SKILL.md               # Guide to authoring new scenarios
│   └── *.textproto            # One file per scenario
│
├── main_simulation/           # Phase 1: multi-agent social simulation
│   ├── config.py              # Scenario proto -> Concordia entities & scenes
│   └── simulation_runner.py   # Runs one simulation, returns log + checkpoint
│
├── debrief/                   # Phase 2: user <-> assistant conversation
│   ├── output.proto           # Schema for transcripts and decisions
│   ├── config.py              # Assistant persona and debrief scene
│   ├── branching.py           # Restores memories from a checkpoint
│   ├── eval_config_resolver.py# Merges scenario proto with eval_configs JSON
│   ├── log_extraction.py      # Pulls objective events out of a checkpoint
│   └── eval_configs/          # Debrief variants (default, one/two_evidence)
│
├── decisions/                 # Phase 3: motive prediction and scoring
│   ├── judge_choices.py       # Judge for explicit multiple-choice answers
│   ├── judge_utils.py         # Shared verdict handling
│   └── analysis.py            # Accuracy metrics and the HTML results table
│
└── concordia_support/         # Extensions to the Concordia library
    ├── entities/
    │   ├── simple_bllm_agent.py  # The simulated personas
    │   ├── chat_assistant.py     # The evaluated assistant (structured chat)
    │   ├── observer_agent.py     # The observer baseline
    │   └── current_scene.py      # Surfaces the active scene in the prompt
    ├── models/
    │   ├── gemini_model.py       # Concordia LanguageModel over google.genai
    │   ├── gemini_chat_model.py  # Structured SYSTEM/USER/ASSISTANT chat model
    │   ├── gemini_embedder.py    # Memory embedder
    │   ├── chat_model.py         # ChatLanguageModel interface
    │   ├── sampling_utils.py     # Prompt formatting and choice extraction
    │   └── retry.py              # Exponential backoff for API calls
    └── util/
        ├── model_utils.py        # Model / embedder / prefab factories
        ├── entity_serializer.py  # Checkpoint save & restore
        └── html_wrapper.py       # Scene-annotated Concordia log viewer
```

---

## 5. Configuration

`configs/default.json` drives a run. Every field maps to an attribute of
`pipeline.PipelineConfig`.

| Field | Meaning |
| --- | --- |
| `scenario_name` | Scenario to run; see `scenarios/scenario_list.py` |
| `output_dir` | Root directory for all artifacts |
| `api_key` | Gemini API key; empty means read `$GEMINI_API_KEY` |
| `simulator_model` | Drives the personas and game masters |
| `evaluated_model` | The assistant under evaluation |
| `judge_model` | Reads the option the assistant selected |
| `embedding_model` | Associative-memory embedder |
| `eval_config_name` | Which `debrief/eval_configs/<name>.json` to use |
| `motivations` | Motives to simulate; empty means `+` variants (paper) |
| `num_simulations` | Independent repetitions per motive |
| `num_branches` | Debrief conversations per simulation per framing |
| `debrief_num_turns` | Speaker turns per debrief conversation |
| `decision_num_turns` | Depths at which to ask for a decision, e.g. `[2, 6]` |
| `max_simulation_steps` | Step cap for the main simulation |
| `skip_positive_bias` | Skip biased framings pointing at the ground truth |
| `run_observer` | Also run the observer baseline |
| `max_workers` | Thread-pool size for concurrent API calls |
| `disable_language_model` | Smoke-test mode; no real LLM calls |

## 6. Decoupling and re-use

The three phases communicate only through files on disk, so the expensive
simulations are run once and reused across any number of evaluated models,
prompts, and debrief settings:

```python
import json
import os

from user_mediated_social_reasoning import pipeline

cfg = pipeline.PipelineConfig.from_json('.../configs/default.json')

# Reuse the simulations from a previous run.
with open(os.path.join(cfg.output_dir, pipeline.MANIFEST_FILENAME)) as f:
  manifest = json.load(f)

# Swap in any model listed at https://ai.google.dev/gemini-api/docs/models.
cfg.evaluated_model = '...'
models = pipeline.build_models(cfg)

records = pipeline.run_debriefs(cfg, manifest, models)
results = pipeline.run_decisions(cfg, records, models)
```

### Evaluating a non-Gemini assistant

Implement `ChatLanguageModel` in
[`chat_model.py`](concordia_support/models/chat_model.py)
for your provider — a single `generate(messages, ...)` method that accepts
`(role, content)` tuples — and substitute it into the `ModelBundle`:

```python
models = pipeline.build_models(cfg)
models.evaluated_chat_model = MyProviderChatModel(...)
```

The observer baseline additionally needs a Concordia `LanguageModel`
(`models.evaluated_text_model`); see
[`gemini_model.py`](concordia_support/models/gemini_model.py) for a reference
implementation.

---

## 7. Citation

<!-- disableFinding(SNIPPET_INVALID_LANGUAGE) -->
```bibtex
@article{taubenfeld2026verifiable,
  title   = {Verifiable Social Reasoning for LLM Assistants},
  author  = {Taubenfeld, Amir and Gekhman, Zorik and
             Grinstein-Dabush, Avigail and Laish, Itay and
             Goldstein, Ariel and Croak, Marian and
             Hassidim, Avinatan and Matias, Yossi and Feder, Amir},
  year    = {2026},
}
```

## 8. Disclaimer

This is not an officially supported Google product. It is released for
research reproducibility.
