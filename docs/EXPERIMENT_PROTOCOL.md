# StudyLoop experiment protocol

Status: v1 is frozen through the completed joint pilot. The source-grounded v2
treatment revision is preregistered in
[TREATMENT_V2_PROTOCOL.md](TREATMENT_V2_PROTOCOL.md) as the gate for the full
30-question, multi-budget experiment.

## Research question

Does active self-testing and revision produce a more useful fixed codebase study
artifact than a one-pass cheatsheet, particularly at low evaluation-time
compute?

## Model roles

The two model providers have deliberately non-overlapping roles:

- `gemma4:12b-it-qat`, served privately through Ollama, performs all repository
  studying and all evaluation-question answering.
- `gpt-5.6-sol`, called through the OpenAI Responses API, grades completed final
  answers against the StudyBench gold answer, rubric, and evidence.

GPT-5.6 Sol never generates a guide or answers an evaluation question. Gemma
never receives gold answers, rubrics, or benchmark evidence and never grades
itself. The grader receives no study-condition label and no Gemma thinking trace.

## Primary factors

| Factor | Levels |
| --- | --- |
| Study method | Base, Cheatsheet, StudyLoop |
| Evaluation thinking | Off, On |
| Evaluation tool budget | Direct, Search-5, Search-20 |

The full design contains 18 cells and 30 paired StudyBench questions:

```text
3 study methods x 2 evaluation-thinking modes x 3 budgets x 30 questions
= 540 evaluation trajectories
```

`evaluation_thinking` is an independent field in run data rather than part of
the study-method name. This supports estimates of the study-method main effect,
the thinking main effect, and their interaction.

## Frozen v1 guide-generation policy

This section records the policy used by the completed v1 joint pilot. The
study-treatment audit found that both successful guide runs met the mechanical
limits without meaningfully reading repository source. The policy and prompts
therefore remain frozen for interpreting v1, but they are not approved for the
full experiment. Any treatment-fidelity revision must use a new version and
output namespace as described in the
[joint-pilot next gate](JOINT_PILOT_RESULTS.md#next-gate).

The primary experiment fixes `study_thinking=false`.

The full experiment uses the separately versioned v2 manipulation. V1 artifacts
remain excluded and are not eligible for resume reconciliation in the v2 output
namespace.

Cheatsheet produces one guide and StudyLoop produces one guide. Each guide is
frozen and hashed before evaluation, then reused for both evaluation-thinking
modes, every tool budget, and every question in its study condition.

The two study methods share these study-stage ceilings:

- at most 20 repository tool calls across the complete guide-generation run;
- at most 2,048 generated tokens in the final guide; and
- the same 32,768-token context and 4,000-character tool-output cap used by the
  answerer.

The ceilings control repository access and the artifact presented at evaluation
time. StudyLoop may use more intermediate generation than Cheatsheet by design,
so every study-stage model call, token, tool call, file read, runtime, recovery,
and intermediate artifact must be logged and reported separately.

The frozen StudyLoop process generates exactly eight self-questions and divides
its repository access into 5 survey calls, 12 grounded-answer calls, and 3
critique calls. Concept mapping, self-question generation, and final revision
are tool-free. Unused stage calls do not roll into another stage.

Varying thinking during both guide generation and evaluation would confound two
causal mechanisms. Study-time thinking is therefore reserved for a later
ablation:

```text
study method: Cheatsheet / StudyLoop
study thinking: Off / On
evaluation thinking: fixed
```

## Completed joint Search-5 pilot order

The completed engineering milestone is named
`joint-search5-five-question-v1`. It uses the same five question IDs as the
completed Base v3 engineering pilot, but writes to a new isolated output root;
historical Base trajectories and score rows are not eligible for the joint
comparison.

Before the first dataset-backed evaluation cell, the runner must generate and
hash the Cheatsheet guide and then the StudyLoop guide, in that order. Both
guides must come from the same clean committed harness revision and must be
reused unchanged across all applicable cells.

For each question, the six condition/thinking pairs are a rotation of this
fixed template:

```text
Base/off, Cheatsheet/on, StudyLoop/off,
Base/on,  Cheatsheet/off, StudyLoop/on
```

The five questions use zero-based left-rotation offsets `0, 3, 1, 4, 2` in the
already-frozen question order. This yields exactly one cell for every study
method and evaluation-thinking combination per question, with 30 cells total.
The checkpoint freezes the expanded order, harness commit, both guide hashes,
attempts, and trajectory identities. Resume is allowed only when all frozen
configuration and hashes still match.

Before either long guide run, the joint runner validates the pinned repositories,
Gemma model/digest and thinking capability, answerer settings, direct OpenAI
grader settings, and credential presence. After both guides are ready—but
before the first paid cell—it validates guide provenance and confirms all five
question IDs in the pinned dataset. No OpenAI request is made during these
preflights or guide generation.

The official run completed all 30 cells on harness commit
`e912560438fe65ede72fae0831b8916a2aa8011e`. Both guides were frozen and reused
under one hash per condition, all evaluation cells completed on their first
attempt, and all 30 expected grader calls produced valid structured decisions.
The results, compute, strict-score audit, and weak study-treatment fidelity are
reported in [JOINT_PILOT_RESULTS.md](JOINT_PILOT_RESULTS.md).

## Evaluation-time compute

Evaluation thinking changes generated compute, so equal tool-call budgets do not
imply equal total compute. Primary plots must include actual generated tokens,
not only nominal Direct/Search-5/Search-20 labels.

For every answer trajectory, record:

- cumulative prompt tokens processed across model calls;
- maximum prompt tokens in any single call;
- generated tokens, including thinking tokens as reported by Ollama;
- whether thinking was enabled;
- thinking character count and the private raw thinking trace;
- tool calls, files read, runtime, model digest, context size, and generation
  settings.

Only the final answer is sent to the grader or used for scoring.

The local context-capacity diagnostic selected and freezes a 32,768-token
Ollama context. This is a hardware-constrained operating point, not Gemma's
architectural maximum.

## Gemma repository-action protocol

Every Gemma condition uses the same structured JSON action protocol over
Ollama's native chat endpoint. On each turn Gemma returns one schema-constrained
object that either requests one of `glob`, `grep`, or `read_file`, or emits a
short final-readiness signal. A readiness signal, or exhaustion of the tool
budget, starts a separate tool-free turn in which Gemma returns the substantive
final answer as plain text. Tool results are returned to Gemma as JSON
conversation messages. Thinking, when enabled, remains in Ollama's separate
`thinking` field. Raw Ollama responses are logged before any parse failure is
raised. This split prevents long code answers from depending on JSON escaping.

This compatibility layer was frozen after the first live engineering attempt.
In that attempt, Gemma emitted an argument-bearing `glob` control sequence, but
Ollama 0.32.5 returned an empty assistant message instead of a parsed
`tool_calls` object. A token-level diagnostic confirmed that the model had
attempted the call. The same question produced a valid argument-bearing action
under Ollama's JSON-schema output mode. The failed trajectory is retained but
excluded from benchmark scoring.

The structured protocol avoids silently reconstructing tool calls from token
logs and is fixed across study methods, thinking modes, and tool budgets. It
does not expose additional repository information or any grader-only data.
Ollama requests use a fixed 900-second timeout; this accommodates the measured
local generation rate and is an execution safeguard rather than extra model
compute.

If a thinking-enabled turn contains a non-empty Ollama `thinking` field but no
visible JSON action, the harness logs the raw response and thinking trace, then
issues one fixed follow-up asking for the required action with thinking disabled
for that recovery request. This forces an observable action rather than another
unbounded reasoning-only turn. It does not consume a repository tool call. Its
prompt and generated tokens are counted normally, and a failed recovery
preserves the trajectory. The policy is available in every cell but triggers
only when the model produces this incomplete turn.

If Gemma emits `action: "final"` with an empty `tool_name` but incorrectly puts
non-empty text in a sole recognized stage/output argument (`content`, `answer`,
`guide`, `survey`, `grounded_answers`, `answers`, or `critique`), the harness
logs and counts the raw generation, discards that embedded text, normalizes the
stored readiness signal, and requests the same separate plain-text final
answer. A non-JSON action response that is non-empty plain text is treated the
same way. Object- or array-like malformed JSON and unrecognized argument shapes
still fail. This bounded compatibility rule preserves the tool-free final-answer
protocol rather than silently scoring text produced in the wrong channel.

If Ollama reports a completed tool-free final response but exposes neither
assistant text nor a usable thinking trace, the harness logs and counts the raw
response, then makes one fixed follow-up request for the visible plain-text
answer with thinking disabled. A second empty response fails and preserves the
trajectory. This recovery does not add a repository tool call.

## Fixed grader

The judge configuration is:

- provider: OpenAI;
- model: `gpt-5.6-sol`;
- endpoint: Responses API;
- reasoning effort: `high`;
- maximum combined reasoning/output tokens: 8,192;
- output contract: strict Structured Outputs JSON schema;
- response storage: disabled;
- truncation: disabled.

The harness validates that every expected rubric claim appears exactly once,
rejects unknown or duplicate claims, and computes scores locally:

- lenient score: sum of satisfied rubric weights;
- strict score: lenient score only when every core claim is satisfied, otherwise
  zero.

The completed five-question pilot received a claim-level audit: 47 of 48 GPT
decisions clearly agreed with a manual reading, while one 42-point decision was
materially debatable. The GPT decision remains the official frozen-grader
result, and the conservative manual interpretation is reported separately as a
sensitivity analysis. The grader and grading prompt remain unchanged; they must
not be optimized against the pilot or to favor a study condition.

## Data separation

Study stage may access only the pinned DSPy repository and root-confined
`glob`, `grep`, and `read_file` tools.

Evaluation answering may access one question, the same repository tools, and
the already-frozen guide when the condition has one.

Only grading may access the candidate answer, gold answer, rubric, and evidence.
Condition labels, guide-generation traces, and answerer thinking are excluded
from the grader payload.

## Analysis

Questions are the paired sampling unit. Report both lenient and strict scores,
bootstrap confidence intervals over questions, score versus generated compute,
runtime, retrieval behavior, and failure modes. Preserve failed trajectories and
negative results.

Compute constraints and the context-capacity decision are documented separately
in [COMPUTE_CONSTRAINTS.md](COMPUTE_CONSTRAINTS.md).
