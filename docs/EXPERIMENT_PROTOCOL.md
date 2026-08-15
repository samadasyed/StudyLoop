# StudyLoop experiment protocol

Status: frozen and completed. The source-grounded-v2 experiment produced 525
valid answer-and-grade trajectories from 540 planned cells. Results are reported
in [FULL_EXPERIMENT_RESULTS.md](FULL_EXPERIMENT_RESULTS.md).

## Research question

Does active self-testing and revision produce a more useful fixed codebase study
artifact than a one-pass cheatsheet, particularly when evaluation-time compute
is constrained?

In this artifact, “studying” means creating a reusable external guide. The
experiment does not update model weights or retain memory between evaluation
questions.

## Factorial design

| Factor | Levels |
| --- | --- |
| Study method | Base, Cheatsheet, StudyLoop |
| Evaluation thinking | Off, On |
| Repository tools | Direct, Search-5, Search-20 |

The full plan contains 18 settings for each of 30 paired StudyBench DSPy
questions:

```text
3 study methods × 2 evaluation-thinking modes × 3 tool budgets × 30 questions
= 540 trajectories
```

`evaluation_thinking` is recorded independently from study method. Direct means
zero repository calls during answering; Search-5 and Search-20 allow at most
five and twenty calls.

## Provider roles and data separation

The providers have deliberately non-overlapping roles:

- `gemma4:12b-it-qat`, served privately through Ollama, performs repository
  studying, repository searches, and evaluation-question answering.
- `gpt-5.6-sol`, called through the OpenAI Responses API, grades only completed
  answers against StudyBench grading material.

The study stage receives the pinned DSPy repository and generic study
instructions only. It cannot load StudyBench questions, gold answers, rubrics,
evidence, topic labels, or exam-derived summaries.

The answer stage receives one question, the already-frozen guide when its
condition has one, and the configured repository-tool budget. It never receives
gold answers, rubrics, or benchmark evidence.

Only the grading stage receives the candidate answer, gold answer, rubric, and
evidence. The grader receives no condition label, guide-generation trace, or
Gemma thinking. GPT-5.6 Sol never writes a guide or answers an evaluation
question.

## Study conditions

Base has no precomputed artifact.

Cheatsheet performs one repository-study session and writes a conventional
developer guide. It must not quiz itself, critique an earlier guide, or revise
iteratively.

StudyLoop uses six fixed stages:

```text
survey repository (5 tools)
→ build concept map (no tools)
→ generate exactly 8 self-questions (no tools)
→ answer from source (12 tools)
→ critique consequential doubts (3 tools)
→ revise the final guide (no tools)
```

Both study methods use the same model, repository, tools, temperature, seed,
context size, study-thinking setting, total 20-call ceiling, and 2,048-token
final-guide cap. Every model call, token, tool call, file read, runtime,
recovery, and intermediate artifact is logged.

The v1 engineering treatment completed mechanically but failed its intended
manipulation: both successful guides made one broad file listing and no explicit
source-file reads. Those artifacts were retained as a negative engineering
result and were not scaled.

The full run used the separately versioned
[source-grounded-v2 treatment](TREATMENT_V2_PROTOCOL.md). Both methods had to:

1. successfully call `read_file` for at least six distinct repository paths;
2. cite at least four of those exact paths in the final guide; and
3. fail before guide freezing if either requirement was unmet.

Each valid guide was generated once, hashed, frozen, and reused unchanged for
both thinking modes, all tool budgets, and all 30 questions in its condition.

## Frozen model and tool settings

- StudyBench revision:
  `11e27d7c4e7ac98515ef383fe4bf6700ff6821f2`
- DSPy commit: `9cdb0aac28b2a04b064e40697ccd301872cf6a43`
- Gemma model: `gemma4:12b-it-qat`
- Gemma digest:
  `38044be4f923e5a55264ed7df4eaac2676651a905f735197c504045140c02bd3`
- Ollama version used: `0.32.5`
- Context: 32,768 tokens
- Maximum Ollama output: 2,048 tokens
- Maximum tool output: 4,000 characters
- Temperature: 0
- Seed: 42
- Request timeout: 900 seconds
- Study thinking: off

Repository access is confined to the pinned checkout through `glob`, `grep`,
and `read_file`. Paths are resolved beneath the configured repository root;
escapes are rejected. Gemma has no internet-search or shell tool.

## Gemma action and recovery protocol

Each tool-using turn requests a schema-constrained JSON action. Gemma either
requests one repository tool call or emits a short final-readiness signal. The
substantive answer is then collected through a separate tool-free plain-text
turn. This avoids forcing long code answers through JSON escaping.

Raw Ollama responses are written before parsing. Bounded compatibility rules
cover observed Ollama/Gemma interface failures without inventing hidden model
content:

- A thinking-only response with no visible action gets one fixed action
  follow-up with thinking disabled.
- A recognized answer or stage signal embedded in the wrong final-action field
  is discarded and followed by the required plain-text final turn.
- A completed final response with neither visible text nor usable thinking gets
  one fixed visible-answer follow-up.
- Object-like malformed JSON, unrecognized argument shapes, repeated empty
  responses, and exhausted recoveries fail and preserve the trajectory.

Recovery generations count toward recorded compute but do not add repository
tool calls unless they actually invoke a tool.

## Grader

The frozen judge configuration is:

- provider: OpenAI Responses API;
- model: `gpt-5.6-sol`;
- reasoning effort: high;
- maximum combined reasoning/output tokens: 8,192;
- strict Structured Outputs schema;
- response storage disabled; and
- truncation disabled.

The harness requires one decision for every expected rubric claim, rejects
unknown or duplicate claims, and computes both scores locally:

- **Lenient:** sum the weights of satisfied rubric claims.
- **Strict:** retain the lenient score only if every core claim is satisfied;
  otherwise return zero.

The grader and prompt were frozen before the full run and were not tuned to
favor a study condition.

## Execution, resumption, and outputs

`src.evaluation.run_full_experiment` freezes the expanded cell order, harness
commit, prompt hashes, provider settings, input revisions, guide hashes, and
question IDs in an atomic checkpoint. It runs sequentially, retries each failed
cell at most three times, reconciles completed JSONL trajectories after a
restart, and continues past terminal per-cell failures.

A dirty harness or configuration/hash drift blocks launch or resume. V1 pilot
artifacts and other output namespaces are ineligible for reconciliation.

For every attempt, the release records raw responses, private Gemma thinking,
tokens, tool calls, files read, runtime, failures, recoveries, model settings,
prompt hashes, guide provenance, the final answer, and the grader response.

## Analysis policy and final status

Questions are the paired sampling unit. Analyses report lenient and strict
scores, question-clustered bootstrap intervals, actual token/runtime compute,
tool behavior, and failures. Failed trajectories and negative results remain in
the raw release. Nominal tool budgets are not treated as equivalent to actual
compute.

The final run, `studyloop-full-source-grounded-v2-final`, used harness commit
`6435f65e381e1d5ffe5877a8147738596417967f`. It completed 525 cells and retained
15 terminal failures. The run package and publication checks are described in
[RESULTS_DATA.md](RESULTS_DATA.md); hardware constraints are documented in
[COMPUTE_CONSTRAINTS.md](COMPUTE_CONSTRAINTS.md).
