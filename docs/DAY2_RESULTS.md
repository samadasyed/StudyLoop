# DAY 2 RESULTS

Status: completed five-question paired Base engineering pilot; not an
inferential benchmark result.

## The simple version

Day 2 tested whether the Base/Search-5 harness could finish repeated paired
runs and whether Gemma's evaluation-time thinking changed answer quality:

```text
same StudyBench question
        ↓
Gemma answers once without thinking and once with thinking
        ↓
GPT-5.6 Sol grades each completed answer
```

Gemma performed every repository search and wrote every answer. GPT-5.6 Sol
only graded completed answers against the StudyBench rubric. It never searched
the repository, answered a question, or saw Gemma's thinking.

The completed v3 pilot used harness commit
`903e292e0fcd09e3c4a9a974f3d7fdfce211d83b`, the pinned Gemma digest, 32K
context, Search-5, temperature 0, seed 42, and the fixed high-reasoning GPT
grader. It ran from `2026-07-31T05:18:31Z` to `2026-07-31T07:29:46Z`.

## What ran

The first five exact IDs in the pinned DSPy StudyBench file were each evaluated
with thinking off and on. All five concern GEPA optimizer usage, so this is a
narrow engineering sample rather than a representative benchmark sample.

Pair order alternated as preregistered. All ten v3 cells completed, and exactly
ten GPT grading calls were made.

## Official frozen-grader results

| Question | Thinking off | Thinking on | On minus off | Runtime off | Runtime on |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dspy_db6c58a4b861` | 0 / 0 | 0 / 0 | 0 | 9.2 min | 13.6 min |
| `dspy_024049972dfc` | 0 / 0 | 42 / 0 | +42 | 7.4 min | 15.5 min |
| `dspy_89c0e8c85588` | 44 / 0 | 82 / 0 | +38 | 9.5 min | 18.9 min |
| `dspy_52b34e22e3eb` | 35 / 0 | 0 / 0 | -35 | 8.6 min | 21.5 min |
| `dspy_9e8d3c68af73` | 0 / 0 | 10 / 0 | +10 | 7.7 min | 19.4 min |
| **Mean** | **15.8 / 0** | **26.8 / 0** | **+11.0** | **8.5 min** | **17.8 min** |

Each score is `lenient / strict`. Thinking improved the official lenient score
on three questions, tied on one, and hurt on one. Every strict score was zero
because every answer missed at least one core rubric claim.

The paired mean difference was +11 points and the median difference was +10.
An exact enumeration of the 3,125 five-question paired bootstrap resamples gave
a 95% percentile interval of -13.4 to +34.0. The interval crosses zero, the
sample contains only five non-random questions, and all questions share one
topic. This pilot therefore does not establish a general thinking benefit.

## Compute comparison

| Metric | Thinking off | Thinking on | On/off |
| --- | ---: | ---: | ---: |
| Total runtime | 42.3 min | 88.9 min | 2.10x |
| Mean runtime per answer | 8.5 min | 17.8 min | 2.10x |
| Cumulative answerer input tokens | 107,242 | 136,049 | 1.27x |
| Reported answerer output tokens | 7,032 | 12,389 | 1.76x |
| Thinking characters | 0 | 44,710 | — |
| Repository tool calls | 24 | 25 | 1.04x |
| Repository paths recorded | 246 | 503 | 2.04x |
| Tool errors | 2 | 1 | — |
| Thinking-only action recoveries | 0 | 13 | — |

Thinking used about 2.1 times the runtime, 27% more cumulative input tokens, and
76% more reported output tokens. One thinking final-answer turn also required
the existing thinking-without-final recovery. One no-thinking answer required
the new empty-final recovery. Both succeeded and their compute was counted.

The path counts are dominated by broad glob/grep results and should not be
interpreted as careful reading of every listed file.

## What the scores mean

Thinking sometimes increased partial rubric coverage:

- On `dspy_89c0e8c85588`, the official score rose from 44 to 82. The thinking
  answer covered four of five claims: the five-argument metric, score plus
  critique, separate judge routing, and question-only examples. It still passed
  the reflection model through the wrong GEPA argument, so a core claim failed
  and strict score remained zero.
- On `dspy_024049972dfc`, thinking received 42 points for moving instructions
  from the invalid `Predict(instructions=...)` path into a Signature docstring.
  It still omitted a valid GEPA metric, reflection model, budget, and before/after
  instruction reads.
- On `dspy_9e8d3c68af73`, thinking earned only the 10-point claim for using
  GEPA's light candidate count of six. It still invented the budget formula
  instead of using `auto_budget`, so the dominant 50-point claim failed.

Thinking did not help consistently:

- On `dspy_52b34e22e3eb`, the no-thinking answer correctly avoided GEPA's
  nonexistent `prompt_model` argument and earned 35 points. The thinking answer
  followed that exact decoy and scored zero.
- On `dspy_db6c58a4b861`, both answers missed the required runnable GEPA setup.
  The thinking answer's final text was itself only a JSON repository action, so
  it satisfied no claims.

The recurring failure mode was precise API synthesis. Gemma often found
relevant concepts but mixed real DSPy interfaces with invented constructor
arguments, invalid `DummyLM` usage, or code from other optimizers.

## Claim-level grader audit

The development agent manually compared all 48 GPT claim decisions with the
candidate answers and rubric statements:

- 47 decisions clearly agreed.
- One decision was materially debatable.

The disputed decision is claim `c1` for the thinking answer to
`dspy_024049972dfc`. GPT marked it satisfied because the answer demonstrated a
docstring-bearing Signature. A conservative static reading marks it false
because the runnable code uses the literal placeholder
`"Your BASE_INSTRUCTION goes here as the docstring."` instead of actually
placing the user's `BASE_INSTRUCTION` value in the Signature.

The official result remains the frozen grader's 42 points. If a human reviewer
changes only this decision to false:

- thinking mean lenient score becomes 18.4 instead of 26.8;
- the paired mean thinking difference becomes +2.6 instead of +11.0; and
- the paired bootstrap interval becomes -19.0 to +22.8.

Strict scores remain zero. Because this single 42-point judgment materially
changes the descriptive effect, a human should resolve it before the grader is
treated as frozen for a larger paid experiment.

## Roadblocks and version boundaries

The ten completed results come only from v3. Earlier versions are retained as
engineering evidence and excluded from the paired analysis:

1. **v1:** completed five grades, then Gemma embedded a long answer inside
   `arguments.content` of a structured final-readiness action. The harness
   rejected it before grading.
2. **v2:** made no grading calls. Its first cell ended when Ollama reported a
   completed tool-free response but exposed an empty assistant message.
3. **v3:** narrowly handles embedded final content by discarding it and
   requesting normal plain text, and allows one bounded visible-final recovery
   for an empty completion. All ten cells completed.

Across versions, 15 GPT grading calls were made: five excluded v1 grades and ten
included v3 grades. v2 made none. No grader retry was used to improve a score.

During v3, the empty-final recovery triggered once and succeeded. The embedded
final-content rule did not trigger. Three repository calls returned ordinary
file-not-found tool errors; Gemma received those error results and continued.

## Run record

The ten included run identifiers, in execution order, are:

1. `20260731T051831667236Z-base-no-think-dspy_db6c58a4b861-980de52d`
2. `20260731T052741115923Z-base-think-dspy_db6c58a4b861-d1ddb98b`
3. `20260731T054116785912Z-base-think-dspy_024049972dfc-624e42b6`
4. `20260731T055647545537Z-base-no-think-dspy_024049972dfc-1fb0f0fe`
5. `20260731T060413955332Z-base-no-think-dspy_89c0e8c85588-878ae3df`
6. `20260731T061342182562Z-base-think-dspy_89c0e8c85588-1072af32`
7. `20260731T063237229743Z-base-think-dspy_52b34e22e3eb-443fc408`
8. `20260731T065407650042Z-base-no-think-dspy_52b34e22e3eb-279a428c`
9. `20260731T070240990562Z-base-no-think-dspy_9e8d3c68af73-a530692d`
10. `20260731T071022513715Z-base-think-dspy_9e8d3c68af73-c24dba21`

Raw trajectories, score rows, and pilot checkpoints remain local ignored
research outputs and are intentionally not committed.

## Historical decisions and subsequent milestone

The post-pilot gate is resolved as follows:

1. Keep the GPT decision on the disputed 42-point claim as the official
   frozen-grader result and retain the conservative manual interpretation as a
   sensitivity analysis.
2. Keep the v3 action/final recovery rules as the permanent operational
   definition and apply them uniformly across conditions.
3. Keep the grader and grading prompt unchanged rather than tuning them against
   this narrow pilot.

At the end of Day 2, the next engineering milestone was the Cheatsheet study
path followed by StudyLoop. Both were specified to use Gemma only, study
thinking off, at most 20 repository tool calls, and a 2,048-generated-token
final guide. That milestone and its joint five-question run have since
completed; the outcome and current gate are recorded in
[JOINT_PILOT_RESULTS.md](JOINT_PILOT_RESULTS.md).
