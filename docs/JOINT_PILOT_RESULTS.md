# Joint Search-5 pilot results

Status: completed five-question, three-condition engineering pilot; not an
inferential benchmark result and not a full StudyLoop experiment.

## The simple version

The joint pilot tested the complete frozen comparison:

```text
                         no guide (Base)
DSPy repository -> one-pass guide (Cheatsheet) -> Gemma answers -> GPT grades
                -> staged revised guide (StudyLoop)
```

Each of the five fixed StudyBench questions was answered once in every study
condition with evaluation thinking off and once with it on. The study guides
were generated and frozen before any benchmark question was loaded. Gemma did
all studying, repository work, and answering. GPT-5.6 Sol graded completed
answers only and received neither condition labels nor Gemma thinking.

All 30 evaluation cells completed on their first attempt. The official run
used harness commit
`e912560438fe65ede72fae0831b8916a2aa8011e` and ran from
`2026-08-02T20:00:59Z` through `2026-08-03T04:01:13Z`.

## Frozen study artifacts

| Artifact | Final tokens | Successful-run tools | Successful-run source reads | Attempts | SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| Cheatsheet | 1,113 | 1 | 0 | 1 | `02786aa8df2056358e4a976f9e2f0f2275f3d28f83852bc2e74b0df77f37ba62` |
| StudyLoop | 916 | 1 | 0 | 2 | `f1584f0447002b59df24efe07909dddf014da9255e1b6e56e17fa45e63a499f8` |

The Cheatsheet used one broad repository `glob`. StudyLoop's successful
attempt used one broad `glob` during survey, then completed concept mapping,
eight self-questions, grounded-answer, critique, and revision stages without
another repository call. Neither final guide mentions GEPA,
`signature.instructions`, GEPA's five-argument metric, or its budget controls.

StudyLoop's first attempt is preserved separately. It used six repository
tools, including five calls during grounded answering, but failed before a
valid guide was frozen because its grounded-answer output was malformed JSON.
The unchanged second attempt succeeded but performed much less source work.

This is the pilot's most important engineering finding: data separation and
stage sequencing worked, but treatment fidelity was weak. The successful
StudyLoop artifact was revised through the intended stages, yet its allegedly
grounded stages were not grounded in source reads. The comparison therefore
measures these particular generic artifacts, not a strong implementation of
active source-grounded study.

## Official frozen-grader scores

| Study method | Evaluation thinking | Questions | Mean lenient | Mean strict | Mean runtime |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | Off | 5 | 10.8 | 0.0 | 8.7 min |
| Base | On | 5 | 12.2 | 0.0 | 19.4 min |
| Cheatsheet | Off | 5 | 12.2 | 0.0 | 9.1 min |
| Cheatsheet | On | 5 | **29.0** | 0.0 | 20.2 min |
| StudyLoop | Off | 5 | 19.6 | 0.0 | 9.2 min |
| StudyLoop | On | 5 | 16.2 | 0.0 | 19.1 min |

Question-level lenient scores are shown as `thinking off / thinking on`:

| Question | Base | Cheatsheet | StudyLoop |
| --- | ---: | ---: | ---: |
| `dspy_db6c58a4b861` | 20 / 0 | 16 / 20 | 9 / 0 |
| `dspy_024049972dfc` | 0 / 0 | 0 / 0 | 0 / 0 |
| `dspy_89c0e8c85588` | 34 / 26 | 0 / 80 | 54 / 46 |
| `dspy_52b34e22e3eb` | 0 / 35 | 35 / 35 | 35 / 35 |
| `dspy_9e8d3c68af73` | 0 / 0 | 10 / 10 | 0 / 0 |

The all-mode condition means were 11.5 for Base, 20.6 for Cheatsheet, and 17.9
for StudyLoop. Scores were sparse and strongly item-dependent. The apparent
Cheatsheet advantage is concentrated in Cheatsheet with thinking on, especially
one 80-point answer.

## Paired descriptive effects

Questions are the paired unit. For a study-method main-effect summary, each
question's thinking-off and thinking-on scores were averaged before taking the
study-method difference.

| Comparison | Mean difference | Median | Wins / ties / losses | Exact five-question resample interval |
| --- | ---: | ---: | ---: | ---: |
| Cheatsheet minus Base | +9.1 | +10.0 | 4 / 1 / 0 | 4.0 to 14.1 |
| StudyLoop minus Base | +6.4 | 0.0 | 2 / 2 / 1 | -2.2 to 15.5 |
| StudyLoop minus Cheatsheet | -2.7 | 0.0 | 1 / 2 / 2 | -10.1 to 4.0 |

The interval enumerates all 3,125 five-question paired bootstrap resamples. It
is a finite-sample sensitivity summary, not a population confidence interval:
the questions were not randomly sampled and all belong to a narrow GEPA topic
cluster.

Condition comparisons within each evaluation-thinking mode were:

| Comparison | Mean difference | Wins / ties / losses | Resample interval |
| --- | ---: | ---: | ---: |
| Cheatsheet minus Base, thinking off | +1.4 | 2 / 1 / 2 | -19.2 to 21.0 |
| StudyLoop minus Base, thinking off | +8.8 | 2 / 2 / 1 | -4.4 to 25.0 |
| Cheatsheet minus Base, thinking on | +16.8 | 3 / 2 / 0 | 2.0 to 36.4 |
| StudyLoop minus Base, thinking on | +4.0 | 1 / 4 / 0 | 0.0 to 12.0 |

Evaluation thinking changed the mean lenient score by +1.4 for Base, +16.8
for Cheatsheet, and -3.4 for StudyLoop. These heterogeneous five-question
effects do not establish a general interaction.

## Strict-score audit

Every strict score was zero. This is not an implementation, parsing, or CSV
error.

The audit independently loaded the pinned StudyBench rubric, compared all 144
raw GPT claim decisions with the completed-run metadata, recomputed both scores
locally, and compared them with all 30 CSV rows. There were no mismatches.

Strict scoring returns the lenient score only when every core claim is
satisfied. The number of missing core claims per answer was:

| Missing core claims | Answers |
| ---: | ---: |
| 1 | 3 |
| 2 | 11 |
| 3 | 11 |
| 4 | 5 |

The three near-strict answers were Base/off and Cheatsheet/on on
`dspy_db6c58a4b861`, each missing one core claim, and Cheatsheet/on on
`dspy_89c0e8c85588`, which scored 80 but failed explicit judge-model routing.
Strict therefore correctly records that no answer supplied a complete core
solution. It has a floor effect in this pilot and cannot distinguish methods.

## Grader and failure audit

A manual semantic review covered all 24 decisions for the universally-zero
question plus 25 decisions from five representative high-, middle-, and
zero-score trajectories. No clearly inconsistent decision was found in this
49-decision sample. This was not a second full human grade of all 144 decisions,
so the official numbers remain the frozen GPT grader's output.

The universally-zero item, `dspy_024049972dfc`, asks how to seed GEPA from a
hand-written predictor instruction. All six answers searched for GEPA source or
attempted to do so, but every answer used at least one invalid seeding method:

- passing `instructions=` to `dspy.Predict`;
- setting a predictor-level `.instructions` attribute;
- using a literal `{BASE_INSTRUCTION}` class docstring;
- failing to read and write `predictor.signature.instructions`;
- omitting or mis-shaping GEPA's five-argument feedback metric; or
- omitting the reflection model, budget, or valid compile call.

Every one of its 24 claim decisions was false under the static rubric. Since
neither guide contained the needed API details, this is a shared answer and
retrieval failure rather than evidence of grader-condition bias.

The highest-scoring answer, Cheatsheet/on at 80, demonstrates why lenient and
strict must both be retained. It included a five-argument metric, score plus
written feedback, a separate reflection LM, and question-only examples, but it
never routed the judge call to the intended judge LM. The answer therefore
covered substantial partial knowledge but was not a correct end-to-end
solution.

Across all evaluation cells, Gemma made 147 repository tool calls: 22 `glob`,
36 `grep`, and 89 `read_file`. Five `read_file` calls returned ordinary
file-not-found errors; the errors were returned to Gemma and the cells
continued. No failed cell or grader retry was used to improve a score.

The bounded compatibility recoveries triggered 49 times during evaluation:

| Recovery | Count |
| --- | ---: |
| Thinking without visible action | 41 |
| Thinking without visible final answer | 5 |
| Plain final-readiness follow-up | 1 |
| Embedded final content discarded and regenerated | 1 |
| Empty visible final regenerated | 1 |

All recovery generations and runtime are included in the condition's compute.

## Compute

| Metric | Thinking off | Thinking on | On / off |
| --- | ---: | ---: | ---: |
| Total evaluation runtime | 134.8 min | 293.5 min | 2.18x |
| Mean runtime per answer | 9.0 min | 19.6 min | 2.18x |
| Cumulative answerer input tokens | 332,496 | 498,186 | 1.50x |
| Answerer output tokens | 22,267 | 43,622 | 1.96x |
| Repository tool calls | 72 | 75 | 1.04x |
| Repository paths recorded | 1,778 | 2,281 | 1.28x |

The path count includes paths returned by broad `glob` and `grep` operations;
it is not a count of files carefully read.

The 30 official grader calls used 147,703 input tokens and 19,054 output
tokens. Evaluation runtime summed to 25,701.1 seconds, or about 7.14 hours. The
complete pilot, including guide generation and the preserved failed StudyLoop
guide attempt, took about 8.0 wall-clock hours.

Guide-generation compute was:

| Attempt | Status | Runtime | Input tokens | Output tokens | Tools |
| --- | --- | ---: | ---: | ---: | ---: |
| Cheatsheet | Completed | 7.4 min | 6,619 | 1,758 | 1 |
| StudyLoop attempt 1 | Failed and excluded | 21.1 min | 46,258 | 3,989 | 6 |
| StudyLoop attempt 2 | Completed | 22.8 min | 24,529 | 5,122 | 1 |

Earlier separately named harness-development runs are also preserved locally
but are not part of these aggregates.

## What this pilot establishes

The pilot validates:

- end-to-end Base, Cheatsheet, and StudyLoop execution from one committed
  harness revision;
- guide freezing, provenance, hash reuse, and benchmark-data separation;
- the preregistered interleaved 30-cell order and resumable checkpoint;
- consistent grader application and locally reproducible scoring; and
- bounded compatibility recovery across all conditions.

It does not establish that Cheatsheet is generally better than StudyLoop, that
thinking generally helps, or that either guide method improves codebase
expertise. Five non-random GEPA questions are too narrow, strict score has a
complete floor, and the successful guides did not perform meaningful source
study.

## Next gate

Do not launch the 30-question, multi-budget experiment with these study prompts
unchanged. The next engineering revision should be preregistered as a new
pilot version and should strengthen treatment fidelity without using these
five answers or rubrics for prompt content. In particular:

1. Require the study artifact to cite and actually read repository sources;
   otherwise fail guide generation rather than freeze an ungrounded guide.
2. Add a condition-neutral minimum evidence requirement while retaining the
   same 20-call ceiling and 2,048-token guide cap for Cheatsheet and StudyLoop.
3. Add tests that distinguish a completed stage sequence from genuinely
   source-grounded study.
4. Validate the revised manipulation on repository-only diagnostics or fresh
   held-out engineering items, not by tuning against these five pilot rubrics.
5. Keep the grader and the current result frozen; any new study protocol must
   write to a new run namespace and preserve this negative result.

The frozen design and model boundaries remain documented in
[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).
