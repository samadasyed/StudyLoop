# Base engineering pilot

Status: completed one-question engineering pilot; not an inferential benchmark
result.

## Purpose

This pilot tested whether the frozen dual-provider pipeline can complete paired
Base trajectories while preserving the experimental role boundary:

- Gemma 4 12B studies the DSPy repository and answers the question.
- GPT-5.6 Sol receives only the completed candidate answer and grader-only
  StudyBench material.
- Evaluation thinking is the only changed factor in the final pair.

The pilot used the first pinned DSPy StudyBench item,
`dspy_db6c58a4b861`, on 2026-07-29. Both paired runs used harness commit
`3796139bb770e3ac037e60cb5710b6139734d0ad`, Search-5, the same model digest,
32,768-token context, 2,048-token per-call output cap, seed, temperature, tool
caps, prompts, dataset revision, repository commit, and grader settings.

## Paired result

| Metric | Thinking off | Thinking on |
| --- | ---: | ---: |
| Lenient score | 0.0 | 0.0 |
| Strict score | 0.0 | 0.0 |
| Runtime | 475.3 s | 1,056.1 s |
| Cumulative answerer input tokens | 23,662 | 31,736 |
| Cumulative answerer output tokens | 1,718 | 3,296 |
| Maximum prompt tokens | 6,405 | 6,153 |
| Thinking characters | 0 | 7,648 |
| Tool calls | 5 | 5 |
| Tool errors | 1 | 0 |
| Files touched by retrieval tools | 2 | 240 |
| Thinking-only action recoveries | 0 | 4 |
| Grader input tokens | 6,502 | 6,125 |
| Grader output tokens | 443 | 563 |

Run identifiers:

- thinking off:
  `20260729T232429587836Z-base-no-think-dspy_db6c58a4b861-7de72527`;
- thinking on:
  `20260729T233231826856Z-base-think-dspy_db6c58a4b861-0c8f92d2`.

Raw trajectories and the score table are local ignored research outputs. They
are intentionally not committed.

## What this establishes

The final harness can complete both sides of the evaluation-thinking factor,
including local repository use, final-answer generation, isolated API grading,
and full failure/recovery logging.

On this single question, thinking used about 2.2 times the wall time and nearly
twice the generated tokens without improving the score. It also produced much
broader retrieval because a `grep` call scanned many repository files. This is
a useful negative pilot observation, not evidence of a general thinking effect.
One non-randomly selected question cannot support a performance conclusion.

Both zero scores also mean successful execution is not sufficient evidence that
the task or grader configuration is scientifically ready. The candidate answers
and claim-level grader decisions need human inspection before scaling.

## Independent claim audit

A separate manual artifact audit agreed with all ten GPT claim decisions: five
unsatisfied claims for each candidate.

For both answers:

- the code failed to recover the positional reflection request from
  `reflection_lm.history[-1]["prompt"]`;
- it substituted a hand-written LM class for the required two real `DummyLM`
  instances;
- it did not provide the required five-argument GEPA feedback metric returning
  score plus feedback;
- it did not construct the requested valid one-budget GEPA compile; and
- it did not reliably print
  `optimized.predictor.signature.instructions`.

The thinking answer additionally supplied two mutually exclusive GEPA budget
controls. These are direct rubric violations, so the observed `0.0` scores are
plausible rather than a grader-format artifact. This audit was performed by the
development agent and does not replace confirmation by a human reviewer.

## Engineering attempts excluded from comparison

Earlier trajectories exposed and preserved four implementation constraints:

1. Ollama 0.32.5 did not parse Gemma's argument-bearing native tool-control
   sequence.
2. A code-heavy local generation exceeded the original 300-second request
   timeout while the tunnel remained healthy.
3. Long final answers were unreliable when wrapped in JSON.
4. Thinking-enabled Gemma sometimes stopped after reasoning without emitting a
   visible repository action.

The final protocol uses short schema-constrained tool/readiness actions,
plain-text final answers, a 900-second transport timeout, and one fixed
non-thinking action-emission recovery after a thinking-only turn. Those
decisions are documented in
[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) and held fixed in the paired
result above.

## Next gate

Before a five-question paid Base pilot:

1. Have a human reviewer confirm the two candidate-answer and claim audits.
2. Decide whether the thinking-only recovery policy is acceptable as part of
   the factorial treatment.
3. If accepted, freeze commit `3796139` and run the paired five-question Base
   pilot without further prompt or harness tuning.

Cheatsheet and StudyLoop conditions should remain unimplemented until this gate
is resolved.
