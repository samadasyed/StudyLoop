# DAY 1 RESULTS

Status: completed one-question engineering pilot; not an inferential benchmark
result.

Subsequent five-question paired results are reported separately in
[DAY2_RESULTS.md](DAY2_RESULTS.md).

## The simple version

On Day 1, we built and tested the first working slice of StudyLoop:

```text
StudyBench question
        ↓
Gemma searches the DSPy repository and writes an answer
        ↓
GPT-5.6 Sol grades that completed answer
```

Gemma 4 12B did all repository work and answering. GPT-5.6 Sol only graded the
completed answer afterward and could not help Gemma solve the question.

This was the Base condition: Gemma had the question and bounded repository
tools, but no Cheatsheet or StudyLoop-generated study guide. Those study
conditions remain intentionally unimplemented until the Base pipeline is
scientifically stable.

## What we tested

### Local context capacity

We first tested how much context the available local inference hardware could
reliably sustain:

- 16,384 tokens passed.
- 32,768 tokens passed and became the frozen experimental setting.
- 65,536 tokens was not tested because the 32K stress prompt already took about
  7.2 minutes and moved substantial runtime memory outside GPU VRAM.

This is a compute-constrained operating point, not a claim about Gemma's
architectural maximum.

### Paired Base experiment

We then ran the first pinned DSPy StudyBench item, `dspy_db6c58a4b861`, under
two conditions:

- Base, Search-5, evaluation thinking off.
- Base, Search-5, evaluation thinking on.

Both final runs used harness commit
`3796139bb770e3ac037e60cb5710b6139734d0ad`, the same Gemma model and digest,
question, DSPy revision, prompts, 32K context, 2,048-token per-call output cap,
seed, temperature, tool caps, and GPT grader settings. Evaluation thinking was
the only experimental factor changed.

Smaller smoke tests and failed engineering runs were useful for debugging but
are excluded from the paired comparison.

## Roadblocks and how we fixed them

### 1. Gemma tried to use a tool, but Ollama returned an empty message

A token-level diagnostic showed that Gemma had attempted an argument-bearing
repository search, but Ollama 0.32.5 failed to convert it into a usable
`tool_calls` object.

We replaced that unreliable boundary with a short schema-constrained action:

```text
Gemma: {"action": "tool", "tool_name": "grep", ...}
StudyLoop: executes the search and returns the result
```

This preserves Gemma as the decision-maker while avoiding the broken parser.

### 2. Local generation exceeded the request timeout

A code-heavy final answer took longer than the original 300-second request
timeout. The SSH tunnel was still healthy; local Gemma generation was simply
slow on the available hardware.

We increased the transport timeout to 900 seconds. This gives the same bounded
generation more wall-clock time but does not increase Gemma's token allowance.

### 3. Long code answers were unreliable inside JSON

Long answers contain quotes, newlines, and code. Gemma did not always escape
them correctly inside a JSON answer envelope, causing useful generations to
fail parsing.

We split the responsibilities:

- short repository tool/readiness decisions use structured JSON;
- the substantive final answer is generated as plain text on a tool-free turn.

### 4. Thinking sometimes ended without a visible action

Gemma occasionally produced a private reasoning trace and then stopped without
requesting a tool or giving an answer.

The frozen recovery policy now:

1. logs and counts the thinking-only response;
2. asks once for the visible action with thinking disabled on that recovery
   request;
3. does not consume an additional repository tool call; and
4. fails and preserves the trajectory if recovery still does not produce a
   visible response.

The recovery tokens and runtime remain part of the thinking condition's compute
accounting.

## Final paired result

| Metric | Thinking off | Thinking on |
| --- | ---: | ---: |
| Lenient score | 0.0 | 0.0 |
| Strict score | 0.0 | 0.0 |
| Runtime | 475.3 s (7.9 min) | 1,056.1 s (17.6 min) |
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

Thinking used about 2.2 times the wall time, 34% more cumulative input tokens,
and nearly twice the generated tokens. It did not improve the score on this
question.

## Why both answers scored zero

The question contained a subtle but important trap. The reflection model's
request was not stored only in:

```python
reflection_lm.history[-1]["messages"]
```

GEPA invoked the reflection model with a positional prompt, so the missing
request needed to be recovered from:

```python
reflection_lm.history[-1]["prompt"]
```

A correct runnable answer also needed:

- two real `DummyLM` instances;
- GEPA's five-argument feedback metric returning score plus feedback;
- exactly one GEPA budget control;
- a valid GEPA compile call; and
- the final instruction from
  `optimized.predictor.signature.instructions`.

Both Gemma answers missed most or all of these requirements. They invented
custom LM wrappers and alternative programs instead of explaining and using
the real `history["prompt"]` behavior. The thinking answer also supplied two
mutually exclusive GEPA budget controls.

GPT marked all five rubric claims false for each answer. A separate manual
artifact audit agreed with all ten claim decisions, so the zero scores appear
to be genuine answer failures rather than grader-format failures. This audit
was performed by the development agent and does not replace confirmation by a
human reviewer.

## Why thinking did not help on this question

The simplest explanation is that thinking increased activity without improving
focus.

The thinking run searched much more broadly: its retrieval tools touched about
240 files, compared with two in the no-thinking run. Despite doing more work,
it failed to isolate and apply the small piece of evidence that mattered most.

```text
More reasoning + more searching did not produce better grounding.
```

The task also required precise synthesis across several interacting DSPy APIs.
A local quantized 12B model may have struggled with that synthesis after a long
tool conversation. This is a plausible explanation, not a demonstrated general
limitation of Gemma or thinking.

## What Day 1 establishes

The final harness can now complete:

- local Gemma repository retrieval and answering;
- paired thinking-off and thinking-on runs;
- isolated GPT-5.6 Sol grading;
- strict provider and benchmark-data separation;
- raw response, thinking, tool, runtime, and token logging; and
- bounded recovery with failed trajectories preserved.

Day 1 does **not** establish that thinking is generally useless, that Gemma
cannot solve StudyBench, or that one study method is better than another. This
was one non-randomly selected engineering question, so it cannot support a
general performance conclusion.

## Run record

Final paired run identifiers:

- thinking off:
  `20260729T232429587836Z-base-no-think-dspy_db6c58a4b861-7de72527`;
- thinking on:
  `20260729T233231826856Z-base-think-dspy_db6c58a4b861-0c8f92d2`.

Raw trajectories and the score table are local ignored research outputs. They
are intentionally not committed.

The detailed experimental specification and compatibility decisions are in
[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md). Hardware measurements are in
[COMPUTE_CONSTRAINTS.md](COMPUTE_CONSTRAINTS.md).

## Next gate

Before a five-question paid Base pilot:

1. Have a human reviewer confirm the two candidate-answer and claim audits.
2. Decide whether the one non-thinking visible-action recovery is acceptable as
   part of the operational definition of the thinking condition.
3. If accepted, freeze the implementation introduced by commit `3796139` and
   run the paired five-question Base pilot without further prompt or harness
   tuning.

Cheatsheet and StudyLoop conditions should remain unimplemented until this gate
is resolved.
