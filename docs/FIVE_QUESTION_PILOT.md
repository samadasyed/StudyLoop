# Five-question Base pilot protocol

Historical status: versions 1 and 2 stopped after preserved model/protocol
failures; version 3 completed all ten cells. The later three-condition pilot is
reported separately in [JOINT_PILOT_RESULTS.md](JOINT_PILOT_RESULTS.md).

## Purpose

This is an engineering pilot of the Base/Search-5 condition, not a benchmark
result. It tested whether the harness could complete repeated paired runs,
whether the fixed grader produced useful score variation, and how evaluation
thinking changed compute and retrieval behavior before Cheatsheet and StudyLoop
were built.

All five selected questions concern GEPA optimizer usage. They are the first five
items in the pinned DSPy StudyBench file, selected by exact ID:

1. `dspy_db6c58a4b861`
2. `dspy_024049972dfc`
3. `dspy_89c0e8c85588`
4. `dspy_52b34e22e3eb`
5. `dspy_9e8d3c68af73`

This narrow topic cluster makes the pilot useful for engineering comparisons
but not representative of the full 30-question benchmark.

## Frozen cells

Each question is answered twice by Gemma, once with evaluation thinking off and
once with it on. Pair order alternates to reduce simple time/order effects:

| Sequence | Question | Thinking |
| ---: | --- | --- |
| 1 | `dspy_db6c58a4b861` | Off |
| 2 | `dspy_db6c58a4b861` | On |
| 3 | `dspy_024049972dfc` | On |
| 4 | `dspy_024049972dfc` | Off |
| 5 | `dspy_89c0e8c85588` | Off |
| 6 | `dspy_89c0e8c85588` | On |
| 7 | `dspy_52b34e22e3eb` | On |
| 8 | `dspy_52b34e22e3eb` | Off |
| 9 | `dspy_9e8d3c68af73` | Off |
| 10 | `dspy_9e8d3c68af73` | On |

The remaining settings are fixed:

- condition: Base;
- evaluation budget: Search-5;
- answerer: pinned `gemma4:12b-it-qat` digest through private Ollama;
- grader: `gpt-5.6-sol`, high reasoning, grading only;
- context: 32,768 tokens;
- maximum generated tokens per Ollama call: 2,048;
- temperature: 0;
- seed: 42;
- study thinking: off.

GPT-5.6 Sol receives only the completed candidate answer and grader-only
StudyBench material. It does not answer questions, search the repository, or
see Gemma's thinking trace.

## Recovery and resumption

The thinking-action recovery rule in
[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) remains fixed. A recovery
request is counted as model compute but not as one of the five repository tool
calls.

The pilot runner checkpoints its progress in the ignored file
`results/pilots/base-search5-five-question-v3.json`. It records the StudyLoop
harness commit and refuses to resume on a different revision. On restart, it
checks whether an interrupted attempt already produced a completed trajectory
before issuing another model or grader call. Completed cells are never rerun.

Infrastructure failures may be retried with the same committed harness. Model
or answer-quality failures are retained rather than retried. If the harness
itself must change, this pilot version stops and a separately named version is
required so results from different implementations are not mixed.

### Version 1 stop

Version 1 ran on harness commit `9090ae2` and completed five graded cells. Cell
6 then failed before grading when Gemma returned a valid JSON object labeled
`action: "final"` but placed a long substantive answer in
`arguments.content`. The failed trajectory is
`20260731T043041538063Z-base-think-dspy_89c0e8c85588-075f6043`.

The raw response and approximately 20-minute failed attempt are retained.
Version 1 will not be resumed or mixed with later results. Version 2 adds the
narrow final-signal compatibility rule documented in
[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) and was intended to rerun all
ten cells from one new committed harness revision.

### Version 2 stop

Version 2 ran on harness commit `85ca0ea` and stopped in cell 1 before grading.
After five valid repository calls, Ollama reported a completed tool-free final
response with 54 generated tokens but an empty assistant `content` field. The
failed trajectory is
`20260731T051123650456Z-base-no-think-dspy_db6c58a4b861-50260fba`.

Version 2 used none of the ten newly authorized grader calls. It will not be
retried or mixed with later results. Version 3 adds one bounded visible-final
recovery, retains the same ten-cell plan, and remains within the authorized
grader-call count.

Run or resume all ten cells with:

```bash
set -a
source .env
set +a
UV_CACHE_DIR=/tmp/studyloop-uv-cache \
  uv run python -m src.evaluation.run_base_pilot
```

The environment file is ignored and its values are never placed in the pilot
checkpoint or trajectory metadata.

The completed results and claim audit are reported in
[DAY2_RESULTS.md](DAY2_RESULTS.md).

## Analysis

For each question, report the thinking-on minus thinking-off difference in
lenient and strict score. Also report generated tokens, cumulative input tokens,
maximum prompt size, runtime, tool calls, files read, thinking output, recovery
events, and failures. Inspect all ten claim-level grader decisions against the
candidate answer and benchmark rubric before treating the grader as frozen for
the larger experiment.
