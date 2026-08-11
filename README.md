# StudyLoop

StudyLoop is a small, inspectable research artifact asking whether an AI agent
learns a codebase more effectively through active self-questioning and revision
than through a one-pass cheatsheet.

The experiment uses the DSPy subset of StudyBench and compares three
exam-agnostic conditions:

1. **Base** — no precomputed study artifact.
2. **Cheatsheet** — one guide produced in a single repository-study session.
3. **StudyLoop** — a guide produced through survey, self-questioning, grounded
   answering, critique, and revision.

Study stages cannot access evaluation questions, gold answers, rubrics,
benchmark evidence, topic labels, or summaries derived from the exam. Guides
are frozen before evaluation.

## Project status

This repository is a work-in-progress research release, not a completed
benchmark submission.

| Component | Status |
| --- | --- |
| Base evaluation harness | Implemented and tested |
| Evaluation thinking on/off | Implemented as a separate factor |
| Resumable five-question Base pilot | Completed |
| Cheatsheet harness | Implemented, tested, and run |
| StudyLoop harness | Implemented, tested, and run |
| Resumable 30-cell joint Search-5 runner | Completed |
| Frozen study guides | Generated and audited |
| Joint five-question Search-5 pilot | Completed and audited |
| Source-grounded v2 treatment gate | Implemented and repository-only pilot passed |
| Full 30-question, multi-budget experiment | Running locally; generated state is not published |

The full offline suite passes 69 tests, including all 35 pre-existing Base
tests. The harness pins the model and data revisions, keeps Ollama on a
loopback-only connection, confines repository tools to the target checkout,
preserves raw failures, and records model, prompt, token, tool, file, runtime,
and grader metadata.

## Provider separation

The two providers have deliberately non-overlapping roles:

```text
StudyBench question
        ↓
Gemma 4 12B searches the pinned DSPy repository and writes the answer
        ↓
GPT-5.6 Sol grades the completed answer against grader-only benchmark data
```

- `gemma4:12b-it-qat`, served privately through Ollama, performs all repository
  work, guide generation, and answer generation.
- `gpt-5.6-sol`, called through the OpenAI Responses API, grades only the final
  completed answer.

The grader does not search the repository, answer evaluation questions, write
study guides, or receive Gemma's thinking trace. Gemma never receives gold
answers, rubrics, or benchmark evidence.

## Experimental design

The planned factorial experiment separates studying method from
evaluation-time thinking:

| Factor | Levels |
| --- | --- |
| Study method | Base, Cheatsheet, StudyLoop |
| Evaluation thinking | Off, On |
| Evaluation tool budget | Direct, Search-5, Search-20 |

The full design contains 18 cells and 30 paired questions, or 540 evaluation
trajectories. Primary analysis will compare score against actual generated
compute as well as nominal tool budgets.

The fixed StudyLoop process is:

```text
survey repository
→ build concept map
→ generate self-questions
→ answer using repository tools
→ critique weak or unsupported understanding
→ revise one fixed guide
→ freeze and hash the guide
→ evaluate on unseen questions
```

The protocol, data boundaries, recovery rules, and fixed grader are specified
in [the experiment protocol](docs/EXPERIMENT_PROTOCOL.md).

## Base pilot result

The completed v3 engineering pilot evaluated the first five pinned DSPy items
under Base/Search-5 with evaluation thinking off and on. All ten cells completed
and made exactly ten included grading calls.

| Metric | Thinking off | Thinking on |
| --- | ---: | ---: |
| Mean lenient score | 15.8 | 26.8 |
| Mean strict score | 0.0 | 0.0 |
| Mean runtime per answer | 8.5 min | 17.8 min |
| Total runtime | 42.3 min | 88.9 min |
| Answerer output tokens | 7,032 | 12,389 |

The official paired mean lenient difference was +11 points, but the five
questions form one narrow GEPA topic cluster and the paired interval crossed
zero. One 42-point grader decision was materially debatable; changing only that
decision reduces the descriptive difference to +2.6. The official frozen-grader
result and the conservative sensitivity analysis are both retained.

This pilot validates the engineering path. It does not establish a general
benefit from thinking or from any study method. See the complete
[Day 2 results](docs/DAY2_RESULTS.md) and the earlier
[Day 1 results](docs/PILOT_RESULTS.md).

## Joint pilot result

The completed joint Search-5 engineering pilot generated one frozen
Cheatsheet, one frozen StudyLoop guide, and 30 evaluation trajectories:

```text
5 fixed questions x 3 study methods x 2 evaluation-thinking modes
```

All 30 cells completed on their first evaluation attempt. Mean lenient scores
were:

| Study method | Thinking off | Thinking on | Across both modes |
| --- | ---: | ---: | ---: |
| Base | 10.8 | 12.2 | 11.5 |
| Cheatsheet | 12.2 | 29.0 | 20.6 |
| StudyLoop | 19.6 | 16.2 | 17.9 |

Every strict score was zero because every answer missed at least one core
rubric claim. An audit independently recomputed all 30 scores without finding
a scoring or serialization error.

The strongest engineering finding is a study-treatment failure rather than a
performance ranking. The successful Cheatsheet and StudyLoop runs each used
only one broad repository `glob` and no source-file reads. Both resulting
guides were generic, and neither contained the GEPA details needed by this
narrow question cluster. The current study prompts should therefore not be
scaled unchanged to the full experiment. The preregistered replacement is the
[source-grounded v2 treatment](docs/TREATMENT_V2_PROTOCOL.md).

See the complete [joint pilot results](docs/JOINT_PILOT_RESULTS.md) for paired
descriptive effects, exact five-question resample intervals, compute, grader
and trajectory audits, guide provenance, limitations, and the next gate.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Access to the pinned StudyBench dataset and DSPy repository revisions
- A private Ollama endpoint containing the pinned Gemma model
- An OpenAI API key for grading only

The documented environment uses Ollama 0.32.5 on the same Linux host at the
loopback-only endpoint `127.0.0.1:11434`. Do not expose the Ollama port publicly.

## Setup

Clone the exact external inputs into ignored artifact directories:

```bash
mkdir -p artifacts/datasets artifacts/repos

git clone https://huggingface.co/datasets/jacobli/studybench \
  artifacts/datasets/studybench
git -C artifacts/datasets/studybench checkout --detach \
  11e27d7c4e7ac98515ef383fe4bf6700ff6821f2

git clone https://github.com/stanfordnlp/dspy.git artifacts/repos/dspy
git -C artifacts/repos/dspy checkout --detach \
  9cdb0aac28b2a04b064e40697ccd301872cf6a43
```

Install the locked Python environment:

```bash
uv sync --locked
```

Copy the safe template, add the local grader key, and load it without printing
its value:

```bash
cp .env.example .env
set -a
source .env
set +a
```

`.env` is ignored. Never commit, log, paste, or send `OPENAI_API_KEY`.

The harness pins:

- StudyBench revision
  `11e27d7c4e7ac98515ef383fe4bf6700ff6821f2`;
- DSPy commit `9cdb0aac28b2a04b064e40697ccd301872cf6a43`;
- Gemma model tag and digest;
- a 32,768-token Ollama context;
- GPT-5.6 Sol with high reasoning and strict Structured Outputs.

## Run the Base condition

Run one Search-5 question with evaluation thinking off:

```bash
uv run python -m src.evaluation.run_exam \
  --condition base \
  --question-limit 1 \
  --max-tool-iterations 5
```

Add `--evaluation-thinking` for the paired thinking-on cell. Use
`--max-tool-iterations 0` for Direct or `20` for Search-20.

Run or resume the frozen ten-cell Base pilot with:

```bash
UV_CACHE_DIR=/tmp/studyloop-uv-cache \
  uv run python -m src.evaluation.run_base_pilot
```

Live commands require the private Ollama tunnel and make paid OpenAI grading
calls. The pilot has already completed; rerun it only when intentionally
reproducing that engineering result.

## Generate and use the study guides

The Cheatsheet implementation is deliberately split into two steps. Guide
generation has no dataset argument and cannot load StudyBench items:

```bash
uv run python -m src.studying.cheatsheet
```

This uses Gemma with thinking disabled, allows at most 20 root-confined
repository tool calls, and rejects a final guide over 2,048 generated tokens.
It writes the raw study trajectory before validation and stores the valid frozen
guide under `results/studies/cheatsheet/`. Both locations are ignored generated
state. The command is long-running because it uses the private Ollama model; do
not run it casually.

StudyLoop uses the same ceilings but runs a fixed six-stage process:

```text
survey (5 tools)
→ concept map (no tools)
→ 8 self-questions (no tools)
→ grounded answers (12 tools)
→ critique (3 tools)
→ final revision (no tools)
```

Generate its frozen guide with:

```bash
uv run python -m src.studying.studyloop
```

Every stage, intermediate artifact, prompt hash, model response, token count,
tool call, file read, recovery, and runtime is retained in ignored generated
state. Only the final revised guide is injected during evaluation.

After generation, pass the exact artifact to every Cheatsheet evaluation cell:

```bash
uv run python -m src.evaluation.run_exam \
  --condition cheatsheet \
  --guide-path results/studies/cheatsheet/<study-id>.json \
  --question-limit 1 \
  --max-tool-iterations 5
```

Use the equivalent command for StudyLoop:

```bash
uv run python -m src.evaluation.run_exam \
  --condition studyloop \
  --guide-path results/studies/studyloop/<study-id>.json \
  --question-limit 1 \
  --max-tool-iterations 5
```

Evaluation revalidates the guide hash and provenance before loading benchmark
items. It records the same guide hash in each raw completed-run record. The
evaluation command makes paid OpenAI grading calls.

## Reproduce the joint five-question pilot

The completed joint pilot has one resumable entry point:

```bash
set -a
source .env
set +a

UV_CACHE_DIR=/tmp/studyloop-uv-cache \
  uv run python -m src.evaluation.run_joint_pilot
```

Run this only from a clean committed harness revision. It first performs a
no-cost preflight, then generates and hashes the Cheatsheet guide followed by
the StudyLoop guide. Only after both guides pass provenance validation does it
load the five fixed StudyBench items and execute the preregistered 30-cell
Search-5 order. The evaluation phase makes exactly 30 Gemma answer runs and 30
paid OpenAI grading calls when completed without retries. The two guide runs
are additional long-running Gemma inference.

All joint-pilot state is isolated under:

```text
results/pilots/joint-search5-five-question-v1/
├── state.json
├── raw/
├── scores.csv
└── studies/
```

The checkpoint records the committed harness revision, exact cell order, guide
artifact and content hashes, attempts, and completed trajectories. Re-run the
same command after an interruption; it validates existing guide hashes and
reconciles completed JSONL trajectories before continuing. It will not read or
append the historical Base-pilot score table.

The official pilot has already completed. Do not delete its ignored checkpoint
or rerun it unless intentionally reproducing the frozen engineering result.

## Outputs

## Full source-grounded v2 experiment

The full runner creates an isolated, atomic checkpoint and sequentially runs
the 540 cells defined in the v2 protocol. It generates and validates both guides
before loading evaluation items, retries each failed evaluation at most three
times, reconciles completed raw trajectories on restart, and continues past a
terminal per-cell failure:

```bash
set -a; source .env; set +a
.venv/bin/python -m src.evaluation.run_full_experiment
```

Use `--prepare-only` for the repository-only treatment pilot and plan audit;
rerunning without that flag resumes the same frozen checkpoint.

Production execution uses `studyloop-full-experiment.service`. Inspect it with:

```bash
./scripts/experiment_status.sh
systemctl status studyloop-full-experiment.service
journalctl -u studyloop-full-experiment.service -f
tail -F results/experiments/studyloop-full-source-grounded-v2-final/service.log
```

Stop safely with `sudo systemctl stop studyloop-full-experiment.service` and
resume idempotently with `sudo systemctl start studyloop-full-experiment.service`.
The service does not restart after a successful completed run.

For a clean cloud reproduction—including exact model/digest checks, pinned
inputs, preflight, preparation-only guide validation, portable systemd install,
launch, monitoring, and backup boundaries—follow
[CLOUD_RUN.md](docs/CLOUD_RUN.md).

A standalone evaluation run writes:

```text
results/raw/<run_id>.jsonl
results/scores.csv
```

Raw Ollama responses are saved before parsing. Gemma thinking is logged locally
when enabled but is never sent to the grader. API keys are never serialized.

Downloaded inputs, trajectories, score rows, diagnostic reports, and pilot
checkpoints are ignored because they are generated or machine-specific research
state. The current source release therefore includes aggregate pilot reports,
not the private raw trajectories.

## Context-capacity diagnostic

The local 16K and 32K synthetic diagnostics both passed; 32K was selected as a
compute-constrained operating point. The diagnostic does not load StudyBench
data:

```bash
uv run python -m src.diagnostics.context_capacity
```

See [compute constraints](docs/COMPUTE_CONSTRAINTS.md) for the measurements,
decision rule, and limitations.

## Tests

The offline suite does not require an API key or live Ollama model:

```bash
uv lock --check
uv run python -m compileall -q src tests
uv run python -m unittest discover -s tests -v
```

## Repository map

```text
prompts/                 versioned study, answer, and grading prompts
src/agents/              provider clients, tool protocol, and agent loop
src/diagnostics/         context-capacity diagnostic
src/evaluation/          dataset adapter, grader, exam runner, and pilot runner
src/studying/            frozen-guide contracts and study-condition generators
src/logging/             JSONL trajectory and CSV score writers
tests/                   offline acceptance and regression tests
docs/                    protocol, compute notes, pilot plans, and results
```

## Research limitations

- The completed study runs satisfied the mechanical workflow but not the
  intended source-grounding treatment: each successful guide run used one
  broad `glob` and no source-file reads. The current prompts should not be
  scaled unchanged.
- The completed pilot used five non-random questions from one topic cluster.
- The answerer is a quantized 12B model on constrained local hardware.
- Thinking roughly doubled runtime in the pilot and did not reliably improve
  precise API synthesis.
- All strict pilot scores were zero because every answer missed at least one
  core rubric claim.
- Raw trajectories are not part of the current source release.

## Documentation

- [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md)
- [Compute constraints](docs/COMPUTE_CONSTRAINTS.md)
- [Five-question pilot protocol](docs/FIVE_QUESTION_PILOT.md)
- [Day 1 results](docs/PILOT_RESULTS.md)
- [Day 2 results](docs/DAY2_RESULTS.md)
- [Joint pilot results](docs/JOINT_PILOT_RESULTS.md)

## License

StudyLoop is released under the [MIT License](LICENSE).
