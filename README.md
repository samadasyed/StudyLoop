# StudyLoop

Can an AI agent develop more useful expertise by actively testing and revising its understanding of a codebase, rather than producing a one-pass cheatsheet?

We compare three exam-agnostic studying conditions on the DSPy subset of StudyBench:

1. No studying
2. One-pass cheatsheet
3. Active self-questioning and note revision

All conditions use the same model, repository snapshot, repository tools, evaluation questions, and inference budgets. Studying algorithms cannot access evaluation questions, gold answers, rubrics, evidence, or labels derived from the exam.

## Why this project exists

A simple study guide may help an agent answer questions more cheaply, but passive note generation can miss gaps in understanding. StudyLoop tests whether an agent benefits from actively generating questions, answering them from the source corpus, critiquing its own understanding, and revising a final fixed guide.

## StudyLoop algorithm

```text
survey repository
→ build concept map
→ generate self-questions
→ answer using repository tools
→ critique weak or unsupported understanding
→ revise a fixed study guide
→ freeze guide
→ evaluate on unseen questions
```

## Experimental conditions

### Base

The model answers each question with the repository tools but receives no precomputed study artifact.

### Cheatsheet

The model studies the repository once and writes a fixed guide. The guide is reused for every evaluation question.

### StudyLoop

The model studies the repository through self-questioning, grounded answering, critique, and revision. The final guide is frozen before evaluation.

## Initial scope

- Benchmark: DSPy subset of StudyBench
- Questions: 30
- Answerer/study model: Gemma 4 12B
- Grader: GPT-5.6 Sol, isolated from studying and answering
- Study methods: Base, Cheatsheet, StudyLoop
- Evaluation-thinking factor: off, on
- Evaluation budgets: direct, 5 tool iterations, 20 tool iterations
- Final guide length: fixed and equal across Cheatsheet and StudyLoop

## First target

```bash
python -m src.evaluation.run_exam \
  --condition base \
  --question-limit 1 \
  --max-tool-iterations 5
```

That command should:

1. Load one evaluation item.
2. Let the agent answer with repository tools.
3. Save the full trajectory.
4. Grade the answer.
5. Write a machine-readable result.

## Reproducibility goals

Every run should record:

- Git commit
- Dataset version
- DSPy repository commit
- Model name
- Model digest and provider role
- Prompt version
- Condition
- Evaluation-thinking and study-thinking settings
- Inference budget
- Cumulative input tokens, maximum per-call prompt tokens, and output tokens
- Tool calls
- Files read
- Runtime
- Score
- Random seed when applicable

## Status

The dual-provider Base milestone is implemented and passes its offline tests.
Gemma performs repository work and answer generation through private Ollama;
GPT-5.6 Sol only grades the completed answer through the OpenAI Responses API.
The synthetic context-capacity diagnostic passed at 16K and 32K, and the
experiment freezes 32K. The first live Base run is waiting on a locally
configured OpenAI API key and an active Ollama SSH tunnel.
Cheatsheet and StudyLoop are intentionally not implemented yet.

The frozen factorial design is documented in
[`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md). Local hardware and
context-window limitations are documented in
[`docs/COMPUTE_CONSTRAINTS.md`](docs/COMPUTE_CONSTRAINTS.md).

## Milestone 1 setup

StudyLoop currently implements only the one-question Base pipeline. It expects
these pinned inputs:

- StudyBench dataset revision:
  `11e27d7c4e7ac98515ef383fe4bf6700ff6821f2`
- DSPy repository commit:
  `9cdb0aac28b2a04b064e40697ccd301872cf6a43`

From a clean checkout, download those exact revisions:

```bash
git clone https://huggingface.co/datasets/jacobli/studybench \
  artifacts/datasets/studybench
git -C artifacts/datasets/studybench checkout --detach \
  11e27d7c4e7ac98515ef383fe4bf6700ff6821f2

git clone https://github.com/stanfordnlp/dspy.git artifacts/repos/dspy
git -C artifacts/repos/dspy checkout --detach \
  9cdb0aac28b2a04b064e40697ccd301872cf6a43
```

Install the locked environment. Start the private Ollama SSH tunnel so its API is
available only through local port `11435`, then configure the two providers:

```bash
uv sync --locked
export OLLAMA_BASE_URL="http://127.0.0.1:11435"
export OLLAMA_MODEL="gemma4:12b-it-qat"
export OPENAI_API_KEY="..."
```

The harness pins the Ollama model digest and the grader model
`gpt-5.6-sol`. The grader uses `high` reasoning and strict Structured Outputs.
Keep the API key in your shell or secret manager; never paste it into repository
configuration or chat.

Gemma requests repository tools through a schema-constrained JSON action
protocol. This works around an Ollama 0.32.5 parser failure observed with
argument-bearing Gemma 4 tool calls and is held constant across all conditions.
The rationale is recorded in
[`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md).

The selected 32K context was measured without loading StudyBench data. Reproduce
the 16K/32K diagnostic with:

```bash
uv run python -m src.diagnostics.context_capacity
```

The measurement and decision rule are recorded in
[`docs/COMPUTE_CONSTRAINTS.md`](docs/COMPUTE_CONSTRAINTS.md).

The completed one-question paired Base pilot, including its negative score and
compute observations, is recorded in
[`docs/PILOT_RESULTS.md`](docs/PILOT_RESULTS.md). It is an engineering result,
not a benchmark conclusion.

The five-question paired Base pilot protocol is in
[`docs/FIVE_QUESTION_PILOT.md`](docs/FIVE_QUESTION_PILOT.md), and its completed
v3 results are reported in
[`docs/DAY2_RESULTS.md`](docs/DAY2_RESULTS.md).

Run the first milestone:

```bash
uv run python -m src.evaluation.run_exam \
  --condition base \
  --question-limit 1 \
  --max-tool-iterations 5
```

Run the paired evaluation-thinking cell with:

```bash
uv run python -m src.evaluation.run_exam \
  --condition base \
  --question-limit 1 \
  --max-tool-iterations 5 \
  --evaluation-thinking
```

Run or resume the preregistered ten-cell pilot with:

```bash
set -a
source .env
set +a
UV_CACHE_DIR=/tmp/studyloop-uv-cache \
  uv run python -m src.evaluation.run_base_pilot
```

The command writes one trajectory to `results/raw/<run_id>.jsonl`, appends a
row to `results/scores.csv`, and prints a score summary. Raw model responses are
saved before parsing. Gemma thinking is logged privately when enabled but is
never sent to the grader. API keys are never serialized.

Run the offline acceptance tests without an API key:

```bash
uv run python -m unittest discover -s tests -v
```
