# StudyLoop

StudyLoop is an inspectable research harness for testing whether an AI agent
benefits from studying a codebase before it sees the questions it will later
answer.

The completed experiment compared three exam-agnostic conditions on the 30
DSPy questions in StudyBench:

1. **Base** — no precomputed study artifact.
2. **Cheatsheet** — one source-grounded guide written in a single study session.
3. **StudyLoop** — survey, concept map, self-questions, grounded answers,
   critique, and revision into one guide.

The guides were created before any benchmark question was loaded, then hashed
and reused unchanged. StudyLoop does not train model weights or preserve memory
between questions; it tests the usefulness of a reusable external study
artifact.

## Result in brief

The full factorial run planned 540 trajectories:

```text
30 questions
× 3 study methods
× 3 repository-search budgets (Direct, Search-5, Search-20)
× 2 evaluation-thinking modes (Off, On)
```

Of those, 525 completed with a valid answer and grade. Mean lenient scores were
12.8 for Base, 13.4 for Cheatsheet, and 15.3 for StudyLoop. StudyLoop finished
highest in aggregate, but its paired uncertainty intervals against both
comparators included zero. The more informative pattern was that Cheatsheet led
all thinking-off settings, while Base became strongest when repository search
and evaluation-time thinking were both abundant.

This is a suggestive result from one model, one repository, and one guide per
study method—not evidence that StudyLoop is generally superior. See the
[full results and limitations](docs/FULL_EXPERIMENT_RESULTS.md).

## What this repository provides

- A provider-separated evaluation harness: local Gemma studies and answers;
  GPT-5.6 Sol grades completed answers only.
- Root-confined `glob`, `grep`, and `read_file` tools with complete JSONL
  trajectory logging.
- Frozen-guide contracts with hashes, provenance, and source-grounding checks.
- Individual-cell and resumable 540-cell experiment runners.
- Versioned prompts, offline tests, cloud preflight, and optional systemd
  deployment helpers.
- A reproducibility record and a separately packaged raw-results release.

The critical data boundary is:

```text
pinned DSPy repository + unseen StudyBench question
                    ↓
Gemma 4 12B studies, searches, and writes the answer
                    ↓
GPT-5.6 Sol receives the completed answer and grader-only material
```

Gemma never receives gold answers, rubrics, benchmark evidence, topic labels,
or exam-derived summaries. The grader receives neither the study condition nor
Gemma's private thinking trace.

## Quick start

Requirements:

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Ollama with the pinned `gemma4:12b-it-qat` model for live answer runs
- an OpenAI API key for live grading

Install the locked environment and run the no-cost offline checks:

```bash
uv sync --locked
uv lock --check
uv run python -m compileall -q src tests
uv run python -m unittest discover -s tests -v
```

The unit suite uses fixtures and does not require Ollama, StudyBench, or an
OpenAI key.

### Fetch the pinned inputs

Downloaded inputs live under ignored `artifacts/` directories:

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

Copy the safe environment template and add local values without printing them:

```bash
cp .env.example .env
chmod 600 .env
set -a
source .env
set +a
```

`.env` is ignored. Never commit or log `OPENAI_API_KEY`.
The frozen live protocol rejects `OPENAI_BASE_URL` overrides so the grader key
cannot be redirected to a custom endpoint.

`OLLAMA_BASE_URL=http://127.0.0.1:11434` is appropriate when Ollama runs on the
same host. For the documented SSH-tunnel setup, override it with
`http://127.0.0.1:11435`. Never expose Ollama directly on a public interface.

## Run one evaluation cell

Run Base with five repository calls and evaluation thinking disabled:

```bash
uv run python -m src.evaluation.run_exam \
  --condition base \
  --question-limit 1 \
  --max-tool-iterations 5
```

Add `--evaluation-thinking` for thinking on. Set
`--max-tool-iterations 0` for Direct or `20` for Search-20.

This command uses live Gemma inference and paid OpenAI grading. Review its full
interface before adapting it:

```bash
uv run python -m src.evaluation.run_exam --help
```

## Generate frozen guides

Generate the one-pass guide:

```bash
uv run python -m src.studying.cheatsheet
```

Generate the six-stage StudyLoop guide:

```bash
uv run python -m src.studying.studyloop
```

Both methods share a 20-call ceiling, a 2,048-token final-guide cap, and the v2
source-grounding floor: at least six explicit source-file reads and at least
four exact cited paths. Failed attempts and malformed model outputs are
preserved. Valid guides are written beneath ignored `results/studies/` paths.

Pass the exact artifact to an evaluation condition:

```bash
uv run python -m src.evaluation.run_exam \
  --condition studyloop \
  --guide-path results/studies/studyloop/<study-id>.json \
  --question-limit 1 \
  --max-tool-iterations 5
```

The evaluator revalidates the guide content hash and provenance before loading
benchmark items.

## Reproduce the full experiment

The full runner generates and validates both guides before loading evaluation
questions, freezes an exact 540-cell plan, retries failed cells at most three
times, and resumes from an atomic checkpoint:

```bash
set -a
source .env
set +a

uv run python -m src.evaluation.run_full_experiment --prepare-only
uv run python -m src.evaluation.run_full_experiment
```

`--prepare-only` performs the repository-only treatment validation and freezes
the plan without starting evaluation. `--output-root PATH` creates an isolated
experiment namespace. The runner requires a clean committed harness revision so
that resume checks can detect protocol drift.

The complete run is long-running and makes hundreds of paid grading calls. Use
the [reproduction and deployment guide](docs/REPRODUCING.md) for hardware,
preflight, systemd, monitoring, recovery, and backup instructions.

## Adapt StudyLoop for another experiment

The main extension points are intentionally visible:

- [`prompts/`](prompts/) contains every study, answer, and grading prompt.
- [`src/evaluation/run_exam.py`](src/evaluation/run_exam.py) defines one
  evaluation path.
- [`src/evaluation/run_full_experiment.py`](src/evaluation/run_full_experiment.py)
  freezes the DSPy factorial plan and resumable execution policy.
- [`src/studying/`](src/studying/) contains the two guide generators and shared
  provenance contract.
- [`src/evaluation/dataset.py`](src/evaluation/dataset.py) is the StudyBench
  adapter boundary.

For a new domain or design, create a new experiment name/output namespace and
version any changed prompts or treatment rules. Do not reuse checkpoints after
changing the model, corpus, guide, grader, factor grid, or data-separation
policy. Keep benchmark answers and grading material inaccessible to every study
and answer stage.

## Outputs and released data

Standalone runs write raw JSONL trajectories and a CSV score table under
ignored `results/` paths. The completed full experiment additionally produced
frozen guides, checkpoints, a canonical score table, failure analysis,
compute summaries, and a performance-versus-compute plot.

The complete 56 MB result package—including successful and failed attempts and
Gemma thinking—is prepared as a checksummed GitHub Release asset rather than
being added to normal Git history. Its contents, licenses, integrity checks,
and publication status are documented in the
[results data guide](docs/RESULTS_DATA.md).

## Documentation

- [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md)
- [Source-grounded v2 treatment](docs/TREATMENT_V2_PROTOCOL.md)
- [Full experiment results](docs/FULL_EXPERIMENT_RESULTS.md)
- [Compute constraints](docs/COMPUTE_CONSTRAINTS.md)
- [Reproduction and deployment](docs/REPRODUCING.md)
- [Raw results data](docs/RESULTS_DATA.md)

The earlier one- and five-question engineering reports were removed from the
current documentation path after their durable findings were incorporated into
the protocol and final report. Their exact historical text remains available
in Git history.

## License and attribution

StudyLoop is released under the [MIT License](LICENSE). StudyBench data and
grading material are distributed under CC BY 4.0; DSPy and excerpts of its
source are MIT-licensed. See the results data guide for release-specific
attribution and the full report for the research citation trail.
