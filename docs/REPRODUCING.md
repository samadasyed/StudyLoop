# Reproducing and extending StudyLoop

This guide covers the exact completed experiment and the pieces most useful when
adapting StudyLoop to another controlled study. The full reproduction is a
long-running GPU workload with paid grading calls; the offline checks and
preparation gate should pass first.

## Frozen reference configuration

The completed run used:

- one Linux host with an NVIDIA RTX 5090;
- Ollama 0.32.5 and `gemma4:12b-it-qat`;
- one loaded model and one sequential inference request;
- a 32,768-token context and 2,048-token output limit;
- pinned StudyBench and DSPy revisions;
- GPT-5.6 Sol grading through the OpenAI Responses API; and
- harness commit `6435f65e381e1d5ffe5877a8147738596417967f`.

The runner validates the model digest, revisions, prompt hashes, clean harness
commit, guide hashes, and factor grid before resuming. Changing any of these
requires a new experiment name and output directory.

## 1. Prepare the host

Install Git, Python 3.11+, uv, an NVIDIA driver, and Ollama 0.32.5. Confirm the
GPU and tools:

```bash
nvidia-smi
git --version
uv --version
ollama --version
```

For the reference sequential design, configure Ollama for one loaded model and
one parallel request. On a systemd host, an override can set:

```ini
[Service]
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_KEEP_ALIVE=-1"
```

Restart Ollama after changing its service environment. Keep the service bound
to loopback. Do not publish port 11434.

## 2. Install the repository and pinned inputs

Follow the README setup, then verify the checkouts:

```bash
git -C artifacts/datasets/studybench rev-parse HEAD
git -C artifacts/repos/dspy rev-parse HEAD
```

Expected values:

```text
11e27d7c4e7ac98515ef383fe4bf6700ff6821f2
9cdb0aac28b2a04b064e40697ccd301872cf6a43
```

Install the model and verify its immutable digest:

```bash
ollama pull gemma4:12b-it-qat
curl -fsS http://127.0.0.1:11434/api/tags
```

The expected digest is:

```text
38044be4f923e5a55264ed7df4eaac2676651a905f735197c504045140c02bd3
```

If Ollama runs on another private machine, expose it through an SSH local
forward such as `127.0.0.1:11435` and set `OLLAMA_BASE_URL` accordingly. The
same-host default is `http://127.0.0.1:11434`.

## 3. Configure secrets safely

```bash
cp .env.example .env
chmod 600 .env
```

Set `OPENAI_API_KEY` locally. Never print the value or include `.env` in an
archive. Leave `OPENAI_BASE_URL` unset; the frozen live protocol requires the
official OpenAI endpoint. Load configuration with:

```bash
set -a
source .env
set +a
```

Credential presence is checked before paid evaluation. No OpenAI call is made
during guide generation or the repository-only preparation gate.

## 4. Run offline acceptance checks

```bash
uv lock --check
uv run python -m compileall -q src tests
uv run python -m unittest discover -s tests -v
uv build
```

These commands validate configuration, tool confinement, guide contracts,
source-grounding requirements, provider parsing, scoring, the exact 540-cell
plan, and checkpoint invariants without live inference.

## 5. Run the live preflight

The preflight validates commands, GPU visibility, Ollama version, pinned model
digest, a short live model response, repository revisions, credential presence,
and disk capacity:

```bash
./scripts/cloud_preflight.sh
```

This does not grade benchmark answers, but it does make one live local-model
request. Inspect every failure before continuing.

## 6. Freeze the study treatment before evaluation

From a clean committed harness revision:

```bash
uv run python -m src.evaluation.run_full_experiment --prepare-only
```

This creates an isolated checkpoint, generates the Cheatsheet and StudyLoop
artifacts, enforces six distinct successful source reads and four cited paths,
freezes their hashes, loads the 30 question IDs only after guide validation, and
writes the exact 540-cell plan. It does not run or grade evaluation cells.

Inspect the prepared state and guides before authorizing the paid run. Reusing
the same output root preserves the frozen artifacts.

## 7. Launch and resume

Foreground execution:

```bash
uv run python -m src.evaluation.run_full_experiment
```

Use another isolated namespace with:

```bash
uv run python -m src.evaluation.run_full_experiment \
  --output-root results/experiments/<new-experiment-name>
```

The reference runner executes sequentially, retries each failed cell at most
three times, writes checkpoint updates atomically, reconciles valid completed
trajectories on restart, and continues after terminal per-cell failures.
Interrupting and rerunning the same command is the supported resume path.

## Optional detached systemd service

The included template resolves the current repository path and invoking user:

```bash
sudo ./deploy/install_systemd_service.sh
sudo systemctl start studyloop-full-experiment.service
```

Monitor with:

```bash
./scripts/experiment_status.sh
systemctl status studyloop-full-experiment.service
journalctl -u studyloop-full-experiment.service -f
```

Stop safely with:

```bash
sudo systemctl stop studyloop-full-experiment.service
```

Starting the service again resumes the same checkpoint. The service does not
restart after a successful completed run.

## Outputs and backups

The default experiment root is:

```text
results/experiments/studyloop-full-source-grounded-v2-final/
```

It contains the state checkpoint, frozen guides, raw JSONL attempts, score
tables, and completion manifest. Back up the complete experiment directory
together; do not copy only `scores.csv` while the run is active.

Generated state is ignored by Git. Do not back up `.env`, the Ollama model
store, downloaded repositories, virtual environments, or caches as part of a
public result package.

## Adapting the harness

For a new study, treat the reference full runner as an exact example rather than
a universal configuration format:

1. Create a new experiment identifier and output namespace.
2. Version changed prompts and manipulation requirements.
3. Keep study/answer stages separated from grader-only data.
4. Define the factor plan and paired unit before live evaluation.
5. Add offline tests for plan cardinality, provenance, resume drift, and any new
   data adapter.
6. Run a repository-only treatment-fidelity check before loading evaluation
   questions or spending grading credits.
7. Preserve malformed attempts and report missingness by factor setting.

Do not resume an old checkpoint after changing model settings, revisions,
prompts, tools, guides, grader behavior, or factor definitions.
