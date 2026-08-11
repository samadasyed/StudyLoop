# Cloud deployment for the full 540-trajectory experiment

This procedure starts a new, isolated reproduction of the source-grounded v2
experiment on one Linux cloud instance. It does not copy, merge, or resume the
partially completed server run. The cloud run generates its own two frozen
guides before freezing and evaluating the same 540-cell factorial plan.

## Invariants

Do not change the model tag or digest, prompts, dataset/repository revisions,
seed, temperature, 32,768-token context, 2,048-token output ceiling, tool caps,
grader, or sequential execution. A faster GPU changes wall time but not nominal
experimental compute. Do not run two experiment services against one output
directory.

Use one NVIDIA GPU with enough host RAM for a 32K context. The original 8 GB
GPU required CPU offload and experienced long timeouts; a 24 GB or larger GPU
is a practical cloud target. This is an operational recommendation, not a new
experimental factor. Keep Ollama at one loaded model and one parallel request.

The run makes 540 paid OpenAI grading calls plus bounded retries. Set account
limits accordingly. Never place the API key in cloud-init, shell history, the
Git repository, logs, or a machine image intended for sharing.

## 1. Prepare the instance

Install a compatible NVIDIA driver and verify `nvidia-smi`. Install the frozen
Ollama version as documented by Ollama:

```bash
curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.32.5 sh
ollama --version
sudo systemctl enable --now ollama
```

Configure Ollama with a systemd override:

```bash
sudo systemctl edit ollama.service
```

Use:

```ini
[Service]
Environment="OLLAMA_HOST=127.0.0.1:11434"
Environment="OLLAMA_CONTEXT_LENGTH=4096"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_KEEP_ALIVE=5m"
Environment="OLLAMA_NO_CLOUD=1"
```

Then reload and verify loopback binding:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
ss -ltnp | grep 11434
```

The harness supplies 32,768 per request; the 4,096 service value is only the
default for unrelated requests.

## 2. Clone and install

Clone the published cloud branch and use its exact commit:

```bash
git clone --branch cloud-full-experiment --single-branch \
  https://github.com/samadasyed/StudyLoop.git
cd StudyLoop
git status --short --branch
```

Install `uv`, then the exact lockfile:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --locked
```

Fetch the pinned external inputs:

```bash
mkdir -p artifacts/datasets artifacts/repos
git clone https://huggingface.co/datasets/jacobli/studybench artifacts/datasets/studybench
git -C artifacts/datasets/studybench checkout --detach 11e27d7c4e7ac98515ef383fe4bf6700ff6821f2
git clone https://github.com/stanfordnlp/dspy.git artifacts/repos/dspy
git -C artifacts/repos/dspy checkout --detach 9cdb0aac28b2a04b064e40697ccd301872cf6a43
```

## 3. Install the exact model

Try the registry pull first:

```bash
ollama pull gemma4:12b-it-qat
curl -fsS http://127.0.0.1:11434/api/tags | python3 -m json.tool
```

The required digest is:

```text
38044be4f923e5a55264ed7df4eaac2676651a905f735197c504045140c02bd3
```

If the tag is not available from the registry or the digest differs, stop. Copy
the existing server's Ollama model store to the cloud host while Ollama is
stopped, preserving ownership and all manifest/blob files; then restart Ollama
and rerun the digest check. Do not rebuild a merely similar model from another
quantization.

## 4. Configure secrets and validate

```bash
cp .env.example .env
chmod 600 .env
${EDITOR:-vi} .env
./scripts/cloud_preflight.sh
.venv/bin/python -m compileall -q src tests
.venv/bin/python -m unittest discover -s tests -v
```

Only `OPENAI_API_KEY` should need a secret value. `.env`, downloaded inputs,
model files, raw trajectories, checkpoints, and analysis outputs are ignored.
The preflight also makes one ungraded 32K-context Gemma request and can take a
few minutes while the model loads. It does not load StudyBench.

## 5. Prepare without evaluation

Generate and mechanically audit both source-grounded guides before any
StudyBench item or paid grade is run:

```bash
set -a; source .env; set +a
.venv/bin/python -m src.evaluation.run_full_experiment --prepare-only
./scripts/experiment_status.sh
```

Expect `Status: prepared`, `0 / 540`, and two completed guide entries in
`results/experiments/studyloop-full-source-grounded-v2-final/state.json`.

## 6. Install and launch the detached service

```bash
./deploy/install_systemd_service.sh
sudo systemctl start studyloop-full-experiment.service
systemctl status studyloop-full-experiment.service --no-pager
./scripts/experiment_status.sh
```

The service resumes idempotently after failure or reboot and stops restarting
after a successful full completion. It runs trajectories sequentially.

Operational commands:

```bash
./scripts/experiment_status.sh
tail -F results/experiments/studyloop-full-source-grounded-v2-final/service.log
sudo journalctl -u studyloop-full-experiment.service -f
sudo systemctl stop studyloop-full-experiment.service
sudo systemctl start studyloop-full-experiment.service
```

Back up the entire ignored experiment directory periodically. Never combine it
with the original server's directory or copy individual completed cells between
runs; their harness commit and frozen-guide hashes differ.

## Outputs

The full output tree is under:

```text
results/experiments/studyloop-full-source-grounded-v2-final/
```

It contains atomic state, raw JSONL trajectories, frozen guides, incremental and
canonical scores, a final manifest, failure analysis, bootstrap intervals,
performance-versus-compute data and SVG, expertise tables, and compute tables.
