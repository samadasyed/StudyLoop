#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

fail=0
check_command() {
  if command -v "$1" >/dev/null 2>&1; then
    echo "OK command: $1"
  else
    echo "MISSING command: $1" >&2
    fail=1
  fi
}

for command in git curl python3 nvidia-smi ollama; do check_command "$command"; done

if ollama --version 2>&1 | grep -q '0\.32\.5'; then
  echo "OK Ollama 0.32.5"
else
  echo "WRONG Ollama version; expected 0.32.5" >&2
  fail=1
fi

if nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >/dev/null 2>&1; then
  echo "OK NVIDIA GPU visible"
else
  echo "NVIDIA GPU unavailable" >&2
  fail=1
fi

if [[ -x .venv/bin/python ]]; then
  echo "OK locked virtual environment"
else
  echo "MISSING .venv; run uv sync --locked" >&2
  fail=1
fi

if [[ -f .env ]]; then
  set -a
  source .env
  set +a
  echo "OK .env"
else
  echo "MISSING .env" >&2
  fail=1
fi

if [[ -n "${OPENAI_API_KEY:-}" ]]; then
  echo "OK grader credential present"
else
  echo "MISSING OPENAI_API_KEY" >&2
  fail=1
fi

expected_digest=38044be4f923e5a55264ed7df4eaac2676651a905f735197c504045140c02bd3
base_url="${OLLAMA_BASE_URL:-http://127.0.0.1:11434}"
valid_base_url=1
if ! python3 - "$base_url" <<'PY'
import sys
from urllib.parse import urlparse

parsed = urlparse(sys.argv[1])
valid = (
    parsed.scheme in {"http", "https"}
    and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    and parsed.username is None
    and parsed.password is None
)
raise SystemExit(0 if valid else 1)
PY
then
  echo "OLLAMA_BASE_URL must be an HTTP(S) loopback URL without credentials" >&2
  fail=1
  valid_base_url=0
fi
if (( valid_base_url )) && payload="$(curl -fsS --max-time 15 "$base_url/api/tags")"; then
  actual_digest="$(python3 -c 'import json,sys; d=json.load(sys.stdin); print(next((m.get("digest", "") for m in d.get("models", []) if m.get("name") == "gemma4:12b-it-qat"), ""))' <<<"$payload")"
  if [[ "$actual_digest" == "$expected_digest" ]]; then
    echo "OK Gemma model digest"
  else
    echo "WRONG/MISSING Gemma digest: ${actual_digest:-none}" >&2
    fail=1
  fi
else
  echo "UNREACHABLE Ollama endpoint: $base_url" >&2
  fail=1
fi

if (( valid_base_url )) && response="$(curl -fsS --max-time 1800 "$base_url/api/generate" \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma4:12b-it-qat","prompt":"Reply with exactly: STUDYLOOP_OK","stream":false,"think":false,"options":{"temperature":0,"seed":42,"num_ctx":32768,"num_predict":32}}')"; then
  visible="$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("response", "").strip())' <<<"$response")"
  if [[ "$visible" == "STUDYLOOP_OK" ]]; then
    echo "OK live 32K model request"
  else
    echo "BAD live model response: $visible" >&2
    fail=1
  fi
else
  echo "FAILED live 32K model request" >&2
  fail=1
fi

dataset_commit="$(git -C artifacts/datasets/studybench rev-parse HEAD 2>/dev/null || true)"
repo_commit="$(git -C artifacts/repos/dspy rev-parse HEAD 2>/dev/null || true)"
[[ "$dataset_commit" == 11e27d7c4e7ac98515ef383fe4bf6700ff6821f2 ]] && echo "OK StudyBench revision" || { echo "WRONG/MISSING StudyBench revision" >&2; fail=1; }
[[ "$repo_commit" == 9cdb0aac28b2a04b064e40697ccd301872cf6a43 ]] && echo "OK DSPy revision" || { echo "WRONG/MISSING DSPy revision" >&2; fail=1; }

available_kb="$(df -Pk . | awk 'NR==2 {print $4}')"
if (( available_kb >= 20 * 1024 * 1024 )); then
  echo "OK disk: at least 20 GiB free"
else
  echo "LOW disk: less than 20 GiB free" >&2
  fail=1
fi

if (( fail )); then
  echo "Cloud preflight FAILED" >&2
  exit 1
fi
echo "Cloud preflight PASSED"
