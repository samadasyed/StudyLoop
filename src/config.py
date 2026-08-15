from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


DSPY_COMMIT = "9cdb0aac28b2a04b064e40697ccd301872cf6a43"
STUDYBENCH_REVISION = "11e27d7c4e7ac98515ef383fe4bf6700ff6821f2"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:12b-it-qat"
DEFAULT_OLLAMA_MODEL_DIGEST = (
    "38044be4f923e5a55264ed7df4eaac2676651a905f735197c504045140c02bd3"
)
DEFAULT_GRADER_MODEL = "gpt-5.6-sol"
GRADER_REASONING_EFFORTS = {"none", "low", "medium", "high", "xhigh", "max"}


class ConfigurationError(ValueError):
    """Raised when a run cannot be reproduced from its configuration."""


@dataclass(frozen=True)
class RunSettings:
    dataset_path: Path
    repository_path: Path
    output_root: Path
    model: str
    grader_model: str
    condition: str = "base"
    question_limit: int = 1
    question_ids: tuple[str, ...] = ()
    max_tool_iterations: int = 5
    evaluation_thinking: bool = False
    study_thinking: bool = False
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model_digest: str | None = DEFAULT_OLLAMA_MODEL_DIGEST
    ollama_timeout_seconds: float = 900.0
    ollama_temperature: float = 0.0
    ollama_seed: int = 42
    ollama_context_length: int = 32_768
    ollama_max_output_tokens: int = 2_048
    max_tool_output_chars: int = 4_000
    grader_reasoning_effort: str = "high"
    grader_max_output_tokens: int = 8_192
    expected_repository_commit: str | None = DSPY_COMMIT
    expected_dataset_revision: str | None = STUDYBENCH_REVISION
    grader_api_key: str | None = None
    grader_base_url: str | None = None
    guide_path: Path | None = None

    def validate(self, *, require_credentials: bool = True) -> None:
        if self.condition not in {"base", "cheatsheet", "studyloop"}:
            raise ConfigurationError(
                "condition must be 'base', 'cheatsheet', or 'studyloop'"
            )
        if self.condition == "base" and self.guide_path is not None:
            raise ConfigurationError("Base runs cannot receive a frozen guide")
        if self.condition in {"cheatsheet", "studyloop"} and (
            self.guide_path is None or not self.guide_path.is_file()
        ):
            raise ConfigurationError(
                "Study-condition runs require an existing frozen guide file"
            )
        if self.question_limit < 1:
            raise ConfigurationError("question_limit must be at least 1")
        if any(not question_id.strip() for question_id in self.question_ids):
            raise ConfigurationError("question_ids cannot contain empty values")
        if len(set(self.question_ids)) != len(self.question_ids):
            raise ConfigurationError("question_ids must be unique")
        if self.max_tool_iterations < 0:
            raise ConfigurationError("max_tool_iterations cannot be negative")
        if self.study_thinking:
            raise ConfigurationError(
                "The primary factorial protocol fixes study_thinking=false. "
                "Study-time thinking is reserved for a later ablation."
            )
        if not self.model.strip():
            raise ConfigurationError("An Ollama model is required")
        if not self.grader_model.strip():
            raise ConfigurationError("grader_model cannot be empty")
        require_loopback_url(self.ollama_base_url)
        if self.ollama_timeout_seconds <= 0:
            raise ConfigurationError("ollama_timeout_seconds must be positive")
        if not 0 <= self.ollama_temperature <= 2:
            raise ConfigurationError("ollama_temperature must be between 0 and 2")
        if self.ollama_context_length < 4_096:
            raise ConfigurationError(
                "ollama_context_length must be at least 4096 tokens"
            )
        if self.ollama_max_output_tokens < 1:
            raise ConfigurationError("ollama_max_output_tokens must be positive")
        if self.max_tool_output_chars < 1:
            raise ConfigurationError("max_tool_output_chars must be positive")
        if self.grader_reasoning_effort not in GRADER_REASONING_EFFORTS:
            raise ConfigurationError(
                "Unsupported grader_reasoning_effort: "
                f"{self.grader_reasoning_effort}"
            )
        if self.grader_max_output_tokens < 1:
            raise ConfigurationError("grader_max_output_tokens must be positive")
        if require_credentials and self.model != DEFAULT_OLLAMA_MODEL:
            raise ConfigurationError(
                "The frozen answerer model is "
                f"{DEFAULT_OLLAMA_MODEL}; received {self.model}"
            )
        if (
            require_credentials
            and self.ollama_model_digest != DEFAULT_OLLAMA_MODEL_DIGEST
        ):
            raise ConfigurationError(
                "Live runs require the frozen Gemma model digest"
            )
        if require_credentials and self.grader_model != DEFAULT_GRADER_MODEL:
            raise ConfigurationError(
                "The frozen grader model is "
                f"{DEFAULT_GRADER_MODEL}; received {self.grader_model}"
            )
        if require_credentials and self.grader_base_url is not None:
            raise ConfigurationError(
                "Live primary-protocol grading must use the official OpenAI "
                "endpoint; unset OPENAI_BASE_URL"
            )
        if require_credentials and not self.grader_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is required only for the GPT-5.6 Sol grader. "
                "It is never written to run metadata."
            )
        if not self.dataset_path.is_file():
            raise ConfigurationError(
                f"Dataset JSONL does not exist: {self.dataset_path}"
            )
        if not self.repository_path.is_dir():
            raise ConfigurationError(
                f"Repository directory does not exist: {self.repository_path}"
            )
        if self.expected_repository_commit:
            actual = git_revision(self.repository_path)
            if actual != self.expected_repository_commit:
                raise ConfigurationError(
                    "DSPy repository revision mismatch: "
                    f"expected {self.expected_repository_commit}, got {actual}"
                )
            require_clean_git(self.repository_path, label="DSPy repository")
        if self.expected_dataset_revision:
            actual = git_revision(self.dataset_path.parent)
            if actual != self.expected_dataset_revision:
                raise ConfigurationError(
                    "StudyBench dataset revision mismatch: "
                    f"expected {self.expected_dataset_revision}, got {actual}"
                )
            require_clean_git(self.dataset_path.parent, label="StudyBench dataset")


def git_revision(path: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ConfigurationError(f"Cannot determine git revision for {path}") from exc
    return result.stdout.strip()


def optional_git_revision(path: Path) -> str | None:
    try:
        return git_revision(path)
    except ConfigurationError:
        return None


def require_clean_git(path: Path, *, label: str) -> None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ConfigurationError(f"Cannot inspect git status for {path}") from exc
    if result.stdout.strip():
        raise ConfigurationError(
            f"{label} has local modifications; use the pinned clean snapshot"
        )


def prompt_text(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(f"Cannot read required prompt: {path}") from exc
    if "prompt_name:" not in text or "version:" not in text:
        raise ConfigurationError(f"Prompt lacks name/version header: {path}")
    return text


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def from_environment(
    *,
    dataset_path: Path,
    repository_path: Path,
    output_root: Path,
    model: str | None,
    grader_model: str | None,
    condition: str,
    question_limit: int,
    question_ids: tuple[str, ...],
    max_tool_iterations: int,
    evaluation_thinking: bool,
    ollama_context_length: int | None,
    ollama_max_output_tokens: int | None,
    max_tool_output_chars: int | None,
    guide_path: Path | None = None,
) -> RunSettings:
    selected_model = (
        model
        or os.environ.get("OLLAMA_MODEL")
        or DEFAULT_OLLAMA_MODEL
    )
    selected_grader = (
        grader_model
        or os.environ.get("STUDYLOOP_GRADER_MODEL")
        or DEFAULT_GRADER_MODEL
    )
    return RunSettings(
        dataset_path=dataset_path,
        repository_path=repository_path,
        output_root=output_root,
        model=selected_model,
        grader_model=selected_grader,
        condition=condition,
        question_limit=question_limit,
        question_ids=question_ids,
        max_tool_iterations=max_tool_iterations,
        evaluation_thinking=evaluation_thinking,
        ollama_base_url=os.environ.get(
            "OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL
        ),
        ollama_model_digest=os.environ.get(
            "OLLAMA_MODEL_DIGEST", DEFAULT_OLLAMA_MODEL_DIGEST
        ),
        ollama_timeout_seconds=_env_float(
            "STUDYLOOP_OLLAMA_TIMEOUT_SECONDS", 900.0
        ),
        ollama_temperature=_env_float(
            "STUDYLOOP_OLLAMA_TEMPERATURE", 0.0
        ),
        ollama_seed=_env_int("STUDYLOOP_OLLAMA_SEED", 42),
        ollama_context_length=(
            ollama_context_length
            if ollama_context_length is not None
            else _env_int("STUDYLOOP_OLLAMA_CONTEXT_LENGTH", 32_768)
        ),
        ollama_max_output_tokens=(
            ollama_max_output_tokens
            if ollama_max_output_tokens is not None
            else _env_int("STUDYLOOP_OLLAMA_MAX_OUTPUT_TOKENS", 2_048)
        ),
        max_tool_output_chars=(
            max_tool_output_chars
            if max_tool_output_chars is not None
            else _env_int("STUDYLOOP_MAX_TOOL_OUTPUT_CHARS", 4_000)
        ),
        guide_path=guide_path,
        grader_reasoning_effort=os.environ.get(
            "STUDYLOOP_GRADER_REASONING_EFFORT", "high"
        ),
        grader_max_output_tokens=_env_int(
            "STUDYLOOP_GRADER_MAX_OUTPUT_TOKENS", 8_192
        ),
        grader_api_key=os.environ.get("OPENAI_API_KEY"),
        grader_base_url=os.environ.get("OPENAI_BASE_URL"),
    )


def require_loopback_url(value: str) -> None:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise ConfigurationError(
            "OLLAMA_BASE_URL must use a loopback host; keep Ollama behind "
            "the private SSH tunnel"
        )


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be numeric") from exc
