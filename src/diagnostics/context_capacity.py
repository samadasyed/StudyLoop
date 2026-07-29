from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

from src.agents.client import OllamaChatClient, OllamaError
from src.config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_MODEL_DIGEST,
    ConfigurationError,
    require_loopback_url,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def benchmark(
    *,
    base_url: str,
    model: str,
    expected_digest: str | None,
    contexts: list[int],
    timeout_seconds: float,
    prompt_fill_ratio: float,
    output_path: Path,
) -> dict:
    require_loopback_url(base_url)
    if not contexts or any(context < 4_096 for context in contexts):
        raise ConfigurationError("Every context candidate must be at least 4096")
    if not 0.1 <= prompt_fill_ratio <= 0.8:
        raise ConfigurationError("prompt_fill_ratio must be between 0.1 and 0.8")

    results: list[dict] = []
    health: dict | None = None
    for context_length in contexts:
        client = OllamaChatClient(
            model=model,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            temperature=0,
            seed=42,
            context_length=context_length,
            max_output_tokens=16,
            thinking=False,
        )
        if health is None:
            health = client.health_check(expected_digest=expected_digest)
        target_words = int(context_length * prompt_fill_ratio)
        synthetic_context = "token " * target_words
        prompt = (
            "This is a synthetic context-capacity diagnostic. It contains no "
            "StudyBench questions or answers. Read the repeated tokens, then "
            "reply with exactly OK.\n\n"
            f"{synthetic_context}"
        )
        started = time.monotonic()
        response = client.create_response(
            instructions=(
                "This is an infrastructure diagnostic, not an evaluation. "
                "Reply with exactly OK and do not call tools."
            ),
            input_items=[{"role": "user", "content": prompt}],
        )
        elapsed = time.monotonic() - started
        runtime = client.runtime_status()
        results.append(
            {
                "requested_context_length": context_length,
                "prompt_fill_ratio": prompt_fill_ratio,
                "synthetic_word_count": target_words,
                "prompt_eval_count": response.input_tokens,
                "eval_count": response.output_tokens,
                "wall_time_seconds": elapsed,
                "total_duration_ns": response.raw.get("total_duration"),
                "load_duration_ns": response.raw.get("load_duration"),
                "prompt_eval_duration_ns": response.raw.get(
                    "prompt_eval_duration"
                ),
                "eval_duration_ns": response.raw.get("eval_duration"),
                "done_reason": response.raw.get("done_reason"),
                "response_text": response.output_text,
                "runtime_status": runtime,
            }
        )

    report = {
        "diagnostic": "ollama_context_capacity",
        "created_at": datetime.now(UTC).isoformat(),
        "uses_studybench_data": False,
        "health": health,
        "candidates": results,
        "decision_rule": (
            "Freeze 32768 if it completes reliably with acceptable throughput. "
            "Use 16384 only if 32768 is unstable. Test 65536 separately only "
            "after 32768 shows hardware headroom."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    parser = argparse.ArgumentParser(
        description="Benchmark safe Ollama context sizes without StudyBench data."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
    )
    parser.add_argument(
        "--expected-digest",
        default=os.environ.get(
            "OLLAMA_MODEL_DIGEST", DEFAULT_OLLAMA_MODEL_DIGEST
        ),
    )
    parser.add_argument(
        "--contexts",
        type=int,
        nargs="+",
        default=[16_384, 32_768],
    )
    parser.add_argument("--timeout-seconds", type=float, default=900)
    parser.add_argument("--prompt-fill-ratio", type=float, default=0.6)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=(
            PROJECT_ROOT
            / "results"
            / "diagnostics"
            / f"context-capacity-{timestamp}.json"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = benchmark(
            base_url=args.base_url,
            model=args.model,
            expected_digest=args.expected_digest,
            contexts=args.contexts,
            timeout_seconds=args.timeout_seconds,
            prompt_fill_ratio=args.prompt_fill_ratio,
            output_path=args.output_path,
        )
    except (ConfigurationError, OllamaError) as exc:
        print(f"error: {exc}")
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"saved: {args.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
