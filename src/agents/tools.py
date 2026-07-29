from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


MAX_RESULTS = 200
DEFAULT_MAX_OUTPUT_CHARS = 4_000
MAX_FILE_BYTES = 2_000_000


class RepositoryToolError(ValueError):
    """A visible, recorded repository-tool failure."""


@dataclass(frozen=True)
class ToolDefinition:
    schema: dict[str, Any]
    handler: Callable[..., str]


class RepositoryTools:
    def __init__(
        self, root: Path, *, max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    ) -> None:
        if max_output_chars < 1:
            raise ValueError("max_output_chars must be positive")
        self.root = root.resolve(strict=True)
        self.max_output_chars = max_output_chars
        self.files_read: set[str] = set()
        self._tools = {
            "glob": ToolDefinition(self._glob_schema(), self.glob),
            "grep": ToolDefinition(self._grep_schema(), self.grep),
            "read_file": ToolDefinition(self._read_file_schema(), self.read_file),
        }

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema for tool in self._tools.values()]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            definition = self._tools[name]
        except KeyError as exc:
            raise RepositoryToolError(f"Unknown repository tool: {name}") from exc
        return definition.handler(**arguments)

    def glob(self, pattern: str) -> str:
        self._validate_relative_pattern(pattern)
        matches: list[str] = []
        for match in self.root.glob(pattern):
            if self._is_allowed(match):
                suffix = "/" if match.is_dir() else ""
                matches.append(f"{match.relative_to(self.root).as_posix()}{suffix}")
                if len(matches) >= MAX_RESULTS:
                    break
        return json.dumps(
            {"matches": sorted(matches), "truncated": len(matches) >= MAX_RESULTS}
        )

    def grep(self, query: str, include_glob: str | None) -> str:
        if not query:
            raise RepositoryToolError("grep query cannot be empty")
        try:
            pattern = re.compile(query)
        except re.error as exc:
            raise RepositoryToolError(f"Invalid regular expression: {exc}") from exc
        file_glob = include_glob or "**/*"
        self._validate_relative_pattern(file_glob)
        matches: list[dict[str, Any]] = []
        output_chars = 0
        for path in self.root.glob(file_glob):
            if not path.is_file() or not self._is_allowed(path):
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            relative = path.relative_to(self.root).as_posix()
            self.files_read.add(relative)
            for line_number, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    entry = {
                        "path": relative,
                        "line": line_number,
                        "text": line,
                    }
                    matches.append(entry)
                    output_chars += len(line) + len(relative) + 24
                    if (
                        len(matches) >= MAX_RESULTS
                        or output_chars >= self.max_output_chars
                    ):
                        return json.dumps({"matches": matches, "truncated": True})
        return json.dumps({"matches": matches, "truncated": False})

    def read_file(
        self, path: str, start_line: int | None, end_line: int | None
    ) -> str:
        target = self._resolve_file(path)
        if start_line is not None and start_line < 1:
            raise RepositoryToolError("start_line must be at least 1")
        if end_line is not None and end_line < 1:
            raise RepositoryToolError("end_line must be at least 1")
        start = start_line or 1
        end = end_line
        if end is not None and end < start:
            raise RepositoryToolError("end_line cannot be less than start_line")
        if target.stat().st_size > MAX_FILE_BYTES:
            raise RepositoryToolError(
                f"File exceeds {MAX_FILE_BYTES} byte read limit: {path}"
            )
        try:
            lines = target.read_text(encoding="utf-8").splitlines()
        except UnicodeError as exc:
            raise RepositoryToolError(f"File is not UTF-8 text: {path}") from exc
        selected = lines[start - 1 : end]
        rendered = "\n".join(
            f"{number:04d}: {line}"
            for number, line in enumerate(selected, start=start)
        )
        truncated = False
        if len(rendered) > self.max_output_chars:
            rendered = rendered[: self.max_output_chars]
            truncated = True
        relative = target.relative_to(self.root).as_posix()
        self.files_read.add(relative)
        return json.dumps(
            {
                "path": relative,
                "start_line": start,
                "end_line": start + len(selected) - 1,
                "content": rendered,
                "truncated": truncated,
            }
        )

    def _resolve_file(self, path: str) -> Path:
        if not path or Path(path).is_absolute():
            raise RepositoryToolError("read_file path must be non-empty and relative")
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root):
            raise RepositoryToolError("Path escapes the repository root")
        if not target.is_file():
            raise RepositoryToolError(f"File does not exist: {path}")
        if not self._is_allowed(target):
            raise RepositoryToolError(f"Path is not readable: {path}")
        return target

    def _validate_relative_pattern(self, pattern: str) -> None:
        parts = Path(pattern).parts
        if not pattern or Path(pattern).is_absolute() or ".." in parts:
            raise RepositoryToolError(
                "Patterns must be non-empty, relative, and cannot contain '..'"
            )

    def _is_allowed(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
        except OSError:
            return False
        if not resolved.is_relative_to(self.root):
            return False
        relative_parts = resolved.relative_to(self.root).parts
        return ".git" not in relative_parts

    @staticmethod
    def _glob_schema() -> dict[str, Any]:
        return {
            "type": "function",
            "name": "glob",
            "description": "List repository paths matching a relative glob.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Relative glob such as 'dspy/**/*.py'.",
                    }
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        }

    @staticmethod
    def _grep_schema() -> dict[str, Any]:
        return {
            "type": "function",
            "name": "grep",
            "description": "Regex-search UTF-8 repository files.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Python regular expression.",
                    },
                    "include_glob": {
                        "type": ["string", "null"],
                        "description": "Optional relative file glob, e.g. '**/*.py'.",
                    },
                },
                "required": ["query", "include_glob"],
                "additionalProperties": False,
            },
        }

    @staticmethod
    def _read_file_schema() -> dict[str, Any]:
        return {
            "type": "function",
            "name": "read_file",
            "description": "Read a UTF-8 repository file with numbered lines.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Repository-relative file path.",
                    },
                    "start_line": {
                        "type": ["integer", "null"],
                        "description": "Optional first line, one-indexed.",
                    },
                    "end_line": {
                        "type": ["integer", "null"],
                        "description": "Optional inclusive last line.",
                    },
                },
                "required": ["path", "start_line", "end_line"],
                "additionalProperties": False,
            },
        }
