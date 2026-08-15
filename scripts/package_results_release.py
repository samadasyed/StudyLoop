"""Audit and package the completed StudyLoop result directory for release."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "studyloop-full-source-grounded-v2-final"
DEFAULT_SOURCE = PROJECT_ROOT / "results" / "experiments" / EXPERIMENT_NAME
DEFAULT_OUTPUT = PROJECT_ROOT / "dist"
ARCHIVE_NAME = f"{EXPERIMENT_NAME}.tar.gz"
EXCLUDED_PATHS = {"supervisor.pid"}

PRIVATE_KEY = re.compile(rb"BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY")
OPENAI_LIKE = re.compile(r"sk-[A-Za-z0-9_-]{20,}")
GITHUB_TOKEN = re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}")
BEARER_TOKEN = re.compile(
    rb"authorization.{0,20}bearer [A-Za-z0-9._-]{20,}", re.IGNORECASE
)


class ReleaseAuditError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release_files(source: Path) -> list[Path]:
    if source.is_symlink():
        raise ReleaseAuditError(f"result directory cannot be a symlink: {source}")
    symlinks = [path for path in source.rglob("*") if path.is_symlink()]
    if symlinks:
        relative = symlinks[0].relative_to(source).as_posix()
        raise ReleaseAuditError(f"symlink in result directory: {relative}")
    files = [
        path
        for path in source.rglob("*")
        if path.is_file() and path.relative_to(source).as_posix() not in EXCLUDED_PATHS
    ]
    return sorted(files, key=lambda path: path.relative_to(source).as_posix())


def walk_strings(value: Any, path: str = "$") -> Iterable[tuple[str, str]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from walk_strings(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk_strings(child, f"{path}[{index}]")
    elif isinstance(value, str):
        yield path, value


def allowed_encrypted_content_match(
    event: dict[str, Any], json_path: str, matches: list[re.Match[str]]
) -> bool:
    return (
        event.get("event") == "grader_response"
        and json_path.startswith("$.payload.raw.output[")
        and json_path.endswith(".encrypted_content")
        and all(len(match.group()) >= 500 for match in matches)
    )


def audit_openai_like(path: Path) -> int:
    matches = 0
    if path.suffix not in {".json", ".jsonl"}:
        text = path.read_text(errors="ignore")
        if OPENAI_LIKE.search(text):
            raise ReleaseAuditError(f"unreviewed OpenAI-like token in {path}")
        return matches

    with path.open(errors="ignore") as handle:
        for line_number, line in enumerate(handle, 1):
            if not OPENAI_LIKE.search(line):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReleaseAuditError(
                    f"OpenAI-like token in unparsable JSON at {path}:{line_number}"
                ) from exc
            for json_path, value in walk_strings(event):
                found = list(OPENAI_LIKE.finditer(value))
                if not found:
                    continue
                if not allowed_encrypted_content_match(event, json_path, found):
                    raise ReleaseAuditError(
                        f"unreviewed OpenAI-like token at {path}:{line_number} {json_path}"
                    )
                matches += len(found)
    return matches


def audit_files(source: Path, files: list[Path]) -> dict[str, int]:
    if not source.is_dir():
        raise ReleaseAuditError(f"missing result directory: {source}")
    required = {
        "run_manifest.json",
        "scores.canonical.csv",
        "state.json",
        "analysis/performance_vs_compute.svg",
    }
    present = {path.relative_to(source).as_posix() for path in files}
    missing = sorted(required - present)
    if missing:
        raise ReleaseAuditError(f"missing required release files: {missing}")

    counts = {
        "files": len(files),
        "bytes": 0,
        "raw_jsonl": 0,
        "openai_encrypted_content_allowlist_matches": 0,
        "workspace_path_files": 0,
    }
    for path in files:
        relative = path.relative_to(source).as_posix()
        lowered = {part.lower() for part in Path(relative).parts}
        if ".env" in lowered or "agentdocs" in lowered or "artifacts" in lowered:
            raise ReleaseAuditError(f"private or downloaded path in release: {relative}")
        data = path.read_bytes()
        counts["bytes"] += len(data)
        if relative.startswith("raw/") and path.suffix == ".jsonl":
            counts["raw_jsonl"] += 1
        if b"/home/" in data:
            raise ReleaseAuditError(f"local home path in release: {relative}")
        if b"/workspace/" in data:
            counts["workspace_path_files"] += 1
        if PRIVATE_KEY.search(data):
            raise ReleaseAuditError(f"private key material in release: {relative}")
        if GITHUB_TOKEN.search(data):
            raise ReleaseAuditError(f"GitHub-like token in release: {relative}")
        if BEARER_TOKEN.search(data):
            raise ReleaseAuditError(f"bearer-like token in release: {relative}")
        counts["openai_encrypted_content_allowlist_matches"] += audit_openai_like(path)
    return counts


def data_readme() -> bytes:
    text = f"""# StudyLoop full raw results

Experiment: `{EXPERIMENT_NAME}`

This package contains every preserved successful and failed model trajectory,
Gemma thinking record, frozen guide, checkpoint, score table, analysis artifact,
and the service log from the completed run. The ephemeral `supervisor.pid` file
is intentionally excluded.

Recorded `/workspace/StudyLoop/...` paths identify the original run location.
They are retained unchanged for integrity and are not expected to exist on a
different machine.

The raw evaluation logs contain StudyBench questions and grader responses but
do not contain `gold_answer`, `rubric`, or `evidence` fields. They include
private Gemma thinking traces. Five opaque OpenAI `encrypted_content` values
match a broad `sk-...` detector; the packaging audit allows those values only in
the exact grader-response field, requires a matched span of at least 500
characters, and rejects such matches everywhere else.

StudyBench is licensed CC BY 4.0. Its DSPy items and evidence are derived from
the MIT-licensed DSPy repository. StudyLoop source is MIT-licensed. See the
source repository's `docs/RESULTS_DATA.md` for links and full attribution.
"""
    return text.encode()


def manifest(source: Path, files: list[Path], audit: dict[str, int]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": EXPERIMENT_NAME,
        "source_directory": source.name,
        "excluded_paths": sorted(EXCLUDED_PATHS),
        "audit": audit,
        "files": [
            {
                "path": path.relative_to(source).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_path(path),
            }
            for path in files
        ],
    }


def add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    info.mtime = 0
    archive.addfile(info, io.BytesIO(data))


def package(source: Path, output: Path) -> tuple[Path, Path, Path, dict[str, int]]:
    files = release_files(source)
    audit = audit_files(source, files)
    release_manifest = manifest(source, files, audit)
    manifest_bytes = (json.dumps(release_manifest, indent=2, sort_keys=True) + "\n").encode()
    readme_bytes = data_readme()

    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / ARCHIVE_NAME
    with archive_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                prefix = EXPERIMENT_NAME
                add_bytes(archive, f"{prefix}/README.md", readme_bytes)
                add_bytes(archive, f"{prefix}/RELEASE_MANIFEST.json", manifest_bytes)
                for path in files:
                    relative = path.relative_to(source).as_posix()
                    info = archive.gettarinfo(path, arcname=f"{prefix}/{relative}")
                    info.uid = info.gid = 0
                    info.uname = info.gname = "root"
                    info.mtime = 0
                    with path.open("rb") as handle:
                        archive.addfile(info, handle)

    manifest_path = output / f"{EXPERIMENT_NAME}.manifest.json"
    manifest_path.write_bytes(manifest_bytes)
    digest = sha256_path(archive_path)
    checksum_path = output / f"{ARCHIVE_NAME}.sha256"
    checksum_path.write_text(f"{digest}  {ARCHIVE_NAME}\n")
    return archive_path, checksum_path, manifest_path, audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    archive, checksum, release_manifest, audit = package(
        args.source.resolve(), args.output.resolve()
    )
    print(f"release audit: {json.dumps(audit, sort_keys=True)}")
    print(f"archive: {archive}")
    print(f"checksum: {checksum}")
    print(f"manifest: {release_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
